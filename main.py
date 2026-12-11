# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads each test batch from $MAKEFUN_INPUT_DIR (default /input, the only
file there) and writes one optimum per case to the matching .out file in
$MAKEFUN_OUTPUT_DIR (default /output). Standard input is never read and
standard output is never written for answers.

Every case meets one of the four RULES bounds in terms of its usable
items (weight <= W): n*W, n*total_value, n <= 30, or all fit. The solver
filters to usable positive-value items, answers the all-fit case by a
sum, and otherwise picks per case the cheapest exact method the bounds
allow for that case:

- a SWAR bit-packed capacity or value DP (one big-integer lane per
  capacity/value, guarded lane arithmetic) when the packed size fits;
- branch-and-bound over items sorted by decreasing value density with
  a floored fractional bound, on a node budget, when the bound is
  promising;
- a Pareto-frontier merge (value DP over the skyline) otherwise, which
  is meet-in-the-middle shaped and stays exact at any size.

The packed DPs keep one lane per capacity/value in a single integer.
Lane width is chosen so a lane value never exceeds 2**(L-2)-1; the
comparison mask adds 2**(L-1) per lane before subtracting, which keeps
every lane of the difference inside [1, 2**L) so no borrow can cross a
lane, and the sign bit of a lane then says whether the candidate beats
the stored value. See tests/test_main.py for the independent oracles.
"""
import os
from bisect import bisect_right

# Packed-DP size gates, in bits of the packed integer. The gates keep the
# bigint work near the RULES cell bound (2e6 cells) while preferring the
# packed form, which is several times faster per cell than a loop.
_PACK_CAP_BITS = 4_000_000
_PACK_VAL_BITS = 4_000_000
# Branch-and-bound node budget for the medium shapes.
_BNB_BUDGET = 200_000


def _packed_cap(items, W, total_v):
    """Optimum by capacity DP packed into one integer, lane per capacity.

    Returns None when the lane width cannot hold total_v safely.
    """
    lanes = W + 1
    bits = max(16, total_v.bit_length() + 8)
    bits = (bits + 7) // 8 * 8
    if lanes * bits > _PACK_CAP_BITS or total_v > (1 << (bits - 2)) - 1:
        return None
    mask = (1 << bits) - 1
    unit = ((1 << (bits * lanes)) - 1) // mask
    mid = (1 << (bits - 1)) * unit
    full = mask * unit
    dp = 0
    hi = 0
    for w, v in items:
        hi += w
        if hi > W:
            hi = W
        cand = ((dp << (bits * w)) + v * unit) & full
        cand &= full ^ ((1 << (bits * w)) - 1)
        gt = ((cand + mid) - dp) & mid
        sel = gt - (gt >> (bits - 1))
        dp ^= (cand ^ dp) & sel
    raw = dp.to_bytes((bits * lanes + 7) // 8, "little")
    best = 0
    step = bits // 8
    # lane c starts at bit c*bits; bits is a multiple of 8 but the byte
    # offset c*bits/8 is exact only when bits % 8 == 0 per lane step.
    for c in range(lanes):
        pos = c * step
        x = int.from_bytes(raw[pos:pos + step + 1], "little") & mask
        if x > best:
            best = x
    return best


def _packed_val(items, W, total_v):
    """Optimum by value DP packed into one integer, lane per value.

    Lane c holds the minimum weight achieving value c, or INF =
    2**(bits-2) when c is unreachable. Every stored lane stays below
    2**(bits-1) (weights are capped by the lane-width choice), so the
    comparison mask (add 2**(bits-1) per lane, then subtract) never
    borrows across a lane. A challenger drawn from an unreachable lane
    exceeds INF; those lanes are folded back to INF before selection.
    Returns None when the case cannot be packed safely.
    """
    lanes = total_v + 1
    peak = max(W, max((w for w, _ in items), default=0))
    bits = max(24, peak.bit_length() + 8)
    bits = (bits + 7) // 8 * 8
    top = 1 << (bits - 2)
    if peak >= top or lanes * bits > _PACK_VAL_BITS:
        return None
    mask = (1 << bits) - 1
    unit = ((1 << (bits * lanes)) - 1) // mask
    inf = top * unit
    mid = (1 << (bits - 1)) * unit
    full = mask * unit
    dp = inf - top
    hi = 0
    for w, v in items:
        hi += v
        if hi > total_v:
            hi = total_v
        cand = (dp << (bits * v)) + w * unit
        cand &= full
        cand |= inf & (((1 << (bits * v)) - 1) |
                       (full ^ ((1 << (bits * (hi + 1))) - 1)))
        over = ((cand + mid) - (top + 1) * unit) & mid
        sel = over - (over >> (bits - 1))
        cand ^= (cand ^ inf) & sel
        gt = ((dp + mid) - cand) & mid
        sel = gt - (gt >> (bits - 1))
        dp ^= (cand ^ dp) & sel
    raw = dp.to_bytes((bits * lanes + 7) // 8, "little")
    step = bits // 8
    for c in range(total_v, -1, -1):
        pos = c * step
        x = int.from_bytes(raw[pos:pos + step + 1], "little") & mask
        if x <= W:
            return c
    return 0


def _lane_max_packed(dp, lanes, bits):
    """Maximum lane value of a packed DP (defined for clarity/tests)."""
    mask = (1 << bits) - 1
    raw = dp.to_bytes((bits * lanes + 7) // 8, "little")
    step = bits // 8
    best = 0
    for c in range(lanes):
        pos = c * step
        x = int.from_bytes(raw[pos:pos + step + 1], "little") & mask
        if x > best:
            best = x
    return best


def _mitm(usable, W):
    """Meet-in-the-middle: Pareto frontier of each half, then best pair."""
    mid = len(usable) // 2
    fw = [0]
    fv = [0]
    for w, v in usable[:mid]:
        cw = []
        cv = []
        for a, b in zip(fw, fv):
            nw = a + w
            if nw <= W:
                cw.append(nw)
                cv.append(b + v)
        fw, fv = _merge(fw, fv, cw, cv)
    bw = [0]
    bv = [0]
    for w, v in usable[mid:]:
        cw = []
        cv = []
        for a, b in zip(bw, bv):
            nw = a + w
            if nw <= W:
                cw.append(nw)
                cv.append(b + v)
        bw, bv = _merge(bw, bv, cw, cv)
    best = 0
    br = bisect_right
    for w, v in zip(fw, fv):
        j = br(bw, W - w)
        if j:
            c = v + bv[j - 1]
            if c > best:
                best = c
    return best


def _merge(fw, fv, cw, cv):
    ow = []
    ov = []
    i = j = 0
    nf = len(fw)
    nc = len(cw)
    best = -1
    while i < nf or j < nc:
        if j >= nc or (i < nf and fw[i] < cw[j]):
            nw = fw[i]
            nv = fv[i]
            i += 1
        elif i >= nf or cw[j] < fw[i]:
            nw = cw[j]
            nv = cv[j]
            j += 1
        else:
            nw = fw[i]
            nv = fv[i] if fv[i] >= cv[j] else cv[j]
            i += 1
            j += 1
        if nv > best:
            ow.append(nw)
            ov.append(nv)
            best = nv
    return ow, ov


def _frontier(items, W):
    """Exact optimum via an item-by-item Pareto frontier merge."""
    fw = [0]
    fv = [0]
    for w, v in items:
        cw = []
        cv = []
        for a, b in zip(fw, fv):
            nw = a + w
            if nw <= W:
                cw.append(nw)
                cv.append(b + v)
        ow = []
        ov = []
        i = j = 0
        nf = len(fw)
        nc = len(cw)
        best = -1
        while i < nf or j < nc:
            if j >= nc or (i < nf and fw[i] < cw[j]):
                nw = fw[i]
                nv = fv[i]
                i += 1
            elif i >= nf or cw[j] < fw[i]:
                nw = cw[j]
                nv = cv[j]
                j += 1
            else:
                nw = fw[i]
                nv = fv[i] if fv[i] >= cv[j] else cv[j]
                i += 1
                j += 1
            if nv > best:
                ow.append(nw)
                ov.append(nv)
                best = nv
        fw = ow
        fv = ov
    return fv[-1]


def _bnb(usable, W, budget):
    """Branch-and-bound with a floored fractional relaxation bound.

    Items are visited in decreasing density order (exact cross
    multiplication, stable on ties). Returns the optimum, or None when
    the node budget runs out so the caller can fall back.
    """
    import sys
    from functools import cmp_to_key

    n0 = len(usable)
    if n0 > 600:
        return None
    old_limit = sys.getrecursionlimit()
    if old_limit < n0 + 1000:
        sys.setrecursionlimit(n0 + 1000)

    def by_density(a, b):
        left = a[1] * b[0]
        right = b[1] * a[0]
        if left > right:
            return -1
        if left < right:
            return 1
        return 0

    order = sorted(usable, key=cmp_to_key(by_density))
    n = len(order)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i, (w, v) in enumerate(order):
        pref_w[i + 1] = pref_w[i] + w
        pref_v[i + 1] = pref_v[i] + v
    best = 0
    room = W
    for w, v in order:
        if w <= room:
            room -= w
            best += v
    nodes = [budget]

    def dfs(i, used_w, val):
        nonlocal best
        nodes[0] -= 1
        if nodes[0] < 0:
            return False
        if val > best:
            best = val
        if i == n:
            return True
        room = W - used_w
        # largest j with pref_w[j] - pref_w[i] <= room
        lo, hi = i, n + 1
        base = pref_w[i]
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if pref_w[mid] - base <= room:
                lo = mid
            else:
                hi = mid
        bound = val + pref_v[lo] - pref_v[i]
        if lo < n:
            w2, v2 = order[lo]
            bound += (room - (pref_w[lo] - base)) * v2 // w2
        if bound <= best:
            return True
        w, v = order[i]
        if used_w + w <= W and not dfs(i + 1, used_w + w, val + v):
            return False
        return dfs(i + 1, used_w, val)

    if dfs(0, 0, 0):
        return best
    return None


def solve(items, W):
    """Maximum total value of a 0/1 subset of items within capacity W."""
    usable = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if v > 0 and w <= W:
            usable.append((w, v))
            total_w += w
            total_v += v
    if not usable:
        return 0
    if total_w <= W:
        return total_v
    n = len(usable)
    cap_cells = n * (W + 1) if W <= 10 ** 7 else None
    val_cells = n * (total_v + 1) if total_v <= 10 ** 7 else None
    cap_ok = cap_cells is not None and cap_cells <= 2_000_000
    val_ok = val_cells is not None and val_cells <= 2_000_000
    # Meet-in-the-middle first whenever no DP bound holds: the frontier
    # is the cheapest exact method at n <= 30 and no search budget is
    # burned before it.
    if n <= 30 and not cap_ok and not val_ok:
        return _mitm(usable, W)
    if cap_ok:
        got = _packed_cap(usable, W, total_v)
        if got is not None:
            return got
        return _frontier(usable, W)
    if val_ok:
        got = _packed_val(usable, W, total_v)
        if got is not None:
            return got
        return _frontier(usable, W)
    got = _bnb(usable, W, _BNB_BUDGET)
    if got is not None:
        return got
    if W <= 10 ** 7:
        got = _packed_cap(usable, W, total_v)
        if got is not None:
            return got
    if total_v <= 10 ** 7:
        got = _packed_val(usable, W, total_v)
        if got is not None:
            return got
    return _frontier(usable, W)


def _solve_bytes(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = [(nums[idx + 2 * i], nums[idx + 2 * i + 1])
                 for i in range(n)]
        idx += 2 * n
        out.append(str(solve(items, W)))
    return ("\n".join(out) + "\n").encode()


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(inp) if f.endswith(".in"))
    except FileNotFoundError:
        names = []
    os.makedirs(outp, exist_ok=True)
    for name in names:
        with open(os.path.join(inp, name), "rb") as fh:
            result = _solve_bytes(fh.read())
        with open(os.path.join(outp, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)


if __name__ == "__main__":
    main()
