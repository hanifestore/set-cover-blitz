"""Set Cover Blitz: fewest subsets covering {0..U-1}, or -1 if impossible.

Blitz entry, tuned for least CPU on batches of up to 64 instances with
U <= 40 and M <= 64. The solver is a bitmask branch and bound: dominated
subsets are dropped first, elements are relabelled by increasing degree
so the lowest uncovered bit is always a least-covered element, a greedy
cover caps the answer from above, and a decision search ("cover within
k subsets?") climbs from a lower bound. The lower bounds are universe
size over the largest subset and a packing bound: elements no two of
which share a subset each need their own subset. Failed uncovered masks
are memoised per k so repeated subproblems cost one dict lookup.
"""
import os
import sys


def solve(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if not full:
        return 0
    # Dedupe, drop empty, largest first; drop dominated subsets.
    ms = sorted({m for m in masks if m}, key=int.bit_count, reverse=True)
    kept = []
    for m in ms:
        for k in kept:
            if m | k == k:
                break
        else:
            kept.append(m)
    ms = kept
    if ms[0] == full:
        return 1
    # Relabel elements by increasing degree.
    deg = [0] * U
    for m in ms:
        x = m
        while x:
            b = x & -x
            deg[b.bit_length() - 1] += 1
            x ^= b
    order = sorted(range(U), key=deg.__getitem__)
    nb = [0] * U
    for r, e in enumerate(order):
        nb[e] = 1 << r
    new = []
    for m in ms:
        x = m
        nm = 0
        while x:
            b = x & -x
            nm |= nb[b.bit_length() - 1]
            x ^= b
        new.append(nm)
    ms = tuple(new)
    # Subsets containing each element (largest first), and neighbourhoods.
    eset = [[] for _ in range(U)]
    for m in ms:
        x = m
        while x:
            b = x & -x
            eset[b.bit_length() - 1].append(m)
            x ^= b
    eset = [tuple(x) for x in eset]
    neigh = [0] * U
    for e in range(U):
        for m in eset[e]:
            neigh[e] |= m
    neigh = tuple(neigh)
    maxsize = ms[0].bit_count()

    def pack_lb(unc, d=99):
        rem = unc
        c = 0
        while rem:
            b = rem & -rem
            c += 1
            if c > d:
                return c
            rem &= ~neigh[b.bit_length() - 1]
        return c

    lb0 = max((U + maxsize - 1) // maxsize, pack_lb(full))
    # Greedy upper bound.
    unc = full
    g = 0
    while unc:
        bestm = 0
        bg = -1
        for m in ms:
            gain = (m & unc).bit_count()
            if gain > bg:
                bg = gain
                bestm = m
        unc &= ~bestm
        g += 1
    if g == lb0:
        return g
    seen = {}

    def dfs(unc, d):
        if not unc:
            return True
        if d == 0:
            return False
        if (unc.bit_count() + maxsize - 1) // maxsize > d:
            return False
        if pack_lb(unc, d) > d:
            return False
        if seen.get(unc, -1) >= d:
            return False
        e = (unc & -unc).bit_length() - 1
        for m in eset[e]:
            if dfs(unc & ~m, d - 1):
                return True
        if seen.get(unc, -1) < d:
            seen[unc] = d
        return False

    k = lb0
    while k < g:
        seen.clear()
        if dfs(full, k):
            return k
        k += 1
    return g


def run(data):
    it = list(map(int, data.split()))
    if not it:
        return b""
    i = 1
    out = []
    for _ in range(it[0]):
        U, M = it[i], it[i + 1]
        i += 2
        masks = []
        for _ in range(M):
            k = it[i]
            i += 1
            m = 0
            for e in it[i:i + k]:
                m |= 1 << e
            i += k
            masks.append(m)
        out.append(str(solve(U, masks)))
    return ("\n".join(out) + "\n").encode()


def main():
    # The grader gives one input file in /input and expects the answer in
    # /output with the same id; fall back to stdin/stdout for local runs.
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        with open("/output/" + name[:-3] + ".out", "wb") as f:
            f.write(run(data))
    else:
        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
