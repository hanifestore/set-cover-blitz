"""Set Cover Blitz: fewest subsets covering {0..U-1}, or -1 if impossible.

Rebuilt for the Blitz batch format (up to 64 instances, U <= 40, M <= 64,
least CPU). Approach, per instance:

1. Reject fast when the union of all subsets misses an element.
2. Drop empty, duplicate and dominated subsets (a subset contained in
   another can never be in a strictly better cover).
3. Relabel elements by increasing degree, so the lowest set bit of the
   uncovered mask is always a least-covered element: branching on the
   subsets containing it is the narrowest branch available.
4. Cap the answer with a greedy cover, floor it with two lower bounds
   (universe size over the largest subset, and a packing bound: elements
   pairwise sharing no subset each need their own subset).
5. Decision search "cover within k subsets?" climbing k from the floor,
   memoising failed uncovered masks per k.

All set algebra is on Python int bitmasks, so each node is a handful of
big-int ops and bit_count calls.
"""
import os
import sys


def bits_of(mask):
    """Yield the indices of set bits, low to high."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def prune(masks, full):
    """Unique non-empty masks, largest first, dominated ones removed."""
    ordered = sorted({m for m in masks if m}, key=int.bit_count, reverse=True)
    kept = []
    for m in ordered:
        if not any(m | k == k for k in kept):
            kept.append(m)
    return kept


def relabel(masks, U):
    """Rename elements so rarer elements get lower bit positions."""
    degree = [0] * U
    for m in masks:
        for e in bits_of(m):
            degree[e] += 1
    rank = sorted(range(U), key=degree.__getitem__)
    new_bit = [0] * U
    for pos, elem in enumerate(rank):
        new_bit[elem] = 1 << pos
    renamed = []
    for m in masks:
        nm = 0
        for e in bits_of(m):
            nm |= new_bit[e]
        renamed.append(nm)
    return renamed


def solve(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full == 0:
        return 0

    ms = prune(masks, full)
    if ms[0] == full:
        return 1
    ms = tuple(relabel(ms, U))

    # Subsets containing each element, and each element's neighbourhood
    # (every element sharing a subset with it) for the packing bound.
    containing = [[] for _ in range(U)]
    for m in ms:
        for e in bits_of(m):
            containing[e].append(m)
    containing = [tuple(x) for x in containing]
    neighbourhood = []
    for e in range(U):
        hood = 0
        for m in containing[e]:
            hood |= m
        neighbourhood.append(hood)
    neighbourhood = tuple(neighbourhood)
    biggest = ms[0].bit_count()

    def packing_bound(uncovered, cap):
        """Count pairwise-incompatible uncovered elements, stopping
        as soon as the count exceeds cap."""
        rest = uncovered
        count = 0
        while rest:
            elem = (rest & -rest).bit_length() - 1
            count += 1
            if count > cap:
                return count
            rest &= ~neighbourhood[elem]
        return count

    floor = max(-(-U // biggest), packing_bound(full, U))

    # Greedy cover: an upper bound, often already optimal.
    uncovered = full
    greedy = 0
    while uncovered:
        best = max(ms, key=lambda m: (m & uncovered).bit_count())
        uncovered &= ~best
        greedy += 1
    if greedy == floor:
        return greedy

    failed = {}

    def can_cover(uncovered, budget):
        if uncovered == 0:
            return True
        if budget == 0:
            return False
        if -(-uncovered.bit_count() // biggest) > budget:
            return False
        if packing_bound(uncovered, budget) > budget:
            return False
        if failed.get(uncovered, -1) >= budget:
            return False
        # Branch on the least-covered uncovered element (lowest bit),
        # trying the subsets that cover most of what remains first, so
        # a feasible budget is usually confirmed on the first descent.
        elem = (uncovered & -uncovered).bit_length() - 1
        branches = sorted(
            containing[elem],
            key=lambda m: (m & uncovered).bit_count(),
            reverse=True,
        )
        for m in branches:
            if can_cover(uncovered & ~m, budget - 1):
                return True
        if failed.get(uncovered, -1) < budget:
            failed[uncovered] = budget
        return False

    for k in range(floor, greedy):
        failed.clear()
        if can_cover(full, k):
            return k
    return greedy


def run(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return b""
    pos = 1
    answers = []
    for _ in range(numbers[0]):
        U, M = numbers[pos], numbers[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            size = numbers[pos]
            pos += 1
            mask = 0
            for elem in numbers[pos:pos + size]:
                mask |= 1 << elem
            pos += size
            masks.append(mask)
        answers.append(str(solve(U, masks)))
    return ("\n".join(answers) + "\n").encode()


def main():
    # The grader drops one input file in /input and expects the answer
    # in /output under the same id; stdin/stdout is the local fallback.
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
