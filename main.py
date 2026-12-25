"""Exact minimum set cover for a batch of small instances.

Input:  T, then per instance U M followed by M subsets, each given as
        a size and that many element labels in [0, U).
Output: one line per instance -- the size of a smallest subfamily
        whose union is the whole universe, or -1 when some element
        belongs to no subset at all.

Method (bitmasks throughout, U <= 40 so a universe fits in one int):
  * discard empty / repeated subsets and any subset contained in
    another -- it can always be swapped for its container;
  * renumber elements rarest-first, so the lowest set bit of the
    still-uncovered mask is a good branching element;
  * bound the optimum between a greedy cover above and, below, both
    ceil(|uncovered| / largest subset) and a packing bound (elements
    no two of which share a subset each force a distinct choice);
  * test budgets upward from the lower bound with a depth-first
    decision search that branches on the subsets through the rarest
    uncovered element and remembers uncovered masks already shown
    to need more than a given budget.
"""
import os
import sys


def set_bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def drop_dominated(masks):
    """Non-empty distinct masks, biggest first, none containing another
    kept mask... i.e. keep a mask only if no kept mask covers it."""
    kept = []
    for m in sorted({m for m in masks if m}, key=int.bit_count, reverse=True):
        if all(m & k != m for k in kept):
            kept.append(m)
    return kept


def rarest_first(masks, width):
    """Permute bit positions so low-degree elements sit in low bits."""
    degree = [0] * width
    for m in masks:
        for e in set_bits(m):
            degree[e] += 1
    order = sorted(range(width), key=lambda e: degree[e])
    moved = [0] * width
    for new_pos, old_elem in enumerate(order):
        moved[old_elem] = 1 << new_pos
    out = []
    for m in masks:
        renamed = 0
        for e in set_bits(m):
            renamed |= moved[e]
        out.append(renamed)
    return out


def minimum_cover(width, masks):
    universe = (1 << width) - 1
    if universe == 0:
        return 0
    covered_by_all = 0
    for m in masks:
        covered_by_all |= m
    if covered_by_all != universe:
        return -1

    family = drop_dominated(masks)
    if family[0] == universe:
        return 1
    family = rarest_first(family, width)
    widest = max(m.bit_count() for m in family)

    # through[e]: subsets containing e.  reach[e]: union of those,
    # used by the packing bound (pick e, delete everything that could
    # be covered together with e, repeat).
    through = [[] for _ in range(width)]
    for m in family:
        for e in set_bits(m):
            through[e].append(m)
    reach = []
    for e in range(width):
        hood = 0
        for m in through[e]:
            hood |= m
        reach.append(hood)

    def packing(uncovered, limit):
        """Greedy maximal set of pairwise-incompatible elements;
        bail out early once it exceeds `limit`."""
        rest, tally = uncovered, 0
        while rest:
            e = (rest & -rest).bit_length() - 1
            tally += 1
            if tally > limit:
                return tally
            rest &= ~reach[e]
        return tally

    lower = max(-(-width // widest), packing(universe, width))

    # Greedy cover for the upper bound.
    rest, upper = universe, 0
    while rest:
        pick = max(family, key=lambda m: (m & rest).bit_count())
        rest &= ~pick
        upper += 1
    if upper == lower:
        return upper

    hopeless = {}  # uncovered mask -> largest budget proven too small

    def fits(uncovered, budget):
        if not uncovered:
            return True
        if budget <= 0:
            return False
        # Revision: cheapest refutations first -- memo hit and the
        # size bound before the packing scan -- and settle the
        # last-pick case by direct scan instead of recursing.
        if hopeless.get(uncovered, -1) >= budget:
            return False
        if -(-uncovered.bit_count() // widest) > budget:
            return False
        rarest = (uncovered & -uncovered).bit_length() - 1
        if budget == 1:
            return any(m & uncovered == uncovered
                       for m in through[rarest])
        if packing(uncovered, budget) > budget:
            return False
        options = sorted(through[rarest],
                         key=lambda m: (m & uncovered).bit_count(),
                         reverse=True)
        for m in options:
            if fits(uncovered & ~m, budget - 1):
                return True
        if hopeless.get(uncovered, -1) < budget:
            hopeless[uncovered] = budget
        return False

    for budget in range(lower, upper):
        hopeless.clear()
        if fits(universe, budget):
            return budget
    return upper


def solve_batch(raw):
    nums = list(map(int, raw.split()))
    if not nums:
        return b""
    cursor = 1
    lines = []
    for _ in range(nums[0]):
        width, count = nums[cursor], nums[cursor + 1]
        cursor += 2
        masks = []
        for _ in range(count):
            size = nums[cursor]
            cursor += 1
            mask = 0
            for e in nums[cursor:cursor + size]:
                mask |= 1 << e
            cursor += size
            masks.append(mask)
        lines.append(str(minimum_cover(width, masks)))
    return ("\n".join(lines) + "\n").encode()


def main():
    # Grader convention: one *.in file in /input, answer to /output
    # under the same stem.  Fall back to stdin/stdout locally.
    try:
        inputs = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        inputs = []
    if inputs:
        name = inputs[0]
        with open("/input/" + name, "rb") as fh:
            payload = fh.read()
        with open("/output/" + name[:-3] + ".out", "wb") as fh:
            fh.write(solve_batch(payload))
    else:
        sys.stdout.buffer.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
