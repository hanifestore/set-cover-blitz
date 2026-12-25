# Set Cover Blitz: Minimum Subsets in Least CPU

![make.fun](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499.svg)
![rank](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/hanifestore/set-cover-blitz/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/hanifestore/set-cover-blitz/reward.svg)

Entry for the make.fun bounty
[Set Cover Blitz: Minimum Subsets in Least CPU](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499).

`main.py` (Python standard library only) reads a batch of exact set cover
instances and writes, per instance, the minimum number of subsets covering
all elements `{0..U-1}`, or `-1` if impossible. Under the grader it reads
the single `/input/<id>.in` file and writes `/output/<id>.out`; locally it
falls back to stdin/stdout, matching the sample in the brief.

Method: bitmask branch and bound — dominated subsets dropped, elements
relabelled by increasing degree, greedy upper bound, and a decision search
from a lower bound (size bound and packing bound) upward, with memoised
failed uncovered masks. Exact optimal counts only; least CPU wins.
