# Online Assessment (OA) DSA Patterns & Revision Notes

## Sliding Window & Two Pointers
Use Sliding Window whenever the problem asks for the longest, shortest, or count of contiguous subarrays/substrings satisfying a monotonic condition.
- Fixed-size window: maintain sum/frequency map as `right` advances and `left = right - k` leaves.
- Variable-size window: expand `right`, update state, and shrink `left` while the window becomes invalid (for "longest valid") or while valid (for "shortest valid").
- Exact K distinct elements trick: `atMost(K) - atMost(K - 1)` avoids tricky shrinking invariants.
- Two pointers on sorted arrays: 3Sum, container with most water, trapping rain water (maintain `left_max` and `right_max`).

## Binary Search & Binary Search on Answer
Whenever a problem asks for "minimum possible maximum" or "maximum possible minimum" and monotonicity holds (`check(x)` transitions from False to True or True to False), binary search on the answer space `[low, high]`.
- Common OA problems: Koko Eating Bananas, Allocate Minimum Pages, Aggressive Cows, Capacity to Ship Packages Within D Days, Minimize Max Distance to Gas Station.
- Template tip: keep `ans = high` (or `-1`) and update `ans = mid` inside the `if check(mid):` branch instead of guessing whether `low` or `high` holds the answer after loop termination.
- Rotated sorted array: check which half `[low..mid]` or `[mid..high]` is sorted, then decide whether `target` lies within that sorted range.

## Monotonic Stack & Monotonic Queue
Use a monotonic stack to find the Next Greater Element, Previous Smaller Element, or span of dominance for each element in O(n) amortized time.
- Largest Rectangle in Histogram: maintain increasing height indices; pop when current height is smaller and compute area with `width = i - stack[-1] - 1`.
- Sliding Window Maximum: use a `collections.deque` storing indices in decreasing order of values; pop out-of-window indices from the front and smaller values from the back.
- Stock Span, Daily Temperatures, Sum of Subarray Minimums (careful with duplicate tie-breaking: use `<` on one side and `<=` on the other).

## Graph Algorithms & Shortest Paths
Identify whether the graph is unweighted, weighted (non-negative), negative-weighted, or a DAG before choosing the traversal:
- Unweighted shortest path / minimum steps: standard BFS (`deque`), mark visited WHEN PUSHING to queue (not when popping) to avoid TLE and duplicate queue entries.
- Multi-source BFS: push all starting sources (e.g., rotten oranges, 0-cells) into queue at distance 0 simultaneously.
- Cycle detection & ordering in DAGs: Kahn's algorithm (indegree array + queue); if processed count < V, a cycle exists.
- Weighted non-negative graphs: Dijkstra with `heapq` storing `(dist, node)`; skip stale heap entries where `d > dist[u]`.
- Dynamic connectivity / MST: Union-Find (DSU) with path compression and union by rank gives near-O(1) per operation. Essential for Kruskal's MST and "Number of Islands II" / redundant connections.

## Dynamic Programming Patterns
Always define the DP state clearly in words, write the recurrence relation, identify base cases, and determine iteration order before coding.
- 0/1 Knapsack & Subset Sum: iterate capacity backwards in 1D space optimization so each item is used at most once.
- Unbounded Knapsack / Coin Change: iterate capacity forwards when items can be reused infinitely; beware combinations (outer loop = coins) vs permutations (outer loop = target).
- LIS (Longest Increasing Subsequence): O(n^2) DP for general variants; O(n log n) patience sorting with `bisect_left` for pure length.
- Grid DP & String DP (LCS, Edit Distance, Palindromic Substrings): watch space optimization to 1D row and base case indexing (`dp[0][j]`, `dp[i][0]`).
- Bitmask DP: common in OAs when `N <= 16` or `N <= 20` (TSP, matching/partitioning subsets).

## OA Time-Saving Checklist
- Check constraints first: `N <= 20` suggests backtracking/bitmask; `N <= 10^3` allows O(N^2); `N <= 10^5` requires O(N log N) or O(N); `N <= 10^9` needs O(log N) or math.
- Watch out for integer overflow in C++/Java (`long long`) and recursion depth limit in Python (`sys.setrecursionlimit(200000)` or use iterative BFS/DFS).
- Always test empty/single-element inputs, all-equal elements, negative numbers, and disconnected graphs before submitting.
