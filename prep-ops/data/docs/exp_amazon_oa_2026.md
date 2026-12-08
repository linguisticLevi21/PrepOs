# Amazon SDE-1 / Intern OA & Interview Experience (Campus 2026)

## Timeline & Overview
Applied via campus placement portal in August 2026. CGPA cutoff was 7.0 with no active backlogs. Approximately 450 students took the Online Assessment on HackerEarth / Amazon platform, and 38 were shortlisted for interviews.

## Online Assessment (OA)
The OA lasted 115 minutes and consisted of three parts:
- Coding Question 1 (Medium): Given an array of package weights and server capacities, find the minimum number of operations to balance load across clusters. Solved using sorting + two pointers in O(n log n). Passed all 15/15 test cases.
- Coding Question 2 (Medium-Hard): Shortest path in a grid with obstacles where up to K obstacles can be removed (classic 3D BFS state `(row, col, remaining_k)`). Passed 14/15 test cases (1 TLE due to Python set overhead; switching to a 3D visited array fixed similar problems in practice).
- Amazon Work Style Assessment & Work Simulation: Situational judgment questions mapped directly to Amazon Leadership Principles (Customer Obsession, Ownership, Bias for Action, Dive Deep). Tip: stay consistent across paired prompts and prioritize long-term customer trust over quick hacks.

## Technical Interview - Round 1 (60 mins)
Started with 10 minutes on my internship project (caching layer and SQL query optimization), followed by two coding problems on a live shared editor:
1. Top K Frequent Elements in a data stream / logs. Discussed min-heap O(n log k) vs bucket sort O(n).
2. Lowest Common Ancestor of a Binary Tree, followed by a follow-up where parent pointers are given and nodes may not exist in the tree.
Behavioral LP question: "Tell me about a time you missed a deadline or made a mistake and how you handled it."

## Technical Interview - Round 2 (60 mins)
Focused heavily on problem-solving and edge-case analysis:
1. LRU Cache implementation from scratch using doubly linked list + hashmap. Interviewer asked about thread safety and eviction under memory pressure.
2. Course Schedule II (topological sort with cycle detection using Kahn's algorithm).
Behavioral LP question: "Tell me about a time you disagreed with a teammate or mentor and used data to resolve it."

## Key Takeaways
- Write clean variable names and dry-run with edge cases (empty input, single element, cycles) before saying you're done.
- Prepare 2-3 concrete STAR stories mapped to Ownership, Dive Deep, Deliver Results, and Learn and Be Curious.
