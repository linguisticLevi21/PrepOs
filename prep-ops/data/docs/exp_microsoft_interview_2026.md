# Microsoft SDE Campus Interview Experience (2026)

## Online Assessment (Codility - 90 mins)
Two coding problems with hidden test cases (no feedback on hidden cases during submission, so write your own edge-case tests):
1. Minimum deletions to make character frequencies unique (Greedy + frequency array).
2. Maximum length of a concatenated string with unique characters (Bitmask backtracking, O(2^N) where N <= 16).

## Round 1: Technical DSA (45 mins)
The interviewer was a Senior Engineer from Azure Compute. After brief introductions, we jumped straight into coding:
- Problem 1: Serialize and Deserialize a Binary Tree. I used level-order BFS with `"#"` markers for null nodes. Discussed space trade-offs vs preorder DFS.
- Problem 2: Implement a Trie with prefix search and wildcard `.` matching (WordDictionary). Walked through recursion depth and memory optimization.
- Quick CS fundamentals check: Process vs Thread, Virtual Memory & Page Faults, and TCP 3-way handshake vs UDP.

## Round 2: Low-Level Design & Problem Solving (60 mins)
Asked to design an in-memory Parking Lot or Rate Limiter system:
- Clarified requirements: multiple vehicle types (bike, car, truck), multiple floors, spot allocation strategy (nearest to entry), and ticketing/pricing.
- Defined clean classes: `ParkingLot`, `ParkingFloor`, `ParkingSpot`, `Vehicle`, `Ticket`, `PricingStrategy` (Strategy pattern).
- Discussed concurrency: using per-floor locks or atomic spot reservation to prevent double-booking when two gates assign the same spot simultaneously.

## Round 3: AA (As Appropriate) / Hiring Manager Round (45 mins)
- Deep dive into my backend project: why I chose SQLite/Postgres, how I handled schema migrations, and how I would scale the API to 10x traffic using read replicas, async queues, and caching.
- Coding question: Merge K Sorted Lists using a min-heap (O(N log K)).
- Behavioral discussion: handling ambiguity, learning new codebases quickly, and why Microsoft.
- Verdict: Received the offer two days later!
