# Capstone Project Report: Mini-Courier Planner

**K.R. Mangalam University, Gurugram, Haryana**  
**Course:** Design & Analysis of Algorithms (`ETCCDA302`)  
**Faculty:** Dr. Shweta Agarwal  
**Student Name:** Vaibhav  
**Roll Number:** `2501420010`  
**Programme & Section:** B.Tech CSE Data Science — Section A  
**Mapped Course Outcomes & Bloom's Level:** CO1, CO2, CO3, CO4 — L5 (Create / Evaluate)  

---

## Phase 1: Courier Problem Design and Planning (20 Marks)

### 1.1 Problem Statement
Modern last-mile logistics must solve two coupled optimization problems for every dispatch van:
1. **Which parcels should be loaded** onto a vehicle with strict weight capacity $W$, respecting service priorities, deadlines, and parcel utility values?
2. **In what sequence should the selected destinations be visited** on a weighted city road network starting and ending at the central depot (`HUB`), minimizing total travel distance?

### 1.2 Data Model Design (`src/models.py`, `src/graph.py`)
- **`Parcel`**: Immutable record containing `parcel_id`, `destination` (graph node), integer `weight` (kg), `value` (utility score), `priority` (`1` = Critical to `4` = Economy), `deadline` (hours), and `description`.
- **`DeliveryGraph`**: Adjacency-list representation `dict[str, list[tuple[str, float]]]` for $O(V + E)$ memory efficiency on sparse road networks, with non-negative edge weight validation and `to_adjacency_matrix()` support.
- **`CourierPlan`**: Aggregates `sorted_parcels`, `KnapsackResult` (selected/excluded parcels, DP table, backtracking trace, utilization %), `RoutePlan` (shortest paths from `HUB`, ordered stops, road-level `RouteLeg` list, total distance), and stage-wise timings.

### 1.3 Integrated Pipeline Architecture
```text
[Pending Parcels + Capacity W + Road Graph]
                  │
                  ▼
  Phase 2A: Merge Sort Prioritization  ──► Deterministic order by (priority, deadline, -value, weight, id)
                  │
                  ▼
  Phase 2B: 0/1 Knapsack DP            ──► Optimal parcel subset <= W kg maximizing total utility
                  │
                  ▼
  Phase 3A: Dijkstra's Algorithm       ──► Shortest paths & distances between HUB and unique stops
                  │
                  ▼
  Phase 3B: Nearest-Neighbor TSP       ──► Ordered round-trip delivery route & total road distance
```

### 1.4 Suitability of Selected Algorithms
- **Merge Sort** guarantees $\Theta(n \log n)$ worst-case time and **stability**, ensuring parcels with equal `(priority, deadline, value, weight)` keep deterministic arrival order.
- **0/1 Knapsack DP** is exact (unlike greedy value/weight heuristics, which can leave unused capacity and suboptimal total utility).
- **Dijkstra's Algorithm** with a binary min-heap finds exact shortest paths on road networks with non-negative distances in $O((V + E) \log V)$ per stop.
- **Nearest-Neighbor TSP** avoids the $O(k!)$ factorial explosion of exact TSP when $k$ grows, computing a complete delivery tour in $O(k^2)$ time over the Dijkstra metric matrix.

---

## Phase 2: Package Prioritization and Box Filling (20 Marks)

### 2.1 Parcel Prioritization (`src/sorting.py`)
`prioritize_parcels()` implements **Merge Sort**, **3-Way Randomized Quick Sort**, and **Insertion Sort** from scratch using the composite key `(priority, deadline, -value, weight, parcel_id)`.

On the 8-parcel Gurugram dataset (`data/sample_small.json`, capacity $W = 20\text{ kg}$), Merge Sort produces:

| Order | Parcel ID | Destination | Priority | Deadline (h) | Weight (kg) | Value | Val/Wt | Description |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `P101` | `Sector_14` | 1 | 2 | 4 | 50 | 12.50 | Medical Diagnostic Kit |
| 2 | `P102` | `CyberHub` | 1 | 3 | 6 | 65 | 10.83 | Enterprise Server SSD |
| 3 | `P103` | `MG_Road` | 2 | 4 | 5 | 55 | 11.00 | Signed Legal Contracts |
| 4 | `P104` | `Sohna_Road` | 2 | 5 | 8 | 70 | 8.75 | University Lab Sensor Rig |
| 5 | `P105` | `Udyog_Vihar` | 2 | 6 | 7 | 62 | 8.86 | Prototype PCB Assembly |
| 6 | `P106` | `Golf_Course_Rd` | 3 | 7 | 3 | 32 | 10.67 | Retail Electronics Parcel |
| 7 | `P107` | `Sector_56` | 3 | 8 | 9 | 68 | 7.56 | Office Laser Printer |
| 8 | `P108` | `CyberHub` | 4 | 12 | 5 | 40 | 8.00 | Corporate Stationery Pack |

### 2.2 Optimal Box Filling via 0/1 Knapsack DP (`src/knapsack.py`)
The bottom-up recurrence is:
$$dp[i][w] = \begin{cases} dp[i-1][w] & \text{if } w_i > w \\ \max\big(dp[i-1][w],\; v_i + dp[i-1][w - w_i]\big) & \text{if } w_i \le w \end{cases}$$

**Generated DP Table (`dp[0..8][0..20]`) for `Gurugram_City_Small`:**
```text
Item \ Cap   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19  20
----------------------------------------------------------------------------------------------
0 (none)     0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
P101         0   0   0   0  50  50  50  50  50  50  50  50  50  50  50  50  50  50  50  50  50
P102         0   0   0   0  50  50  65  65  65  65 115 115 115 115 115 115 115 115 115 115 115
P103         0   0   0   0  50  55  65  65  65 105 115 120 120 120 120 170 170 170 170 170 170
P104         0   0   0   0  50  55  65  65  70 105 115 120 120 125 135 170 170 175 185 190 190
P105         0   0   0   0  50  55  65  65  70 105 115 120 120 127 135 170 170 177 185 190 190
P106         0   0   0  32  50  55  65  82  87 105 115 120 137 147 152 170 170 177 202 202 209
P107         0   0   0  32  50  55  65  82  87 105 115 120 137 147 152 170 170 177 202 202 209
P108         0   0   0  32  50  55  65  82  87 105 115 120 137 147 152 170 170 177 202 202 210
```

**Backtracking Trace & Packing Result:**
- **Selected:** `P101` (4 kg, 50), `P102` (6 kg, 65), `P103` (5 kg, 55), `P108` (5 kg, 40)
- **Deferred:** `P104`, `P105`, `P106`, `P107`
- **Total Weight:** `20 / 20 kg` (**100.0% utilization**) | **Optimal Utility Value:** `210`
- *Insight:* A greedy density heuristic (`Val/Wt`) would pick `P101, P103, P102, P106` (18 kg, utility `202`), leaving 2 kg unused and missing the optimal `210` packing (`P108` fills the remaining 5 kg exactly).

---

## Phase 3: Route Maker and Graph Processing (20 Marks)

### 3.1 Road Network & Shortest Paths (Dijkstra's Algorithm)
From the selected parcels, the unique delivery stops are `{Sector_14, MG_Road, CyberHub}`. Running `dijkstra(graph, "HUB")` yields:

| Destination | Shortest Distance from `HUB` | Road Path |
|---|---:|---|
| `Sector_14` | `4.5 km` | `HUB -> Sector_14` |
| `MG_Road` | `8.0 km` | `HUB -> Sector_14 -> MG_Road` |
| `CyberHub` | `10.5 km` | `HUB -> Udyog_Vihar -> CyberHub` |

### 3.2 Nearest-Neighbor TSP Route Sequence (`src/routing.py`)
Starting at `HUB`, the Nearest-Neighbor heuristic selects the closest unvisited stop at each step over the Dijkstra pairwise distance matrix and returns to `HUB`:

- **Ordered Route:** `HUB -> Sector_14 -> MG_Road -> CyberHub -> HUB`
- **Leg 1:** `HUB -> Sector_14` (`4.5 km`, path `HUB -> Sector_14`)
- **Leg 2:** `Sector_14 -> MG_Road` (`3.5 km`, path `Sector_14 -> MG_Road`)
- **Leg 3:** `MG_Road -> CyberHub` (`3.0 km`, path `MG_Road -> CyberHub`)
- **Leg 4:** `CyberHub -> HUB` (`10.5 km`, path `CyberHub -> Udyog_Vihar -> HUB`)
- **Total Route Distance:** **`21.50 km`** (matches the exact brute-force TSP optimum of `21.50 km`, **`0.00%` gap**).

---

## Phase 4: Performance Testing and Optimization (20 Marks)

All experiments were executed via `python main.py --benchmark` (median of 3 runs per configuration) and verified with 10 automated unit/integration tests (`python -m unittest discover -s tests -v`, all 10 passing in `0.036 s`).

### 4.1 Multi-Dataset End-to-End Verification
| Dataset | Parcels ($n$) | Nodes ($V$) | Capacity ($W$) | Loaded Parcels | Weight Utilization | Utility | Route Distance | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gurugram_City_Small` | 8 | 8 | 20 kg | 4 / 8 | 20/20 kg (100.0%) | 210 | 21.50 km | `0.5275 ms` |
| `sample_medium` | 30 | 15 | 60 kg | 13 / 30 | 59/60 kg (98.3%) | 1203 | 95.10 km | `1.4805 ms` |
| `sample_large` | 120 | 40 | 120 kg | 31 / 120 | 120/120 kg (100.0%) | 2704 | 276.90 km | `4.5660 ms` |

### 4.2 Component Scaling Benchmarks
1. **Sorting Comparison (`n = 25 .. 1000`):**
   - At `n = 1000`, `Merge Sort` took `6.9553 ms` and `Quick Sort` took `3.9621 ms`, while `Insertion Sort` degraded quadratically to `56.4732 ms` (~8.1x slower than Merge Sort).
   ![Sorting Runtime Chart](../outputs/charts/sorting_runtime.png)

2. **0/1 Knapsack DP (`n = 80`, `W = 25 .. 400`):**
   - Runtime scales linearly with capacity $W$: `2D DP` scaled from `0.6668 ms` ($W=25$) to `6.3488 ms` ($W=400$), whereas `1D Bitmask DP` achieved `0.3717 ms` at $W=25$ and `7.1021 ms` at $W=400$ while cutting auxiliary memory from $O(nW)$ to $O(W)$.
   ![Knapsack Runtime Chart](../outputs/charts/knapsack_runtime.png)

3. **Graph & Routing Scaling (`V = 10 .. 150`):**
   - Combined Dijkstra + NN-TSP scaled smoothly from `0.3040 ms` ($V=10$) to `24.6858 ms` ($V=150$).
   ![Routing Runtime Chart](../outputs/charts/routing_runtime.png)

4. **End-to-End Pipeline Breakdown (`n = 200, V = 80, W = 150`):**
   - `Merge Sort`: `1.1132 ms` (4.8%) | `Knapsack DP`: `8.0630 ms` (34.8%) | `Dijkstra + NN-TSP`: `14.0255 ms` (60.4%) | **Total:** `23.2017 ms`.
   ![Pipeline Breakdown Chart](../outputs/charts/pipeline_breakdown.png)

### 4.3 TSP Approximation Quality Evaluation
| Stop Count ($k$) | NN-TSP Distance | Exact Optimal TSP | Optimality Gap |
|---:|---:|---:|---:|
| 5 (`benchmark` seed) | `64.9 km` | `64.9 km` | `0.00%` |
| 6 (`benchmark` seed) | `72.7 km` | `63.6 km` | `14.31%` |
| 7 (`benchmark` seed) | `76.1 km` | `76.1 km` | `0.00%` |
| 7 (`sample_medium`) | `95.10 km` | `86.40 km` | `10.07%` |

### 4.4 Future Optimization Recommendations
1. **2-Opt Local Search Post-Processing:** Applying $O(k^2)$ 2-opt edge swaps on the Nearest-Neighbor tour typically reduces the 10–14% heuristic gap down to under 2% without exponential cost.
2. **Meet-in-the-Middle / Branch-and-Bound for Large $W$:** When capacity $W$ is very large (e.g., grams instead of kilograms), scaling $O(nW)$ DP becomes expensive; GCD weight scaling or Branch-and-Bound avoids pseudo-polynomial blowup.
3. **A\* Heuristic & Caching for Road Graphs:** Using Euclidean coordinate heuristics (A\*) and precomputing hub-to-zone shortest paths further reduces Dijkstra overhead on large city graphs.

---

## Phase 5: Demonstration & Viva Preparation Notes

- **Why Merge Sort over Insertion/Quick Sort?** Merge Sort guarantees $O(n \log n)$ worst-case complexity (unlike Quick Sort's $O(n^2)$ worst case) and is **stable**, preserving deterministic tie-breaking for parcels.
- **Why 0/1 Knapsack DP instead of Greedy?** Parcels cannot be split (0/1 constraint); greedy value-to-weight fails when high-density items leave awkward leftover capacity (as proven on `sample_small.json`: `202` greedy vs `210` DP optimal).
- **Why Dijkstra cannot handle negative edges?** Dijkstra greedily finalizes the minimum-distance unvisited vertex assuming path costs never decrease when extended; negative edges violate this invariant (Bellman-Ford would be required instead).
- **Why Nearest-Neighbor TSP is an approximation?** Exact TSP is NP-hard ($O(k!)$ or $O(k^2 2^k)$ via Held-Karp). Nearest-Neighbor runs in $O(k^2)$ and gives fast, practical routes with occasional 0–15% detour overhead on general metric graphs.
