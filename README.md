[README.md](https://github.com/user-attachments/files/35917880/README.md)
# Mini-Courier Planner — DAA Capstone Project (ETCCDA302)

**K.R. Mangalam University, Gurugram, Haryana**  
School of Engineering & Technology — Capstone Assignment

| Field | Details |
|---|---|
| **Student Name** | Vaibhav |
| **Roll Number** | `2501420010` |
| **Course & Section** | B.Tech CSE Data Science — Section A |
| **Subject & Code** | Design & Analysis of Algorithms (`ETCCDA302`) |
| **Faculty** | Dr. Shweta Agarwal |
| **Mapped COs & Bloom's Level** | CO1, CO2, CO3, CO4 — L5 (Create / Evaluate) |

---

## Project Overview

The **Mini-Courier Planner** is an integrated Python prototype (zero external runtime dependencies) that simulates an intelligent courier dispatch system. Given a list of pending parcels, a courier vehicle capacity $W$, and a weighted city road network anchored at a central `HUB`, the planner combines four classical algorithmic paradigms:

1. **Parcel Prioritization (Sorting — Merge Sort / Quick Sort / Insertion Sort):** Orders parcels deterministically by `(priority, deadline, -value, weight, parcel_id)` using a from-scratch stable **Merge Sort** ($O(n \log n)$ worst-case).
2. **Box Filling / Cargo Selection (Dynamic Programming — 0/1 Knapsack):** Selects the optimal subset of parcels that maximizes total delivery utility without exceeding capacity $W$, providing both a full 2D DP table ($O(nW)$ space) with backtracking trace and a space-optimized 1D bitmask variant ($O(W)$ space).
3. **Shortest-Path Computation (Greedy Graph Search — Dijkstra's Algorithm):** Uses a binary min-heap over an adjacency-list road graph to compute exact shortest paths and predecessor trees between `HUB` and every selected delivery destination in $O((V + E) \log V)$ per source.
4. **Delivery Route Sequencing (Approximation — Nearest-Neighbor TSP):** Builds a complete round-trip tour `HUB -> stops... -> HUB` in $O(k^2)$ over the Dijkstra metric distance matrix, expanding each tour leg into actual road-network hops (with an exact brute-force TSP baseline for small stop counts $k \le 8$).

---

## Repository Structure

```text
mini-courier-planner-2501420010/
├── data/
│   ├── sample_small.json          # Gurugram 8-node road network & 8 parcels (W=20 kg)
│   ├── sample_medium.json         # Synthetic 15-node network & 30 parcels (W=60 kg)
│   └── sample_large.json          # Synthetic 40-node network & 120 parcels (W=120 kg)
├── outputs/
│   ├── charts/                    # Generated SVG & PNG runtime comparison charts
│   ├── benchmark_results.json     # Phase 4 raw timing & approximation data
│   ├── benchmark_results.csv      # Tabular benchmark results
│   ├── sample_small_trace.txt     # Full captured Phase 2 & 3 execution trace
│   ├── sample_medium_trace.txt    # Medium dataset execution trace
│   └── sample_large_trace.txt     # Large dataset execution trace
├── report/
│   └── Capstone_Report.md         # Complete 5-phase report & Viva guide
├── src/
│   ├── models.py                  # Parcel, KnapsackResult, RouteLeg, RoutePlan, CourierPlan
│   ├── graph.py                   # Weighted DeliveryGraph (adjacency list + matrix export)
│   ├── sorting.py                 # Merge Sort, Quick Sort, Insertion Sort (from scratch)
│   ├── knapsack.py                # 2D 0/1 Knapsack DP + 1D space-optimized DP + table formatter
│   ├── routing.py                 # Heap-based Dijkstra, path reconstruction, NN-TSP, Exact TSP
│   ├── planner.py                 # End-to-end MiniCourierPlanner orchestrator
│   ├── datasets.py                # JSON dataset loader & synthetic graph/parcel generator
│   ├── charts.py                  # Pure-Python SVG & PNG chart generator
│   └── benchmark.py               # Phase 4 scaling benchmark & approximation evaluator
├── tests/
│   └── test_courier_planner.py    # Unit & integration tests (unittest)
├── main.py                        # CLI runner & formatted trace exporter
└── README.md
```

---

## Quick Start & Execution Steps

Requires **Python 3.10+** (tested on Python 3.14.6) with **no third-party packages**.

### 1. Run the Unit & Integration Test Suite
```bash
python -m unittest discover -s tests -v
```

### 2. Run the Gurugram Small Demonstration (with Full DP Table & Route Trace)
```bash
python main.py --dataset data/sample_small.json --show-dp-table --export-trace outputs/sample_small_trace.txt
```

### 3. Run Medium and Large Datasets
```bash
python main.py --dataset data/sample_medium.json --export-trace outputs/sample_medium_trace.txt
python main.py --dataset data/sample_large.json --export-trace outputs/sample_large_trace.txt
```

### 4. Run Phase 4 Benchmarks & Regenerate Charts
```bash
python main.py --benchmark
```

---

## Algorithm Complexity Summary

| Stage | Algorithm | Time Complexity | Space Complexity | Role in Pipeline |
|---|---|---|---|---|
| **Prioritization** | Merge Sort *(Primary)* | $\Theta(n \log n)$ | $O(n)$ | Stable priority + deadline ordering |
| **Prioritization** | Quick Sort *(3-way)* | $O(n \log n)$ avg / $O(n^2)$ worst | $O(\log n)$ stack | Runtime comparison |
| **Prioritization** | Insertion Sort *(Baseline)* | $O(n^2)$ worst / $O(n)$ best | $O(1)$ aux | Small-input vs scaling baseline |
| **Box Filling** | 0/1 Knapsack DP (2D) | $O(n \cdot W)$ | $O(n \cdot W)$ | Optimal cargo subset + DP table trace |
| **Box Filling** | 0/1 Knapsack DP (1D Bitmask) | $O(n \cdot W)$ | $O(W)$ | Space-optimized variant |
| **Shortest Paths** | Dijkstra (Binary Heap) | $O((k+1)(V + E)\log V)$ | $O(V)$ | All-stops shortest road paths |
| **Route Ordering** | Nearest-Neighbor TSP | $O(k^2)$ | $O(k)$ | Fast heuristic tour approximation |
| **Validation** | Exact Brute-Force TSP | $O(k!)$ | $O(k)$ | Optimality gap check for $k \le 9$ |

*(where $n$ = number of parcels, $W$ = vehicle weight capacity, $V$ = graph vertices, $E$ = graph edges, $k$ = unique selected delivery stops)*
