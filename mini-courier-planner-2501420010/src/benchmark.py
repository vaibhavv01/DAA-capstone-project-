"""Phase 4 benchmarking, scaling evaluation, and chart generation."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from src.charts import save_bar_chart, save_line_chart
from src.datasets import generate_synthetic_dataset
from src.knapsack import knapsack_01_dp, knapsack_01_space_optimized
from src.planner import MiniCourierPlanner
from src.routing import exact_tsp_bruteforce, nearest_neighbor_tsp
from src.sorting import prioritize_parcels


def _measure_ms(fn: Callable[[], object], repeats: int = 3) -> float:
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        end = time.perf_counter()
        samples.append((end - start) * 1000.0)
    return round(statistics.median(samples), 4)


def run_benchmarks(output_dir: str | Path = "outputs") -> Dict[str, Any]:
    """Run all Phase 4 performance experiments and save reports & charts."""
    out_path = Path(output_dir)
    charts_dir = out_path / "charts"
    out_path.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sorting scaling benchmark: Merge vs Quick vs Insertion
    sort_sizes = [25, 50, 100, 250, 500, 1000]
    sort_results: Dict[str, List[float]] = {
        "Merge Sort": [],
        "Quick Sort": [],
        "Insertion Sort": [],
    }
    for n in sort_sizes:
        _, _, _, _, parcels = generate_synthetic_dataset(num_parcels=n, num_nodes=20, capacity=100, seed=100 + n)
        sort_results["Merge Sort"].append(_measure_ms(lambda p=parcels: prioritize_parcels(p, "merge")))
        sort_results["Quick Sort"].append(_measure_ms(lambda p=parcels: prioritize_parcels(p, "quick")))
        sort_results["Insertion Sort"].append(_measure_ms(lambda p=parcels: prioritize_parcels(p, "insertion")))

    save_line_chart(
        svg_path=charts_dir / "sorting_runtime.svg",
        png_path=charts_dir / "sorting_runtime.png",
        title="Sorting Runtime vs Parcel Count (n)",
        x_label="Number of Parcels (n)",
        y_label="Runtime (ms)",
        x_values=sort_sizes,
        series=sort_results,
    )

    # 2. Knapsack DP benchmark: 2D DP vs 1D Space-Optimized DP
    knapsack_capacities = [25, 50, 100, 200, 400]
    knapsack_results: Dict[str, List[float]] = {
        "2D DP Table O(nW) space": [],
        "1D DP Bitmask O(W) space": [],
    }
    _, _, _, _, fixed_parcels = generate_synthetic_dataset(num_parcels=80, num_nodes=20, capacity=400, seed=77)
    for cap in knapsack_capacities:
        knapsack_results["2D DP Table O(nW) space"].append(
            _measure_ms(lambda p=fixed_parcels, c=cap: knapsack_01_dp(p, c, keep_table=True))
        )
        knapsack_results["1D DP Bitmask O(W) space"].append(
            _measure_ms(lambda p=fixed_parcels, c=cap: knapsack_01_space_optimized(p, c))
        )

    save_line_chart(
        svg_path=charts_dir / "knapsack_runtime.svg",
        png_path=charts_dir / "knapsack_runtime.png",
        title="0/1 Knapsack DP Runtime vs Capacity W (n=80)",
        x_label="Vehicle Capacity W (kg)",
        y_label="Runtime (ms)",
        x_values=knapsack_capacities,
        series=knapsack_results,
    )

    # 3. Graph & Routing benchmark: Dijkstra + Nearest-Neighbor TSP
    graph_nodes = [10, 25, 50, 100, 150]
    routing_times: List[float] = []
    for v_count in graph_nodes:
        _, hub, _, graph, parcels = generate_synthetic_dataset(
            num_parcels=v_count, num_nodes=v_count, capacity=100, seed=300 + v_count
        )
        stops = [p.destination for p in parcels[: max(5, v_count // 3)]]
        routing_times.append(
            _measure_ms(lambda g=graph, h=hub, s=stops: nearest_neighbor_tsp(g, h, s))
        )

    save_line_chart(
        svg_path=charts_dir / "routing_runtime.svg",
        png_path=charts_dir / "routing_runtime.png",
        title="Dijkstra + Nearest-Neighbor TSP Runtime vs Graph Size",
        x_label="Graph Nodes (V)",
        y_label="Runtime (ms)",
        x_values=graph_nodes,
        series={"Dijkstra + NN-TSP": routing_times},
    )

    # 4. End-to-end pipeline breakdown on a larger synthetic workload
    _, hub_l, cap_l, graph_l, parcels_l = generate_synthetic_dataset(
        num_parcels=200, num_nodes=80, capacity=150, seed=999, name="Large_Pipeline_Benchmark"
    )
    planner = MiniCourierPlanner(graph_l, hub=hub_l)
    plan_large = planner.plan(
        parcels=parcels_l,
        capacity=cap_l,
        dataset_name="Large_Pipeline_Benchmark",
        sort_algorithm="merge",
        keep_dp_table=False,
    )

    save_bar_chart(
        svg_path=charts_dir / "pipeline_breakdown.svg",
        png_path=charts_dir / "pipeline_breakdown.png",
        title="End-to-End Pipeline Breakdown (n=200, V=80, W=150)",
        y_label="Runtime (ms)",
        categories=["Merge Sort", "Knapsack DP", "Dijkstra+TSP"],
        values=[
            plan_large.timings_ms["sorting_ms"],
            plan_large.timings_ms["knapsack_ms"],
            plan_large.timings_ms["routing_ms"],
        ],
    )

    # 5. Nearest-Neighbor TSP approximation quality check against Exact TSP (k=6..8 stops)
    approx_checks: List[Dict[str, Any]] = []
    for k in [5, 6, 7]:
        _, hub_s, _, graph_s, parcels_s = generate_synthetic_dataset(
            num_parcels=k * 2, num_nodes=12, capacity=50, seed=500 + k
        )
        unique_stops = list(dict.fromkeys(p.destination for p in parcels_s))[:k]
        nn_plan = nearest_neighbor_tsp(graph_s, hub_s, unique_stops)
        opt_order, opt_dist = exact_tsp_bruteforce(graph_s, hub_s, unique_stops)
        gap_pct = ((nn_plan.total_distance - opt_dist) / opt_dist * 100.0) if opt_dist > 0 else 0.0
        approx_checks.append(
            {
                "stops": len(unique_stops),
                "nn_distance": nn_plan.total_distance,
                "exact_optimal_distance": opt_dist,
                "gap_pct": round(gap_pct, 2),
                "exact_order": opt_order,
            }
        )

    summary = {
        "sorting": {"sizes": sort_sizes, "runtimes_ms": sort_results},
        "knapsack": {"capacities": knapsack_capacities, "n": 80, "runtimes_ms": knapsack_results},
        "routing": {"nodes": graph_nodes, "runtimes_ms": routing_times},
        "pipeline_breakdown_ms": plan_large.timings_ms,
        "tsp_approximation_checks": approx_checks,
    }

    (out_path / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Also write tabular CSV for easy spreadsheet import
    with (out_path / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Category", "Parameter", "Algorithm", "Runtime_ms"])
        for idx, n in enumerate(sort_sizes):
            for algo, vals in sort_results.items():
                writer.writerow(["Sorting", f"n={n}", algo, vals[idx]])
        for idx, cap in enumerate(knapsack_capacities):
            for algo, vals in knapsack_results.items():
                writer.writerow(["Knapsack", f"n=80,W={cap}", algo, vals[idx]])
        for idx, v in enumerate(graph_nodes):
            writer.writerow(["Routing", f"V={v}", "Dijkstra + NN-TSP", routing_times[idx]])

    return summary
