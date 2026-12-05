"""CLI entrypoint and trace formatter for the Mini-Courier Planner capstone project."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import List

from src.benchmark import run_benchmarks
from src.datasets import generate_synthetic_dataset, load_dataset, save_dataset
from src.knapsack import format_dp_table
from src.models import CourierPlan
from src.planner import MiniCourierPlanner
from src.routing import exact_tsp_bruteforce


STUDENT_BANNER = """================================================================================
  K.R. MANGALAM UNIVERSITY, GURUGRAM, HARYANA
  Course   : Design & Analysis of Algorithms (ETCCDA302)
  Project  : Capstone Assignment - Mini-Courier Planner
  Student  : Vaibhav  |  Roll No: 2501420010
  Programme: B.Tech CSE Data Science (Section A)
  Faculty  : Dr. Shweta Agarwal
================================================================================
"""


def render_plan_report(
    plan: CourierPlan,
    show_dp_table: bool = True,
    compare_exact_tsp: bool = True,
    graph=None,
) -> str:
    """Format a complete Phase 1-3 execution trace for terminal display and report evidence."""
    buf = io.StringIO()
    buf.write(STUDENT_BANNER)
    buf.write(f"Dataset          : {plan.dataset_name}\n")
    buf.write(f"Hub Node         : {plan.route_plan.hub}\n")
    buf.write(f"Vehicle Capacity : {plan.capacity} kg\n")
    buf.write(f"Total Parcels    : {len(plan.all_parcels)}\n\n")

    # Phase 2A: Sorted Parcels
    buf.write("--- PHASE 2A: PACKAGE PRIORITIZATION (MERGE SORT) ---\n")
    buf.write(f"{'ID':<7} {'Destination':<16} {'Prio':>4} {'DL(h)':>5} {'Wt(kg)':>6} {'Value':>6} {'Val/Wt':>7}  Description\n")
    buf.write("-" * 80 + "\n")
    for p in plan.sorted_parcels:
        buf.write(
            f"{p.parcel_id:<7} {p.destination:<16} {p.priority:>4} {p.deadline:>5} "
            f"{p.weight:>6} {p.value:>6} {p.value_density:>7.2f}  {p.description}\n"
        )
    buf.write("\n")

    # Phase 2B: 0/1 Knapsack DP
    pack = plan.packing_result
    buf.write("--- PHASE 2B: BOX FILLING (0/1 KNAPSACK DYNAMIC PROGRAMMING) ---\n")
    if show_dp_table and pack.dp_table is not None:
        buf.write(format_dp_table(pack.dp_table, plan.sorted_parcels, max_cols=25))
        buf.write("\n\n")

    if pack.trace_steps:
        buf.write("Backtracking Trace:\n")
        for step in pack.trace_steps:
            buf.write(f"  * {step}\n")
        buf.write("\n")

    buf.write("Selected Packing Plan:\n")
    for p in pack.selected_parcels:
        buf.write(f"  [+] {p.parcel_id} -> {p.destination} (weight={p.weight}kg, value={p.value}, prio={p.priority})\n")
    for p in pack.excluded_parcels:
        buf.write(f"  [-] {p.parcel_id} -> {p.destination} (weight={p.weight}kg, value={p.value}) [Deferred]\n")
    buf.write(
        f"\nPacking Summary  : {len(pack.selected_parcels)}/{len(plan.all_parcels)} parcels | "
        f"Weight = {pack.total_weight}/{pack.capacity} kg ({pack.utilization_pct:.1f}%) | "
        f"Total Utility Value = {pack.total_value}\n\n"
    )

    # Phase 3: Dijkstra & Nearest-Neighbor TSP
    rp = plan.route_plan
    buf.write("--- PHASE 3: SHORTEST PATHS (DIJKSTRA) & ROUTE PLAN (NEAREST-NEIGHBOR TSP) ---\n")
    buf.write(f"Shortest Paths from {rp.hub}:\n")
    for stop, (dist, path) in sorted(rp.shortest_paths_from_hub.items()):
        buf.write(f"  {rp.hub} -> {stop:<16} : {dist:>5.1f} km  via {' -> '.join(path)}\n")

    buf.write("\nOrdered Delivery Route Sequence:\n")
    buf.write(f"  {' -> '.join(rp.ordered_stops)}\n\n")

    buf.write("Leg-by-Leg Road Navigation:\n")
    for idx, leg in enumerate(rp.legs, start=1):
        buf.write(
            f"  Leg {idx}: {leg.from_stop} -> {leg.to_stop} ({leg.distance:.1f} km) "
            f"[Road path: {' -> '.join(leg.road_path)}]\n"
        )
    buf.write(f"\nTotal Route Distance : {rp.total_distance:.2f} km\n")

    unique_stops = [s for s in dict.fromkeys(p.destination for p in pack.selected_parcels) if s != rp.hub]
    if compare_exact_tsp and graph is not None and 1 <= len(unique_stops) <= 8:
        opt_order, opt_dist = exact_tsp_bruteforce(graph, rp.hub, unique_stops)
        gap = ((rp.total_distance - opt_dist) / opt_dist * 100.0) if opt_dist > 0 else 0.0
        buf.write(f"Exact Optimal TSP    : {' -> '.join(opt_order)} ({opt_dist:.2f} km, NN gap = {gap:.2f}%)\n")

    buf.write("\n--- RUNTIME BREAKDOWN ---\n")
    for key, val in plan.timings_ms.items():
        buf.write(f"  {key:<14}: {val:.4f} ms\n")
    buf.write("=" * 80 + "\n")
    return buf.getvalue()


def generate_sample_datasets(data_dir: Path) -> None:
    """Create sample_medium.json and sample_large.json deterministically if requested."""
    for filename, n_parcels, n_nodes, cap, seed in [
        ("sample_medium.json", 30, 15, 60, 202),
        ("sample_large.json", 120, 40, 120, 404),
    ]:
        name, hub, capacity, graph, parcels = generate_synthetic_dataset(
            num_parcels=n_parcels, num_nodes=n_nodes, capacity=cap, seed=seed, name=filename.replace(".json", "")
        )
        edges = []
        seen = set()
        for u in graph.nodes():
            for v, w in graph.neighbors(u):
                pair = tuple(sorted((u, v)))
                if pair not in seen:
                    seen.add(pair)
                    edges.append((u, v, w))
        save_dataset(
            path=data_dir / filename,
            name=name,
            hub=hub,
            capacity=capacity,
            nodes=graph.nodes(),
            edges=edges,
            parcels=parcels,
            directed=False,
        )


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mini-Courier Planner (ETCCDA302 Capstone)")
    parser.add_argument("--dataset", type=str, default="data/sample_small.json", help="Path to JSON dataset")
    parser.add_argument("--sort-algo", type=str, default="merge", choices=["merge", "quick", "insertion"])
    parser.add_argument("--show-dp-table", action="store_true", help="Display full 2D DP table")
    parser.add_argument("--export-trace", type=str, default="", help="Write output trace to a text file")
    parser.add_argument("--benchmark", action="store_true", help="Run Phase 4 scaling benchmarks and generate charts")
    parser.add_argument("--generate-datasets", action="store_true", help="Generate medium and large sample JSON datasets")
    args = parser.parse_args(argv)

    if args.generate_datasets:
        generate_sample_datasets(Path("data"))
        print("Generated data/sample_medium.json and data/sample_large.json")

    if args.benchmark:
        summary = run_benchmarks("outputs")
        print(STUDENT_BANNER)
        print("Phase 4 Benchmarks Complete!")
        print(json.dumps(summary, indent=2))
        print("\nSaved charts to outputs/charts/ (SVG & PNG) and data to outputs/benchmark_results.{json,csv}")
        return

    name, hub, capacity, graph, parcels = load_dataset(args.dataset)
    planner = MiniCourierPlanner(graph=graph, hub=hub)
    plan = planner.plan(
        parcels=parcels,
        capacity=capacity,
        dataset_name=name,
        sort_algorithm=args.sort_algo,
        keep_dp_table=True,
    )
    report_text = render_plan_report(plan, show_dp_table=args.show_dp_table or len(parcels) <= 15, graph=graph)
    print(report_text)

    if args.export_trace:
        out_file = Path(args.export_trace)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    main()
