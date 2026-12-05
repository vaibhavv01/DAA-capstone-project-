"""Comprehensive unit and integration tests for the Mini-Courier Planner."""

from __future__ import annotations

import itertools
import random
import unittest
from pathlib import Path

from src.datasets import generate_synthetic_dataset, load_dataset
from src.graph import DeliveryGraph
from src.knapsack import knapsack_01_dp, knapsack_01_space_optimized
from src.models import Parcel
from src.planner import MiniCourierPlanner
from src.routing import dijkstra, exact_tsp_bruteforce, nearest_neighbor_tsp, reconstruct_path
from src.sorting import insertion_sort, merge_sort, prioritize_parcels, quick_sort


class TestSortingAlgorithms(unittest.TestCase):
    def test_sorting_parity_and_edge_cases(self) -> None:
        for arr in ([], [1], [5, 4, 3, 2, 1], [3, 1, 2, 3, 1, 0, -4]):
            expected = sorted(arr)
            self.assertEqual(merge_sort(arr), expected)
            self.assertEqual(quick_sort(arr), expected)
            self.assertEqual(insertion_sort(arr), expected)
            self.assertEqual(merge_sort(arr, reverse=True), sorted(arr, reverse=True))
            self.assertEqual(quick_sort(arr, reverse=True), sorted(arr, reverse=True))
            self.assertEqual(insertion_sort(arr, reverse=True), sorted(arr, reverse=True))

    def test_merge_sort_stability(self) -> None:
        items = [("a", 2), ("b", 1), ("c", 2), ("d", 1), ("e", 2)]
        sorted_items = merge_sort(items, key=lambda x: x[1])
        self.assertEqual(sorted_items, [("b", 1), ("d", 1), ("a", 2), ("c", 2), ("e", 2)])

    def test_parcel_prioritization_order(self) -> None:
        p1 = Parcel("P1", "A", weight=5, value=40, priority=2, deadline=4)
        p2 = Parcel("P2", "B", weight=4, value=50, priority=1, deadline=5)
        p3 = Parcel("P3", "C", weight=3, value=30, priority=1, deadline=2)
        for algo in ("merge", "quick", "insertion"):
            ordered = prioritize_parcels([p1, p2, p3], algorithm=algo)
            self.assertEqual([p.parcel_id for p in ordered], ["P3", "P2", "P1"])


class TestKnapsackDP(unittest.TestCase):
    def test_matches_bruteforce_on_random_instances(self) -> None:
        rng = random.Random(12345)
        for trial in range(15):
            n = rng.randint(4, 10)
            capacity = rng.randint(5, 25)
            parcels = [
                Parcel(
                    parcel_id=f"P{i}",
                    destination="A",
                    weight=rng.randint(1, 10),
                    value=rng.randint(5, 60),
                    priority=1,
                    deadline=5,
                )
                for i in range(n)
            ]

            best_val = 0
            for mask in range(1 << n):
                w_sum = sum(parcels[i].weight for i in range(n) if mask & (1 << i))
                v_sum = sum(parcels[i].value for i in range(n) if mask & (1 << i))
                if w_sum <= capacity and v_sum > best_val:
                    best_val = v_sum

            res_2d = knapsack_01_dp(parcels, capacity, keep_table=True)
            res_1d = knapsack_01_space_optimized(parcels, capacity)

            self.assertEqual(res_2d.total_value, best_val, f"Failed on trial {trial}")
            self.assertEqual(res_1d.total_value, best_val, f"1D DP failed on trial {trial}")
            self.assertLessEqual(res_2d.total_weight, capacity)
            self.assertLessEqual(res_1d.total_weight, capacity)
            self.assertEqual(sum(p.value for p in res_2d.selected_parcels), res_2d.total_value)
            self.assertEqual(sum(p.value for p in res_1d.selected_parcels), res_1d.total_value)

    def test_zero_capacity_and_overweight(self) -> None:
        p1 = Parcel("P1", "A", weight=10, value=100, priority=1, deadline=1)
        res_zero = knapsack_01_dp([p1], capacity=0)
        self.assertEqual(res_zero.total_value, 0)
        self.assertEqual(res_zero.selected_parcels, [])

        res_over = knapsack_01_dp([p1], capacity=5)
        self.assertEqual(res_over.total_value, 0)
        self.assertEqual(res_over.selected_parcels, [])


class TestRoutingAndTSP(unittest.TestCase):
    def test_dijkstra_shortest_path_and_reconstruction(self) -> None:
        g = DeliveryGraph.from_edge_list(
            nodes=["HUB", "A", "B", "C"],
            edges=[("HUB", "A", 2.0), ("A", "C", 2.0), ("HUB", "B", 1.0), ("B", "C", 10.0)],
        )
        dists, preds = dijkstra(g, "HUB")
        self.assertEqual(dists["C"], 4.0)
        self.assertEqual(reconstruct_path(preds, "HUB", "C"), ["HUB", "A", "C"])

    def test_negative_edge_rejected(self) -> None:
        g = DeliveryGraph()
        with self.assertRaises(ValueError):
            g.add_edge("HUB", "A", -3.0)

    def test_nearest_neighbor_tsp_visits_all_stops_and_returns(self) -> None:
        g = DeliveryGraph.from_edge_list(
            nodes=["HUB", "A", "B", "C", "D"],
            edges=[
                ("HUB", "A", 2.0),
                ("A", "B", 3.0),
                ("B", "C", 4.0),
                ("C", "D", 2.0),
                ("D", "HUB", 3.0),
                ("HUB", "C", 10.0),
            ],
        )
        route = nearest_neighbor_tsp(g, "HUB", ["C", "A", "B", "A"])
        self.assertEqual(route.ordered_stops[0], "HUB")
        self.assertEqual(route.ordered_stops[-1], "HUB")
        self.assertEqual(set(route.ordered_stops), {"HUB", "A", "B", "C"})
        self.assertAlmostEqual(sum(leg.distance for leg in route.legs), route.total_distance, places=4)

        _, opt_dist = exact_tsp_bruteforce(g, "HUB", ["A", "B", "C"])
        self.assertGreaterEqual(route.total_distance, opt_dist)


class TestEndToEndPipeline(unittest.TestCase):
    def test_sample_small_dataset_pipeline(self) -> None:
        dataset_path = Path(__file__).resolve().parent.parent / "data" / "sample_small.json"
        name, hub, cap, graph, parcels = load_dataset(dataset_path)
        planner = MiniCourierPlanner(graph=graph, hub=hub)
        plan = planner.plan(parcels=parcels, capacity=cap, dataset_name=name)

        self.assertEqual(plan.packing_result.total_weight, 20)
        self.assertEqual(plan.packing_result.total_value, 210)
        self.assertEqual(plan.route_plan.ordered_stops[0], "HUB")
        self.assertEqual(plan.route_plan.ordered_stops[-1], "HUB")

        expected_stops = {p.destination for p in plan.packing_result.selected_parcels}
        self.assertTrue(expected_stops.issubset(set(plan.route_plan.ordered_stops)))

    def test_synthetic_large_dataset_pipeline(self) -> None:
        name, hub, cap, graph, parcels = generate_synthetic_dataset(80, 25, 100, seed=42, name="TestLarge")
        planner = MiniCourierPlanner(graph=graph, hub=hub)
        plan = planner.plan(parcels=parcels, capacity=cap, dataset_name=name, keep_dp_table=False)
        self.assertLessEqual(plan.packing_result.total_weight, cap)
        self.assertGreater(plan.packing_result.total_value, 0)
        self.assertGreater(plan.route_plan.total_distance, 0)


if __name__ == "__main__":
    unittest.main()
