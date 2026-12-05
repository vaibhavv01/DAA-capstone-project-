"""Integrated Mini-Courier Planner pipeline combining Phases 1, 2, and 3."""

from __future__ import annotations

import time
from typing import Sequence

from src.graph import DeliveryGraph
from src.knapsack import knapsack_01_dp, knapsack_01_space_optimized
from src.models import CourierPlan, Parcel
from src.routing import nearest_neighbor_tsp
from src.sorting import prioritize_parcels


class MiniCourierPlanner:
    """Coordinates parcel prioritization, 0/1 Knapsack box filling, and route planning."""

    def __init__(self, graph: DeliveryGraph, hub: str = "HUB") -> None:
        self.graph = graph
        self.hub = hub

    def plan(
        self,
        parcels: Sequence[Parcel],
        capacity: int,
        dataset_name: str = "custom",
        sort_algorithm: str = "merge",
        keep_dp_table: bool = True,
        space_optimized_knapsack: bool = False,
        return_to_hub: bool = True,
    ) -> CourierPlan:
        """Execute the end-to-end courier planning workflow and record step timings."""
        t0 = time.perf_counter()
        sorted_parcels = prioritize_parcels(parcels, algorithm=sort_algorithm)
        t1 = time.perf_counter()

        if space_optimized_knapsack:
            packing = knapsack_01_space_optimized(sorted_parcels, capacity)
        else:
            packing = knapsack_01_dp(sorted_parcels, capacity, keep_table=keep_dp_table)
        t2 = time.perf_counter()

        delivery_stops = [p.destination for p in packing.selected_parcels]
        route_plan = nearest_neighbor_tsp(
            graph=self.graph,
            hub=self.hub,
            delivery_stops=delivery_stops,
            return_to_hub=return_to_hub,
        )
        t3 = time.perf_counter()

        timings_ms = {
            "sorting_ms": round((t1 - t0) * 1000.0, 4),
            "knapsack_ms": round((t2 - t1) * 1000.0, 4),
            "routing_ms": round((t3 - t2) * 1000.0, 4),
            "total_ms": round((t3 - t0) * 1000.0, 4),
        }

        return CourierPlan(
            dataset_name=dataset_name,
            capacity=capacity,
            all_parcels=list(parcels),
            sorted_parcels=sorted_parcels,
            packing_result=packing,
            route_plan=route_plan,
            timings_ms=timings_ms,
        )
