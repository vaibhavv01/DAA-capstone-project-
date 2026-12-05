"""Core data models for the Mini-Courier Planner capstone project."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Parcel:
    """Represents a courier parcel awaiting prioritization, packing, and delivery.

    Attributes:
        parcel_id: Unique identifier (e.g., "P101").
        destination: Graph node ID where the parcel must be delivered.
        weight: Integer weight in kg (used as capacity cost in 0/1 Knapsack DP).
        value: Priority/utility score (objective to maximize in 0/1 Knapsack DP).
        priority: Service tier (1 = Critical/Same-Day, 2 = Express, 3 = Standard, 4 = Economy).
        deadline: Delivery deadline in hours from dispatch (smaller = more urgent).
        description: Optional human-readable label for the parcel.
    """

    parcel_id: str
    destination: str
    weight: int
    value: int
    priority: int
    deadline: int
    description: str = ""

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"Parcel {self.parcel_id} weight must be positive, got {self.weight}")
        if self.value < 0:
            raise ValueError(f"Parcel {self.parcel_id} value must be non-negative, got {self.value}")
        if self.priority < 1:
            raise ValueError(f"Parcel {self.parcel_id} priority must be >= 1, got {self.priority}")
        if self.deadline <= 0:
            raise ValueError(f"Parcel {self.parcel_id} deadline must be positive, got {self.deadline}")

    @property
    def value_density(self) -> float:
        """Return value-to-weight ratio for reporting and tie-breaking."""
        return self.value / self.weight


@dataclass
class KnapsackResult:
    """Result returned by 0/1 Knapsack Dynamic Programming."""

    selected_parcels: List[Parcel]
    excluded_parcels: List[Parcel]
    total_value: int
    total_weight: int
    capacity: int
    dp_table: List[List[int]] | None = None
    trace_steps: List[str] = field(default_factory=list)

    @property
    def utilization_pct(self) -> float:
        if self.capacity <= 0:
            return 0.0
        return (self.total_weight / self.capacity) * 100.0


@dataclass
class RouteLeg:
    """One leg of the delivery route between two stops using a shortest path."""

    from_stop: str
    to_stop: str
    distance: float
    road_path: List[str]


@dataclass
class RoutePlan:
    """Complete delivery route computed by Dijkstra + Nearest-Neighbor TSP."""

    hub: str
    ordered_stops: List[str]
    legs: List[RouteLeg]
    total_distance: float
    shortest_paths_from_hub: Dict[str, Tuple[float, List[str]]]
    pairwise_distances: Dict[Tuple[str, str], float]


@dataclass
class CourierPlan:
    """Integrated output of the Mini-Courier Planner pipeline."""

    dataset_name: str
    capacity: int
    all_parcels: List[Parcel]
    sorted_parcels: List[Parcel]
    packing_result: KnapsackResult
    route_plan: RoutePlan
    timings_ms: Dict[str, float]
