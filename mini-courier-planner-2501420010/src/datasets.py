"""Dataset loading and synthetic benchmark dataset generation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.graph import DeliveryGraph
from src.models import Parcel


def load_dataset(path: str | Path) -> Tuple[str, str, int, DeliveryGraph, List[Parcel]]:
    """Load a courier dataset JSON file into (name, hub, capacity, graph, parcels)."""
    file_path = Path(path)
    raw: Dict[str, Any] = json.loads(file_path.read_text(encoding="utf-8"))

    name = str(raw.get("name", file_path.stem))
    hub = str(raw.get("hub", "HUB"))
    capacity = int(raw["capacity"])
    directed = bool(raw.get("directed", False))

    nodes = [str(n) for n in raw["nodes"]]
    edges = [(str(e["from"]), str(e["to"]), float(e["weight"])) for e in raw["edges"]]
    graph = DeliveryGraph.from_edge_list(nodes=nodes, edges=edges, directed=directed)

    parcels = [
        Parcel(
            parcel_id=str(p["parcel_id"]),
            destination=str(p["destination"]),
            weight=int(p["weight"]),
            value=int(p["value"]),
            priority=int(p["priority"]),
            deadline=int(p["deadline"]),
            description=str(p.get("description", "")),
        )
        for p in raw["parcels"]
    ]
    return name, hub, capacity, graph, parcels


def save_dataset(
    path: str | Path,
    name: str,
    hub: str,
    capacity: int,
    nodes: List[str],
    edges: List[Tuple[str, str, float]],
    parcels: List[Parcel],
    directed: bool = False,
) -> None:
    """Serialize a courier dataset cleanly to JSON."""
    payload = {
        "name": name,
        "hub": hub,
        "capacity": capacity,
        "directed": directed,
        "nodes": nodes,
        "edges": [{"from": u, "to": v, "weight": w} for u, v, w in edges],
        "parcels": [
            {
                "parcel_id": p.parcel_id,
                "destination": p.destination,
                "weight": p.weight,
                "value": p.value,
                "priority": p.priority,
                "deadline": p.deadline,
                "description": p.description,
            }
            for p in parcels
        ],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_synthetic_dataset(
    num_parcels: int,
    num_nodes: int,
    capacity: int,
    seed: int = 42,
    name: str = "synthetic",
) -> Tuple[str, str, int, DeliveryGraph, List[Parcel]]:
    """Generate a connected weighted delivery graph and random parcel workload."""
    if num_nodes < 3:
        raise ValueError("num_nodes must be >= 3")

    rng = random.Random(seed)
    hub = "HUB"
    nodes = [hub] + [f"N{idx:03d}" for idx in range(1, num_nodes)]
    graph = DeliveryGraph(directed=False)
    for node in nodes:
        graph.add_node(node)

    # First construct a random spanning tree so the graph is guaranteed connected
    edge_set = set()
    for i in range(1, num_nodes):
        parent = nodes[rng.randint(0, i - 1)]
        child = nodes[i]
        w = round(rng.uniform(1.5, 18.0), 1)
        graph.add_edge(parent, child, w)
        edge_set.add(tuple(sorted((parent, child))))

    # Add extra cross-edges (~2 extra edges per node) to create non-trivial shortest paths
    extra_edges = min(num_nodes * 2, (num_nodes * (num_nodes - 1)) // 2 - (num_nodes - 1))
    attempts = 0
    added = 0
    while added < extra_edges and attempts < extra_edges * 10:
        attempts += 1
        u, v = rng.sample(nodes, 2)
        pair = tuple(sorted((u, v)))
        if pair not in edge_set:
            edge_set.add(pair)
            graph.add_edge(u, v, round(rng.uniform(2.0, 22.0), 1))
            added += 1

    destinations = nodes[1:]
    parcels: List[Parcel] = []
    for idx in range(1, num_parcels + 1):
        weight = rng.randint(1, max(2, min(15, capacity // 3)))
        priority = rng.randint(1, 4)
        deadline = rng.randint(1, 24)
        # Higher-priority parcels tend to have higher utility value
        base_val = (5 - priority) * 18 + rng.randint(5, 30) + weight * 3
        parcels.append(
            Parcel(
                parcel_id=f"P{idx:04d}",
                destination=rng.choice(destinations),
                weight=weight,
                value=base_val,
                priority=priority,
                deadline=deadline,
                description=f"Synthetic Parcel #{idx}",
            )
        )

    return name, hub, capacity, graph, parcels
