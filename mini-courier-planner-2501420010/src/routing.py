"""Graph shortest-path (Dijkstra) and TSP route approximation (Nearest Neighbor) for Phase 3."""

from __future__ import annotations

import heapq
import itertools
from typing import Dict, Iterable, List, Sequence, Tuple

from src.graph import DeliveryGraph
from src.models import RouteLeg, RoutePlan


def dijkstra(
    graph: DeliveryGraph,
    source: str,
) -> Tuple[Dict[str, float], Dict[str, str | None]]:
    """Compute single-source shortest paths using a binary min-heap.

    Time Complexity:  O((V + E) log V)
    Space Complexity: O(V)
    """
    if not graph.has_node(source):
        raise KeyError(f"Source node '{source}' does not exist in the delivery graph")

    inf = float("inf")
    distances: Dict[str, float] = {node: inf for node in graph.nodes()}
    predecessors: Dict[str, str | None] = {node: None for node in graph.nodes()}
    distances[source] = 0.0

    heap: List[Tuple[float, str]] = [(0.0, source)]
    while heap:
        curr_dist, u = heapq.heappop(heap)
        if curr_dist > distances[u]:
            continue

        for v, weight in graph.neighbors(u):
            alt = curr_dist + weight
            if alt < distances[v]:
                distances[v] = alt
                predecessors[v] = u
                heapq.heappush(heap, (alt, v))

    return distances, predecessors


def reconstruct_path(
    predecessors: Dict[str, str | None],
    source: str,
    target: str,
) -> List[str]:
    """Reconstruct shortest path from source to target using Dijkstra predecessors."""
    if source == target:
        return [source]
    if predecessors.get(target) is None:
        return []

    path: List[str] = []
    curr: str | None = target
    while curr is not None:
        path.append(curr)
        if curr == source:
            break
        curr = predecessors.get(curr)

    path.reverse()
    return path if path and path[0] == source else []


def compute_pairwise_shortest_paths(
    graph: DeliveryGraph,
    stops: Iterable[str],
) -> Tuple[
    Dict[Tuple[str, str], float],
    Dict[Tuple[str, str], List[str]],
    Dict[str, Tuple[Dict[str, float], Dict[str, str | None]]],
]:
    """Run Dijkstra from each unique stop to build an all-stops shortest-path lookup."""
    unique_stops = list(dict.fromkeys(stops))
    pairwise_dist: Dict[Tuple[str, str], float] = {}
    pairwise_path: Dict[Tuple[str, str], List[str]] = {}
    dijkstra_cache: Dict[str, Tuple[Dict[str, float], Dict[str, str | None]]] = {}

    for src in unique_stops:
        dists, preds = dijkstra(graph, src)
        dijkstra_cache[src] = (dists, preds)
        for dst in unique_stops:
            pairwise_dist[(src, dst)] = dists[dst]
            pairwise_path[(src, dst)] = reconstruct_path(preds, src, dst)

    return pairwise_dist, pairwise_path, dijkstra_cache


def nearest_neighbor_tsp(
    graph: DeliveryGraph,
    hub: str,
    delivery_stops: Sequence[str],
    return_to_hub: bool = True,
) -> RoutePlan:
    """Approximate the optimal delivery tour using the Nearest-Neighbor TSP heuristic.

    Time Complexity:
        - Dijkstra from (k + 1) stops: O((k + 1) * (V + E) log V)
        - Nearest-Neighbor tour construction: O(k^2)
    """
    unique_deliveries = [stop for stop in dict.fromkeys(delivery_stops) if stop != hub]
    all_stops = [hub] + unique_deliveries

    pairwise_dist, pairwise_path, dijkstra_cache = compute_pairwise_shortest_paths(graph, all_stops)

    hub_dists, hub_preds = dijkstra_cache[hub]
    shortest_from_hub: Dict[str, Tuple[float, List[str]]] = {}
    for stop in unique_deliveries:
        dist = hub_dists[stop]
        if dist == float("inf"):
            raise ValueError(f"Delivery stop '{stop}' is unreachable from hub '{hub}'")
        shortest_from_hub[stop] = (dist, reconstruct_path(hub_preds, hub, stop))

    unvisited = set(unique_deliveries)
    ordered_stops: List[str] = [hub]
    legs: List[RouteLeg] = []
    current = hub
    total_distance = 0.0

    while unvisited:
        # Deterministic tie-breaking by node name when shortest distances are equal
        next_stop = min(
            unvisited,
            key=lambda candidate: (pairwise_dist[(current, candidate)], candidate),
        )
        leg_dist = pairwise_dist[(current, next_stop)]
        if leg_dist == float("inf"):
            raise ValueError(f"Stop '{next_stop}' is unreachable from '{current}'")

        legs.append(
            RouteLeg(
                from_stop=current,
                to_stop=next_stop,
                distance=leg_dist,
                road_path=pairwise_path[(current, next_stop)],
            )
        )
        total_distance += leg_dist
        ordered_stops.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop

    if return_to_hub and unique_deliveries:
        back_dist = pairwise_dist[(current, hub)]
        if back_dist == float("inf"):
            raise ValueError(f"Hub '{hub}' is unreachable from final stop '{current}'")
        legs.append(
            RouteLeg(
                from_stop=current,
                to_stop=hub,
                distance=back_dist,
                road_path=pairwise_path[(current, hub)],
            )
        )
        total_distance += back_dist
        ordered_stops.append(hub)

    return RoutePlan(
        hub=hub,
        ordered_stops=ordered_stops,
        legs=legs,
        total_distance=round(total_distance, 4),
        shortest_paths_from_hub=shortest_from_hub,
        pairwise_distances=pairwise_dist,
    )


def exact_tsp_bruteforce(
    graph: DeliveryGraph,
    hub: str,
    delivery_stops: Sequence[str],
    return_to_hub: bool = True,
) -> Tuple[List[str], float]:
    """Compute exact optimal TSP tour for small stop counts (k <= 8) to measure NN gap."""
    unique_deliveries = [stop for stop in dict.fromkeys(delivery_stops) if stop != hub]
    if len(unique_deliveries) > 9:
        raise ValueError("Exact TSP brute force is restricted to at most 9 delivery stops.")
    if not unique_deliveries:
        return [hub], 0.0

    pairwise_dist, _, _ = compute_pairwise_shortest_paths(graph, [hub] + unique_deliveries)
    best_dist = float("inf")
    best_order: List[str] = []

    for perm in itertools.permutations(unique_deliveries):
        dist = pairwise_dist[(hub, perm[0])]
        for idx in range(len(perm) - 1):
            dist += pairwise_dist[(perm[idx], perm[idx + 1])]
        if return_to_hub:
            dist += pairwise_dist[(perm[-1], hub)]
        if dist < best_dist:
            best_dist = dist
            best_order = [hub] + list(perm) + ([hub] if return_to_hub else [])

    return best_order, round(best_dist, 4)
