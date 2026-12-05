"""Weighted graph representation for courier road networks."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple


class DeliveryGraph:
    """Adjacency-list representation of a weighted road network.

    Supports both undirected (default for two-way city roads) and directed edges,
    plus adjacency-matrix export for tabular inspection.
    """

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self._adj: Dict[str, List[Tuple[str, float]]] = {}

    def add_node(self, node: str) -> None:
        """Ensure a node exists in the graph."""
        if node not in self._adj:
            self._adj[node] = []

    def add_edge(self, u: str, v: str, weight: float, bidirectional: bool | None = None) -> None:
        """Add a weighted road segment between u and v.

        Args:
            u: Source node ID.
            v: Destination node ID.
            weight: Non-negative distance or travel cost.
            bidirectional: Overrides graph default if provided.
        """
        if weight < 0:
            raise ValueError(f"Edge weight must be non-negative for Dijkstra's algorithm, got {weight}")
        self.add_node(u)
        self.add_node(v)
        self._adj[u].append((v, float(weight)))
        is_two_way = (not self.directed) if bidirectional is None else bidirectional
        if is_two_way and u != v:
            self._adj[v].append((u, float(weight)))

    def neighbors(self, node: str) -> List[Tuple[str, float]]:
        """Return outgoing (neighbor, weight) pairs for a node."""
        if node not in self._adj:
            raise KeyError(f"Node '{node}' does not exist in the delivery graph")
        return self._adj[node]

    def nodes(self) -> List[str]:
        """Return sorted list of all node IDs."""
        return sorted(self._adj.keys())

    def edge_count(self) -> int:
        """Return logical edge count (halved for undirected graphs)."""
        total = sum(len(edges) for edges in self._adj.values())
        return total if self.directed else total // 2

    def has_node(self, node: str) -> bool:
        return node in self._adj

    def to_adjacency_matrix(self) -> Tuple[List[str], List[List[float]]]:
        """Convert the adjacency list to a sorted-node adjacency matrix."""
        node_list = self.nodes()
        index = {node: idx for idx, node in enumerate(node_list)}
        inf = float("inf")
        matrix = [[0.0 if i == j else inf for j in range(len(node_list))] for i in range(len(node_list))]

        for u in node_list:
            i = index[u]
            for v, w in self._adj[u]:
                j = index[v]
                if w < matrix[i][j]:
                    matrix[i][j] = w
        return node_list, matrix

    @classmethod
    def from_edge_list(
        cls,
        nodes: Iterable[str],
        edges: Iterable[Tuple[str, str, float]],
        directed: bool = False,
    ) -> "DeliveryGraph":
        """Build a DeliveryGraph from node and (u, v, weight) edge collections."""
        graph = cls(directed=directed)
        for node in nodes:
            graph.add_node(node)
        for u, v, w in edges:
            graph.add_edge(u, v, w)
        return graph
