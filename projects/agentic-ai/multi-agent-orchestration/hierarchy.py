"""
Multi-Agent Orchestration - Hierarchical Topology Management
Zahid Pasha, 2025
"""
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import networkx as nx
from collections import deque


class NodeType(Enum):
    ROOT = "root"           # Single swarm controller
    STRATEGIST = "strategist"
    COORDINATOR = "coordinator"
    EXECUTOR = "executor"
    LEAF = "leaf"           # Task-specific specialist


@dataclass
class HierarchyNode:
    id: str
    node_type: NodeType
    agent_id: str
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    depth: int = 0
    max_children: int = 10
    responsibility_domain: str = ""
    performance_history: List[float] = field(default_factory=list)

    def is_full(self) -> bool:
        return len(self.children_ids) >= self.max_children

    def add_child(self, child_id: str) -> bool:
        if self.is_full():
            return False
        self.children_ids.append(child_id)
        return True

    def remove_child(self, child_id: str):
        if child_id in self.children_ids:
            self.children_ids.remove(child_id)

    def get_average_performance(self) -> float:
        if not self.performance_history:
            return 1.0
        return sum(self.performance_history) / len(self.performance_history)


class HierarchicalTopology:
    """Manages a tree-based agent hierarchy with dynamic restructuring."""

    def __init__(self, max_depth: int = 4, branching_factor: int = 5):
        self.max_depth = max_depth
        self.branching_factor = branching_factor
        self.nodes: Dict[str, HierarchyNode] = {}
        self.graph = nx.DiGraph()
        self.root_id: Optional[str] = None

    def create_root(self, agent_id: str) -> HierarchyNode:
        """Create the root strategist node."""
        node_id = f"hnode_{agent_id}"
        node = HierarchyNode(
            id=node_id,
            node_type=NodeType.ROOT,
            agent_id=agent_id,
            depth=0,
            max_children=self.branching_factor * 2,
            responsibility_domain="global"
        )
        self.nodes[node_id] = node
        self.graph.add_node(node_id, node=node)
        self.root_id = node_id
        return node

    def add_node(self, agent_id: str, node_type: NodeType,
                 parent_id: str, responsibility_domain: str = "") -> Optional[HierarchyNode]:
        """Add a node to the hierarchy under a parent."""
        if parent_id not in self.nodes:
            raise ValueError(f"Parent node {parent_id} not found")

        parent = self.nodes[parent_id]
        if parent.depth >= self.max_depth - 1:
            raise ValueError(f"Cannot add node: max depth ({self.max_depth}) reached")

        if parent.is_full():
            # Try to find alternative parent at same depth
            alternatives = self._find_alternative_parents(parent.depth, node_type)
            if alternatives:
                parent_id = alternatives[0]
                parent = self.nodes[parent_id]
            else:
                # Split parent: promote one child to coordinator
                return self._split_and_add(agent_id, node_type, parent_id, responsibility_domain)

        node_id = f"hnode_{agent_id}"
        node = HierarchyNode(
            id=node_id,
            node_type=node_type,
            agent_id=agent_id,
            parent_id=parent_id,
            depth=parent.depth + 1,
            max_children=self.branching_factor if node_type != NodeType.LEAF else 0,
            responsibility_domain=responsibility_domain or f"domain_{node_id}"
        )

        self.nodes[node_id] = node
        self.graph.add_node(node_id, node=node)
        self.graph.add_edge(parent_id, node_id)
        parent.add_child(node_id)

        return node

    def _find_alternative_parents(self, depth: int, node_type: NodeType) -> List[str]:
        """Find parent nodes at given depth with capacity."""
        candidates = []
        for node in self.nodes.values():
            if node.depth == depth and not node.is_full() and node.node_type in (NodeType.ROOT, NodeType.STRATEGIST, NodeType.COORDINATOR):
                candidates.append(node.id)
        return candidates

    def _split_and_add(self, agent_id: str, node_type: NodeType,
                       parent_id: str, responsibility_domain: str) -> HierarchyNode:
        """Split an overloaded parent by promoting a child to coordinator."""
        parent = self.nodes[parent_id]

        # Find best child to promote (highest performance)
        if not parent.children_ids:
            raise ValueError("Parent has no children to promote")

        best_child_id = max(parent.children_ids,
                           key=lambda cid: self.nodes[cid].get_average_performance())

        # Promote to coordinator level
        best_child = self.nodes[best_child_id]
        best_child.node_type = NodeType.COORDINATOR
        best_child.max_children = self.branching_factor

        # Move some siblings under the promoted child
        siblings = [cid for cid in parent.children_ids if cid != best_child_id]
        for sibling_id in siblings[:self.branching_factor // 2]:
            self._reparent_node(sibling_id, best_child_id)

        # Now add the new node under the original parent (which has space)
        return self.add_node(agent_id, node_type, parent_id, responsibility_domain)

    def _reparent_node(self, node_id: str, new_parent_id: str):
        """Move a node to a new parent."""
        if node_id not in self.nodes or new_parent_id not in self.nodes:
            return

        node = self.nodes[node_id]
        old_parent = self.nodes.get(node.parent_id) if node.parent_id else None
        new_parent = self.nodes[new_parent_id]

        if old_parent:
            old_parent.remove_child(node_id)
            self.graph.remove_edge(old_parent.id, node_id)

        node.parent_id = new_parent_id
        node.depth = new_parent.depth + 1
        new_parent.add_child(node_id)
        self.graph.add_edge(new_parent_id, node_id)

    def optimize_topology(self):
        """Rebalance the hierarchy based on performance metrics."""
        # Identify underperforming branches
        for node in list(self.nodes.values()):
            if node.node_type in (NodeType.COORDINATOR, NodeType.STRATEGIST):
                avg_perf = node.get_average_performance()
                if avg_perf < 0.5 and node.children_ids:
                    # Merge underperforming branch into sibling
                    self._merge_branch(node.id)

        # Flatten excessively deep paths
        deepest = self.get_deepest_path()
        if len(deepest) > self.max_depth:
            self._flatten_path(deepest)

    def _merge_branch(self, node_id: str):
        """Merge a node's children into its parent or siblings."""
        node = self.nodes[node_id]
        if not node.parent_id:
            return

        parent = self.nodes[node.parent_id]
        siblings = [cid for cid in parent.children_ids if cid != node_id]

        for child_id in node.children_ids:
            if siblings:
                # Distribute to sibling with lowest load
                best_sibling = min(siblings, key=lambda sid: len(self.nodes[sid].children_ids))
                self._reparent_node(child_id, best_sibling)
            else:
                # Move directly under parent
                self._reparent_node(child_id, parent.id)

        # Remove the merged node
        parent.remove_child(node_id)
        self.graph.remove_node(node_id)
        del self.nodes[node_id]

    def _flatten_path(self, path: List[str]):
        """Reduce depth of a path by skipping intermediate nodes."""
        if len(path) <= 3:
            return

        # Skip middle nodes: connect grandparent directly to grandchildren
        for i in range(1, len(path) - 1):
            node = self.nodes[path[i]]
            parent = self.nodes[path[i - 1]]

            for child_id in list(node.children_ids):
                if self.nodes[child_id].depth < self.max_depth - 1:
                    self._reparent_node(child_id, parent.id)

    def get_deepest_path(self) -> List[str]:
        """Find the longest path from root to leaf."""
        if not self.root_id:
            return []

        longest = []
        for node_id in self.nodes:
            if self.graph.out_degree(node_id) == 0:  # Leaf
                try:
                    path = nx.shortest_path(self.graph, self.root_id, node_id)
                    if len(path) > len(longest):
                        longest = path
                except nx.NetworkXNoPath:
                    continue
        return longest

    def get_subtree_nodes(self, node_id: str) -> List[str]:
        """Get all nodes in a subtree."""
        if node_id not in self.nodes:
            return []
        return list(nx.descendants(self.graph, node_id)) + [node_id]

    def get_routing_path(self, source_id: str, target_id: str) -> List[str]:
        """Get the routing path between two nodes (up to LCA, then down)."""
        if source_id not in self.nodes or target_id not in self.nodes:
            return []

        # Find Lowest Common Ancestor
        try:
            lca = nx.lowest_common_ancestor(self.graph, source_id, target_id)
        except Exception:
            # Fallback: path through root
            lca = self.root_id

        # Path: source -> ... -> lca -> ... -> target
        path_up = nx.shortest_path(self.graph, source_id, lca)
        path_down = nx.shortest_path(self.graph, lca, target_id)

        # Combine, avoiding duplicate LCA
        return path_up[:-1] + path_down

    def visualize(self) -> str:
        """Generate Mermaid diagram of the hierarchy."""
        lines = ["graph TD"]
        for edge in self.graph.edges:
            parent = self.nodes[edge[0]]
            child = self.nodes[edge[1]]
            lines.append(f"    {parent.agent_id}[{parent.node_type.value}] --> {child.agent_id}[{child.node_type.value}]")
        return "\n".join(lines)

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
