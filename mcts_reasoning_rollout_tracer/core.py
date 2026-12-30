"""Core MCTS reasoning trace analyzer and invariant verifier."""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


VALID_PATH_MODES = {"max_visits", "max_mean_value", "uct"}


class MCTSTracerError(ValueError):
    """Raised when an MCTS trace payload is malformed."""


@dataclass(frozen=True)
class MCTSNode:
    """Single node in an MCTS reasoning search tree."""

    node_id: str
    parent_id: Optional[str]
    visits: int
    value_sum: float
    action: str = ""
    stored_uct: Optional[float] = None
    self_reward: float = 0.0
    is_terminal: bool = False
    dead_end: bool = False

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MCTSNode":
        if not isinstance(raw, dict):
            raise MCTSTracerError("Each MCTS node must be a dict.")
        node_id = str(raw.get("id", "")).strip()
        if not node_id:
            raise MCTSTracerError("Node requires non-empty 'id'.")
        parent_id = raw.get("parent_id")
        if parent_id is not None:
            parent_id = str(parent_id).strip() or None
        visits = raw.get("visits")
        if isinstance(visits, bool) or not isinstance(visits, int) or visits < 0:
            raise MCTSTracerError(f"Node {node_id!r} visits must be an int >= 0.")
        value_sum = raw.get("value_sum")
        if isinstance(value_sum, bool) or not isinstance(value_sum, (int, float)) or not math.isfinite(float(value_sum)):
            raise MCTSTracerError(f"Node {node_id!r} value_sum must be a finite number.")
        stored_uct = raw.get("stored_uct")
        if stored_uct is not None:
            stored_uct = float(stored_uct)
            if not math.isfinite(stored_uct):
                raise MCTSTracerError(f"Node {node_id!r} stored_uct must be finite.")
        self_reward = float(raw.get("self_reward", 0.0))
        return cls(
            node_id=node_id,
            parent_id=parent_id,
            visits=visits,
            value_sum=float(value_sum),
            action=str(raw.get("action", "")),
            stored_uct=stored_uct,
            self_reward=self_reward,
            is_terminal=bool(raw.get("is_terminal", False)),
            dead_end=bool(raw.get("dead_end", False)),
        )


@dataclass(frozen=True)
class TreeInvariantViolation:
    """Single structural, UCT, or backpropagation invariant violation."""

    code: str
    node_id: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "node_id": self.node_id, "message": self.message}


@dataclass(frozen=True)
class MCTSTraceReport:
    """Comprehensive verification and path extraction report for an MCTS rollout tree."""

    valid: bool
    root_id: str
    total_nodes: int
    active_nodes: int
    pruned_dead_ends: Tuple[str, ...]
    best_path_ids: Tuple[str, ...]
    best_path_mean_value: float
    uct_scores: Dict[str, float]
    violations: Tuple[TreeInvariantViolation, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "root_id": self.root_id,
            "total_nodes": self.total_nodes,
            "active_nodes": self.active_nodes,
            "pruned_dead_ends": list(self.pruned_dead_ends),
            "best_path_ids": list(self.best_path_ids),
            "best_path_mean_value": self.best_path_mean_value,
            "uct_scores": self.uct_scores,
            "violations": [v.to_dict() for v in self.violations],
        }


def compute_uct_score(
    value_sum: float,
    visits: int,
    parent_visits: int,
    exploration_c: float = 1.41421356,
) -> float:
    """Compute UCT = Q/N + c * sqrt(ln(N_parent) / N)."""
    if exploration_c < 0:
        raise MCTSTracerError("exploration_c must be >= 0.")
    if visits <= 0:
        return float("inf")
    if parent_visits < 1:
        raise MCTSTracerError("parent_visits must be >= 1 when visits > 0.")
    exploit = value_sum / float(visits)
    explore = exploration_c * math.sqrt(math.log(max(1, parent_visits)) / float(visits))
    return round(exploit + explore, 6)


def analyze_mcts_trace(
    nodes: Sequence[Dict[str, Any]],
    exploration_c: float = 1.41421356,
    path_mode: str = "max_visits",
    dead_end_min_visits: int = 2,
    uct_tol: float = 1e-3,
    value_tol: float = 1e-4,
) -> MCTSTraceReport:
    """Validate MCTS invariants, check UCT scores, prune dead-ends, and extract best path."""
    if not isinstance(nodes, (list, tuple)) or not nodes:
        raise MCTSTracerError("nodes must be a non-empty list.")
    if path_mode not in VALID_PATH_MODES:
        raise MCTSTracerError(f"Unsupported path_mode {path_mode!r}; expected {sorted(VALID_PATH_MODES)}.")
    if exploration_c < 0 or uct_tol < 0 or value_tol < 0:
        raise MCTSTracerError("Tolerances and exploration_c must be >= 0.")

    parsed: Dict[str, MCTSNode] = {}
    children: Dict[Optional[str], List[MCTSNode]] = {}
    for raw in nodes:
        node = MCTSNode.from_dict(raw)
        if node.node_id in parsed:
            raise MCTSTracerError(f"Duplicate node id {node.node_id!r}.")
        parsed[node.node_id] = node
        children.setdefault(node.parent_id, []).append(node)

    roots = children.get(None, [])
    if len(roots) != 1:
        raise MCTSTracerError(f"MCTS tree must have exactly 1 root node; found {len(roots)}.")
    root = roots[0]

    for n in parsed.values():
        if n.parent_id is not None and n.parent_id not in parsed:
            raise MCTSTracerError(f"Node {n.node_id!r} references missing parent {n.parent_id!r}.")

    # Reachability & cycle check from root
    visited_topo: Set[str] = set()
    stack = [root.node_id]
    while stack:
        cur = stack.pop()
        if cur in visited_topo:
            raise MCTSTracerError(f"Cycle detected at node {cur!r}.")
        visited_topo.add(cur)
        for ch in children.get(cur, []):
            stack.append(ch.node_id)

    if len(visited_topo) != len(parsed):
        unreachable = sorted(set(parsed.keys()) - visited_topo)
        raise MCTSTracerError(f"Disconnected nodes found (cycle or orphan): {unreachable}")

    violations: List[TreeInvariantViolation] = []
    uct_scores: Dict[str, float] = {}

    for node in parsed.values():
        ch_list = children.get(node.node_id, [])
        if ch_list:
            child_visits_sum = sum(c.visits for c in ch_list)
            if node.visits < child_visits_sum:
                violations.append(
                    TreeInvariantViolation(
                        code="VISIT_BACKPROP_UNDERFLOW",
                        node_id=node.node_id,
                        message=f"parent visits ({node.visits}) < sum(child visits) ({child_visits_sum})",
                    )
                )
            expected_val = sum(c.value_sum for c in ch_list) + node.self_reward
            if node.visits == child_visits_sum and abs(node.value_sum - expected_val) > value_tol:
                violations.append(
                    TreeInvariantViolation(
                        code="VALUE_BACKPROP_MISMATCH",
                        node_id=node.node_id,
                        message=f"value_sum ({node.value_sum}) != children+self ({expected_val:.6g})",
                    )
                )

        if node.parent_id is not None:
            parent = parsed[node.parent_id]
            if node.visits > 0 and parent.visits < 1:
                violations.append(
                    TreeInvariantViolation(
                        code="PARENT_ZERO_VISITS",
                        node_id=node.node_id,
                        message="child has visits > 0 while parent has 0 visits",
                    )
                )
            else:
                uct = compute_uct_score(node.value_sum, node.visits, max(1, parent.visits), exploration_c)
                if math.isfinite(uct):
                    uct_scores[node.node_id] = uct
                if node.stored_uct is not None and math.isfinite(uct):
                    if abs(node.stored_uct - uct) > uct_tol:
                        violations.append(
                            TreeInvariantViolation(
                                code="UCT_SCORE_MISMATCH",
                                node_id=node.node_id,
                                message=f"stored_uct={node.stored_uct} != computed={uct}",
                            )
                        )

    # Identify dead-end subtrees (explicit dead_end OR zero-reward leaf after dead_end_min_visits, excluding root)
    dead_end_ids: Set[str] = set()

    def mark_subtree_dead(nid: str) -> None:
        dead_end_ids.add(nid)
        for ch in children.get(nid, []):
            mark_subtree_dead(ch.node_id)

    for node in parsed.values():
        if node.node_id == root.node_id:
            continue
        is_leaf = len(children.get(node.node_id, [])) == 0
        zero_win_leaf = is_leaf and node.visits >= dead_end_min_visits and node.value_sum <= 0.0
        if node.dead_end or zero_win_leaf:
            mark_subtree_dead(node.node_id)

    # Extract best path starting at root avoiding dead_end_ids when alternatives exist
    path_ids: List[str] = [root.node_id]
    cur_node = root
    while True:
        ch_list = children.get(cur_node.node_id, [])
        if not ch_list:
            break
        live_children = [c for c in ch_list if c.node_id not in dead_end_ids]
        pool = live_children if live_children else ch_list
        if path_mode == "max_visits":
            nxt = max(pool, key=lambda c: (c.visits, c.value_sum / max(1, c.visits)))
        elif path_mode == "max_mean_value":
            nxt = max(pool, key=lambda c: (c.value_sum / max(1, c.visits), c.visits))
        else:
            nxt = max(pool, key=lambda c: uct_scores.get(c.node_id, float("inf")))
        path_ids.append(nxt.node_id)
        cur_node = nxt
        if cur_node.is_terminal:
            break

    leaf = parsed[path_ids[-1]]
    mean_val = round(leaf.value_sum / max(1, leaf.visits), 6) if leaf.visits > 0 else 0.0

    return MCTSTraceReport(
        valid=len(violations) == 0,
        root_id=root.node_id,
        total_nodes=len(parsed),
        active_nodes=len(parsed) - len(dead_end_ids),
        pruned_dead_ends=tuple(sorted(dead_end_ids)),
        best_path_ids=tuple(path_ids),
        best_path_mean_value=mean_val,
        uct_scores=uct_scores,
        violations=tuple(violations),
    )
