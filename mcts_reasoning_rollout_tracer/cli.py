"""CLI entrypoint for mcts-reasoning-rollout-tracer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import MCTSTracerError, analyze_mcts_trace


def _demo_payload() -> Dict[str, Any]:
    return {
        "exploration_c": 1.41421356,
        "path_mode": "max_visits",
        "nodes": [
            {"id": "root", "parent_id": None, "visits": 12, "value_sum": 8.0},
            {"id": "step_a", "parent_id": "root", "visits": 9, "value_sum": 7.5},
            {"id": "step_b", "parent_id": "root", "visits": 3, "value_sum": 0.5, "dead_end": True},
            {"id": "leaf_a1", "parent_id": "step_a", "visits": 7, "value_sum": 6.5, "is_terminal": True},
            {"id": "leaf_a2", "parent_id": "step_a", "visits": 2, "value_sum": 1.0, "is_terminal": True},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mcts-reasoning-rollout-tracer",
        description="Validate MCTS reasoning rollouts, UCT scores, backpropagation invariants, and best paths.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in MCTS rollout trace demo")
    parser.add_argument("--input", type=str, help="Path to JSON MCTS trace payload")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        demo = _demo_payload()
        rep = analyze_mcts_trace(
            demo["nodes"],
            exploration_c=demo["exploration_c"],
            path_mode=demo["path_mode"],
        ).to_dict()
        if args.json:
            print(json.dumps({"demo": True, **rep}, indent=2))
        else:
            print(f"demo valid={rep['valid']} best_path={rep['best_path_ids']} pruned={rep['pruned_dead_ends']}")
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        rep = analyze_mcts_trace(
            payload.get("nodes", []),
            exploration_c=float(payload.get("exploration_c", 1.41421356)),
            path_mode=payload.get("path_mode", "max_visits"),
        ).to_dict()
    except (OSError, json.JSONDecodeError, MCTSTracerError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"valid={rep['valid']} best_path={rep['best_path_ids']} violations={len(rep['violations'])}")
    return 0 if rep["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
