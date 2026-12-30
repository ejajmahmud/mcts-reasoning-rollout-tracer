import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from mcts_reasoning_rollout_tracer import (
    MCTSTracerError,
    analyze_mcts_trace,
    compute_uct_score,
)
from mcts_reasoning_rollout_tracer.cli import main


class TestMctsReasoningRolloutTracer(unittest.TestCase):
    def test_uct_score_formula_exact(self):
        score = compute_uct_score(value_sum=6.0, visits=8, parent_visits=20, exploration_c=1.4)
        expected = 6.0 / 8.0 + 1.4 * math.sqrt(math.log(20) / 8.0)
        self.assertAlmostEqual(score, expected, places=5)
        self.assertEqual(compute_uct_score(0.0, 0, 10), float("inf"))

    def test_valid_tree_and_dead_end_pruning(self):
        nodes = [
            {"id": "root", "parent_id": None, "visits": 10, "value_sum": 6.0},
            {"id": "good", "parent_id": "root", "visits": 7, "value_sum": 6.0, "is_terminal": True},
            {"id": "bad", "parent_id": "root", "visits": 3, "value_sum": 0.0},
        ]
        rep = analyze_mcts_trace(nodes)
        self.assertTrue(rep.valid)
        self.assertEqual(rep.pruned_dead_ends, ("bad",))
        self.assertEqual(rep.best_path_ids, ("root", "good"))

    def test_detects_visit_and_value_backprop_violations(self):
        nodes = [
            {"id": "root", "parent_id": None, "visits": 5, "value_sum": 10.0},
            {"id": "c1", "parent_id": "root", "visits": 4, "value_sum": 2.0},
            {"id": "c2", "parent_id": "root", "visits": 4, "value_sum": 2.0},
        ]
        rep = analyze_mcts_trace(nodes)
        self.assertFalse(rep.valid)
        codes = {v.code for v in rep.violations}
        self.assertIn("VISIT_BACKPROP_UNDERFLOW", codes)

        bad_val = [
            {"id": "root", "parent_id": None, "visits": 8, "value_sum": 9.0},
            {"id": "c1", "parent_id": "root", "visits": 4, "value_sum": 2.0},
            {"id": "c2", "parent_id": "root", "visits": 4, "value_sum": 2.0},
        ]
        rep2 = analyze_mcts_trace(bad_val)
        self.assertFalse(rep2.valid)
        self.assertIn("VALUE_BACKPROP_MISMATCH", {v.code for v in rep2.violations})

    def test_stored_uct_drift_detected(self):
        uct = compute_uct_score(3.0, 4, 10, exploration_c=1.0)
        nodes = [
            {"id": "root", "parent_id": None, "visits": 10, "value_sum": 5.0},
            {"id": "c1", "parent_id": "root", "visits": 4, "value_sum": 3.0, "stored_uct": uct + 0.5},
        ]
        rep = analyze_mcts_trace(nodes, exploration_c=1.0)
        self.assertFalse(rep.valid)
        self.assertIn("UCT_SCORE_MISMATCH", {v.code for v in rep.violations})

    def test_malformed_tree_raises(self):
        with self.assertRaises(MCTSTracerError):
            analyze_mcts_trace([])
        with self.assertRaises(MCTSTracerError):
            analyze_mcts_trace([
                {"id": "r1", "parent_id": None, "visits": 1, "value_sum": 1.0},
                {"id": "r2", "parent_id": None, "visits": 1, "value_sum": 1.0},
            ])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["valid"])
        self.assertEqual(out["best_path_ids"], ["root", "step_a", "leaf_a1"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mcts.json"
            p.write_text(
                json.dumps({"nodes": [{"id": "root", "parent_id": None, "visits": 2, "value_sum": 2.0}]}),
                encoding="utf-8",
            )
            out2 = io.StringIO()
            with redirect_stdout(out2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(out2.getvalue())["valid"])


if __name__ == "__main__":
    unittest.main()
