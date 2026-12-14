# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
# Planner integration provenance and MotionBricks third-party terms: see NOTICE.

"""Unused ONNX imports must not make the planner incompatible with deployment ORT."""
import unittest
import onnx
from onnx import helper
from deploy.scripts.prepare_motionbricks_tensorrt import remove_unused_opsets


class PlannerPreparationTests(unittest.TestCase):
    def test_unused_domains_removed_but_subgraph_domains_preserved(self):
        child = helper.make_graph([helper.make_node("TreeEnsemble", [], [], domain="ai.onnx.ml")],
                                  "child", [], [])
        graph = helper.make_graph([helper.make_node("If", ["condition"], ["result"], then_branch=child)],
                                  "graph", [], [])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
            helper.make_opsetid("ai.onnx.ml", 3), helper.make_opsetid("unused.domain", 99)])
        remove_unused_opsets(model)
        self.assertEqual({item.domain for item in model.opset_import}, {"", "ai.onnx.ml"})
        del model.graph.node[:]
        remove_unused_opsets(model)
        self.assertEqual([item.domain for item in model.opset_import], [""])


if __name__ == "__main__":
    unittest.main()
