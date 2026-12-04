import ast
import json
import runpy
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch


class LlamacppDecisionTests(unittest.TestCase):
    def setUp(self):
        repo = Path(__file__).resolve().parents[1]
        source = repo / "llm_llamacpp_decision.py"
        tree = ast.parse(source.read_text())
        node_class = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        self.server = Mock()
        self.session = Mock(return_value=nullcontext(self.server))
        self.encode = Mock(
            side_effect=["data:image/png;base64,one", "data:image/png;base64,two"]
        )
        shared = runpy.run_path(str(repo / "decision.py"))
        namespace = {
            "io": SimpleNamespace(
                ComfyNode=object, Schema=object, NodeOutput=lambda *args: args
            ),
            "np": np,
            "json": json,
            "decision_question": shared["decision_question"],
            "decision_values": shared["decision_values"],
            "convert_image_to_data_url": self.encode,
            "resolve_gguf": lambda filename: f"/models/{filename}",
            "llamacpp_model": self.session,
        }
        exec(  # noqa: S102 - Load only the node class, without booting ComfyUI.
            compile(
                ast.Module(body=[node_class], type_ignores=[]), str(source), "exec"
            ),
            namespace,
        )
        self.node = namespace["LlamacppDecision"]

    def run_node(self, **changes):
        inputs = {
            "state": "The image is already satisfactory.",
            "prompt": "Which processing path is needed?",
            "mode": "choice",
            "criteria": '{"process": null, "skip": "Already satisfactory"}',
            "model": "clef-flash.gguf",
            "cutoff": 0.5,
            "unload_model": True,
            "timeout": 120,
            "n_ctx": 2048,
            "n_gpu_layers": -1,
        }
        inputs.update(changes)
        return self.node.execute(**inputs)

    def test_choice_uses_native_request_and_returns_workflow_outputs(self):
        response = {
            "answers": {
                "decision": {
                    "type": "choice",
                    "choice": "skip",
                    "probabilities": {"skip": 0.8, "process": 0.2},
                    "confidence": 0.6,
                }
            },
            "usage": {"input_tokens": 21, "output_tokens": 1},
        }
        self.server.decision.return_value = response
        result = self.run_node(
            images=torch.ones((2, 4, 5, 1), requires_grad=True),
            projector="mmproj-clef-flash.gguf",
            unload_model=False,
        )
        self.assertEqual(
            (*result[:4], json.loads(result[4])), ("skip", 1, 0.8, True, response)
        )
        self.session.assert_called_once_with(
            "/models/clef-flash.gguf",
            2048,
            -1,
            "/models/mmproj-clef-flash.gguf",
            unload_model=False,
        )
        payload, timeout = self.server.decision.call_args.args
        self.assertEqual(timeout, 120)
        self.assertEqual(
            payload,
            {
                "state": "The image is already satisfactory.",
                "questions": {
                    "decision": {
                        "type": "choice",
                        "instructions": "Which processing path is needed?",
                        "criteria": {"process": None, "skip": "Already satisfactory"},
                    }
                },
                "images": ["data:image/png;base64,one", "data:image/png;base64,two"],
            },
        )
        self.assertEqual(
            [call.args[0].shape for call in self.encode.call_args_list],
            [(4, 5), (4, 5)],
        )

    def test_noul_and_score_reuse_decision_contract(self):
        for answer, criteria, cutoff, expected in (
            ({"type": "noul", "noul": 0.2}, "", 0.5, ("", -1, 0.2, False)),
            (
                {
                    "type": "score",
                    "score": 1.7,
                    "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8},
                    "confidence": 0.5,
                },
                '["low","medium","high"]',
                1.6,
                ("", -1, 1.7, True),
            ),
        ):
            with self.subTest(mode=answer["type"]):
                self.server.decision.return_value = {"answers": {"decision": answer}}
                self.assertEqual(
                    self.run_node(
                        mode=answer["type"], criteria=criteria, cutoff=cutoff
                    )[:4],
                    expected,
                )

    def test_missing_projector_fails_before_loading_the_model(self):
        with self.assertRaisesRegex(ValueError, "mmproj"):
            self.run_node(images=torch.ones((1, 4, 5, 3)))
        self.session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
