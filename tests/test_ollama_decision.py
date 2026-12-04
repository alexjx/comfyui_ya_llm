"""Exercise the decision node through the released SDK without ComfyUI or a server."""

import ast
import base64
import inspect
import json
import runpy
import types
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import ollama
import torch
from PIL import Image

SOURCE = Path(__file__).resolve().parents[1] / "llm_ollama.py"


class OllamaDecisionTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.clients = []
        self.status = 200
        self.body = {
            "model": "clef-flash:9b",
            "answers": {
                "decision": {
                    "type": "choice",
                    "choice": "skip",
                    "probabilities": {"skip": 0.8, "process": 0.2},
                    "confidence": 0.3,
                }
            },
            "usage": {"input_tokens": 50, "output_tokens": 1},
        }

        def respond(request):
            self.requests.append(request)
            return httpx.Response(self.status, json=self.body)

        class Client(ollama.Client):
            def __init__(client_self, **kwargs):
                super().__init__(
                    transport=httpx.MockTransport(respond), trust_env=False, **kwargs
                )
                self.clients.append(client_self)

        self.clear = Mock()
        self.unload = Mock()
        decision = runpy.run_path(str(SOURCE.with_name("decision.py")))
        namespace = {
            "ollama": types.SimpleNamespace(
                Client=Client,
                ResponseError=ollama.ResponseError,
                SystemOneRequest=ollama.SystemOneRequest,
                SystemOneResponse=ollama.SystemOneResponse,
            ),
            "inspect": inspect,
            "MethodType": types.MethodType,
            "np": np,
            "base64": base64,
            "BytesIO": BytesIO,
            "Image": Image,
            "decision_question": decision["decision_question"],
            "decision_values": decision["decision_values"],
            "clear_memory_for_ollama": self.clear,
            "wait_for_model_unload": self.unload,
        }
        tree = ast.parse(SOURCE.read_text())
        classes = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and node.name in ("OllamaDecision", "_enable_systemone_images")
        ]
        exec(  # noqa: S102 - Execute only the local node class under test.
            compile(ast.Module(body=classes, type_ignores=[]), str(SOURCE), "exec"),
            namespace,
        )
        self.node = namespace["OllamaDecision"]()
        self.enable_images = namespace["_enable_systemone_images"]

    def test_image_batch_png_roundtrip_and_order(self):
        images = torch.tensor(
            [
                [[[1.0, 0.0, 0.0], [0.0, 0.5, 1.0]]],
                [[[0.0, 1.0, 0.0], [-1.0, 2.0, 0.25]]],
            ]
        )
        self.run_node(images=images)
        payload = json.loads(self.requests[0].content)
        self.assertEqual(
            (self.requests[0].method, self.requests[0].url.path),
            ("POST", "/v1/systemone"),
        )
        self.assertEqual(len(payload["images"]), 2)
        for index, encoded in enumerate(payload["images"]):
            with Image.open(
                BytesIO(base64.b64decode(encoded, validate=True))
            ) as decoded:
                self.assertEqual(decoded.format, "PNG")
                expected = np.clip(images[index].numpy() * 255, 0, 255).astype(np.uint8)
                np.testing.assert_array_equal(np.asarray(decoded), expected)
        self.assertTrue(self.clients[0]._client.is_closed)

    def test_grayscale_rgba_and_gradient_tensors(self):
        for channels, mode in ((1, "L"), (4, "RGBA")):
            with self.subTest(channels=channels):
                self.run_node(
                    images=torch.ones((1, 2, 3, channels), requires_grad=True)
                )
                encoded = json.loads(self.requests[-1].content)["images"][0]
                with Image.open(BytesIO(base64.b64decode(encoded))) as decoded:
                    self.assertEqual(decoded.mode, mode)
                    self.assertEqual(decoded.size, (3, 2))
                    self.assertTrue(np.all(np.asarray(decoded) == 255))

    def test_invalid_images_rejected_before_memory_or_network(self):
        invalid = [
            torch.zeros((2, 3, 3)),
            torch.zeros((0, 2, 3, 3)),
            torch.zeros((1, 0, 3, 3)),
            torch.zeros((1, 2, 3, 2)),
            torch.full((1, 2, 3, 3), float("nan")),
            torch.full((1, 2, 3, 3), float("inf")),
        ]
        for images in invalid:
            with self.subTest(shape=images.shape), self.assertRaises(ValueError):
                self.run_node(images=images)
        self.clear.assert_not_called()
        self.assertEqual(self.requests, [])
        self.assertEqual(self.clients, [])

    def test_image_patch_is_instance_scoped_and_idempotent(self):
        original = ollama.Client.systemone
        with (
            ollama.Client(trust_env=False) as first,
            ollama.Client(trust_env=False) as second,
        ):
            self.enable_images(first)
            patched = first.systemone
            self.enable_images(first)
            self.assertIs(first.systemone, patched)
            self.assertIn("images", inspect.signature(first.systemone).parameters)
            self.assertIs(second.systemone.__func__, original)
            self.assertIs(ollama.Client.systemone, original)

    def test_native_image_method_is_preserved(self):
        class NativeClient:
            def systemone(self, model, state, questions, keep_alive=None, images=None):
                return images

        client = NativeClient()
        self.enable_images(client)
        self.assertNotIn("systemone", client.__dict__)
        self.assertEqual(
            client.systemone("model", "state", {}, images=["encoded"]), ["encoded"]
        )

    def test_image_server_error_closes_client_and_unloads(self):
        self.status = 400
        self.body = {"error": "image inputs are not supported by this decision model"}
        with self.assertRaisesRegex(
            RuntimeError, "image inputs are not supported"
        ) as caught:
            self.run_node(images=torch.zeros((1, 2, 3, 3)), keep=0)
        self.assertIsInstance(caught.exception.__cause__, ollama.ResponseError)
        self.assertIn("images", json.loads(self.requests[0].content))
        self.clear.assert_not_called()
        self.unload.assert_called_once_with(self.clients[0], "clef-flash:9b")
        self.assertTrue(self.clients[0]._client.is_closed)

    def run_node(self, **changes):
        inputs = {
            "state": "Image description",
            "prompt": "Which processing path?",
            "mode": "choice",
            "criteria": '{"process": null, "skip": "Already good"}',
            "url": "http://localhost:11434",
            "model": "clef-flash:9b",
            "cutoff": 0.8,
            "keep": 30,
            "timeout": 120,
        }
        inputs.update(changes)
        return self.node.ollama_decision(**inputs)

    def test_choice_wire_payload_order_probability_and_threshold(self):
        result = self.run_node()
        self.assertEqual(result[:4], ("skip", 1, 0.8, True))
        self.assertEqual(json.loads(result[4]), self.body)
        request = self.requests[0]
        self.assertEqual((request.method, request.url.path), ("POST", "/v1/systemone"))
        payload = json.loads(request.content)
        self.assertEqual(
            payload,
            {
                "model": "clef-flash:9b",
                "state": "Image description",
                "keep_alive": "30s",
                "questions": {
                    "decision": {
                        "type": "choice",
                        "instructions": "Which processing path?",
                        "criteria": {"process": None, "skip": "Already good"},
                    }
                },
            },
        )
        self.assertEqual(
            list(payload["questions"]["decision"]["criteria"]), ["process", "skip"]
        )
        self.assertFalse(self.run_node(cutoff=0.81)[3])
        self.clear.assert_not_called()
        self.unload.assert_not_called()
        self.assertTrue(all(client._client.is_closed for client in self.clients))

    def test_noul_ignores_criteria(self):
        self.body["answers"]["decision"] = {"type": "noul", "noul": 0.35}
        result = self.run_node(mode="noul", criteria="not JSON", cutoff=0.5)
        self.assertEqual(result[:4], ("", -1, 0.35, False))
        question = json.loads(self.requests[0].content)["questions"]["decision"]
        self.assertNotIn("criteria", question)

    def test_score_preserves_unnormalized_expected_level(self):
        self.body["answers"]["decision"] = {
            "type": "score",
            "score": 1.7,
            "legend": {"0": "low", "1": "medium", "2": "high"},
            "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8},
            "confidence": 0.4,
        }
        self.assertEqual(
            self.run_node(mode="score", criteria='["low","medium","high"]', cutoff=1.5)[
                :4
            ],
            ("", -1, 1.7, True),
        )

    def test_bad_configuration_fails_before_memory_or_http(self):
        cases = [
            {"state": " "},
            {"prompt": ""},
            {"model": " "},
            {"url": ""},
            {"mode": "unknown"},
            {"criteria": "invalid"},
            {"criteria": '{"a":null,"a":null}'},
            {"criteria": '{"a":null}'},
            {"criteria": '{"a":true,"b":null}'},
            {"criteria": '{" ":null,"b":null}'},
            {"criteria": json.dumps({str(i): None for i in range(27)})},
            {"mode": "score", "criteria": '["low"]'},
            {"mode": "score", "criteria": '["low",null]'},
            {"mode": "score", "criteria": '["low",""]'},
            {"mode": "score", "criteria": json.dumps(["level"] * 11)},
            {"cutoff": float("nan")},
            {"cutoff": float("inf")},
            {"cutoff": True},
            {"cutoff": 1.1},
            {"cutoff": -0.1},
            {"timeout": 0},
            {"keep": -2},
        ]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_node(**changes)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.clients, [])
        self.clear.assert_not_called()
        self.unload.assert_not_called()

    def test_missing_and_mismatched_answers(self):
        for answers in (
            {},
            {"other": self.body["answers"]["decision"]},
            {"decision": {"type": "noul", "noul": 0.8}},
        ):
            with (
                self.subTest(answers=answers),
                self.assertRaisesRegex(ValueError, "missing or mismatched"),
            ):
                self.body["answers"] = answers
                self.run_node()

    def test_invalid_choice_responses(self):
        original = self.body["answers"]["decision"]
        for changes in (
            {"choice": "unknown"},
            {"probabilities": {"skip": 0.8}},
            {"probabilities": {"skip": 1.1, "process": -0.1}},
            {"confidence": 1.1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.body["answers"]["decision"] = dict(original, **changes)
                self.run_node()

    def test_out_of_range_noul_and_score(self):
        self.body["answers"]["decision"] = {"type": "noul", "noul": -0.1}
        with self.assertRaisesRegex(ValueError, "Decision value"):
            self.run_node(mode="noul")
        self.body["answers"]["decision"] = {
            "type": "score",
            "score": 2.1,
            "legend": {"0": "low", "1": "high"},
            "probabilities": {"0": 0.1, "1": 0.9},
            "confidence": 0.5,
        }
        with self.assertRaisesRegex(ValueError, "Decision value"):
            self.run_node(mode="score", criteria='["low","high"]')

    def test_sdk_rejects_malformed_answer_and_closes_client(self):
        self.body["answers"]["decision"] = {"type": "choice"}
        with self.assertRaises(ValueError):
            self.run_node()
        self.assertTrue(self.clients[0]._client.is_closed)

    def test_server_error_retains_details_and_runs_unload(self):
        self.status = 400
        self.body = {"error": "model does not support decision"}
        with self.assertRaisesRegex(
            RuntimeError, "model does not support decision"
        ) as caught:
            self.run_node(keep=0)
        self.assertIsInstance(caught.exception.__cause__, ollama.ResponseError)
        self.unload.assert_called_once_with(self.clients[0], "clef-flash:9b")
        self.assertTrue(self.clients[0]._client.is_closed)

    def test_default_zero_keep_alive_without_comfy_memory_cleanup(self):
        inputs = self.node.INPUT_TYPES()["required"]
        self.assertNotIn("unload", inputs)
        self.assertEqual(inputs["keep"][1]["default"], 0)
        self.run_node(keep=inputs["keep"][1]["default"])
        self.clear.assert_not_called()
        self.unload.assert_called_once_with(self.clients[0], "clef-flash:9b")
        self.assertEqual(json.loads(self.requests[0].content)["keep_alive"], "0s")

    def test_registration_and_output_contract(self):
        tree = ast.parse(SOURCE.read_text())
        assignments = {
            node.targets[0].id: node.value
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        mappings = assignments["NODE_CLASS_MAPPINGS"]
        entries = {
            key.value: value.id for key, value in zip(mappings.keys, mappings.values)
        }
        self.assertEqual(entries["yaOllamaDecision"], "OllamaDecision")
        self.assertEqual(
            self.node.RETURN_TYPES, ("STRING", "INT", "FLOAT", "BOOLEAN", "STRING")
        )


if __name__ == "__main__":
    unittest.main()
