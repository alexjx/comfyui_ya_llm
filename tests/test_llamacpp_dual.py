"""Verify dual-round orchestration without starting llama-server."""

import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


class LlamacppChatDualTests(unittest.TestCase):
    def setUp(self):
        package = "yallm_dual_test"
        backend = ModuleType(f"{package}.llm_llamacpp")
        backend.get_gguf_models = Mock(return_value=["a.gguf", "b.gguf"])
        backend.resolve_gguf = Mock(side_effect=lambda name: name)
        backend.strip_reasoning = Mock(return_value="First answer")

        self.events = []
        self.server = Mock()
        self.server.generate.side_effect = [
            "<think>Notes</think>\nFirst answer",
            "Second answer",
        ]

        @contextmanager
        def model(path, context, layers, projector, *, unload_model):
            self.events.append(("start", path, context, layers, unload_model))
            try:
                yield self.server
            finally:
                self.events.append(("end", path))

        self.backend = backend
        backend.llamacpp_model = model
        api = ModuleType("comfy_api.latest")
        api.io = SimpleNamespace(ComfyNode=object, NodeOutput=lambda *args: args)
        spec = importlib.util.spec_from_file_location(
            f"{package}.llm_llamacpp_dual",
            Path(__file__).resolve().parents[1] / "llm_llamacpp_dual.py",
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {api.__name__: api, backend.__name__: backend}):
            spec.loader.exec_module(module)
        self.module = module

    def execute(self, **overrides):
        inputs = {
            "system": "System",
            "prompt1": "First question",
            "prompt2": "Follow-up",
            "model1": "a.gguf",
            "model2": self.module.SAME_MODEL,
            "seed": 10,
            "top_k": 40,
            "top_p": 0.9,
            "temperature": 0.8,
            "num_ctx": 2048,
            "num_predict": -2,
            "n_gpu_layers": -1,
            "unload_model": True,
            "keep_thinking": True,
            "format": "json",
        }
        inputs.update(overrides)
        return self.module.LlamacppChatDual.execute(**inputs)

    def test_second_round_gets_answer_without_reasoning(self):
        self.assertEqual(
            self.execute(), ("<think>Notes</think>\nFirst answer", "Second answer")
        )
        original = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "First question"},
        ]
        first, second = self.server.generate.call_args_list
        self.assertEqual(first.args, (original, -2, 0.8, 10))
        self.assertEqual(
            second.args,
            (
                [
                    *original,
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Follow-up"},
                ],
                -2,
                0.8,
                11,
            ),
        )
        self.assertEqual(
            first.kwargs,
            {"top_k": 40, "top_p": 0.9, "keep_reason": True, "format": "json"},
        )
        self.assertEqual(second.kwargs, first.kwargs)
        self.assertEqual(
            self.events, [("start", "a.gguf", 2048, -1, True), ("end", "a.gguf")]
        )

    def test_switching_models_ends_first_scope_before_starting_second(self):
        self.execute(model2="b.gguf", unload_model=False)
        self.assertEqual(
            self.events,
            [
                ("start", "a.gguf", 2048, -1, True),
                ("end", "a.gguf"),
                ("start", "b.gguf", 2048, -1, False),
                ("end", "b.gguf"),
            ],
        )

    def test_empty_second_prompt_does_not_resolve_second_model(self):
        self.assertEqual(
            self.execute(prompt2="", model2="missing.gguf"),
            ("<think>Notes</think>\nFirst answer", ""),
        )
        self.backend.resolve_gguf.assert_called_once_with("a.gguf")
        self.server.generate.assert_called_once()
        self.assertEqual(
            self.events, [("start", "a.gguf", 2048, -1, True), ("end", "a.gguf")]
        )
