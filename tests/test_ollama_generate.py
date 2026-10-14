"""Exercise generator streaming without loading ComfyUI or GPU dependencies."""

import ast
import contextlib
import io
import logging
from pathlib import Path
import re
import types
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "llm_ollama.py"


def load_generator(client):
    # Compile the real node class in isolation: importing the plugin requires a
    # running ComfyUI server and registers HTTP routes as an import side effect.
    tree = ast.parse(SOURCE.read_text())
    node = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OllamaGenerate"
    )
    namespace = {
        "ollama": types.SimpleNamespace(Client=Mock(return_value=client)),
        "logging": logging,
        "re": re,
        "clear_memory_for_ollama": Mock(),
        "wait_for_model_unload": Mock(),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["OllamaGenerate"]()


class OllamaGenerateTests(unittest.TestCase):
    def generate(self, response, keep_reason=False, reasoning="", thinking="ON"):
        client = Mock()
        # Character-sized chunks also cover tags split across streaming chunks.
        chunks = [{"thinking": char} for char in reasoning]
        chunks.extend({"response": char} for char in response)
        chunks.append({"done": True})
        client.generate.return_value = iter(chunks)
        generator = load_generator(client)
        with contextlib.redirect_stdout(io.StringIO()):
            result = generator.ollama_generate(
                prompt="test", url="http://localhost:11434", model="test",
                seed=0, temperature=0.8, num_ctx=2048, num_predict=-1,
                keep_alive=1, keep_reason=keep_reason, thinking=thinking,
                format="text",
            )
        return result[0]

    def test_inline_reasoning(self):
        for opening in ("<think>", ""):
            for mode in ("ON", "HIGH", "MEDIUM", "LOW", "NONE", "OFF"):
                with self.subTest(opening=opening, mode=mode):
                    response = opening + "First thought\nSecond thought</think>\nAnswer"
                    self.assertEqual(self.generate(response, thinking=mode), "Answer")
                    self.assertEqual(
                        self.generate(response, keep_reason=True, thinking=mode),
                        "<think>First thought\nSecond thought</think>\nAnswer",
                    )

    def test_separate_reasoning(self):
        self.assertEqual(self.generate("Answer", reasoning="Reason"), "Answer")
        self.assertEqual(
            self.generate("Answer", keep_reason=True, reasoning="Reason"),
            "<think>Reason</think>\nAnswer",
        )

    def test_untagged_answers_are_preserved(self):
        for response in ("Plain answer", '{"answer": 42}'):
            for keep_reason in (True, False):
                with self.subTest(response=response, keep_reason=keep_reason):
                    self.assertEqual(self.generate(response, keep_reason), response)

    def test_surrounding_content_and_multiple_blocks(self):
        self.assertEqual(
            self.generate("Before<think>First</think>Middle<think>Second</think>After"),
            "BeforeMiddleAfter",
        )

    def test_empty_answer_still_rejected(self):
        with self.assertRaisesRegex(AssertionError, "Response is empty"):
            self.generate("Reason only</think>")


if __name__ == "__main__":
    unittest.main()
