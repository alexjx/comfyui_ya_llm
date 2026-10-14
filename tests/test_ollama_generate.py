"""Exercise generator streaming without loading ComfyUI or GPU dependencies."""

import ast
import contextlib
import io
import logging
import re
import types
import unittest
from pathlib import Path
from unittest.mock import Mock

SOURCE = Path(__file__).resolve().parents[1] / "llm_ollama.py"


def load_generator(client):
    # Compile the real node class in isolation: importing the plugin requires a
    # running ComfyUI server and registers HTTP routes as an import side effect.
    tree = ast.parse(SOURCE.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in ("_ThinkingConsole", "OllamaGenerate")
    ]
    namespace = {
        "ollama": types.SimpleNamespace(Client=Mock(return_value=client)),
        "logging": logging,
        "re": re,
        "clear_memory_for_ollama": Mock(),
        "wait_for_model_unload": Mock(),
    }
    exec(  # noqa: S102 - Execute only the local node classes under test.
        compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace
    )
    return namespace["OllamaGenerate"]()


class OllamaGenerateTests(unittest.TestCase):
    def generate(
        self, response, keep_reason=False, reasoning="", thinking="ON", chunk_size=1
    ):
        client = Mock()
        # Character-sized chunks also cover tags split across streaming chunks.
        chunks = [{"thinking": char} for char in reasoning]
        chunks.extend(
            {"response": response[index : index + chunk_size]}
            for index in range(0, len(response), chunk_size)
        )
        chunks.append({"done": True})
        generator = load_generator(client)
        output = io.StringIO()
        self.stream_snapshots = []

        def stream():
            for chunk in chunks:
                yield chunk
                # Runs when the consumer requests the next chunk, before done.
                self.stream_snapshots.append(output.getvalue())

        client.generate.return_value = stream()
        with contextlib.redirect_stdout(output):
            result = generator.ollama_generate(
                prompt="test",
                url="http://localhost:11434",
                model="test",
                seed=0,
                temperature=0.8,
                num_ctx=2048,
                num_predict=-1,
                keep_alive=1,
                keep_reason=keep_reason,
                thinking=thinking,
                format="text",
            )
        self.console_output = output.getvalue()
        return result[0]

    def console_characters(self):
        return [
            (color, char)
            for color, text in re.findall(
                r"\x1b\[(33|32)m(.*?)\x1b\[0m", self.console_output, re.DOTALL
            )
            for char in text
        ]

    def test_console_inline_reasoning(self):
        for opening in ("<think>", ""):
            response = opening + "Reason\nMore</think>Answer"
            for chunk_size in range(1, len(response) + 1):
                for keep_reason in (True, False):
                    with self.subTest(
                        opening=opening, chunk_size=chunk_size, keep_reason=keep_reason
                    ):
                        self.generate(
                            response, keep_reason=keep_reason, chunk_size=chunk_size
                        )
                        self.assertEqual(
                            self.console_characters(),
                            [("33", char) for char in opening + "Reason\nMore</think>"]
                            + [("32", char) for char in "Answer"],
                        )

    def test_console_separate_reasoning(self):
        self.generate("Answer", reasoning="Reason")
        self.assertEqual(
            self.console_characters(),
            [("33", char) for char in "Reason"] + [("32", char) for char in "Answer"],
        )

    def test_console_plain_answer_and_partial_tag(self):
        for response in (
            "Plain answer",
            "Answer <thi",
            "<think>Reason</think>Answer <thi",
        ):
            self.generate(response, thinking="OFF")
            expected = []
            if response.startswith("<think>"):
                prefix, answer = response.split("</think>")
                expected.extend(("33", char) for char in prefix + "</think>")
            else:
                answer = response
            expected.extend(("32", char) for char in answer)
            self.assertEqual(self.console_characters(), expected)

    def test_console_streams_before_next_chunk(self):
        for mode in ("ON", "HIGH", "MEDIUM", "LOW", "NONE", "OFF"):
            with self.subTest(mode=mode):
                self.generate("Reason</think>Answer", thinking=mode)
                color = "32" if mode in ("NONE", "OFF") else "33"
                self.assertIn(f"\x1b[{color}mR\x1b[0m", self.stream_snapshots[0])
                self.generate("Plain answer", thinking=mode)
                self.assertIn(f"\x1b[{color}mP\x1b[0m", self.stream_snapshots[0])

    def test_separate_reasoning_and_answer_stream_immediately(self):
        self.generate("Answer", reasoning="Reason")
        self.assertIn("\x1b[33mR\x1b[0m", self.stream_snapshots[0])
        self.assertIn("\x1b[32mA\x1b[0m", self.stream_snapshots[len("Reason")])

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
