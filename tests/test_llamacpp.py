"""Exercise the llama.cpp integration without a GPU or model weights."""

import ast
import importlib.util
import logging
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy
import requests


def load_node():
    comfy = ModuleType("comfy")
    comfy.model_management = Mock()
    paths = ModuleType("folder_paths")
    paths.models_dir = "/models"
    paths.add_model_folder_path = Mock()
    paths.get_filename_list = Mock(return_value=["model.gguf"])
    model_dirs = {"LLM": "/models/LLM", "LLM_loras": "/models/LLM/loras"}
    paths.get_full_path_or_raise = Mock(side_effect=lambda folder, name: f"{model_dirs[folder]}/{name}")
    ollama = ModuleType("yallm_test.llm_ollama")
    ollama._ThinkingConsole = Mock()
    spec = importlib.util.spec_from_file_location(
        "yallm_test.llm_llamacpp",
        Path(__file__).resolve().parents[1] / "llm_llamacpp.py",
    )
    module = importlib.util.module_from_spec(spec)
    modules = {
        "comfy": comfy,
        "comfy.model_management": comfy.model_management,
        "folder_paths": paths,
        "llama_cpp": None,
        "numpy": numpy,
        "requests": requests,
        "yallm_test.llm_ollama": ollama,
    }
    with patch.dict(sys.modules, modules), patch("os.makedirs"):
        spec.loader.exec_module(module)
    return module


class LlamacppTests(unittest.TestCase):
    def setUp(self):
        self.module = load_node()
        self.addCleanup(self.module._stop_server)
        self.node = self.module.LlamacppGenerate()
        self.process = Mock()
        self.process.poll.return_value = None
        self.popen = self.use_patch(
            patch.object(self.module.subprocess, "Popen", return_value=self.process)
        )
        self.http = MagicMock()
        self.http.get.return_value.__enter__.return_value.status_code = 200
        self.response = self.http.post.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            b"data: [DONE]",
        ]
        self.use_patch(
            patch.object(self.module.requests, "Session", return_value=self.http)
        )
        self.use_patch(
            patch.object(
                self.module.shutil, "which", return_value="/tools/llama-server"
            )
        )

    def use_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def generate(
        self,
        model="model.gguf",
        *,
        unload=True,
        n_ctx=512,
        n_gpu_layers=0,
        seed=123,
        **kwargs,
    ):
        return self.node.llamacpp_generate(
            "Test", model, seed, 0, -1, n_ctx, n_gpu_layers, unload, **kwargs
        )

    def test_cpu_generation_and_unload(self):
        self.assertEqual(self.generate(), ("Hello",))
        command = self.popen.call_args.args[0]
        self.assertIn("--offline", command)
        self.assertNotIn("--spec-type", command)
        self.assertNotIn("--lora-scaled", command)
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--device") + 1], "none")
        self.assertEqual(self.http.post.call_args.kwargs["json"]["seed"], 123)
        self.process.terminate.assert_called_once()
        self.module.comfy.model_management.unload_all_models.assert_not_called()

    def test_console_finishes_before_logging_generation_timings(self):
        self.response.iter_lines.return_value.insert(
            1,
            b'data: {"timings":{"prompt_n":2,"prompt_ms":100,"predicted_n":1,'
            b'"predicted_ms":50,"predicted_per_second":20}}',
        )
        output = Mock()
        console = self.module._ThinkingConsole.return_value
        output.attach_mock(console, "console")
        with patch.object(self.module.logger, "info", output.info):
            self.assertEqual(self.generate(), ("Hello",))

        console.finish.assert_called_once_with()
        timing_log = output.info.call_args
        self.assertTrue(timing_log.args[0].startswith("Generated:"))
        output.assert_has_calls(
            [
                call.console.write_response("Hello"),
                call.console.finish(),
                call.info(*timing_log.args),
            ]
        )

    def test_unload_waits_for_server_exit_after_kill(self):
        self.process.wait.side_effect = [
            self.module.subprocess.TimeoutExpired("llama-server", 5),
            -9,
        ]
        self.assertEqual(self.generate(), ("Hello",))
        self.assertEqual(
            self.process.method_calls[-5:],
            [
                call.poll(),
                call.terminate(),
                call.wait(timeout=5),
                call.kill(),
                call.wait(),
            ],
        )
        self.assertIsNone(self.module._server)

    def test_retention_control_and_legacy_values(self):
        schema = self.node.INPUT_TYPES()
        self.assertNotIn("keep_alive", schema["required"])
        self.assertNotIn("keep_alive", schema["optional"])
        self.assertEqual(schema["optional"]["unload_model"][0], "BOOLEAN")
        self.assertIs(schema["optional"]["unload_model"][1]["default"], True)

        self.assertEqual(self.generate(keep_alive=-1), ("Hello",))
        self.process.terminate.assert_not_called()
        self.assertEqual(self.generate(unload=False, keep_alive=20), ("Hello",))
        self.process.terminate.assert_called_once()

    def test_model_switch_waits_for_cached_worker_to_exit(self):
        self.generate(unload=False)
        self.generate(unload=False)
        self.popen.assert_called_once()

        replacement = Mock()
        replacement.poll.return_value = None

        def start_replacement(command, **_kwargs):
            self.process.terminate.assert_called_once()
            self.process.wait.assert_called_once_with(timeout=5)
            self.assertEqual(
                command[command.index("--model") + 1], "/models/LLM/new.gguf"
            )
            return replacement

        self.popen.side_effect = start_replacement
        self.assertEqual(self.generate("new.gguf", unload=False), ("Hello",))
        self.assertEqual(self.popen.call_count, 2)
        self.assertIs(self.module._server.process, replacement)

    def test_draft_tokens_restart_worker_with_mtp(self):
        self.generate(unload=False, n_gpu_layers=-1)
        replacement = Mock()
        replacement.poll.return_value = None

        def start_replacement(command, **_kwargs):
            self.process.wait.assert_called_once_with(timeout=5)
            self.assertEqual(command[command.index("--gpu-layers") + 1], "all")
            self.assertEqual(command[command.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "4")
            return replacement

        self.popen.side_effect = start_replacement
        self.assertEqual(self.generate(n_gpu_layers=-1, draft_tokens=4), ("Hello",))
        replacement.wait.assert_called_once_with(timeout=5)

    def test_generate_discovers_adapters_and_the_first_model_shard(self):
        self.module.folder_paths.get_filename_list.side_effect = {
            "LLM": [
                "model-00001-of-00002.gguf",
                "model-00002-of-00002.gguf",
                "mmproj-model.gguf",
                "loras/adapter.gguf",
            ],
            "LLM_loras": ["adapter.gguf", "notes.txt"],
        }.__getitem__
        schema = self.node.INPUT_TYPES()
        self.assertEqual(schema["required"]["model"][0], ["model-00001-of-00002.gguf"])
        self.assertEqual(schema["optional"]["projector"][0], ["(none)", "mmproj-model.gguf"])
        self.assertEqual(schema["optional"]["lora"][0], ["(none)", "adapter.gguf"])

    def test_adapter_settings_control_worker_reuse(self):
        name = "adapter, v1.gguf"
        self.assertEqual(self.generate(unload=False, lora=name, lora_strength=1.8), ("Hello",))
        self.module.folder_paths.get_full_path_or_raise.assert_called_with("LLM_loras", name)
        command = self.popen.call_args.args[0]
        self.assertEqual(command[command.index("--lora-scaled") + 1], '"adapter, v1.gguf:1.8"')
        self.assertEqual(self.popen.call_args.kwargs["cwd"], "/models/LLM/loras")

        self.generate(unload=False, lora=name, lora_strength=1.8)
        self.popen.assert_called_once()
        self.generate(unload=False, lora=name, lora_strength=0.5)
        self.assertEqual(self.popen.call_count, 2)
        self.process.wait.assert_called_once_with(timeout=5)
        self.generate(unload=False)
        self.assertEqual(self.popen.call_count, 3)
        self.assertNotIn("--lora-scaled", self.popen.call_args.args[0])

    def test_adapter_requires_gguf_at_load_boundary(self):
        with self.assertRaisesRegex(ValueError, "GGUF"):
            self.generate(lora="adapter.safetensors")
        self.popen.assert_not_called()

    def test_recover_from_incomplete_stream(self):
        self.response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Partial"}}]}',
        ]
        with self.assertRaisesRegex(RuntimeError, "stream ended before completion"):
            self.generate(unload=False)
        self.process.terminate.assert_called_once()
        self.response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Recovered"}}]}',
            b"data: [DONE]",
        ]
        self.assertEqual(self.generate(), ("Recovered",))
        self.assertEqual(self.popen.call_count, 2)

    def test_json_reasoning_and_seed_controls(self):
        self.response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"reasoning_content":"Consider it."}}]}',
            b'data: {"choices":[{"delta":{"content":"{\\"ok\\":true}"}}]}',
            b"data: [DONE]",
        ]
        self.assertEqual(
            self.generate(seed=0, thinking="HIGH", keep_reason=True, format="json"),
            ('<think>Consider it.</think>\n{"ok":true}',),
        )
        payload = self.http.post.call_args.kwargs["json"]
        self.assertEqual(payload["seed"], 0)
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(self.generate(thinking="OFF", format="json"), ('{"ok":true}',))
        self.assertEqual(
            self.http.post.call_args.kwargs["json"]["reasoning_effort"], "none"
        )

    def test_empty_response_releases_the_model(self):
        self.response.iter_lines.return_value = [b"data: [DONE]"]
        with self.assertRaisesRegex(ValueError, "Response is empty"):
            self.generate(unload=False)
        self.assertIsNone(self.module._server)

    def test_shutdown_releases_retained_worker(self):
        self.generate(unload=False)
        self.module._shutdown_server()
        self.module._shutdown_server()
        self.process.wait.assert_called_once_with(timeout=5)
        self.assertIsNone(self.module._server)

    def test_decision_uses_native_endpoint_and_timeout(self):
        payload = {"state": "test", "questions": {}}
        self.response.json.return_value = {"answers": {}}
        with self.module.llamacpp_model("model.gguf", 512, 0, None) as server:
            self.assertEqual(server.decision(payload, 42), {"answers": {}})
        url = self.http.post.call_args.args[0]
        self.assertTrue(url.endswith("/v1/systemone"))
        self.assertEqual(self.http.post.call_args.kwargs["timeout"], (5, 42))

    def test_segs_restarts_a_dead_worker_for_the_next_segment(self):
        source = Path(__file__).resolve().parents[1] / "segs_caption.py"
        classes = [
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef)
            and node.name.startswith("LlamacppSEGSCaptioner")
        ]
        first, second = Mock(), Mock()
        first.generate.side_effect = self.module.LlamaRequestError("connection closed")
        first.process.poll.return_value = -9
        second.generate.return_value = "red"
        models = iter((first, second))

        @contextmanager
        def load_model(*_args, **_kwargs):
            yield next(models)

        namespace = {
            "LlamaRequestError": self.module.LlamaRequestError,
            "convert_image_to_data_url": Mock(
                return_value="data:image/png;base64,YQ=="
            ),
            "llamacpp_model": load_model,
            "logger": logging.getLogger(__name__),
            "resolve_gguf": lambda model: model,
            "resolve_saved_unload_model": self.module.resolve_saved_unload_model,
        }
        exec(  # noqa: S102 - Exercise the production captioner without ComfyUI imports.
            compile(ast.Module(body=classes, type_ignores=[]), str(source), "exec"),
            namespace,
        )
        node = namespace["LlamacppSEGSCaptionerV2"]()
        node.render_prompt = Mock(return_value="What color?")
        segment = SimpleNamespace(
            cropped_image=numpy.zeros((8, 8, 3)), crop_region=(0, 0, 8, 8)
        )
        options = {"thinking": "OFF", "keep_reason": False}
        with self.assertLogs(level="WARNING"):
            result = node.caption_segs(
                ((8, 8), [segment, segment]),
                "prompt",
                "model.gguf",
                "mmproj.gguf",
                0,
                0,
                10,
                512,
                0,
                True,
                **options,
            )
        self.assertEqual(result, (["(captioning failed)", "red"],))
        self.assertEqual(first.generate.call_args.args[-1], 0)
        self.assertEqual(second.generate.call_args.args[-1], 1)
        self.assertEqual(second.generate.call_args.kwargs, options)

    def test_startup_failure_reports_process_output(self):
        def fail(_command, *, stdout, **_kwargs):
            stdout.write(b"failed to allocate CUDA buffer\n")
            return self.process

        self.popen.side_effect = fail
        self.process.poll.return_value = -6
        with self.assertRaisesRegex(
            RuntimeError, r"(?s)exit code -6.*allocate CUDA buffer"
        ):
            self.generate(unload=False)

    def test_gguf_only_at_load_boundary(self):
        with self.assertRaisesRegex(ValueError, "GGUF"):
            self.generate("model.txt")
        self.popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
