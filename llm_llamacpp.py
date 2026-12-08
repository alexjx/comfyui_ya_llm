import atexit
import base64
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from io import BytesIO

import comfy.model_management
import folder_paths
import numpy as np
import requests
from PIL import Image

from .llm_ollama import _ThinkingConsole

logger = logging.getLogger(__name__)

llm_dir = os.path.join(folder_paths.models_dir, "LLM")
os.makedirs(llm_dir, exist_ok=True)
folder_paths.add_model_folder_path("LLM", llm_dir)
llm_lora_dir = os.path.join(llm_dir, "loras")
folder_paths.add_model_folder_path("LLM_loras", llm_lora_dir)

_server = None
_server_lock = threading.Lock()
THINKING_OPTIONS = ["ON", "OFF", "HIGH", "MEDIUM", "LOW", "NONE"]
UNLOAD_MODEL_OPTIONS = {
    "default": True,
    "tooltip": "Release VRAM before returning. Turn off to retain the model for reuse.",
}
DRAFT_TOKENS_OPTIONS = {
    "default": 0,
    "min": 0,
    "max": 32,
    "tooltip": "Draft tokens to verify per step using the GGUF's built-in MTP head. 0 disables draft decoding.",
}


class LlamaRequestError(RuntimeError):
    pass


def resolve_saved_unload_model(unload_model, keep_alive):
    if keep_alive is None or keep_alive == -2:
        return unload_model
    return keep_alive != -1


def get_gguf_models():
    files = folder_paths.get_filename_list("LLM")
    return [
        f
        for f in files
        if f.lower().endswith(".gguf")
        and not f.startswith("loras" + os.sep)
        and "mmproj" not in os.path.basename(f).lower()
        and not re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", f.lower())
    ] or ["(no models found)"]


def get_mmproj_models():
    files = folder_paths.get_filename_list("LLM")
    return ["(none)"] + [
        f
        for f in files
        if f.lower().endswith(".gguf")
        and not f.startswith("loras" + os.sep)
        and "mmproj" in os.path.basename(f).lower()
    ]


def get_lora_models():
    return ["(none)"] + [
        f for f in folder_paths.get_filename_list("LLM_loras") if f.lower().endswith(".gguf")
    ]


def convert_image_to_data_url(img_tensor):
    if not isinstance(img_tensor, np.ndarray):
        img_tensor = img_tensor.detach().cpu().numpy()
    if img_tensor.ndim == 3 and img_tensor.shape[-1] == 1:
        img_tensor = img_tensor[..., 0]
    img_data = 255.0 * img_tensor
    img = Image.fromarray(np.clip(img_data, 0, 255).astype(np.uint8))
    with BytesIO() as buffer:
        img.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
            "ascii"
        )


def _normalize_reasoning(text):
    first_close = text.find("</think>")
    if first_close != -1 and "<think>" not in text[:first_close]:
        return "<think>" + text
    return text


def strip_reasoning(text):
    return re.sub(
        r"<think>.*?(?:</think>|$)", "", _normalize_reasoning(text), flags=re.DOTALL
    ).strip()


def resolve_gguf(filename, folder="LLM"):
    if not filename.lower().endswith(".gguf"):
        raise ValueError(f"Select a GGUF file (got {filename!r})")
    return os.path.abspath(folder_paths.get_full_path_or_raise(folder, filename))


class _LlamaServer:
    def __init__(self, settings):
        executable, model, n_ctx, n_gpu_layers, projector, draft_tokens, lora = settings
        self.settings = settings
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [
            executable,
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--parallel",
            "1",
            "--ctx-size",
            str(n_ctx),
            "--gpu-layers",
            "all" if n_gpu_layers == -1 else str(n_gpu_layers),
            "--offline",
            "--no-webui",
            "--no-context-shift",
        ]
        if projector:
            command.extend(("--mmproj", projector))
        else:
            command.append("--no-mmproj")
        if n_gpu_layers == 0:
            command.extend(("--device", "none", "--no-mmproj-offload"))
        if draft_tokens:
            command.extend(
                ("--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_tokens))
            )
        cwd = None
        if lora is not None:
            lora_path, strength = lora
            # llama.cpp uses a colon between the path and scale, including on Windows.
            cwd, filename = os.path.split(lora_path)
            if ":" in filename:
                raise ValueError("A llama.cpp LoRA filename cannot contain a colon")
            argument = f"{filename}:{strength}"
            if "," in argument or '"' in argument:
                argument = '"' + argument.replace('"', '""') + '"'
            command.extend(("--lora-scaled", argument))

        api_key = secrets.token_urlsafe()
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("LLAMA_ARG_")
        }
        env["LLAMA_API_KEY"] = api_key
        self.log = tempfile.TemporaryFile()  # noqa: SIM115 - closed with the server
        try:
            self.process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self.log,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            self.log.close()
            raise RuntimeError(
                f"Could not start llama-server at {executable}: {exc}"
            ) from exc
        self.url = f"http://127.0.0.1:{port}"
        self.http = requests.Session()
        self.http.trust_env = False
        self.http.headers["Authorization"] = f"Bearer {api_key}"

    def wait_until_ready(self):
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if self.process.poll() is not None:
                raise RuntimeError("llama-server exited while loading")
            try:
                with self.http.get(
                    self.url + "/health", timeout=1, allow_redirects=False
                ) as response:
                    if response.status_code == 200:
                        return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        raise RuntimeError("llama-server did not become ready within 300 seconds")

    def _post(self, path, payload, *, stream=False, timeout=300):
        return self.http.post(
            self.url + path,
            json=payload,
            stream=stream,
            timeout=(5, timeout),
            allow_redirects=False,
        )

    @staticmethod
    def _check_response(response):
        if response.status_code != 200:
            response.encoding = "utf-8"
            raise LlamaRequestError(
                f"llama-server HTTP {response.status_code}: {response.text[:1000]}"
            )

    def decision(self, payload, timeout):
        comfy.model_management.throw_exception_if_processing_interrupted()
        try:
            with self._post("/v1/systemone", payload, timeout=timeout) as response:
                self._check_response(response)
                result = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise LlamaRequestError(
                f"llama-server decision request failed: {exc}"
            ) from exc
        comfy.model_management.throw_exception_if_processing_interrupted()
        return result

    def generate(
        self,
        messages,
        max_tokens,
        temperature,
        seed,
        *,
        thinking="NONE",
        keep_reason=False,
        format="text",
        top_k=None,
        top_p=None,
    ):
        payload = {
            "messages": messages,
            "max_tokens": -1 if max_tokens <= 0 else max_tokens,
            "temperature": temperature,
            "seed": seed & 0xFFFFFFFF,
            "reasoning_format": "deepseek",
            "stream": True,
        }
        if thinking == "OFF":
            payload["reasoning_effort"] = "none"
        elif thinking == "ON":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        elif thinking != "NONE":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["reasoning_effort"] = thinking.lower()
        if format == "json":
            payload["response_format"] = {"type": "json_object"}
        if top_k is not None:
            payload["top_k"] = top_k
        if top_p is not None:
            payload["top_p"] = top_p

        parts = []
        reasoning = []
        timings = None
        console = _ThinkingConsole(thinking not in ("NONE", "OFF"))
        comfy.model_management.throw_exception_if_processing_interrupted()
        try:
            with self._post("/v1/chat/completions", payload, stream=True) as response:
                self._check_response(response)
                for line in response.iter_lines():
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise LlamaRequestError(f"llama-server: {chunk['error']}")
                    for choice in chunk.get("choices", ()):
                        delta = choice.get("delta", {})
                        if thought := delta.get("reasoning_content"):
                            reasoning.append(thought)
                            console.write_reasoning(thought)
                        if content := delta.get("content"):
                            parts.append(content)
                            console.write_response(content)
                    if (chunk_timings := chunk.get("timings")) and chunk_timings.get("predicted_n"):
                        timings = chunk_timings
                else:
                    raise LlamaRequestError("llama-server stream ended before completion")
        except (requests.RequestException, ValueError) as exc:
            raise LlamaRequestError(f"llama-server request failed: {exc}") from exc
        finally:
            console.finish()

        if timings:
            seconds = (
                timings["prompt_ms"] + timings["predicted_ms"]
            ) / 1000
            logger.info(
                "Generated: prompt %s tokens - response %s tokens in %.2fs (%.2f tokens/s)",
                timings["prompt_n"],
                timings["predicted_n"],
                seconds,
                timings["predicted_per_second"],
            )
        text = "".join(parts)
        if not keep_reason:
            return strip_reasoning(text)
        text = _normalize_reasoning(text).strip()
        if reasoning:
            text = f"<think>{''.join(reasoning)}</think>\n{text}".strip()
        return text

    def close(self, read_log=False):
        self.http.close()
        exit_code = self.process.poll()
        if exit_code is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        with self.log:
            if read_log:
                size = self.log.seek(0, os.SEEK_END)
                self.log.seek(max(0, size - 4096))
                return exit_code, self.log.read().decode(
                    "utf-8", errors="replace"
                ).strip()


def _stop_server():
    global _server
    if _server is not None:
        server, _server = _server, None
        server.close()


@atexit.register
def _shutdown_server():
    with _server_lock:
        _stop_server()


@contextmanager
def llamacpp_model(
    model_path,
    n_ctx,
    n_gpu_layers,
    projector_path,
    *,
    unload_model=True,
    draft_tokens=0,
    lora_path=None,
    lora_strength=1.0,
):
    global _server
    executable = shutil.which(os.environ.get("YALLM_LLAMA_SERVER") or "llama-server")
    if executable is None:
        raise RuntimeError(
            "llama-server not found. Install llama.cpp and put llama-server on PATH "
            "or set YALLM_LLAMA_SERVER to its full path."
        )
    settings = (
        os.path.abspath(executable),
        model_path,
        n_ctx,
        n_gpu_layers,
        projector_path,
        draft_tokens,
        (lora_path, lora_strength) if lora_path is not None else None,
    )
    with _server_lock:
        if _server is not None and (
            _server.settings != settings or _server.process.poll() is not None
        ):
            _stop_server()
        try:
            if n_gpu_layers != 0:
                comfy.model_management.unload_all_models()
                comfy.model_management.soft_empty_cache()
            if _server is None:
                _server = _LlamaServer(settings)
                _server.wait_until_ready()
            yield _server
        except RuntimeError as exc:
            if _server is None:
                raise
            server, _server = _server, None
            exit_code, tail = server.close(read_log=True)
            summary = str(exc)
            if exit_code is not None:
                summary += f" (exit code {exit_code})"
            if tail:
                summary += "\nllama-server log tail:\n" + tail
            raise RuntimeError(summary) from exc
        except BaseException:
            _stop_server()
            raise
        else:
            if unload_model or _server.process.poll() is not None:
                _stop_server()


class LlamacppGenerate:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "What is Art?"}),
                "model": (
                    get_gguf_models(),
                    {"tooltip": "GGUF model from models/LLM directory"},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "temperature": (
                    "FLOAT",
                    {"default": 0.8, "min": 0, "max": 2, "step": 0.05},
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": -1,
                        "min": -2,
                        "max": 8192,
                        "tooltip": "-1 or -2 allows generation up to the context limit.",
                    },
                ),
                "n_ctx": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 1,
                        "max": 262144,
                        "tooltip": "Context window size",
                    },
                ),
                "n_gpu_layers": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 256,
                        "tooltip": "-1 for all layers on GPU, 0 for CPU only. Requires a GPU-enabled llama-server.",
                    },
                ),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {
                        "forceInput": False,
                        "tooltip": "Images for vision models (requires projector)",
                    },
                ),
                "projector": (
                    get_mmproj_models(),
                    {
                        "tooltip": "Vision projection model for multimodal models (mmproj*.gguf)"
                    },
                ),
                "thinking": (THINKING_OPTIONS, {"default": "NONE"}),
                "keep_reason": ("BOOLEAN", {"default": False}),
                "format": (["text", "json", ""], {"default": "text"}),
                "unload_model": ("BOOLEAN", UNLOAD_MODEL_OPTIONS),
                "draft_tokens": ("INT", DRAFT_TOKENS_OPTIONS),
                "lora": (
                    get_lora_models(),
                    {"tooltip": "GGUF adapter from models/LLM/loras"},
                ),
                "lora_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01},
                ),
            },
            "hidden": {"keep_alive": ("INT",)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    FUNCTION = "llamacpp_generate"
    CATEGORY = "Yet Another LLM"

    def llamacpp_generate(
        self,
        prompt,
        model,
        seed,
        temperature,
        max_tokens,
        n_ctx,
        n_gpu_layers,
        unload_model=True,
        images=None,
        projector="(none)",
        thinking="NONE",
        keep_reason=False,
        format="text",
        keep_alive=None,
        draft_tokens=0,
        lora="(none)",
        lora_strength=1.0,
    ):
        model_path = resolve_gguf(model)
        projector_path = (
            resolve_gguf(projector) if projector and projector != "(none)" else None
        )
        lora_path = resolve_gguf(lora, "LLM_loras") if lora and lora != "(none)" else None

        content = [{"type": "text", "text": prompt}]
        if images is not None:
            for image in images:
                if image.shape[0] and image.shape[1]:
                    if projector_path is None:
                        raise ValueError("Select a matching mmproj GGUF to use images")
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": convert_image_to_data_url(image)},
                        }
                    )
        messages = [
            {
                "role": "system",
                "content": "You are a willing AI assistant. You will follow user's instructions exactly.",
            },
            {"role": "user", "content": content if len(content) > 1 else prompt},
        ]
        print(f"Llamacpp generation ({os.path.basename(model)}):", flush=True)
        with llamacpp_model(
            model_path,
            n_ctx,
            n_gpu_layers,
            projector_path,
            unload_model=resolve_saved_unload_model(unload_model, keep_alive),
            draft_tokens=draft_tokens,
            lora_path=lora_path,
            lora_strength=lora_strength,
        ) as server:
            response = server.generate(
                messages,
                max_tokens,
                temperature,
                seed,
                thinking=thinking,
                keep_reason=keep_reason,
                format=format,
            )
            if not response:
                raise ValueError("Response is empty")
            return (response,)


NODE_CLASS_MAPPINGS = {
    "yaLlamacppGenerate": LlamacppGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "yaLlamacppGenerate": "Llamacpp Generate",
}
