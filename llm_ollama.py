import base64
import gc
import inspect
import json
import logging
import math
import re
import time
from io import BytesIO
from types import MethodType

import numpy as np
import ollama
import torch
from aiohttp import web
from ollama import Client
from PIL import Image

import comfy.model_management
from server import PromptServer


# Set the logging level for httpx and httpcore to WARNING or ERROR
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def clear_memory_for_ollama():
    """
    Aggressively clear ComfyUI and PyTorch memory before invoking Ollama.
    This is useful when Ollama runs on the same machine and may need GPU memory.
    """
    # Unload all ComfyUI models
    comfy.model_management.unload_all_models()

    # Force Python garbage collection
    gc.collect()

    # Clear PyTorch CUDA cache if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Wait for everything to settle
    time.sleep(1)


def wait_for_model_unload(client: Client, model_name: str, timeout: int = 30):
    """
    Wait for a model to be fully unloaded from VRAM by polling the running models.

    Args:
        client: The Ollama client instance
        model_name: The name of the model to wait for unloading
        timeout: Maximum time to wait in seconds (default: 30)
    """
    start_time = time.time()
    model_name = model_name.strip()

    while time.time() - start_time < timeout:
        try:
            running_models = client.ps()
            # Check if the model is still in the running list
            is_running = False
            if hasattr(running_models, "models"):
                for model in running_models.models:
                    if hasattr(model, "name") and model.name == model_name:
                        is_running = True
                        break
                    elif hasattr(model, "model") and model.model == model_name:
                        is_running = True
                        break

            if not is_running:
                logging.info(f"Model {model_name} successfully unloaded from VRAM")
                return True

            # Wait a bit before checking again
            time.sleep(0.5)
        except Exception as e:
            logging.warning(f"Error checking model status: {e}")
            # If we can't check, assume it's unloaded
            return False

    logging.warning(f"Timeout waiting for model {model_name} to unload")
    return False


@PromptServer.instance.routes.post("/yallm/get_ollama_models")
async def get_models_endpoint(request):
    data = await request.json()
    url = data.get("url")
    client = Client(host=url)
    models = client.list().get("models", [])
    try:
        models = [model["model"] for model in models]
        return web.json_response(models)
    except Exception:
        models = [model["name"] for model in models]
        return web.json_response(models)


class _ThinkingConsole:
    """Stream text immediately, retaining only possible split tag prefixes."""

    def __init__(self, thinking):
        self.pending = ""
        # Missing opening tags cannot be detected ahead of time. Use the
        # requested mode until an explicit tag or separate thinking says more.
        self.reasoning = bool(thinking)

    def _write(self, text, reasoning):
        if text:
            color = 33 if reasoning else 32
            print(f"\033[{color}m{text}\033[0m", end="", flush=True)

    def write_reasoning(self, text):
        if text:
            self._write(text, True)
            # A separate thinking field establishes that response is the answer.
            self.reasoning = False

    def write_response(self, text):
        self.pending += text
        while self.pending:
            tag = re.search(r"<think>|</think>", self.pending)
            if tag:
                opening = tag.group() == "<think>"
                self._write(self.pending[:tag.start()], self.reasoning)
                self._write(tag.group(), True)
                self.reasoning = opening
                self.pending = self.pending[tag.end():]
            else:
                # Retain a possible tag prefix when a tag spans chunks.
                suffix_length = 0
                for length in range(1, min(len(self.pending), len("</think>") - 1) + 1):
                    suffix = self.pending[-length:]
                    if "<think>".startswith(suffix) or "</think>".startswith(suffix):
                        suffix_length = length
                end = len(self.pending) - suffix_length
                self._write(self.pending[:end], self.reasoning)
                self.pending = self.pending[end:]
                return

    def finish(self):
        self._write(self.pending, self.reasoning)
        self.pending = ""
        print()


class OllamaGenerate:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "What is Art?"}),
                "url": (
                    "STRING",
                    {"multiline": False, "default": "http://127.0.0.1:11434"},
                ),
                "model": ((), {}),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.8, "min": 0, "max": 2, "step": 0.05},
                ),
                "num_ctx": (
                    "INT",
                    {"default": 2048, "min": 1, "max": 262144, "step": 1},
                ),
                "num_predict": (
                    "INT",
                    {"default": -1, "min": -2, "max": 4096, "step": 1},
                ),
                "keep_alive": (
                    "INT",
                    {"default": 0, "min": -1, "max": 3600, "step": 1},
                ),
                "thinking": (
                    ["ON", "OFF", "HIGH", "MEDIUM", "LOW", "NONE"],
                    {"default": "NONE"},
                ),
                "keep_reason": ("BOOLEAN", {"default": False}),
                "format": (["text", "json", ""],),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {
                        "forceInput": False,
                        "tooltip": "Provide an image or a batch of images for vision tasks. Make sure that the selected model supports vision, otherwise it may hallucinate the response.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    FUNCTION = "ollama_generate"
    CATEGORY = "Yet Another LLM"

    def ollama_generate(
        self,
        prompt,
        url,
        model,
        seed,
        temperature,
        num_ctx,
        num_predict,
        keep_alive,
        keep_reason,
        thinking,
        format,
        images=None,
    ):
        client = ollama.Client(host=url)

        if format == "text":
            format = ""

        options = {
            "seed": seed,
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }

        model = model.strip()

        # Process images if provided
        images_b64 = None
        if images is not None and len(images) > 0:
            images_b64 = []
            for image in images:
                # Skip images with zero dimensions
                if image.shape[0] == 0 or image.shape[1] == 0:
                    continue
                i = 255.0 * image.cpu().numpy()
                img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
                buffered = BytesIO()
                img.save(buffered, format="PNG")
                img_bytes = base64.b64encode(buffered.getvalue())
                images_b64.append(str(img_bytes, "utf-8"))
            # If all images were invalid, treat as no images
            if not images_b64:
                images_b64 = None

        # Clear memory before invoking Ollama
        clear_memory_for_ollama()

        # Use streaming API
        full_response = ""
        full_reasoning = ""
        print("Starting Ollama generation (streaming):")

        if thinking == "OFF":
            thinking = False
        elif thinking == "ON":
            thinking = True
        elif thinking == "HIGH":
            thinking = "high"
        elif thinking == "MEDIUM":
            thinking = "medium"
        elif thinking == "LOW":
            thinking = "low"
        elif thinking == "NONE":
            thinking = None

        stream = client.generate(
            model=model,
            system="You are a willing AI assistant. You will follow user's instructions exactly.",
            prompt=prompt,
            images=images_b64,
            options=options,
            keep_alive=f"{keep_alive}s",
            format=format,
            think=thinking,  # type: ignore
            stream=True,
        )

        # Process the stream and log to console
        console = _ThinkingConsole(thinking)
        for chunk in stream:
            if "thinking" in chunk:
                think_text = chunk["thinking"]
                console.write_reasoning(think_text)
                full_reasoning += think_text
            if "response" in chunk:
                response_text = chunk["response"]
                console.write_response(response_text)
                full_response += response_text
            if "done" in chunk and chunk["done"]:
                console.finish()
                logging.info(
                    f"Generated: prompt {chunk.get('prompt_eval_count', 0)} token - response {chunk.get('eval_count', 0)} tokens in {chunk.get('total_duration', 0) / (10**9):.2f}s ({chunk.get('eval_count', 0) / chunk.get('eval_duration', 1) * (10**9):.2f} tokens/s)"
                )
                break
        else:
            console.finish()

        # Some models omit the opening tag for their initial reasoning block.
        think_end = full_response.find("</think>")
        if think_end != -1 and "<think>" not in full_response[:think_end]:
            full_response = "<think>" + full_response

        if not keep_reason:
            full_response = re.sub(
                r"<think>.*?</think>", "", full_response, flags=re.DOTALL
            )
        elif full_reasoning:
            full_response = f"<think>{full_reasoning}</think>\n{full_response}"

        full_response = full_response.strip()
        assert len(full_response) > 0, "Response is empty"

        # Wait for model to unload if keep_alive is 0
        if keep_alive == 0:
            wait_for_model_unload(client, model)

        return (full_response,)


class OllamaChat:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "system": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are an art expert, gracefully describing your knowledge in art domain.",
                        "title": "system",
                    },
                ),
                "prompt1": ("STRING", {"multiline": True, "default": "What is Art?"}),
                "prompt2": (
                    "STRING",
                    {
                        "multiline": True,
                        "placeholder": "This is the second prompt for round two, leave it empty if you don't want to use it.",
                    },
                ),
                "url": (
                    "STRING",
                    {"multiline": False, "default": "http://127.0.0.1:11434"},
                ),
                "model": ((), {}),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.8, "min": 0, "max": 2, "step": 0.05},
                ),
                "num_ctx": (
                    "INT",
                    {"default": 2048, "min": 1, "max": 8192, "step": 1},
                ),
                "num_predict": (
                    "INT",
                    {"default": -1, "min": -2, "max": 4096, "step": 1},
                ),
                "keep_alive": (
                    "INT",
                    {"default": 1, "min": -1, "max": 3600, "step": 1},
                ),
                "format": (["text", "json", ""],),
            },
            "optional": {},
        }

    RETURN_TYPES = (
        "STRING",
        "STRING",
    )
    RETURN_NAMES = (
        "response1",
        "response2",
    )
    FUNCTION = "ollama_chat"
    CATEGORY = "Yet Another LLM"

    def ollama_chat(
        self,
        system,
        prompt1,
        prompt2,
        url,
        model,
        seed,
        temperature,
        num_ctx,
        num_predict,
        keep_alive,
        format,
    ):
        client = ollama.Client(host=url)

        if format == "text":
            format = ""

        # num_keep: int
        # seed: int
        # num_predict: int
        # top_k: int
        # top_p: float
        # tfs_z: float
        # typical_p: float
        # repeat_last_n: int
        # temperature: float
        # repeat_penalty: float
        # presence_penalty: float
        # frequency_penalty: float
        # mirostat: int
        # mirostat_tau: float
        # mirostat_eta: float
        # penalize_newline: bool
        # stop: Sequence[str]

        options = {
            "seed": seed,
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }

        model = model.strip()

        # Clear memory before invoking Ollama
        clear_memory_for_ollama()

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt1},
        ]

        # first round
        phase1_resp = client.chat(
            model=model,
            messages=messages,
            options=options,
            keep_alive=f"{keep_alive}s",
            format=format,
        )
        logging.info(
            f"Phase 1: duration {phase1_resp['total_duration'] / (10**9):.2f}s rate {phase1_resp['eval_count'] / phase1_resp['eval_duration'] * (10**9):.2f} tokens/s"
        )
        phase1_msg = phase1_resp["message"]["content"]
        phase1_msg_content = phase1_msg

        # remove thinking phase: content between </think> and </think> tags
        think_start = phase1_msg_content.find("</think>")
        if think_start != -1:
            think_end = phase1_msg_content.find("</think>", think_start)
            if think_end != -1:
                phase1_msg_content = (
                    phase1_msg_content[:think_start]
                    + phase1_msg_content[think_end + len("</think>") :]
                )

        # second round if prompt2 is provided
        phase2_msg = ""
        if prompt2:
            messages.append({"role": "assistant", "content": phase1_msg_content})
            messages.append({"role": "user", "content": prompt2})
            options["seed"] = seed + 1
            phase2_resp = client.chat(
                model=model,
                messages=messages,
                options=options,
                keep_alive=f"{keep_alive}s",
                format=format,
            )
            logging.info(
                f"Phase 2: duration {phase2_resp['total_duration'] / (10**9):.2f}s rate {phase2_resp['eval_count'] / phase2_resp['eval_duration'] * (10**9):.2f} tokens/s"
            )
            phase2_msg = phase2_resp["message"]["content"]

        # Wait for model to unload if keep_alive is 0
        if keep_alive == 0:
            wait_for_model_unload(client, model)

        return (phase1_msg, phase2_msg)


class OllamaChatDual:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "system": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are an art expert, gracefully describing your knowledge in art domain.",
                        "title": "system",
                    },
                ),
                "prompt1": ("STRING", {"multiline": True, "default": "What is Art?"}),
                "prompt2": (
                    "STRING",
                    {
                        "multiline": True,
                        "placeholder": "This is the second prompt for round two, leave it empty if you don't want to use it.",
                    },
                ),
                "url": (
                    "STRING",
                    {"multiline": False, "default": "http://127.0.0.1:11434"},
                ),
                "model1": ((), {}),
                "model2": ((), {}),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1},
                ),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 100, "step": 1}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0, "max": 1, "step": 0.05}),
                "temperature": (
                    "FLOAT",
                    {"default": 0.8, "min": 0, "max": 2, "step": 0.05},
                ),
                "num_ctx": (
                    "INT",
                    {"default": 2048, "min": 1, "max": 8192, "step": 1},
                ),
                "num_predict": (
                    "INT",
                    {"default": -1, "min": -2, "max": 4096, "step": 1},
                ),
                "tfs_z": ("FLOAT", {"default": 1, "min": 1, "max": 1000, "step": 0.05}),
                "keep_alive": (
                    "INT",
                    {"default": 1, "min": -1, "max": 3600, "step": 1},
                ),
                "keep_thinking": (
                    "BOOLEAN",
                    {"default": False},
                ),
                "format": (["text", "json", ""],),
            },
            "optional": {},
        }

    RETURN_TYPES = (
        "STRING",
        "STRING",
    )
    RETURN_NAMES = (
        "response1",
        "response2",
    )
    FUNCTION = "ollama_chat"
    CATEGORY = "Yet Another LLM"

    def ollama_chat(
        self,
        system,
        prompt1,
        prompt2,
        url,
        model1,
        model2,
        seed,
        top_k,
        top_p,
        temperature,
        num_ctx,
        num_predict,
        tfs_z,
        keep_alive,
        keep_thinking,
        format,
    ):
        client = ollama.Client(host=url)

        if format == "text":
            format = ""

        # num_keep: int
        # seed: int
        # num_predict: int
        # top_k: int
        # top_p: float
        # tfs_z: float
        # typical_p: float
        # repeat_last_n: int
        # temperature: float
        # repeat_penalty: float
        # presence_penalty: float
        # frequency_penalty: float
        # mirostat: int
        # mirostat_tau: float
        # mirostat_eta: float
        # penalize_newline: bool
        # stop: Sequence[str]

        options = {
            "seed": seed,
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "tfs_z": tfs_z,
        }

        model1 = model1.strip()
        model2 = model2.strip()

        # Clear memory before invoking Ollama
        clear_memory_for_ollama()

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt1},
        ]

        # first round
        phase1_resp = client.chat(
            model=model1,
            messages=messages,
            options=options,
            keep_alive=f"{keep_alive}s",
            format=format,
        )
        logging.info(
            f"Round 1: prompt {phase1_resp['prompt_eval_count']} token - response {phase1_resp['eval_count']} tokens in {phase1_resp['total_duration'] / (10**9):.2f}s ({phase1_resp['eval_count'] / phase1_resp['eval_duration'] * (10**9):.2f} tokens/s)"
        )
        phase1_msg = phase1_resp["message"]["content"]
        phase1_msg_content = phase1_msg

        # remove thinking phase: content between </think> and </think> tags
        think_start = phase1_msg_content.find("</think>")
        if think_start != -1:
            think_end = phase1_msg_content.find("</think>", think_start)
            if think_end != -1:
                phase1_msg_content = (
                    phase1_msg_content[:think_start]
                    + phase1_msg_content[think_end + len("</think>") :]
                )
                phase1_msg_content = phase1_msg_content.strip()
        if not keep_thinking:
            phase1_msg = phase1_msg_content

        # second round if prompt2 is provided
        phase2_msg = ""
        if prompt2:
            messages.append({"role": "assistant", "content": phase1_msg_content})
            messages.append({"role": "user", "content": prompt2})
            options["seed"] = seed + 1
            phase2_resp = client.chat(
                model=model2,
                messages=messages,
                options=options,
                keep_alive=f"{keep_alive}s",
                format=format,
            )
            logging.info(
                f"Round 2: prompt {phase2_resp['prompt_eval_count']} token - response {phase2_resp['eval_count']} tokens in {phase2_resp['total_duration'] / (10**9):.2f}s ({phase2_resp['eval_count'] / phase2_resp['eval_duration'] * (10**9):.2f} tokens/s)"
            )
            phase2_msg = phase2_resp["message"]["content"]
        phase2_msg_content = phase2_msg
        if not keep_thinking:
            think_start = phase2_msg_content.find("</think>")
            if think_start != -1:
                think_end = phase2_msg_content.find("</think>", think_start)
                if think_end != -1:
                    phase2_msg_content = (
                        phase2_msg_content[:think_start]
                        + phase2_msg_content[think_end + len("</think>") :]
                    )
                    phase2_msg_content = phase2_msg_content.strip()
            phase2_msg = phase2_msg_content

        # Wait for models to unload if keep_alive is 0
        if keep_alive == 0:
            wait_for_model_unload(client, model1)
            # If model2 is different from model1, wait for it too
            if model2 != model1:
                wait_for_model_unload(client, model2)

        return (phase1_msg, phase2_msg)


def _enable_systemone_images(client):
    """Patch only this client until the released SDK exposes System One images.

    Accepts already base64-encoded images from the node. Reuses SDK request
    validation, authentication, transport, errors, and response parsing. The
    private _request dependency is isolated here and tested against SDK 0.6.3.
    Native implementations with an images parameter are left untouched.
    """
    if "images" in inspect.signature(client.systemone).parameters:
        return

    def systemone(self, model, state, questions, keep_alive=None, images=None):
        payload = ollama.SystemOneRequest(
            model=model, state=state, questions=questions, keep_alive=keep_alive
        ).model_dump(exclude_none=True)
        if images:
            payload["images"] = images
        return self._request(
            ollama.SystemOneResponse, "POST", "/v1/systemone", json=payload
        )

    client.systemone = MethodType(systemone, client)


class OllamaDecision:
    """Expose System One decisions as primitive values for workflow switches."""

    DESCRIPTION = """Ask a local decision model using Ollama's System One API.
Requires Ollama >=0.35 and Python SDK >=0.6.3. Use a decision model such as
clef-flash:9b, nimble, or tev1; ordinary chat models cannot answer this API.

**choice:** criteria is a JSON object of 2–26 labels and descriptions.
Outputs the chosen label, its zero-based index (JSON insertion order), and its probability.
**noul:** yes/no question; criteria is ignored. Value is probability of true.
**score:** criteria is a JSON array of 2–10 descriptions, lowest to highest.
Value is an expected score in [0, number of levels - 1], not a probability.

pass is value >= cutoff. Outside choice mode, choice is empty and
index is -1. json includes all probabilities, confidence, and usage.
Confidence measures distribution concentration, not likelihood of correctness.
Connect pass to a lazy switch to select subsequent work. This node
does not skip branches itself. Optional images require a vision-capable decision
model (e.g. Clef Flash or pplx-decider). Images in a batch share one decision;
refer to them in order in the prompt. State text is still required.
Identical inputs can be cached by ComfyUI.
"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": ("STRING", {"multiline": True, "default": ""}),
                "prompt": (
                    "STRING",
                    {"multiline": True, "default": "Which processing path is needed?"},
                ),
                "mode": (["choice", "noul", "score"],),
                "criteria": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": '{"process": "Needs processing", "skip": "Already satisfactory"}',
                        "tooltip": "choice: JSON object; score: ordered JSON array; noul: ignored.",
                    },
                ),
                "url": ("STRING", {"default": "http://127.0.0.1:11434"}),
                "model": ((), {}),
                "cutoff": (
                    "FLOAT",
                    {"default": 0.5, "min": 0, "max": 9, "step": 0.01},
                ),
                "keep": (
                    "INT",
                    {
                        "default": 0,
                        "min": -1,
                        "max": 3600,
                        "tooltip": "Seconds to keep the Ollama model loaded; 0 unloads, -1 keeps it loaded.",
                    },
                ),
                "timeout": ("INT", {"default": 120, "min": 1, "max": 3600}),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Image or batch for a vision-capable decision model."},
                ),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "FLOAT", "BOOLEAN", "STRING")
    RETURN_NAMES = (
        "choice",
        "index",
        "value",
        "pass",
        "json",
    )
    FUNCTION = "ollama_decision"
    CATEGORY = "Yet Another LLM"

    @staticmethod
    def _number(value, maximum, label):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= maximum
        ):
            raise ValueError(
                f"{label} must be a finite number between 0 and {maximum}."
            )
        return float(value)

    def ollama_decision(
        self,
        state,
        prompt,
        mode,
        criteria,
        url,
        model,
        cutoff,
        keep,
        timeout,
        images=None,
    ):
        if not state.strip() or not prompt.strip():
            raise ValueError("State and prompt must not be empty.")
        if not model.strip() or not url.strip():
            raise ValueError("Model and URL must not be empty.")
        if mode not in ("choice", "noul", "score"):
            raise ValueError("Decision type must be choice, noul, or score.")

        question = {"type": mode, "instructions": prompt}
        maximum = 1
        if mode != "noul":
            # Duplicate labels would silently change the branch index.
            def unique_object(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError(f"Duplicate criterion label: {key}")
                    result[key] = value
                return result

            try:
                parsed = json.loads(criteria, object_pairs_hook=unique_object)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Criteria must be valid JSON: {exc.msg}") from exc
            if mode == "choice":
                if (
                    not isinstance(parsed, dict)
                    or not 2 <= len(parsed) <= 26
                    or any(
                        not key.strip()
                        or (value is not None and not isinstance(value, str))
                        for key, value in parsed.items()
                    )
                ):
                    raise ValueError(
                        "Choice criteria must be a JSON object with 2–26 nonempty "
                        "labels and string or null descriptions."
                    )
            else:
                if (
                    not isinstance(parsed, list)
                    or not 2 <= len(parsed) <= 10
                    or any(not isinstance(v, str) or not v.strip() for v in parsed)
                ):
                    raise ValueError(
                        "Score criteria must be a JSON array of 2–10 nonempty strings."
                    )
                maximum = len(parsed) - 1
            question["criteria"] = parsed

        cutoff = self._number(cutoff, maximum, "Cutoff")
        if not 1 <= timeout <= 3600 or not -1 <= keep <= 3600:
            raise ValueError("Timeout or keep is outside its supported range.")
        if not hasattr(ollama.Client, "systemone"):
            raise RuntimeError(
                "Ollama Decision requires ollama>=0.6.3; upgrade and restart ComfyUI."
            )
        images_b64 = None
        if images is not None:
            if (
                len(images.shape) != 4
                or any(size == 0 for size in images.shape)
                or images.shape[-1] not in (1, 3, 4)
            ):
                raise ValueError(
                    "Images must be a nonempty batch with 1, 3, or 4 channels."
                )
            images_b64 = []
            for image in images:
                pixels = image.detach().cpu().numpy()
                if not np.isfinite(pixels).all():
                    raise ValueError("Images must contain finite pixel values.")
                pixels = np.clip(pixels * 255.0, 0, 255).astype(np.uint8)
                if pixels.shape[-1] == 1:
                    pixels = pixels[..., 0]
                with BytesIO() as buffer:
                    Image.fromarray(pixels).save(buffer, format="PNG")
                    images_b64.append(
                        base64.b64encode(buffer.getvalue()).decode("ascii")
                    )
        with ollama.Client(host=url.strip(), timeout=timeout) as client:
            try:
                image_args = {}
                if images_b64:
                    _enable_systemone_images(client)
                    image_args["images"] = images_b64
                response = client.systemone(
                    model=model.strip(),
                    state=state,
                    questions={"decision": question},
                    keep_alive=f"{keep}s",
                    **image_args,
                )
            except ollama.ResponseError as exc:
                raise RuntimeError(
                    "Ollama decision request failed. Requires server >=0.35 and a "
                    f"downloaded decision-capable model. Server error: {exc}"
                ) from exc
            finally:
                if keep == 0:
                    wait_for_model_unload(client, model.strip())

        answer = response.answers.get("decision")
        if answer is None or answer.type != mode:
            raise ValueError("Ollama returned a missing or mismatched decision answer.")
        choice, index = "", -1
        if mode in ("choice", "score"):
            expected_keys = (
                set(parsed)
                if mode == "choice"
                else {str(i) for i in range(len(parsed))}
            )
            if set(answer.probabilities) != expected_keys:
                raise ValueError(
                    "Ollama returned probabilities for unexpected criteria."
                )
            for probability in answer.probabilities.values():
                self._number(probability, 1, "Probability")
            self._number(answer.confidence, 1, "Confidence")
        if mode == "choice":
            choice = answer.choice
            if choice not in parsed:
                raise ValueError(
                    "Ollama returned a choice outside the supplied criteria."
                )
            index = list(parsed).index(choice)
            value = answer.probabilities[choice]
        elif mode == "noul":
            value = answer.noul
        else:
            value = answer.score
        value = self._number(value, maximum, "Decision value")
        passed = value >= cutoff
        print(
            f"\033[32mOllama Decision ({mode}): model={model!r}, choice={choice!r}, "
            f"index={index}, value={value:.4f}, passed={passed}\033[0m",
            flush=True,
        )
        return choice, index, value, passed, response.model_dump_json()


NODE_CLASS_MAPPINGS = {
    "yaOllamaDecision": OllamaDecision,
    "yaOllamaGenerate": OllamaGenerate,
    "yaOllamaChat": OllamaChat,
    "yaOllamaChatDual": OllamaChatDual,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "yaOllamaDecision": "Ollama Decision",
    "yaOllamaGenerate": "Ollama Generate",
    "yaOllamaChat": "Ollama Chat",
    "yaOllamaChatDual": "Ollama Chat Dual Round",
}
