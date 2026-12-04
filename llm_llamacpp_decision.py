import json

import numpy as np
from comfy_api.latest import io

from .decision import decision_question, decision_values
from .llm_llamacpp import (
    convert_image_to_data_url,
    get_gguf_models,
    get_mmproj_models,
    llamacpp_model,
    resolve_gguf,
)


class LlamacppDecision(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="yaLlamacppDecision",
            display_name="Llamacpp Decision",
            category="Yet Another LLM",
            description=(
                "Ask a local System One decision model, such as Clef Flash. "
                "Choice returns the selected label, its zero-based index and probability. "
                "Noul returns the probability of true. Score returns a value on the supplied scale. "
                "Connect pass to a switch to branch on value >= cutoff."
            ),
            inputs=[
                io.String.Input("state", multiline=True, default=""),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="Which processing path is needed?",
                ),
                io.Combo.Input("mode", options=["choice", "noul", "score"]),
                io.String.Input(
                    "criteria",
                    multiline=True,
                    default='{"process": "Needs processing", "skip": "Already satisfactory"}',
                    tooltip="Choice takes a JSON object. Score takes an ordered JSON array. Noul ignores criteria.",
                ),
                io.Combo.Input(
                    "model",
                    options=get_gguf_models(),
                    tooltip="Decision-capable GGUF from models/LLM",
                ),
                io.Float.Input("cutoff", default=0.5, min=0, max=9, step=0.01),
                io.Boolean.Input(
                    "unload_model",
                    default=True,
                    tooltip="Unload the model after the run to release VRAM.",
                ),
                io.Int.Input("timeout", default=120, min=1, max=3600),
                io.Int.Input("n_ctx", default=2048, min=1, max=262144),
                io.Int.Input(
                    "n_gpu_layers",
                    default=-1,
                    min=-1,
                    max=256,
                    tooltip="-1 offloads all layers to the GPU. 0 uses the CPU.",
                ),
                io.Image.Input(
                    "images",
                    optional=True,
                    tooltip="One image or a batch for a vision-capable decision model.",
                ),
                io.Combo.Input(
                    "projector",
                    options=get_mmproj_models(),
                    default="(none)",
                    optional=True,
                    tooltip="Matching mmproj GGUF for image input.",
                ),
            ],
            outputs=[
                io.String.Output("choice"),
                io.Int.Output("index"),
                io.Float.Output("value"),
                io.Boolean.Output("pass"),
                io.String.Output("json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        state,
        prompt,
        mode,
        criteria,
        model,
        cutoff,
        unload_model,
        timeout,
        n_ctx,
        n_gpu_layers,
        images=None,
        projector="(none)",
    ) -> io.NodeOutput:
        question, cutoff = decision_question(state, prompt, mode, criteria, cutoff)
        if not 1 <= timeout <= 3600:
            raise ValueError("Timeout is outside its supported range.")

        model_path = resolve_gguf(model)
        projector_path = (
            resolve_gguf(projector) if projector and projector != "(none)" else None
        )
        payload = {"state": state, "questions": {"decision": question}}
        if images is not None:
            if projector_path is None:
                raise ValueError("Select a matching mmproj GGUF to use images.")
            if (
                len(images.shape) != 4
                or any(size == 0 for size in images.shape)
                or images.shape[-1] not in (1, 3, 4)
            ):
                raise ValueError(
                    "Images must be a nonempty batch with 1, 3, or 4 channels."
                )
            pixels = images.detach().cpu().numpy()
            if not np.isfinite(pixels).all():
                raise ValueError("Images must contain finite pixel values.")
            if pixels.shape[-1] == 1:
                pixels = pixels[..., 0]
            payload["images"] = [convert_image_to_data_url(image) for image in pixels]

        with llamacpp_model(
            model_path, n_ctx, n_gpu_layers, projector_path, unload_model=unload_model
        ) as server:
            response = server.decision(payload, timeout)
            answers = response.get("answers")
            answer = answers.get("decision") if isinstance(answers, dict) else None
            choice, index, value, passed = decision_values(answer, question, cutoff)
        print(
            f"\033[32mLlamacpp Decision ({mode}): model={model!r}, choice={choice!r}, "
            f"index={index}, value={value:.4f}, passed={passed}\033[0m",
            flush=True,
        )
        return io.NodeOutput(
            choice, index, value, passed, json.dumps(response, ensure_ascii=False)
        )


NODE_CLASS_MAPPINGS = {"yaLlamacppDecision": LlamacppDecision}
NODE_DISPLAY_NAME_MAPPINGS = {"yaLlamacppDecision": "Llamacpp Decision"}
