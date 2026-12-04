from comfy_api.latest import io

from .llm_llamacpp import (
    get_gguf_models,
    llamacpp_model,
    resolve_gguf,
    strip_reasoning,
)

SAME_MODEL = "(same as model1)"


class LlamacppChatDual(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = get_gguf_models()
        return io.Schema(
            node_id="yaLlamacppChatDual",
            display_name="Llamacpp Chat Dual Round",
            category="Yet Another LLM",
            description="Run two rounds with local GGUF models. The second round receives the first answer.",
            inputs=[
                io.String.Input(
                    "system",
                    multiline=True,
                    default="You are an art expert, gracefully describing your knowledge in art domain.",
                ),
                io.String.Input("prompt1", multiline=True, default="What is Art?"),
                io.String.Input(
                    "prompt2",
                    multiline=True,
                    default="",
                    placeholder="Leave empty to skip round two.",
                ),
                io.Combo.Input("model1", options=models),
                io.Combo.Input(
                    "model2", options=[SAME_MODEL, *models], default=SAME_MODEL
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                ),
                io.Int.Input("top_k", default=40, min=0, max=100),
                io.Float.Input("top_p", default=0.9, min=0, max=1, step=0.05),
                io.Float.Input("temperature", default=0.8, min=0, max=2, step=0.05),
                io.Int.Input("num_ctx", default=2048, min=1, max=8192),
                io.Int.Input("num_predict", default=-1, min=-2, max=4096),
                io.Int.Input(
                    "n_gpu_layers",
                    default=-1,
                    min=-1,
                    max=256,
                    tooltip="-1 offloads all layers to the GPU. 0 uses the CPU.",
                ),
                io.Boolean.Input(
                    "unload_model",
                    default=True,
                    tooltip="Unload the model after the run to release VRAM.",
                ),
                io.Boolean.Input("keep_thinking", default=False),
                io.Combo.Input("format", options=["text", "json", ""], default="text"),
            ],
            outputs=[
                io.String.Output(display_name="response1"),
                io.String.Output(display_name="response2"),
            ],
        )

    @classmethod
    def execute(
        cls,
        system,
        prompt1,
        prompt2,
        model1,
        model2,
        seed,
        top_k,
        top_p,
        temperature,
        num_ctx,
        num_predict,
        n_gpu_layers,
        unload_model,
        keep_thinking,
        format,
    ):
        model_path = resolve_gguf(model1)
        second_path = (
            resolve_gguf(model2) if prompt2 and model2 != SAME_MODEL else model_path
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt1},
        ]
        options = {
            "top_k": top_k,
            "top_p": top_p,
            "keep_reason": keep_thinking,
            "format": format,
        }

        with llamacpp_model(
            model_path,
            num_ctx,
            n_gpu_layers,
            None,
            unload_model=unload_model or model_path != second_path,
        ) as server:
            response1 = server.generate(
                messages, num_predict, temperature, seed, **options
            )
            if not prompt2:
                return io.NodeOutput(response1, "")

            messages = [
                *messages,
                {"role": "assistant", "content": strip_reasoning(response1)},
                {"role": "user", "content": prompt2},
            ]
            if model_path == second_path:
                response2 = server.generate(
                    messages, num_predict, temperature, seed + 1, **options
                )
                return io.NodeOutput(response1, response2)

        with llamacpp_model(
            second_path, num_ctx, n_gpu_layers, None, unload_model=unload_model
        ) as server:
            response2 = server.generate(
                messages, num_predict, temperature, seed + 1, **options
            )
        return io.NodeOutput(response1, response2)


NODE_CLASS_MAPPINGS = {"yaLlamacppChatDual": LlamacppChatDual}
NODE_DISPLAY_NAME_MAPPINGS = {"yaLlamacppChatDual": "Llamacpp Chat Dual Round"}
