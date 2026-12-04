# Local llama.cpp quick start

1. [Install llama-server](LLAMACPP_INSTALL.md) and make it available to ComfyUI.
2. Put your local GGUF files in `ComfyUI/models/LLM/`. For vision, also put the model's matching `mmproj*.gguf` in that folder.
3. Add **Yet Another LLM → Llamacpp Generate**, select the model, enter a prompt, and queue the workflow. For images, connect the `images` input and select the matching `projector`.
4. Use `n_gpu_layers=0` for CPU inference. Use `-1` for full GPU offload, or a positive layer count to fit within available VRAM.

## Nodes

| Node | Controls and outputs |
| --- | --- |
| **Llamacpp Generate** | One text response, optional images, thinking mode and retention, and text or JSON output. |
| **Llamacpp Decision** | Uses a System One GGUF such as Clef Flash. Select `choice`, `noul`, or `score`, enter a cutoff, and optionally connect images. Outputs `choice`, `index`, `value`, `pass`, and `json`. |
| **Llamacpp Chat Dual Round** | Two model selectors and two responses. Round two receives the first answer. Leave `prompt2` empty to run one round. Includes `top_k`, `top_p`, reasoning retention, and text or JSON output. |
| **Llamacpp SEGS Captioner** | Converts segments to wildcard captions. Requires a projector and supports thinking and reasoning retention. |
| **Llamacpp SEGS Captioner V2** | Uses the same captioning controls and returns a list. |

Click **Refresh models** after adding a GGUF or projector. The available thinking levels depend on the model's chat template.

On Generate and the SEGS captioners, `draft_tokens` enables speculative decoding with a built-in multi-token prediction (MTP) head. Use `0` for ordinary GGUFs. For Huihui Qwen3.8 27B, `4` matches the corresponding Ollama preset and uses additional VRAM.

## VRAM

- Leave `unload_model` enabled to release VRAM before the node returns. Turn it off to retain the model for reuse until a model switch or ComfyUI exit.
- Older timed retention settings load with `unload_model` enabled. An old indefinite retention setting loads with the checkbox disabled.
- A switch of model, projector, context size, GPU layer count, or draft token count releases the previous worker before loading its replacement. Dual Round follows the same rule between rounds.
