# Install and update llama.cpp

Ya LLM starts the upstream `llama-server` executable on a temporary localhost port. Install a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) for your OS and GPU. Keep the executable and its bundled libraries together. The node uses `YALLM_LLAMA_SERVER` if set, otherwise it looks for `llama-server` on `PATH`.

## Repeatable upgrade procedure

1. Pick a release that supports the GGUF architecture you want to use. Keep your current installation and unpack the new release in a separate versioned directory.
2. For CUDA, select a build supported by your NVIDIA driver. If the release offers a separate CUDA runtime archive, unpack its libraries beside the server. Check the downloaded archive against the SHA-256 shown on the official release asset page.
3. Run the candidate executable directly before changing which version ComfyUI launches.

   ```bash
   /path/to/new/llama-server --version
   /path/to/new/llama-server --list-devices
   ```

   A CUDA build should list your NVIDIA GPU. Start a test session with the candidate.

   ```bash
   YALLM_LLAMA_SERVER=/path/to/new/llama-server \
     uv run --no-project --python .venv/bin/python -- python main.py --port 8189
   ```

4. Run **Llamacpp Generate** with a known-good local GGUF, `n_gpu_layers=0`, and `unload_model=true`. Then try GPU offload and the new model. For a vision model, select its matching `mmproj` and test an image whose expected answer you know.
5. Point your usual ComfyUI launcher at the tested executable or update the `llama-server` link on `PATH`. Restart ComfyUI to pick up a launcher environment change. To roll back, restore the previous executable path.

The Linux CUDA build tested here was [b12774](https://github.com/ggml-org/llama.cpp/releases/tag/b12774), the commit shipped as [v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0). For that build, use the Ubuntu x64 CUDA 12.8 server and matching CUDA runtime archives on the b12774 release page.

Qwen4 GGUFs require a build that supports the `qwen4` tokenizer. Qwen4 text, vision, and GGUF LoRA loading were tested with [b13068](https://github.com/ggml-org/llama.cpp/releases/tag/b13068).

## Diagnose a failed run

ComfyUI reports the server's exit code and recent logs when startup or generation fails. If those logs report a GPU allocation failure, try fewer GPU layers or a smaller context. If a matching text model loads but vision fails, check that the projector belongs to the same model release and that the server version supports it.

Use [LLAMACPP_QUICKSTART.md](LLAMACPP_QUICKSTART.md) for model placement and node settings.
