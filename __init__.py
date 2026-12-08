from aiohttp import web
from server import PromptServer

from . import (
    llm_llamacpp,
    llm_llamacpp_decision,
    llm_llamacpp_dual,
    llm_ollama,
    llm_openai,
    segs_caption,
    text,
)

NODE_CLASS_MAPPINGS = {
    **llm_openai.NODE_CLASS_MAPPINGS,
    **llm_ollama.NODE_CLASS_MAPPINGS,
    **llm_llamacpp.NODE_CLASS_MAPPINGS,
    **llm_llamacpp_decision.NODE_CLASS_MAPPINGS,
    **llm_llamacpp_dual.NODE_CLASS_MAPPINGS,
    **text.NODE_CLASS_MAPPINGS,
    **segs_caption.NODE_CLASS_MAPPINGS,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **llm_openai.NODE_DISPLAY_NAME_MAPPINGS,
    **llm_ollama.NODE_DISPLAY_NAME_MAPPINGS,
    **llm_llamacpp.NODE_DISPLAY_NAME_MAPPINGS,
    **llm_llamacpp_decision.NODE_DISPLAY_NAME_MAPPINGS,
    **llm_llamacpp_dual.NODE_DISPLAY_NAME_MAPPINGS,
    **text.NODE_DISPLAY_NAME_MAPPINGS,
    **segs_caption.NODE_DISPLAY_NAME_MAPPINGS,
}

WEB_DIRECTORY = "./web"


@PromptServer.instance.routes.post("/yallm/get_llamacpp_models")
async def get_llamacpp_models(_request):
    return web.json_response(
        {
            "models": llm_llamacpp.get_gguf_models(),
            "projectors": llm_llamacpp.get_mmproj_models(),
            "loras": llm_llamacpp.get_lora_models(),
        }
    )


__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
