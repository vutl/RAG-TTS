import traceback
import logging
import openai
from app.core.config import settings

logger = logging.getLogger(__name__)


vllm_client = None
vllm_async_client = None


def get_vllm_client():
    global vllm_client
    if vllm_client is None:
        vllm_client = openai.OpenAI(
            base_url=settings.VLLM_API_URL,
            api_key=settings.VLLM_API_KEY,
        )
    return vllm_client


def get_vllm_async_client():
    global vllm_async_client
    if vllm_async_client is None:
        vllm_async_client = openai.AsyncOpenAI(
            base_url=settings.VLLM_API_URL,
            api_key=settings.VLLM_API_KEY,
        )
    return vllm_async_client


def generate_llm_response(prompt: str) -> str:
    """Sync LLM call — dùng cho CLI/scripts."""
    logger.info("--- Đang gọi vLLM (sync) ---")
    try:
        client = get_vllm_client()
        messages = [{"role": "user", "content": prompt}]
        response = client.chat.completions.create(
            model=settings.VLLM_MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=8192
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        traceback.print_exc()
        return "Xin lỗi, đã xảy ra lỗi trong quá trình tạo câu trả lời."


async def generate_llm_response_async(prompt: str, max_tokens: int = 8192) -> str:
    """Async LLM call — dùng trong FastAPI routes, không block event loop."""
    logger.info("--- Đang gọi vLLM (async) ---")
    try:
        client = get_vllm_async_client()
        messages = [{"role": "user", "content": prompt}]
        response = await client.chat.completions.create(
            model=settings.VLLM_MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        traceback.print_exc()
        return "Xin lỗi, đã xảy ra lỗi trong quá trình tạo câu trả lời."


LLM_ERROR_MESSAGE = "Xin lỗi, đã xảy ra lỗi trong quá trình tạo câu trả lời."


async def stream_llm_response_async(prompt: str):
    """Async LLM call that yields text deltas as the model generates them.

    Same request as generate_llm_response_async (temperature 0.1, max_tokens 8192), but with
    stream=True, so callers (the voice pipeline) can start speaking before the answer is complete.
    On failure before any text was produced it yields the same apology message as the
    non-streaming call; after partial output it stops (the partial answer stays).
    """
    logger.info("--- Đang gọi vLLM (async, stream) ---")
    produced = False
    try:
        client = get_vllm_async_client()
        stream = await client.chat.completions.create(
            model=settings.VLLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=8192,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if delta:
                produced = True
                yield delta
    except Exception:
        traceback.print_exc()
        if not produced:
            yield LLM_ERROR_MESSAGE
