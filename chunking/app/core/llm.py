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


async def generate_llm_response_async(prompt: str) -> str:
    """Async LLM call — dùng trong FastAPI routes, không block event loop."""
    logger.info("--- Đang gọi vLLM (async) ---")
    try:
        client = get_vllm_async_client()
        messages = [{"role": "user", "content": prompt}]
        response = await client.chat.completions.create(
            model=settings.VLLM_MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=8192
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        traceback.print_exc()
        return "Xin lỗi, đã xảy ra lỗi trong quá trình tạo câu trả lời."
