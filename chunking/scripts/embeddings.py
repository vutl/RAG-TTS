import json
import logging
import warnings
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "Đánh giá rủi ro"
MODEL_PATH = "vietnamese_embedding"  
CHUNK_FILE = "ruiro.json"

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("EmbeddingUploader")


def main():

    model = SentenceTransformer(MODEL_PATH)
    if not Path(CHUNK_FILE).exists():
        raise FileNotFoundError(f"Không tìm thấy file {CHUNK_FILE}")

    logger.info(f"📂 Đang đọc file chunks: {CHUNK_FILE}")
    with open(CHUNK_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data.get("chunks", [])
    logger.info(f"🔹 Tổng số chunk đọc được: {len(chunks)}")

    texts, payloads = [], []
    for chunk in chunks:
        title = (chunk.get("title") or "").strip()
        content = chunk.get("content", "").strip()
        if not content:
            continue

        combined_text = f"{title}. {content}" if title else content
        texts.append(combined_text)
        payloads.append({
            "chunk_id": chunk.get("chunk_id"),
            "type": chunk.get("type"),          
            "title": chunk.get("title"),
            "content": chunk.get("content"),
            "metadata": chunk.get("metadata", {}),
            "source_file": chunk.get("metadata", {}).get("source_file"),
        })

    logger.info(f"🧾 Tổng số payload hợp lệ: {len(payloads)}")

    client = QdrantClient(url=QDRANT_URL,timeout=60, check_compatibility=False)

    # Kiểm tra nếu collection đã tồn tại
    if client.collection_exists(COLLECTION_NAME):
        logger.warning(f"⚠️ Collection '{COLLECTION_NAME}' đã tồn tại. Tiến hành xóa...")
        client.delete_collection(collection_name=COLLECTION_NAME)
        logger.info(f"🗑️ Đã xóa collection '{COLLECTION_NAME}'.")

    # Luôn tạo collection mới sau khi đã kiểm tra và xóa (nếu có)
    logger.info(f"🆕 Tạo collection mới: {COLLECTION_NAME}")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"size": 1024, "distance": "Cosine"},
    )
    logger.info(f"✅ Đã tạo thành công collection '{COLLECTION_NAME}'.")


    logger.info("⚙️ Đang tính toán embeddings và upsert theo batch...")
    batch_size = 8  # 🔽 nhỏ để tránh lỗi OOM

    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i + batch_size]
        batch_payloads = payloads[i:i + batch_size]

        embeddings = model.encode(
            batch_texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # 🔧 Chuyển numpy -> list(float)
        embeddings = [emb.tolist() if isinstance(emb, np.ndarray) else emb for emb in embeddings]

        points = [
            PointStruct(
                id=i + j,
                vector=embeddings[j],
                payload=batch_payloads[j]
            )
            for j in range(len(batch_texts))
        ]

        client.upsert(collection_name=COLLECTION_NAME, points=points)

    logger.info(f"✅ Hoàn tất insert {len(texts)} chunks vào collection '{COLLECTION_NAME}'.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"❌ Lỗi trong quá trình xử lý: {e}")
