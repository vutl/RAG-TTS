import os
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from prettytable import PrettyTable
from tqdm import tqdm

# --- CẤU HÌNH ---
load_dotenv()
MODEL_PATH = Path(__file__).parent.parent / "models/vietnamese_embedding"
TEST_SET_PATH = Path(__file__).parent.parent / "data/test_KH_ung_cuu.json"
COLLECTION_NAME = "Kế hoạch ứng cứu"
QDRANT_URL = "http://localhost:6333"
K_VALUES = [3, 5, 10]

DEBUG_OUTPUT_DIR = Path(__file__).parent.parent / "debug_results"
DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_OUTPUT_FILE = DEBUG_OUTPUT_DIR / f"evaluation_details_{COLLECTION_NAME.replace(' ', '_')}.json"

# --- KHỞI TẠO CÁC THÀNH PHẦN ---
try:
    print("Đang tải model embedding...")
    model_embeddings = SentenceTransformer(str(MODEL_PATH))
    print("Tải model thành công.")
except Exception as e:
    print(f"Lỗi khi tải model embedding: {e}")
    exit()

try:
    print("Đang kết nối tới Qdrant...")
    client = QdrantClient(url=QDRANT_URL)
    client.get_collections()
    print("Kết nối Qdrant thành công.")
except Exception as e:
    print(f"Không thể kết nối tới Qdrant tại {QDRANT_URL}. Lỗi: {e}")
    exit()

# --- CÁC HÀM TÍNH TOÁN METRICS ---
def calculate_metrics(retrieved_ids: list, expected_id: str, k_values: list):
    """Tính toán các metrics cho một truy vấn duy nhất."""
    metrics = {}
    
    # Chuyển đổi tất cả ID sang dạng chuỗi (string) để đảm bảo so sánh nhất quán
    expected_id_str = str(expected_id)
    retrieved_ids_str = [str(rid) for rid in retrieved_ids]
    
    for k in k_values:
        top_k_ids = retrieved_ids_str[:k]
        
        is_hit = expected_id_str in top_k_ids

        hit_rate = 1.0 if is_hit else 0.0
        recall_at_k = hit_rate
        precision_at_k = 1.0 / k if is_hit else 0.0

        ndcg_at_k = 0.0
        if is_hit:
            # Dùng index trên danh sách chuỗi đã chuyển đổi
            position = top_k_ids.index(expected_id_str) + 1
            ndcg_at_k = 1.0 / np.log2(position + 1)

        metrics[k] = {
            'hit_rate': hit_rate,
            'recall': recall_at_k,
            'precision': precision_at_k,
            'ndcg': ndcg_at_k
        }
    return metrics

def perform_retrieval_with_payload(question: str, top_k: int):
    """Thực hiện truy vấn tìm kiếm và trả về danh sách các ID và payload."""
    query_embedding = model_embeddings.encode(question).tolist()
    search_results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding,
        limit=top_k,
        with_payload=True # Yêu cầu trả về cả payload
    )
    # Trả về một list các dictionary để dễ xem
    results = [
        {
            "id": point.id,
            "score": point.score,
            "title": point.payload.get("title", "N/A"),
            "content_snippet": point.payload.get("content", "")[:200] + "..." # Lấy 200 ký tự đầu
        } 
        for point in search_results
    ]
    retrieved_ids = [point.id for point in search_results]
    return retrieved_ids, results


# --- HÀM CHẠY ĐÁNH GIÁ CHÍNH ---
def evaluate():
    """Chạy toàn bộ quy trình đánh giá."""
    try:
        with open(TEST_SET_PATH, 'r', encoding='utf-8') as f:
            test_set = json.load(f)
        print(f"Đã tải thành công {len(test_set)} câu hỏi từ '{TEST_SET_PATH.name}'.")
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file test set tại '{TEST_SET_PATH}'.")
        return
    except json.JSONDecodeError:
        print(f"Lỗi: File test set '{TEST_SET_PATH.name}' không phải là file JSON hợp lệ.")
        return

    if not test_set:
        print("Test set rỗng. Dừng chương trình.")
        return

    total_metrics = {k: {name: 0.0 for name in ['hit_rate', 'recall', 'precision', 'ndcg']} for k in K_VALUES}
    
    debug_results = []

    max_k = max(K_VALUES)
    for item in tqdm(test_set, desc="Đang đánh giá retrieval"):
        question = item['question']
        expected_id = item['expected_chunk_id']
        
        retrieved_ids, retrieval_details = perform_retrieval_with_payload(question, top_k=max_k)

        query_metrics = calculate_metrics(retrieved_ids, expected_id, K_VALUES)
        
        for k in K_VALUES:
            for metric_name, value in query_metrics[k].items():
                total_metrics[k][metric_name] += value
        
        is_any_hit = any(metrics['hit_rate'] > 0 for metrics in query_metrics.values())
        debug_results.append({
            "question": question,
            "expected_id": expected_id,
            "is_hit_in_top_k": is_any_hit,
            "retrieved_results": retrieval_details,
            "metrics_per_k": query_metrics
        })

    print(f"\nĐang ghi kết quả chi tiết vào file: {DEBUG_OUTPUT_FILE}")
    with open(DEBUG_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(debug_results, f, ensure_ascii=False, indent=2)

    # Tính toán metric
    num_questions = len(test_set)
    avg_metrics = {k: {name: total / num_questions for name, total in metrics.items()}
                   for k, metrics in total_metrics.items()}

    table = PrettyTable()
    table.field_names = ["Metric", f"k={K_VALUES[0]}", f"k={K_VALUES[1]}", f"k={K_VALUES[2]}"]
    table.align["Metric"] = "l"

    for metric_name in ['hit_rate', 'recall', 'precision', 'ndcg']:
        row = [
            metric_name.replace('_', ' ').title(),
            f"{avg_metrics[K_VALUES[0]][metric_name]:.4f}",
            f"{avg_metrics[K_VALUES[1]][metric_name]:.4f}",
            f"{avg_metrics[K_VALUES[2]][metric_name]:.4f}"
        ]
        table.add_row(row)
    
    print("\n--- KẾT QUẢ ĐÁNH GIÁ RETRIEVAL ---")
    print(f"Collection: '{COLLECTION_NAME}'")
    print(f"Tổng số câu hỏi: {num_questions}")
    print(table)


if __name__ == "__main__":
    evaluate()