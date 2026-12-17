import os
import json
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import ScoredPoint
from sentence_transformers import SentenceTransformer, CrossEncoder
from prettytable import PrettyTable
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.utils.RRF_retrieval import RRFRetriever
from app.utils.hybrid_retrieval import ScoreFusionRetriever

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# --- CẤU HÌNH ---
load_dotenv()
MODEL_PATH = Path(__file__).parent.parent / "models/vietnamese_embedding"
RERANKER_MODEL_NAME = "AITeamVN/Vietnamese_Reranker"
QDRANT_URL = "http://localhost:6333/"

K_VALUES_STANDARD = [3, 8, 10]
K_INPUTS_FOR_RERANK = [8, 10]
FINAL_K_AFTER_RERANK = 5
HYBRID_ALPHA = 0.5
K_INPUTS_FOR_RRF_PIPELINE = [8, 10]
K_INPUTS_FOR_SF_PIPELINE = [8, 10]

DEBUG_OUTPUT_DIR = Path(__file__).parent.parent / "debug_results"
DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- KHỞI TẠO MÔ HÌNH & CLIENT ---
print("Đang tải model embedding...")
model_embeddings = SentenceTransformer(str(MODEL_PATH))
print("Đang tải model Reranker...")
reranker_model = CrossEncoder(RERANKER_MODEL_NAME)
print("Đang kết nối tới Qdrant...")
client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
client.get_collections()
print("Khởi tạo thành công tất cả thành phần.\n")

# --- RETRIEVERS ---
hybrid_retriever = RRFRetriever(
    model_embeddings=model_embeddings,
    qdrant_client=client,
    index_dir="bm25_indexes",
    k=60
)
score_fusion_retriever = ScoreFusionRetriever(
    model_embeddings=model_embeddings,
    qdrant_client=client,
    bm25_alpha=HYBRID_ALPHA,
    index_dir="bm25_indexes"
)


def calculate_metrics_for_top_k(retrieved_ids: list, expected_id: str, k: int):
    """Tính các chỉ số đánh giá (Recall, Precision, NDCG, MRR) cho top-k."""
    expected_id_str = str(expected_id)
    top_k_ids = [str(rid) for rid in retrieved_ids[:k]]

    is_hit = expected_id_str in top_k_ids
    hit_rate = 1.0 if is_hit else 0.0
    recall_at_k = hit_rate
    precision_at_k = 1.0 / k if is_hit else 0.0

    ndcg_at_k, rr_at_k = 0.0, 0.0
    if is_hit:
        pos = top_k_ids.index(expected_id_str) + 1
        ndcg_at_k = 1.0 / np.log2(pos + 1)
        rr_at_k = 1.0 / pos

    return {'recall': recall_at_k, 'precision': precision_at_k, 'ndcg': ndcg_at_k, 'mrr': rr_at_k}


def rerank_results(question: str, search_points: list[ScoredPoint]):
    """Rerank kết quả truy vấn bằng CrossEncoder."""
    if not search_points: return []
    pairs = [[question, p.payload.get("content", "")] for p in search_points]
    scores = reranker_model.predict(pairs)
    results = []
    for p, s in zip(search_points, scores):
        results.append({
            "id": p.id,
            "initial_score": p.score,
            "rerank_score": float(s),
            "title": p.payload.get("title", "N/A"),
            "content_snippet": p.payload.get("content", "")[:100] + "..."
        })
    results.sort(key=lambda x: x["rerank_score"], reverse=True)
    return results


def rerank_results_from_hybrid_list(question: str, hybrid_points: list):
    """Rerank danh sách kết hợp từ RRF hoặc Score Fusion."""
    if not hybrid_points: return []
    pairs = [[question, p[1]['payload'].get("content", "")] for p in hybrid_points]
    scores = reranker_model.predict(pairs)
    results = []
    for p, s in zip(hybrid_points, scores):
        base_score = p[1].get('rrf_score', p[1].get('combined_score', 0))
        results.append({
            "id": p[0],
            "initial_hybrid_score": base_score,
            "rerank_score": float(s),
            "payload": p[1]['payload']
        })
    results.sort(key=lambda x: x["rerank_score"], reverse=True)
    return results


def evaluate(collection_name: str, test_set_path: Path):
    """Đánh giá toàn bộ pipeline retrieval + reranking cho 1 collection."""
    debug_output_file = DEBUG_OUTPUT_DIR / f"evaluation_{collection_name.replace(' ', '_')}.json"

    with open(test_set_path, 'r', encoding='utf-8') as f:
        test_set = json.load(f)
    if not test_set:
        print("⚠ Test set rỗng.")
        return

    metric_names = ['recall', 'precision', 'ndcg', 'mrr']
    total_metrics, total_times = {}, {}

    # Khởi tạo các nhóm metric
    for k in K_VALUES_STANDARD:
        for prefix in ['vec', 'rrf', 'sf']:
            total_metrics[f'{prefix}_k={k}'] = {m: 0.0 for m in metric_names}
    for prefix, ks in [('vec_rerank', K_INPUTS_FOR_RERANK),
                       ('rrf_rerank', K_INPUTS_FOR_RRF_PIPELINE),
                       ('sf_rerank', K_INPUTS_FOR_SF_PIPELINE)]:
        for k_in in ks:
            total_metrics[f'{prefix}_{k_in}_to_{FINAL_K_AFTER_RERANK}'] = {m: 0.0 for m in metric_names}

    for key in ['vec', 'rrf', 'sf']:
        total_times[key] = 0.0
    for prefix, ks in [('vec_rerank', K_INPUTS_FOR_RERANK),
                       ('rrf_rerank', K_INPUTS_FOR_RRF_PIPELINE),
                       ('sf_rerank', K_INPUTS_FOR_SF_PIPELINE)]:
        for k_in in ks:
            total_times[f'{prefix}_{k_in}'] = 0.0

    debug_results = []
    max_k = max(K_VALUES_STANDARD + K_INPUTS_FOR_RERANK)

    # --- VÒNG LẶP CHÍNH ---
    for item in tqdm(test_set, desc=f"Đánh giá '{collection_name}'"):
        q, expected_id = item['question'], item['expected_chunk_id']
        q_info = {"question": q, "expected_id": expected_id, "metrics": {}}

        # Vector search
        t0 = time.time()
        initial = client.query_points(collection_name=collection_name,
                                      query=model_embeddings.encode(q).tolist(),
                                      limit=max_k, with_payload=True)
        total_times['vec'] += time.time() - t0
        vec_ids = [p.id for p in initial.points]

        # RRF & Score Fusion retrieval
        t0 = time.time(); rrf_list = hybrid_retriever.retrieve_ranked_list(q, collection_name, top_k=max_k)
        total_times['rrf'] += time.time() - t0
        t0 = time.time(); sf_list = score_fusion_retriever.retrieve_ranked_list(q, collection_name, top_k=max_k)
        total_times['sf'] += time.time() - t0
        rrf_ids, sf_ids = [x[0] for x in rrf_list], [x[0] for x in sf_list]

        # --- Metrics cho Retrieval ---
        for k in K_VALUES_STANDARD:
            for prefix, ids in [('vec', vec_ids), ('rrf', rrf_ids), ('sf', sf_ids)]:
                key = f'{prefix}_k={k}'
                m = calculate_metrics_for_top_k(ids, expected_id, k)
                q_info["metrics"][key] = m
                for name, val in m.items(): total_metrics[key][name] += val

        # --- Pipelines có Rerank ---
        for k_in in K_INPUTS_FOR_RERANK:
            t0 = time.time()
            reranked = rerank_results(q, initial.points[:k_in])
            total_times[f'vec_rerank_{k_in}'] += time.time() - t0
            ids = [r['id'] for r in reranked]
            key = f'vec_rerank_{k_in}_to_{FINAL_K_AFTER_RERANK}'
            m = calculate_metrics_for_top_k(ids, expected_id, FINAL_K_AFTER_RERANK)
            q_info["metrics"][key] = m
            for n, v in m.items(): total_metrics[key][n] += v

        for k_in in K_INPUTS_FOR_RRF_PIPELINE:
            t0 = time.time()
            reranked = rerank_results_from_hybrid_list(q, rrf_list[:k_in])
            total_times[f'rrf_rerank_{k_in}'] += time.time() - t0
            ids = [r['id'] for r in reranked]
            key = f'rrf_rerank_{k_in}_to_{FINAL_K_AFTER_RERANK}'
            m = calculate_metrics_for_top_k(ids, expected_id, FINAL_K_AFTER_RERANK)
            q_info["metrics"][key] = m
            for n, v in m.items(): total_metrics[key][n] += v

        for k_in in K_INPUTS_FOR_SF_PIPELINE:
            t0 = time.time()
            reranked = rerank_results_from_hybrid_list(q, sf_list[:k_in])
            total_times[f'sf_rerank_{k_in}'] += time.time() - t0
            ids = [r['id'] for r in reranked]
            key = f'sf_rerank_{k_in}_to_{FINAL_K_AFTER_RERANK}'
            m = calculate_metrics_for_top_k(ids, expected_id, FINAL_K_AFTER_RERANK)
            q_info["metrics"][key] = m
            for n, v in m.items(): total_metrics[key][n] += v

        debug_results.append(q_info)

    # --- TỔNG HỢP & IN KẾT QUẢ ---
    with open(debug_output_file, 'w', encoding='utf-8') as f:
        json.dump(debug_results, f, ensure_ascii=False, indent=2)

    num_q = len(test_set)
    avg_metrics = {k: {m: v / num_q for m, v in d.items()} for k, d in total_metrics.items()}
    avg_times = {k: v / num_q for k, v in total_times.items()}

    # --- BẢNG 1: Retrieval ---
    table_retrieval = PrettyTable()
    table_retrieval.field_names = ["Metric",
                                   "Vector@3", "Vector@8", "Vector@10",
                                   "SF@3", "SF@8", "SF@10",
                                   "RRF@3", "RRF@8", "RRF@10"]
    for m in metric_names:
        row = [m.upper()]
        for prefix in ['vec', 'sf', 'rrf']:
            for k in K_VALUES_STANDARD:
                row.append(f"{avg_metrics[f'{prefix}_k={k}'][m]:.4f}")
        table_retrieval.add_row(row)
    table_retrieval.add_row(["Avg Time (s)",
                             *([f"{avg_times['vec']:.4f}"] * 3),
                             *([f"{avg_times['sf']:.4f}"] * 3),
                             *([f"{avg_times['rrf']:.4f}"] * 3)])
    print("\n--- KẾT QUẢ RETRIEVAL ---")
    print(table_retrieval)

    # --- BẢNG 2: Reranking Pipeline ---
    table_rerank = PrettyTable()
    pipelines = {
        "Vec→Rerank": ("vec_rerank", K_INPUTS_FOR_RERANK),
        f"SF(a={HYBRID_ALPHA})→Rerank": ("sf_rerank", K_INPUTS_FOR_SF_PIPELINE),
        "RRF→Rerank": ("rrf_rerank", K_INPUTS_FOR_RRF_PIPELINE),
    }
    field_names = ["Metric"]
    for name, (_, ks) in pipelines.items():
        for k_in in ks:
            field_names.append(f"{name} ({k_in}→{FINAL_K_AFTER_RERANK})")
    table_rerank.field_names = field_names

    for m in metric_names:
        row = [m.upper()]
        for _, (prefix, ks) in pipelines.items():
            for k_in in ks:
                row.append(f"{avg_metrics[f'{prefix}_{k_in}_to_{FINAL_K_AFTER_RERANK}'][m]:.4f}")
        table_rerank.add_row(row)

    time_row = ["Avg Time (s)"]
    for _, (prefix, ks) in pipelines.items():
        for k_in in ks:
            base = prefix.split('_')[0]
            total_time = avg_times.get(base, 0) + avg_times.get(f'{prefix}_{k_in}', 0)
            time_row.append(f"{total_time:.4f}")
    table_rerank.add_row(time_row)

    print("\n--- KẾT QUẢ PIPELINE RERANKING ---")
    print(table_rerank)


if __name__ == "__main__":
    evaluation_configs = [
        {"collection_name": "Kế hoạch ứng cứu",
         "test_set_path": Path(__file__).parent.parent / "data/test_KH_ung_cuu.json"},
        {"collection_name": "Đánh giá nguy cơ rủi ro về an toàn",
         "test_set_path": Path(__file__).parent.parent / "data/test_DG_nguy_co_rui_ro.json"}
    ]

    print("\n--- KHỞI TẠO BM25 INDEX ---")
    for cfg in evaluation_configs:
        print(f"→ {cfg['collection_name']}")
        hybrid_retriever.build_and_save_index(cfg["collection_name"], force_rebuild=False)
    print("-----------------------------------------------------\n")

    for cfg in evaluation_configs:
        print(f"\n===== ĐÁNH GIÁ: {cfg['collection_name']} =====")
        evaluate(cfg["collection_name"], cfg["test_set_path"])
        print(f"===== HOÀN THÀNH: {cfg['collection_name']} =====\n")
