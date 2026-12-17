import pickle
from pathlib import Path

from pyvi import ViTokenizer
from rank_bm25 import BM25Okapi

from app.domain import ChunkType, RetrievedChunk


class ScoreFusionRetriever:
    """Kết hợp vector retrieval + BM25 bằng score fusion."""

    def __init__(self, model_embeddings, vector_service, bm25_alpha=0.5, index_dir="bm25_indexes"):
        self.model_embeddings = model_embeddings
        self.vector_service = vector_service
        self.bm25_alpha = bm25_alpha
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(exist_ok=True)
        self.bm25_indexes = {}

    def _get_index_path(self, collection_name: str) -> Path:
        return self.index_dir / f"{collection_name}_bm25.pkl"

    @staticmethod
    def _tokenize_vietnamese(text: str) -> list[str]:
        tokens = ViTokenizer.tokenize(text.lower().strip())
        return tokens.split()

    def _save_index(self, collection_name: str, bm25_data: dict) -> None:
        index_path = self._get_index_path(collection_name)
        with index_path.open("wb") as file_obj:
            pickle.dump(bm25_data, file_obj)

    def _load_index(self, collection_name: str) -> dict | None:
        index_path = self._get_index_path(collection_name)
        if not index_path.exists():
            return None
        with index_path.open("rb") as file_obj:
            return pickle.load(file_obj)

    def build_and_save_index(self, collection_name: str, force_rebuild: bool = False) -> None:
        if not force_rebuild:
            cached_index = self._load_index(collection_name)
            if cached_index:
                self.bm25_indexes[collection_name] = cached_index
                return

        chunks = self.vector_service.list_workspace_chunks(
            collection_name,
            chunk_types=[ChunkType.TEXT, ChunkType.TABLE, ChunkType.IMAGE],
            limit=10000,
        )
        if not chunks:
            return

        corpus = []
        metadata_list = []
        for chunk in chunks:
            full_text = f"{chunk.title} {chunk.content}".strip()
            corpus.append(self._tokenize_vietnamese(full_text))
            metadata_list.append(
                {
                    "point_id": chunk.point_id,
                    "title": chunk.title,
                    "content": chunk.content,
                    "chunk": chunk,
                }
            )

        bm25_data = {
            "bm25": BM25Okapi(corpus),
            "metadata": metadata_list,
            "corpus": corpus,
        }
        self.bm25_indexes[collection_name] = bm25_data
        self._save_index(collection_name, bm25_data)

    def _bm25_search(self, question: str, collection_name: str, top_k: int) -> dict:
        if collection_name not in self.bm25_indexes:
            cached_index = self._load_index(collection_name)
            if cached_index:
                self.bm25_indexes[collection_name] = cached_index
            else:
                return {}

        bm25_data = self.bm25_indexes[collection_name]
        bm25 = bm25_data["bm25"]
        metadata_list = bm25_data["metadata"]
        corpus = bm25_data["corpus"]
        tokens = self._tokenize_vietnamese(question)
        scores = bm25.get_scores(tokens)
        ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]

        bm25_results = {}
        for index in ranked_indexes:
            metadata = metadata_list[index]
            bm25_results[metadata["point_id"]] = {
                "score": float(scores[index]),
                "chunk": metadata["chunk"],
            }
        return bm25_results

    def _vector_search(
        self,
        question: str,
        collection_name: str,
        top_k: int,
        *,
        chunk_types: list[ChunkType] | None = None,
    ) -> dict:
        question_embedding = self.model_embeddings.encode(question).tolist()
        chunks = self.vector_service.query_workspace(
            workspace_collection=collection_name,
            query_vector=question_embedding,
            limit=top_k,
            chunk_types=chunk_types,
        )

        return {
            chunk.point_id: {
                "score": chunk.score,
                "chunk": chunk,
            }
            for chunk in chunks
        }

    @staticmethod
    def _normalize_scores(results_dict: dict) -> dict:
        if not results_dict:
            return {}

        scores = [item["score"] for item in results_dict.values()]
        max_score = max(scores) if scores else 1
        if max_score <= 0:
            return results_dict

        for item in results_dict.values():
            item["score"] = item["score"] / max_score
        return results_dict

    def _merge_results(self, vector_results: dict, bm25_results: dict, alpha: float) -> list:
        vector_results = self._normalize_scores(vector_results)
        bm25_results = self._normalize_scores(bm25_results)

        merged = {}
        for point_id in set(vector_results) | set(bm25_results):
            vector_score = vector_results.get(point_id, {}).get("score", 0.0)
            bm25_score = bm25_results.get(point_id, {}).get("score", 0.0)
            chunk = vector_results.get(point_id, bm25_results.get(point_id, {})).get("chunk")
            merged[point_id] = {
                "combined_score": alpha * vector_score + (1 - alpha) * bm25_score,
                "vector_score": vector_score,
                "bm25_score": bm25_score,
                "chunk": chunk,
            }

        return sorted(
            merged.items(),
            key=lambda item: item[1]["combined_score"],
            reverse=True,
        )

    def retrieve_ranked_list(self, question: str, collection_name: str, top_k: int = 10) -> list:
        vector_results = self._vector_search(question, collection_name, top_k=top_k * 2)
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        return self._merge_results(vector_results, bm25_results, self.bm25_alpha)[:top_k]

    def retrieve_relevant_chunks_text(self, question: str, collection_name: str, top_k: int = 5) -> str:
        vector_results = self._vector_search(
            question,
            collection_name,
            top_k=top_k * 2,
            chunk_types=[ChunkType.TEXT, ChunkType.TABLE],
        )
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        ranked_results = self._merge_results(vector_results, bm25_results, self.bm25_alpha)

        formatted_chunks = []
        for idx, (_, result) in enumerate(ranked_results[:top_k], start=1):
            chunk: RetrievedChunk = result["chunk"]
            chunk_text = f"""### CHUNK {idx}
**Tieu de:** {chunk.title if chunk.title else "Khong co tieu de"}
**Scores:** Vector={result["vector_score"]:.3f} | BM25={result["bm25_score"]:.3f} | Combined={result["combined_score"]:.3f}

**Noi dung:**
{chunk.content}
"""
            formatted_chunks.append(chunk_text)

        return "\n\n".join(formatted_chunks)

    def retrieve_relevant_chunks_image(self, question: str, collection_name: str, top_k: int = 3) -> str:
        vector_results = self._vector_search(
            question,
            collection_name,
            top_k=top_k * 2,
            chunk_types=[ChunkType.IMAGE],
        )
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        ranked_results = self._merge_results(vector_results, bm25_results, self.bm25_alpha)

        context = ""
        for point_id, result in ranked_results[:top_k]:
            chunk: RetrievedChunk = result["chunk"]
            base64_img = chunk.metadata.get("base64", "")
            if not base64_img:
                continue

            context += (
                f"[TIM THAY ANH - ID:{point_id}]\n"
                f"Nguon file: {chunk.source_file or 'Khong ro'}\n"
                f"Score: Vector={result['vector_score']:.3f} | BM25={result['bm25_score']:.3f}\n"
                f"{chunk.title}: {chunk.content or 'Khong co mo ta'}\n"
                f"[[FULL_BASE64_DATA|ID:{point_id}|{base64_img}]]\n\n"
            )

        return context
