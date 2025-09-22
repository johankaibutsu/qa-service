import sqlite3
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import logging

# --- Configuration ---
DB_PATH = 'persisted_data/document_chunks.db'
FAISS_INDEX_PATH = 'persisted_data/faiss_index.bin'
DOC_MAPPING_PATH = 'persisted_data/document_mapping.json'
EMBEDDING_MODEL = 'sentence-transformers/paraphrase-MiniLM-L6-v2' 
RERANKER_CANDIDATE_COUNT = 30
ALPHA = 0.6

class QAService:
    def __init__(self):
        logging.info("Initializing Q&A Service...")
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        
        with open(DOC_MAPPING_PATH, 'r') as f:
            self.doc_mapping = {int(k): v for k, v in json.load(f).items()}
        
        self.id_to_faiss_mapping = {v: k for k, v in self.doc_mapping.items()}
        self.model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
        logging.info("Q&A Service initialized successfully.")

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        if not scores: return []
        min_score, max_score = min(scores), max(scores)
        if max_score == min_score: return [1.0] * len(scores)
        return [(score - min_score) / (max_score - min_score) for score in scores]

    def _get_chunk_by_id(self, chunk_id):
        cursor = self.conn.cursor()
        cursor.execute("SELECT text, source_title, source_url FROM chunks WHERE id = ?", (chunk_id,))
        row = cursor.fetchone()
        return {"text": row[0], "source_title": row[1], "source_url": row[2]} if row else None

    def baseline_search(self, query: str, k: int):
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(query_embedding.astype(np.float32), k)
        
        results = []
        for i in range(len(indices[0])):
            faiss_idx = indices[0][i]
            if faiss_idx == -1: continue
            chunk_id = self.doc_mapping.get(faiss_idx)
            if chunk_id:
                chunk_data = self._get_chunk_by_id(chunk_id)
                if chunk_data:
                    results.append({**chunk_data, "score": float(scores[0][i])})
        return results

    def reranked_search(self, query: str, k: int):
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        vec_scores, vec_indices = self.index.search(query_embedding.astype(np.float32), RERANKER_CANDIDATE_COUNT)

        vector_results = {self.doc_mapping[idx]: score for idx, score in zip(vec_indices[0], vec_scores[0]) if idx != -1}
        
        cursor = self.conn.cursor()
        
        sanitized_query = query.replace('"', '""')
        fts_query = f'"{sanitized_query}"'
        
        cursor.execute(
            "SELECT rowid as id, rank FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (fts_query, RERANKER_CANDIDATE_COUNT)
        )

        keyword_results = {row[0]: row[1] for row in cursor.fetchall()}

        combined_ids = set(vector_results.keys()).union(set(keyword_results.keys()))

        if not combined_ids:
            return []

        scored_candidates = []
        for chunk_id in combined_ids:
            vec_score = vector_results.get(chunk_id, 0.0)
            fts_rank = keyword_results.get(chunk_id, -1000)
            keyword_score = 1.0 / (1.0 - fts_rank)
            
            scored_candidates.append({
                "id": chunk_id, "vector_score": float(vec_score), "keyword_score": float(keyword_score)
            })

        vector_scores = [c['vector_score'] for c in scored_candidates]
        keyword_scores = [c['keyword_score'] for c in scored_candidates]
        
        norm_vector_scores = self._normalize_scores(vector_scores)
        norm_keyword_scores = self._normalize_scores(keyword_scores)
        
        for i, candidate in enumerate(scored_candidates):
            candidate['final_score'] = (ALPHA * norm_vector_scores[i] + (1 - ALPHA) * norm_keyword_scores[i])

        scored_candidates.sort(key=lambda x: x['final_score'], reverse=True)
        
        top_k_results = []
        for candidate in scored_candidates[:k]:
            chunk_data = self._get_chunk_by_id(candidate['id'])
            if chunk_data:
                top_k_results.append({**chunk_data, "score": candidate['final_score']})
                
        return top_k_results