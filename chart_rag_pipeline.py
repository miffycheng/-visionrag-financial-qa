#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chart RAG Pipeline — with Rocchio + MMR (interface preserved)
=============================================================
- Input stays the same: images indexed via VLM summary; query(question + optional --image summary)
- Retrieval: cosine dense retrieval with two upgrades
    1) Rocchio one-shot query refinement from first-stage candidates
    2) MMR diversification for the final top-k
- Output JSON unchanged (used by your CLI that expects the original schema)

This file keeps your Embedder / FileIndexStore / Qwen client usage intact.
"""

import os
import json
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
from collections import OrderedDict
import numpy as np
import pandas as pd

# -------------------- Optional FAISS acceleration ----------------------------
try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

# -------------------- Embedder ------------------------------------------------

class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as e:
                raise RuntimeError("請安裝 sentence-transformers：pip install sentence-transformers") from e

    def encode(self, texts: List[str]) -> np.ndarray:
        self._ensure_model()
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype(np.float32)

# -------------------- Data schema & store ------------------------------------

@dataclass
class MetaRow:
    id: int
    doc_id: str
    file_name: str
    file_path: str
    page_no: Optional[int]
    summary: str
    struct_json: str
    embed_text: str  # for debug/inspection

class FileIndexStore:
    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        self.meta_path = os.path.join(index_dir, "meta.parquet")
        self.emb_path = os.path.join(index_dir, "embeddings.npy")
        self.faiss_path = os.path.join(index_dir, "faiss.index")
        self._faiss_index = None

    def save(self, meta_rows: List[MetaRow], embeddings: np.ndarray):
        df = pd.DataFrame([asdict(m) for m in meta_rows])
        df.to_parquet(self.meta_path, index=False)
        np.save(self.emb_path, embeddings.astype(np.float32))
        if HAS_FAISS:
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)  # inner product (with normalized vectors ≈ cosine)
            index.add(embeddings.astype(np.float32))
            faiss.write_index(index, self.faiss_path)

    def load(self):
        if not os.path.exists(self.meta_path) or not os.path.exists(self.emb_path):
            raise FileNotFoundError("索引不存在，請先執行 index。")
        df = pd.read_parquet(self.meta_path)
        embs = np.load(self.emb_path)
        self._faiss_index = None
        if HAS_FAISS and os.path.exists(self.faiss_path):
            try:
                self._faiss_index = faiss.read_index(self.faiss_path)
            except Exception:
                self._faiss_index = None
        return df, embs

    def search(self, query_vec: np.ndarray, top_k: int = 5):
        """Cosine similarity search. Returns list of dicts including 'row_idx'."""
        df, embs = self.load()
        if self._faiss_index is not None:
            D, I = self._faiss_index.search(query_vec.astype(np.float32), top_k)
            scores = D[0].tolist()
            idxs = I[0].tolist()
        else:
            q = query_vec / (np.linalg.norm(query_vec, axis=1, keepdims=True) + 1e-12)
            M = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
            sims = (q @ M.T)[0]
            idxs = np.argsort(-sims)[:top_k].tolist()
            scores = [float(sims[i]) for i in idxs]

        rows = []
        for i, s in zip(idxs, scores):
            row = df.iloc[i].to_dict()
            row["score"] = float(s)
            row["row_idx"] = int(i)  # 供 Rocchio / MMR 取 embedding 用
            rows.append(row)
        return rows

# -------------------- Helpers -------------------------------------------------

def flatten_struct(struct: dict) -> str:
    if not struct:
        return ""
    parts = []
    for k, v in (struct or {}).items():
        if isinstance(v, (list, tuple)):
            parts.append(f"{k}: " + "；".join(map(str, v)))
        elif isinstance(v, dict):
            parts.append(f"{k}: " + "；".join(f"{kk}:{vv}" for kk, vv in v.items()))
        else:
            parts.append(f"{k}: {v}")
    return " | ".join(parts)

import re

def _guess_page_from_filename(filename: str) -> Optional[int]:
    m = re.search(r"[pP]age?[_\-]?(\d+)", filename)
    if m:
        return int(m.group(1))
    m = re.search(r"[pP](\d+)", filename)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d{1,3})", filename)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None

# -------------------- Pipeline ------------------------------------------------

class ChartRAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        vlm,
        store: FileIndexStore,
        # Retrieval tuning (defaults chosen to be conservative and stable)
        cand_k: int = 50,
        rocchio_m: int = 10,
        rocchio_alpha: float = 0.7,
        rocchio_beta: float = 0.3,
        mmr_lambda: float = 0.7,
    ):
        self.embedder = embedder
        self.vlm = vlm
        self.store = store
        self.cand_k = int(cand_k)
        self.rocchio_m = int(rocchio_m)
        self.rocchio_alpha = float(rocchio_alpha)
        self.rocchio_beta = float(rocchio_beta)
        self.mmr_lambda = float(mmr_lambda)

    # --------- Indexing ---------
    def index_images(self, image_dir: str, doc_id: str, vlm_mode: str = "summary") -> int:
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir)
                 if os.path.splitext(f.lower())[1] in exts]
        paths.sort()
        meta_rows: List[MetaRow] = []
        texts_for_embed: List[str] = []

        for idx, p in enumerate(paths):
            info = self.vlm.summarize_image(p, mode=vlm_mode)
            summary = info.get("summary", "") or os.path.basename(p)
            struct = info.get("struct", {}) or {}
            base = os.path.basename(p)
            page_no = _guess_page_from_filename(base)

            # embed_text 可視需求調整，這裡保留 summary + filename，避免引入規則偏置
            flat_struct = flatten_struct(struct)
            text_for_embed = f"[SUM] {summary} [STRUCT] {flat_struct} [FILE] {base}".strip()

            meta_rows.append(MetaRow(
                id=idx,
                doc_id=doc_id,
                file_name=base,
                file_path=os.path.abspath(p),
                page_no=page_no,
                summary=summary,
                struct_json=json.dumps(struct, ensure_ascii=False),
                embed_text=text_for_embed,
            ))
            texts_for_embed.append(text_for_embed)

        embeddings = self.embedder.encode(texts_for_embed)
        self.store.save(meta_rows, embeddings)
        return len(paths)

    # --------- Query (Rocchio + MMR) ---------
    def query(self, question: str, image_path: str, top_k: int = 5) -> Dict[str, Any]:
        # 0) query 圖片摘要（僅用於輸出與提示，不參與打分）
        try:
            q_info = self.vlm.summarize_image(image_path, mode="summary") if image_path else {"summary": ""}
            q_summary = q_info.get("summary", "") if isinstance(q_info, dict) else str(q_info)
        except Exception:
            q_summary = ""  

        # 1) 首輪：放大候選池的 dense 檢索
        q_vec = self.embedder.encode([question])
        cand_k = max(self.cand_k, top_k * 10)
        first_hits = self.store.search(q_vec, top_k=cand_k)

        # 2) Rocchio：用前 m 筆候選的質心微調查詢向量（仍是 cosine）
        df, embs = self.store.load()  # embs: [N, d]
        m = min(self.rocchio_m, len(first_hits))
        if m > 0:
            idxs = [h["row_idx"] for h in first_hits[:m]]
            centroid = embs[idxs].mean(axis=0, keepdims=True)
            # normalize before linear blend
            def _norm(x):
                return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
            q_refine = self.rocchio_alpha * _norm(q_vec) + self.rocchio_beta * _norm(centroid)
        else:
            q_refine = q_vec

        # 3) 第二輪檢索（用微調後的 query）
        second_hits = self.store.search(q_refine, top_k=cand_k)

        # 4) MMR 多樣化選最終 top_k
        if second_hits:
            sel_idx = [h["row_idx"] for h in second_hits]
            sel_embs = embs[sel_idx]
            sel_embs = sel_embs / (np.linalg.norm(sel_embs, axis=1, keepdims=True) + 1e-12)

            def mmr(hits, embs, k=5, lam=0.7):
                chosen, rest = [], list(range(len(hits)))
                rest.sort(key=lambda i: hits[i]["score"], reverse=True)
                if not rest:
                    return []
                chosen.append(rest.pop(0))
                while len(chosen) < min(k, len(hits)) and rest:
                    best_i, best_val = None, -1e12
                    for i in rest:
                        rel = float(hits[i]["score"])  # relevance by cosine
                        div = max(float(embs[i] @ embs[j]) for j in chosen)  # diversity via cosine
                        val = lam * rel - (1 - lam) * div
                        if val > best_val:
                            best_val, best_i = val, i
                    chosen.append(best_i)
                    rest.remove(best_i)
                return [hits[i] for i in chosen]

            hits = mmr(second_hits, sel_embs, k=top_k, lam=self.mmr_lambda)
        else:
            hits = []

        # 5) 組 evidence（仍沿用原 JSON schema）
        evidence = []
        for h in hits:
            ev = {
                "doc_id": h.get("doc_id"),
                "file_name": h.get("file_name"),
                "file_path": h.get("file_path"),
                "pages": [int(h.get("page_no"))] if pd.notna(h.get("page_no")) else [],
                "summary": h.get("summary", ""),
                "score": float(h.get("score", 0.0)),
            }
            evidence.append(ev)

        # 6) 丟給 VLM 產生最終答案（不做外力規則）
        top_imgs = [ev["file_path"] for ev in evidence[:2] if ev.get("file_path")]
        final = self.vlm.answer_with_context(
            question=question,
            task="",  # 固定空字串，表示不做外部任務判斷
            query_image_summary=q_summary,
            query_images=top_imgs,
            evidence=evidence,
        )

        answer_pages = []
        if evidence:
            pgs = evidence[0].get("pages") or []
            answer_pages = [int(p) for p in pgs if p is not None]

        # 最終輸出（固定 key 順序；答案與頁碼在外層）
        out = OrderedDict([
            ("question", question),
            ("final_answer", str(final).strip()),                 # 你的最終答案字串
            ("answer_page", (answer_pages[0] if answer_pages else None)),
            ("answer_pages", answer_pages),                       # 保留 list 版本，方便你之後用
            ("topk_evidence", evidence),                          # 整包證據放後面
        ])
        return out

    # def query(self, question: str, image_path: str, top_k: int = 5) -> Dict[str, Any]:
    #     # 0) query 圖片摘要（僅用於輸出與提示，不參與打分）
    #     try:
    #         q_info = self.vlm.summarize_image(image_path, mode="summary") if image_path else {"summary": ""}
    #         q_summary = q_info.get("summary", "") if isinstance(q_info, dict) else str(q_info)
    #     except Exception:
    #         q_summary = ""

    #     # 1) 單輪 dense 檢索
    #     q_vec = self.embedder.encode([question])
    #     # 直接用 top_k 取回（若你的 store.search 已內建依分數排序，這樣即可）
    #     dense_hits = self.store.search(q_vec, top_k=top_k) or []

    #     # 2) 組 evidence（沿用原 JSON schema）
    #     evidence = []
    #     for h in dense_hits:
    #         ev = {
    #             "doc_id": h.get("doc_id"),
    #             "file_name": h.get("file_name"),
    #             "file_path": h.get("file_path"),
    #             "pages": [int(h.get("page_no"))] if pd.notna(h.get("page_no")) else [],
    #             "summary": h.get("summary", ""),
    #             "score": float(h.get("score", 0.0)),
    #         }
    #         evidence.append(ev)

    #     # 3) 丟給 VLM 產生最終答案（不做外力規則）
    #     top_imgs = [ev["file_path"] for ev in evidence[:2] if ev.get("file_path")]
    #     final = self.vlm.answer_with_context(
    #         question=question,
    #         task="",  # 固定空字串，表示不做外部任務判斷
    #         query_image_summary=q_summary,
    #         query_images=top_imgs,
    #         evidence=evidence,
    #     )

    #     # 4) 取第一個 evidence 的頁碼作為 answer_page（與原行為一致）
    #     answer_pages = []
    #     if evidence:
    #         pgs = evidence[0].get("pages") or []
    #         answer_pages = [int(p) for p in pgs if p is not None]

    #     # 5) 最終輸出（固定 key 順序）
    #     out = OrderedDict([
    #         ("question", question),
    #         ("final_answer", str(final).strip()),
    #         ("answer_page", (answer_pages[0] if answer_pages else None)),
    #         ("answer_pages", answer_pages),
    #         ("topk_evidence", evidence),
    #     ])
    #     return out


# -------------------- CLI (unchanged behavior) -------------------------------

def main():
    parser = argparse.ArgumentParser(description="Chart RAG Pipeline (Rocchio+MMR, cosine-only)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # index
    p_idx = sub.add_parser("index")
    p_idx.add_argument("--image_dir", required=True)
    p_idx.add_argument("--out_dir", required=True)
    p_idx.add_argument("--doc_id", required=True)
    p_idx.add_argument("--embed_model", default="BAAI/bge-m3")
    p_idx.add_argument("--vlm_mode", default="summary")

    # query
    p_q = sub.add_parser("query")
    p_q.add_argument("--index_dir", required=True)
    p_q.add_argument("--query", required=True)
    p_q.add_argument("--image", required=True)
    p_q.add_argument("--embed_model", default="BAAI/bge-m3")
    p_q.add_argument("--top_k", type=int, default=5)
    # 在 p_q = sub.add_parser("query") 之後加：
    p_q.add_argument("--rocchio_alpha", type=float, default=0.7, help="Rocchio α (default 0.7)")
    p_q.add_argument("--rocchio_beta",  type=float, default=0.3, help="Rocchio β (default 0.3)")
    p_q.add_argument("--mmr_lambda",    type=float, default=0.7, help="MMR λ (default 0.7)")


    args = parser.parse_args()
    from qwen_vlm_client import QwenVLMClient

    if args.cmd == "index":
        embedder = Embedder(model_name=args.embed_model)
        vlm = QwenVLMClient()
        store = FileIndexStore(index_dir=args.out_dir)
        pipe = ChartRAGPipeline(embedder, vlm, store)
        n = pipe.index_images(args.image_dir, doc_id=args.doc_id, vlm_mode=args.vlm_mode)
        print(f"✅ Indexed {n} images -> {args.out_dir}")

    elif args.cmd == "query":
        embedder = Embedder(model_name=args.embed_model)
        vlm = QwenVLMClient()
        store = FileIndexStore(index_dir=args.index_dir)
        pipe = ChartRAGPipeline(
            embedder, vlm, store,
            cand_k=50,                 # 可以保持不變
            rocchio_m=10,              # 前 m 筆 candidate 用來做 Rocchio
            rocchio_alpha=args.rocchio_alpha,
            rocchio_beta=args.rocchio_beta,
            mmr_lambda=args.mmr_lambda,
        )
        out = pipe.query(question=args.query, image_path=args.image, top_k=args.top_k)
        print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
