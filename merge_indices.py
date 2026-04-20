#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, argparse, warnings
import numpy as np
import pandas as pd

try:
    import faiss
except Exception:
    faiss = None

REQ_COLS = ["id", "doc_id", "file_name", "file_path", "page_no", "summary", "struct_json"]

def load_one_index(idx_dir: str, allow_missing_meta: bool):
    """Load one index dir: embeddings.npy (+ optional meta.parquet)."""
    emb_path = os.path.join(idx_dir, "embeddings.npy")
    meta_path = os.path.join(idx_dir, "meta.parquet")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"[{idx_dir}] missing embeddings.npy")

    E = np.load(emb_path)
    N, D = E.shape
    base = os.path.basename(os.path.normpath(idx_dir))

    if os.path.exists(meta_path):
        M = pd.read_parquet(meta_path)
        if len(M) != N:
            warnings.warn(f"[{idx_dir}] meta rows({len(M)}) != embeddings({N}); will align to min length.")
            k = min(len(M), N)
            M = M.iloc[:k].reset_index(drop=True)
            E = E[:k]
    else:
        if not allow_missing_meta:
            raise FileNotFoundError(f"[{idx_dir}] missing meta.parquet (pass --allow_missing_meta to synthesize minimal meta).")
        # 合成最小 meta（無法還原 file_path 等；以 idx_dir 當 doc_id）
        M = pd.DataFrame({
            "id": range(N),
            "doc_id": [base] * N,
            "file_name": [None] * N,
            "file_path": [None] * N,
            "page_no": [None] * N,
            "summary": [None] * N,
            "struct_json": [None] * N,
        })

    # 確保缺欄位也補齊
    for c in REQ_COLS:
        if c not in M.columns:
            M[c] = None

    # 標記來源資料夾
    M["source_dir"] = base
    return M, E.astype("float32"), D

def main():
    ap = argparse.ArgumentParser(description="Merge multiple RAG indices into one.")
    ap.add_argument("--out_dir", required=True, help="Output merged index dir")
    ap.add_argument("--index_dirs", nargs="+", help="Input index dirs (optional flag)")
    ap.add_argument("index_dirs_positional", nargs="*", help="Input index dirs (positional)")
    ap.add_argument("--allow_missing_meta", action="store_true",
                    help="If set, synthesize minimal meta when meta.parquet is missing.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite out_dir if exists.")
    ap.add_argument("--no_faiss", action="store_true", help="Do not build faiss.index even if faiss is available.")
    args = ap.parse_args()

    index_dirs = args.index_dirs or args.index_dirs_positional
    if not index_dirs:
        ap.error("Provide index dirs (either --index_dirs ... or positional).")

    if os.path.exists(args.out_dir):
        if not args.overwrite:
            print(f"[!] out_dir exists: {args.out_dir}  (use --overwrite to proceed)")
            return
    os.makedirs(args.out_dir, exist_ok=True)

    metas, embs = [], []
    dims = set()
    total = 0
    for d in index_dirs:
        M, E, D = load_one_index(d, allow_missing_meta=args.allow_missing_meta)
        metas.append(M)
        embs.append(E)
        dims.add(int(D))
        total += len(M)
        print(f"✔ Loaded {d}: rows={len(M)}, dim={D}")

    if len(dims) != 1:
        raise ValueError(f"Embedding dims mismatch across indices: {sorted(dims)}")

    # 串接
    M_merged = pd.concat(metas, ignore_index=True)

    # 重新編號 id（避免不同庫的 id 碰撞）
    M_merged["id"] = range(len(M_merged))

    E_merged = np.vstack(embs).astype("float32")
    assert len(M_merged) == len(E_merged), "meta & embeddings length mismatch after merge."

    # 輸出
    meta_out = os.path.join(args.out_dir, "meta.parquet")
    emb_out = os.path.join(args.out_dir, "embeddings.npy")
    M_merged.to_parquet(meta_out, index=False)
    np.save(emb_out, E_merged)

    # 建 FAISS
    if (not args.no_faiss) and (faiss is not None):
        idx = faiss.IndexFlatIP(E_merged.shape[1])
        idx.add(E_merged)
        faiss_path = os.path.join(args.out_dir, "faiss.index")
        faiss.write_index(idx, faiss_path)
        print(f"✔ Built FAISS: {faiss_path}")
    else:
        print("ℹ Skip FAISS build (either --no_faiss set or faiss not available).")

    # metadata
    with open(os.path.join(args.out_dir, "index_meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dim": int(E_merged.shape[1]),
            "parts": index_dirs,
            "rows": int(E_merged.shape[0])
        }, f, ensure_ascii=False, indent=2)

    print(f"✅ merged {len(index_dirs)} indices -> {args.out_dir}, shape={E_merged.shape}")

if __name__ == "__main__":
    main()
