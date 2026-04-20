#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chart-RAG + Qwen CLI (with optional CSV export)
===============================================
- index: 建立索引
- query: 單題查詢（JSON 輸出 + 可選 CSV）
- batch_query: 批次查詢（JSONL 輸出 + 可選 CSV）
"""

import argparse
import json
import os
import re
from datetime import datetime
import pandas as pd

from chart_rag_pipeline import ChartRAGPipeline, Embedder, FileIndexStore
from qwen_vlm_client import QwenVLMClient


# ---------- CLI 主程式 ----------
def main():
    parser = argparse.ArgumentParser(description="Chart-RAG + Qwen CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # index
    p_idx = sub.add_parser("index", help="建立索引")
    p_idx.add_argument("--image_dir", required=True)
    p_idx.add_argument("--out_dir", required=True)
    p_idx.add_argument("--doc_id", required=True)
    p_idx.add_argument("--embed_model", default="BAAI/bge-m3")
    p_idx.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")

    # query
    p_q = sub.add_parser("query", help="單題查詢")
    p_q.add_argument("--index_dir", required=True)
    p_q.add_argument("--query", required=True)
    p_q.add_argument("--image", required=True, help="查詢圖片路徑")
    p_q.add_argument("--embed_model", default="BAAI/bge-m3")
    p_q.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p_q.add_argument("--top_k", type=int, default=5)
    # 可選：CSV 輸出
    p_q.add_argument("--out_csv", default=None, help="將本次查詢結果另存為 CSV")

    # batch_query
    p_bq = sub.add_parser("batch_query", help="批次查詢")
    p_bq.add_argument("--index_dir", required=True)
    p_bq.add_argument("--qa_file", required=True, help="CSV/Excel 檔，需含欄位 'Question'")
    p_bq.add_argument("--out", required=False, help="輸出 JSONL（預設 ./runs/<timestamp>.jsonl）")
    p_bq.add_argument("--limit", type=int, default=100)
    p_bq.add_argument("--top_k", type=int, default=5)
    p_bq.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p_bq.add_argument("--embed_model", default="BAAI/bge-m3")
    p_bq.add_argument("--append", action="store_true", help="追加模式（預設覆寫）")
    p_bq.add_argument("--pick", default="", help="選題：'11-15' 或 '3,7,9'（1-based）")
    p_bq.add_argument("--rocchio_alpha", type=float, default=0.7)
    p_bq.add_argument("--rocchio_beta",  type=float, default=0.3)
    p_bq.add_argument("--mmr_lambda",    type=float, default=0.7)

    # 可選：CSV 輸出
    p_bq.add_argument("--out_csv", default=None, help="將整批結果另存為 CSV")

    args = parser.parse_args()

    # ---------- index ----------
    if args.cmd == "index":
        embedder = Embedder(model_name=args.embed_model)
        vlm = QwenVLMClient(model_name_or_path=args.model_name)
        store = FileIndexStore(index_dir=args.out_dir)
        pipe = ChartRAGPipeline(embedder, vlm, store)
        n = pipe.index_images(args.image_dir, doc_id=args.doc_id, vlm_mode="summary")
        print(f"✅ 已索引 {n} 張圖片 → {args.out_dir}")
        return

    # ---------- query ----------
    if args.cmd == "query":
        embedder = Embedder(model_name=args.embed_model)
        vlm = QwenVLMClient(model_name_or_path=args.model_name)
        store = FileIndexStore(index_dir=args.index_dir)
        pipe = ChartRAGPipeline(embedder, vlm, store)

        out = pipe.query(question=args.query, image_path=args.image, top_k=args.top_k)
        print(json.dumps(out, ensure_ascii=False, indent=2))

        # 可選：將單題輸出寫入 CSV
        if args.out_csv:
            os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
            ev = (out["topk_evidence"][0] if out["topk_evidence"] else {})
            row = {
                "question": args.query,
                "final_answer": out.get("final_answer"),
                "query_image_summary": out.get("query_image_summary"),
                "top1_file": ev.get("file_name"),
                "top1_page": (ev.get("pages")[0] if ev.get("pages") else None),
                "num_evidence": len(out.get("topk_evidence", [])),
            }
            pd.DataFrame([row]).to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        return

    # ---------- batch_query ----------
    if args.cmd == "batch_query":
        os.makedirs("./runs", exist_ok=True)
        out_path = args.out or f"./runs/{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

        # 讀題庫
        if args.qa_file.lower().endswith(".xlsx"):
            try:
                df = pd.read_excel(args.qa_file)
            except Exception as e:
                raise RuntimeError("讀 Excel 需要 openpyxl：pip install openpyxl") from e
        else:
            df = pd.read_csv(args.qa_file)

        if "Question" not in df.columns:
            raise ValueError("檔案需包含欄位 'Question'")

        df["Question"] = df["Question"].astype(str).str.strip()
        df = df.drop_duplicates(subset=["Question"]).reset_index(drop=True)

        # ▶ pick：'11-15' 或 '3,7,9'（1-based）
        if getattr(args, "pick", None):
            pick_spec = args.pick.strip()
            if pick_spec:
                if "-" in pick_spec:
                    a, b = pick_spec.split("-", 1)
                    a, b = int(a), int(b)
                    # 轉 0-based，包含 b
                    idxs = list(range(max(1, a) - 1, min(b, len(df))))
                else:
                    idxs = [int(x) - 1 for x in re.split(r"[,\s]+", pick_spec) if x]
                    idxs = [i for i in idxs if 0 <= i < len(df)]
                if idxs:
                    df = df.iloc[idxs].reset_index(drop=True)
                else:
                    print(f"[warn] --pick '{args.pick}' 無有效範圍，將使用全部題目。")

        # limit
        if args.limit > 0:
            df = df.head(args.limit).reset_index(drop=True)
        
        embedder = Embedder(model_name=args.embed_model)
        vlm = QwenVLMClient(model_name_or_path=args.model_name)
        store = FileIndexStore(index_dir=args.index_dir)
        pipe = ChartRAGPipeline(
            embedder, vlm, store,
            cand_k=getattr(args, "cand_k", 50),
            rocchio_m=10,  # 或者讓它也變成 argparse 參數
            rocchio_alpha=args.rocchio_alpha,
            rocchio_beta=args.rocchio_beta,
            mmr_lambda=args.mmr_lambda,
        )

        csv_rows = []
        mode = "a" if args.append else "w"
        cnt = 0
        with open(out_path, mode, encoding="utf-8") as fout:
            for i, (_, row) in enumerate(df.iterrows(), start=1):
                q = str(row["Question"]).strip()
                if not q:
                    continue
                qid = str(row.get("qid", f"q{i:04d}"))

                out_obj = pipe.query(
                    question=q,
                    image_path=row.get("image", args.image if hasattr(args, "image") else None),
                    top_k=args.top_k
                )
                out_obj["qid"] = qid
                fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                cnt += 1

                ev = (out_obj["topk_evidence"][0] if out_obj["topk_evidence"] else {})
                csv_rows.append({
                    "qid": qid,
                    "question": q,
                    "final_answer": out_obj.get("final_answer"),
                    "query_image_summary": out_obj.get("query_image_summary"),
                    "top1_file": ev.get("file_name"),
                    "top1_page": (ev.get("pages")[0] if ev.get("pages") else None),
                    "num_evidence": len(out_obj.get("topk_evidence", [])),
                })

        print(f"✅ 批次完成：{cnt} 題 → {out_path}")

        if args.out_csv and csv_rows:
            os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
            pd.DataFrame(csv_rows).to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        return



if __name__ == "__main__":
    main()
