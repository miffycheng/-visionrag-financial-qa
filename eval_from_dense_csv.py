#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate RAG predictions (v2, single-output scheme)
- Input JSONL: ./runs/{task}/exp/{task}_{quarter}_exp_results.jsonl  或任意單檔
- QA CSV:      ./data/question/{task}.csv
- Output CSV:  ./reports/{task}/{task}_{quarter}_exp_result.csv

功能：
1) 用 Question 對齊 QA CSV 的標準答案/頁碼
2) OpenAI 併發語意評分：回傳 match(0/1)、score(0~1) 與理由
3) 另提供 1~5 分量表（Sem_Score_5 = round(score*5,2)）
4) Page_Match：任一預測頁碼 ∩ 參考頁碼 ≠ ∅ 視為命中
5) Locate 題（或看起來像問頁碼）會從 Pred Answer 抽數字當 pages

使用：
python3 eval_final_answers.py \
  --jsonl ./runs/Compare/exp/Compare_25Q1_exp_results.jsonl \
  --qa_root ./data/question \
  --report_dir ./reports \
  --model gpt-4o-mini \
  --workers 8
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# ---------- ENV ----------
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("❌ 沒讀到 OPENAI_API_KEY，請在 .env 設定或先 export。")

# ---------- OpenAI ----------
_client: Optional[OpenAI] = None
def get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client

SEM_SYSTEM_ZH = (
    "你是一個嚴格的評分員，專門判斷『模型預測答案』是否與『標準答案』等價。\n"
    "【規則】\n"
    "1. 數字與單位必須一致（若能確定為等價表達亦可，例如 100 億元 = NT$100bn）。\n"
    "2. 其中一個是 NA 而另一個不是 → 判定不相同。\n"
    "3. 僅描述趨勢/方向（如『上升 / 下降 / 較高』）且與標準答案一致 → 可視為相同。\n"
    "4. 只根據提供的兩段文字判斷，不使用外部知識。\n"
    "請輸出 JSON：{\"match\":0或1, \"score\":0~1之間, \"reason\":\"簡短原因\"}"
)

def call_openai_sem_match(model: str, ref: str, pred: str) -> Tuple[int, float, str]:
    """
    回傳 (match_0or1, score_0to1, reason)
    """
    client = get_openai_client()
    user = (
        "請判斷以下答案是否語意相同：\n"
        f"標準答案：{ref}\n"
        f"模型預測答案：{pred}\n"
        "若相同輸出 match=1，否則 match=0；score 反映語意相似程度（0=完全不符, 1=完全相同）。"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":SEM_SYSTEM_ZH},
                  {"role":"user","content":user}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    txt = resp.choices[0].message.content
    try:
        obj = json.loads(txt)
        m = 1 if int(obj.get("match", 0)) == 1 else 0
        s = float(obj.get("score", 0.0))
        r = str(obj.get("reason", ""))
        s = max(0.0, min(1.0, s))
        return m, s, r
    except Exception:
        return 0, 0.0, f"parse_error: {(txt or '')[:300]}"

# ---------- Utils: pages ----------
def parse_pages_field(val: Any) -> Set[int]:
    """
    支援 '4', '4,5', '4 5', '4-6', 'p4', 'Page 4-6' 等多種寫法
    """
    if val is None:
        return set()
    s = str(val).strip()
    if not s:
        return set()
    s = s.replace("，", ",").replace("、", ",").replace("；", ",")
    pages: Set[int] = set()
    for token in re.split(r"[,\s]+", s):
        token = token.strip()
        if not token:
            continue
        m = re.match(r"^[pP]?(?P<a>\d+)\-(?P<b>\d+)$", token)
        if m:
            a, b = int(m.group("a")), int(m.group("b"))
            if a <= b:
                pages.update(range(a, b+1))
            else:
                pages.update(range(b, a+1))
            continue
        m2 = re.search(r"(\d+)", token)
        if m2:
            pages.add(int(m2.group(1)))
    return pages

LOCATE_Q_RE = re.compile(r"(哪一頁|第?\d+頁|頁碼|page\b|位於第|出現在.*哪一頁)", re.I)
def looks_like_locate(question: str, task: str) -> bool:
    return (str(task).lower() == "locate") or bool(LOCATE_Q_RE.search(question or ""))

def numbers_in_text_set(s: str) -> Set[int]:
    return set(int(x) for x in re.findall(r"\d+", s or ""))

def page_match(pred_pages: Set[int], ref_pages: Set[int]) -> int:
    if not pred_pages or not ref_pages:
        return 0
    return 1 if (pred_pages & ref_pages) else 0

# ---------- QA loader ----------
def detect_ans_col(columns: List[str]) -> Optional[str]:
    candidates = [
        "Long Answer"
    ]
    low = [c.lower() for c in columns]
    for c in candidates:
        if c.lower() in low:
            return columns[low.index(c.lower())]
    # 容忍大小寫
    for name in columns:
        if name.lower().startswith("answer"):
            return name
    return None

def detect_page_col(columns: List[str]) -> Optional[str]:
    candidates = ["Page", "Pages", "Answer_Page", "Answer Pages", "answer_page", "page", "pages"]
    low = [c.lower() for c in columns]
    for c in candidates:
        if c.lower() in low:
            return columns[low.index(c.lower())]
    return None

def load_qa_map(qa_csv: Path) -> Dict[str, Dict[str, Any]]:
    df = pd.read_csv(qa_csv)
    if "Question" not in df.columns:
        raise ValueError(f"{qa_csv} 必須包含欄位 'Question'")
    df["Question_norm"] = df["Question"].astype(str).str.strip()

    ans_col = detect_ans_col(list(df.columns))
    page_col = detect_page_col(list(df.columns))

    qa_map: Dict[str, Dict[str, Any]] = {}
    for _, r in df.iterrows():
        key = str(r["Question_norm"])
        ref_answer = "NA"
        if ans_col and ans_col in r and pd.notna(r[ans_col]):
            ref_answer = str(r[ans_col]).strip()
        ref_pages = set()
        if page_col and page_col in r and pd.notna(r[page_col]):
            ref_pages = parse_pages_field(r[page_col])
        qa_map[key] = {"ref_answer": ref_answer, "ref_pages": ref_pages}
    return qa_map

# ---------- Helpers ----------
def quarter_from_stem(stem: str) -> str:
    m = re.search(r"(\d{2}Q[1-4])", stem)
    return m.group(1) if m else "UNK"

# ---------- Evaluate one file ----------
def evaluate_file(jsonl_path: Path, qa_csv: Path, model: str, workers: int) -> pd.DataFrame:
    # 從路徑抽 task：允許 runs/{task}/exp/xxx.jsonl 或任意單檔
    if jsonl_path.parent.name == "exp":
        task = jsonl_path.parent.parent.name
    else:
        # 後備：從檔名抓 Compare/Extract/Locate/Rank/Trend
        base = jsonl_path.stem.lower()
        for t in ["compare","extract","locate","rank","trend"]:
            if t in base:
                task = t.capitalize()
                break
        else:
            task = "Unknown"

    qa_map = load_qa_map(qa_csv)

    preds: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fr:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            try:
                preds.append(json.loads(line))
            except Exception:
                pass

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        future2payload = {}
        for obj in preds:
            q = (obj.get("question") or "").strip()
            gt = qa_map.get(q, {"ref_answer":"NA", "ref_pages": set()})
            ref_ans = gt["ref_answer"]
            ref_pages = gt["ref_pages"]

            pred_ans = (obj.get("final_answer") or "").strip()

            # 蒐集預測頁碼：answer_page / answer_pages / top1 evidence
            pred_pages: Set[int] = set()
            ap = obj.get("answer_page", None)
            if ap not in (None, ""):
                try:
                    pred_pages.add(int(ap))
                except Exception:
                    pass
            aps = obj.get("answer_pages", [])
            if isinstance(aps, list):
                for p in aps:
                    try:
                        pred_pages.add(int(p))
                    except Exception:
                        pass
            if not pred_pages:
                evs = obj.get("topk_evidence") or []
                if evs:
                    pgs = evs[0].get("pages") or []
                    for p in pgs:
                        try:
                            pred_pages.add(int(p))
                        except Exception:
                            pass

            # Locate 題從答案抽數字當 pages（例如回答「5」）
            q_task = obj.get("task", task)
            if looks_like_locate(q, q_task):
                pred_pages |= numbers_in_text_set(pred_ans)

            fut = ex.submit(call_openai_sem_match, model, ref_ans, pred_ans)
            future2payload[fut] = (q, ref_ans, sorted(list(ref_pages)), pred_ans, sorted(list(pred_pages)))

        for fut in as_completed(future2payload.keys()):
            q, ref_ans, ref_pages_list, pred_ans, pred_pages_list = future2payload[fut]
            try:
                m, s, r = fut.result()
            except Exception as e:
                m, s, r = 0, 0.0, f"err:{e}"
            pm = page_match(set(pred_pages_list), set(ref_pages_list))
            rows.append({
                "Question": q,
                "Ref Answer": ref_ans,
                "Pred Answer": pred_ans,
                "Sem_Match": int(m),
                "Sem_Score": float(s),
                "Sem_Score_5": round(float(s)*5.0, 2),
                "Reason": r,
                "Ref Pages": ref_pages_list,
                "Pred Pages": pred_pages_list,
                "Page_Match": pm,
            })

    return pd.DataFrame(rows)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Evaluate RAG predictions (semantic + page) — single output scheme")
    ap.add_argument("--jsonl", required=True,
                    help="Path to predictions JSONL, e.g. ./runs/{task}/exp/{task}_{quarter}_exp_results.jsonl")
    ap.add_argument("--qa_root", default="./data/question", help="Root of QA CSVs (./data/question/{task}.csv)")
    ap.add_argument("--report_dir", default="./reports", help="Output root (./reports/{task}/...)")
    ap.add_argument("--model", default="gpt-4o-mini", help="OpenAI model")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent API calls")
    args = ap.parse_args()

    jp = Path(args.jsonl)
    if not jp.exists():
        raise FileNotFoundError(jp)

    # 推斷 task 與 quarter
    if jp.parent.name == "exp":
        task = jp.parent.parent.name
    else:
        # 後備：從檔名抓
        task = "Unknown"
        base = jp.stem.lower()
        for t in ["compare","extract","locate","rank","trend"]:
            if t in base:
                task = t.capitalize(); break

    qa_csv = Path(args.qa_root) / f"{task}.csv"
    if not qa_csv.exists():
        raise FileNotFoundError(f"找不到 QA：{qa_csv}")

    quarter = quarter_from_stem(jp.stem)

    df = evaluate_file(jp, qa_csv, args.model, workers=args.workers)

    out_dir = Path(args.report_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{task}_{quarter}_exp_result.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"✔ Wrote {out_csv}  (n={len(df)})")

if __name__ == "__main__":
    main()
