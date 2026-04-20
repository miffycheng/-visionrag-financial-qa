#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate RAG predictions: semantic score (0-5, by Long Answer) + page hits
- Input JSONL: ./runs/{task}/exp/{task}_{quarter}_exp_results.jsonl
- QA CSV:      ./data/question/{task}.csv   (需含 Question / Long Answer / page)
- Output CSV:  ./reports/{task}/{task}_{quarter}_exp_result.csv

變更重點 (v2):
1) 語意評分預設改以 Long Answer 欄位為主（仍可 --ans_col 覆寫）
2) Locate 題新增 LLM 抽頁評估：從 final_answer 文字抽出頁碼與 QA page 比對 → Locate_Hit (0/1)
3) 保留 JSONL page 與 QA 的 page 比對 → Page_Match_JSONL (0/1)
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
    raise RuntimeError("❌ 沒有讀到 OPENAI_API_KEY，請在 .env 設定或先 export。")

# ---------- OpenAI ----------
_client: Optional[OpenAI] = None
def get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client

def call_openai_sem_match(model: str, ref: str, pred: str) -> Tuple[int, str]:
    """
    回傳 (score_0to5, reason)
    嚴格比對數字/單位；允許描述性的方向一致（上升/下降）。
    """
    client = get_openai_client()
    system = (
        "你是一個嚴格的評分員，專門用來評估模型回答是否和標準答案等價。\n"
        "請只根據『標準答案』(reference answer) 和『模型預測答案』(predicted answer) 判斷語意是否相近。\n"
        "評分範圍為 1 到 5，必須輸出其中之一的整數：\n"
        "1 = 完全不相關，內容完全錯誤或沒有答案\n"
        "2 = 幾乎不相關，僅有少部分相符\n"
        "3 = 部分相關，大致方向正確（如趨勢/增減方向相同），但缺少細節或數值不精確\n"
        "4 = 內容基本等價，僅有小差異或表達方式不同\n"
        "5 = 完全相同，數值、單位、語意皆完全一致\n"
        "請務必以 JSON 格式輸出結果，且只能輸出 JSON，不要有多餘文字。\n"
        "範例輸出：{\"score\":3, \"reason\":\"趨勢相同但數字不同\"}\n"
    )
    user = (
        f"請評分以下答案的語意接近程度（0=完全不符，5=完全相同）：\n"
        f"標準答案：{ref}\n"
        f"模型預測答案：{pred}\n"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    txt = resp.choices[0].message.content
    try:
        obj = json.loads(txt)
        s = int(obj.get("score", 0))
        r = str(obj.get("reason", ""))
        s = max(0, min(5, s))  # clamp 0..5
        return s, r
    except Exception:
        return 0, f"parse_error: {(txt or '')[:300]}"

def call_openai_extract_pages(model: str, text: str) -> List[int]:
    """
    從 final_answer 文字中抽取『頁碼』整數清單。
    要求模型排除年份、金額、百分比等非頁碼數字。
    """
    client = get_openai_client()
    system = (
        "你是一個抽取器，負責從文字中找出『頁碼』。"
        "請只輸出與頁碼相關的整數清單（例如 3, 12, 15），"
        "忽略年份（如 2024）、金額、百分比、數值區間的單位等非頁碼數字。"
        "若沒有頁碼，請輸出空陣列。"
    )
    user = (
        "從以下文字中抽取所有頁碼（整數）。只回傳 JSON：{\"pages\":[...]}。\n"
        f"文字：{text}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    txt = resp.choices[0].message.content
    try:
        obj = json.loads(txt)
        pages = obj.get("pages", [])
        out: List[int] = []
        for p in pages:
            try:
                v = int(p)
                if v >= 1:  # 頁碼通常為正整數
                    out.append(v)
            except Exception:
                continue
        # 去重、排序
        return sorted(list(set(out)))
    except Exception:
        # 後備：正則抽取所有整數，但這可能包含非頁碼；仍回傳以免整段失敗
        fallback = [int(x) for x in re.findall(r"\b\d+\b", text or "") if int(x) >= 1]
        return sorted(list(set(fallback)))

# ---------- Utils: pages ----------
def parse_pages_field(val: Any) -> Set[int]:
    """
    支援 '4', '4,5', '4 5', '4-6', 'p4', 'Page 4-6', '[4]', '(p.4)'
    """
    if val is None:
        return set()
    s = str(val).strip()
    if not s:
        return set()
    s = s.replace("，", ",").replace("、", ",").replace("；", ",")
    pages: Set[int] = set()
    s = re.sub(r"[\[\]\(\)]", " ", s)
    for token in re.split(r"[,\s]+", s):
        token = token.strip()
        if not token:
            continue
        m = re.match(r"^[pP]?(?P<a>\d+)\-(?P<b>\d+)$", token)
        if m:
            a, b = int(m.group("a")), int(m.group("b"))
            lo, hi = (a, b) if a <= b else (b, a)
            pages.update(range(lo, hi+1))
            continue
        m2 = re.search(r"(\d+)", token)
        if m2:
            pages.add(int(m2.group(1)))
    return pages

LOCATE_Q_RE = re.compile(r"(哪一頁|第?\d+頁|頁碼|page\b|位於第|出現在.*哪一頁)", re.I)
def looks_like_locate(question: str, task: str) -> bool:
    return (str(task).lower() == "locate") or bool(LOCATE_Q_RE.search(question or ""))

def page_match(pred_pages: Set[int], ref_pages: Set[int]) -> int:
    if not pred_pages or not ref_pages:
        return 0
    return 1 if (pred_pages & ref_pages) else 0

# ---------- QA loader ----------
def _norm_col(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\ufeff", "")).strip().lower()

def detect_ans_col(columns: List[str]) -> Optional[str]:
    # v2: 以 Long Answer 為預設
    norm_map = {_norm_col(c): c for c in columns if isinstance(c, str)}
    for cand in ["long answer", "long_answer", "longanswer"]:
        if cand in norm_map:
            return norm_map[cand]
    # 後備：若沒有 Long Answer，就嘗試 Short Answer
    for cand in ["short answer", "short_answer", "shortanswer"]:
        if cand in norm_map:
            return norm_map[cand]
    return None

def detect_page_col(columns: List[str]) -> Optional[str]:
    norm_map = {_norm_col(c): c for c in columns if isinstance(c, str)}
    for cand in ["page", "pages"]:
        if cand in norm_map:
            return norm_map[cand]
    return None

def load_qa_map(qa_csv: Path, ans_col_override: Optional[str] = None, page_col_override: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    df = pd.read_csv(qa_csv, encoding="utf-8-sig")
    cols = list(df.columns)
    if "Question" not in cols:
        raise ValueError(f"{qa_csv} 必須包含欄位 'Question'，實際欄位：{cols}")

    df["Question_norm"] = df["Question"].astype(str).str.strip()

    ans_col = ans_col_override or detect_ans_col(cols)
    page_col = page_col_override or detect_page_col(cols)

    if not ans_col:
        raise ValueError(
            f"在 {qa_csv} 找不到答案欄位 'Long Answer'（可用 --ans_col 指定）。"
            f"\n實際欄位：{cols}"
        )
    if page_col is None:
        print(f"[QA] ⚠ 找不到 'page' 欄位，將僅做語意比對。實際欄位：{cols}")
    print(f"[QA] using answer column = {ans_col}, page column = {page_col}")

    qa_map: Dict[str, Dict[str, Any]] = {}
    for _, r in df.iterrows():
        key = str(r["Question_norm"])
        ref_answer = str(r[ans_col]).strip() if pd.notna(r.get(ans_col)) else "NA"
        ref_pages = parse_pages_field(r.get(page_col)) if page_col and (page_col in df.columns) else set()
        qa_map[key] = {"ref_answer": ref_answer, "ref_pages": ref_pages}
    return qa_map

# ---------- Evaluate one file ----------
def quarter_from_stem(stem: str) -> str:
    m = re.search(r"(\d{2}Q[1-4])", stem)
    return m.group(1) if m else "UNK"

def evaluate_file(jsonl_path: Path, qa_csv: Path, model: str, workers: int,
                  ans_col: Optional[str] = None, page_col: Optional[str] = None) -> pd.DataFrame:
    task = jsonl_path.parent.parent.name  # runs/{task}/exp/...
    qa_map = load_qa_map(qa_csv, ans_col_override=ans_col, page_col_override=page_col)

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

            # JSONL → 僅 answer_page 作為 page_match_jsonl 的依據
            pred_pages_jsonl: Set[int] = parse_pages_field(obj.get("answer_page"))

            # 1) 語意評分（Long Answer 為基準）
            fut_sem = ex.submit(call_openai_sem_match, model, ref_ans, pred_ans)

            # 2) 若為 Locate 題，另外請 LLM 從 final_answer 文字抽出「頁碼」
            fut_pages = None
            if looks_like_locate(q, task):
                fut_pages = ex.submit(call_openai_extract_pages, model, pred_ans)

            future2payload[fut_sem] = ("sem", q, ref_ans, ref_pages, pred_ans, pred_pages_jsonl, fut_pages)

        for fut in as_completed(list(future2payload.keys())):
            kind, q, ref_ans, ref_pages, pred_ans, pred_pages_jsonl, fut_pages = future2payload[fut]

            # 語意結果
            try:
                s, r = fut.result()  # 0..5
            except Exception as e:
                s, r = 0, f"err:{e}"

            # JSONL page vs QA page
            page_match_jsonl = page_match(pred_pages_jsonl, ref_pages)

            # LLM 解析 final_answer 文字的頁碼（僅 Locate 題）
            llm_pages_list: List[int] = []
            locate_hit = None  # 非 Locate 題維持 None
            if fut_pages is not None:
                try:
                    llm_pages_list = fut_pages.result() or []
                except Exception as e:
                    llm_pages_list = []
                locate_hit = page_match(set(llm_pages_list), ref_pages)  # 1/0

            rows.append({
                "Question": q,
                "Ref Answer": ref_ans,
                "Pred Answer": pred_ans,
                "Sem_Score": int(s),
                "Reason": r,
                "Ref Pages": sorted(list(ref_pages)),
                "Pred Pages (JSONL)": sorted(list(pred_pages_jsonl)),
                "Page_Match_JSONL": page_match_jsonl,   # ← 只用 JSONL 的 answer_page
                "LLM Pages (from text)": llm_pages_list, # ← 只針對 Locate 題
                "Locate_Hit": locate_hit,               # ← 1/0/None（非 Locate 題為 None）
            })

    return pd.DataFrame(rows)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Evaluate RAG predictions (semantic 0-5 by Long Answer + page hits)")
    ap.add_argument("--jsonl", required=True,
                    help="Path: ./runs/{task}/exp/{task}_{quarter}_exp_results.jsonl")
    ap.add_argument("--qa_root", default="./data/question", help="QA CSV root (./data/question/{task}.csv)")
    ap.add_argument("--report_dir", default="./reports", help="Output root (./reports/{task}/...)")
    ap.add_argument("--model", default="gpt-4o-mini", help="OpenAI model (for scoring & page extraction)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent API calls")
    ap.add_argument("--ans_col", default=None, help="Answer column in QA CSV (default: Long Answer)")
    ap.add_argument("--page_col", default=None, help="Page column in QA CSV (default: page/pages)")
    args = ap.parse_args()

    jp = Path(args.jsonl)
    if not jp.exists():
        raise FileNotFoundError(jp)

    task = jp.parent.parent.name   # runs/{task}/exp/...
    qa_csv = Path(args.qa_root) / f"{task}.csv"
    if not qa_csv.exists():
        raise FileNotFoundError(f"找不到 QA：{qa_csv}")

    quarter = quarter_from_stem(jp.stem)
    df = evaluate_file(jp, qa_csv, args.model, workers=args.workers,
                       ans_col=args.ans_col, page_col=args.page_col)

    out_dir = Path(args.report_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{task}_{quarter}_exp_result.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"✔ Wrote {out_csv}  (n={len(df)})")

if __name__ == "__main__":
    main()
