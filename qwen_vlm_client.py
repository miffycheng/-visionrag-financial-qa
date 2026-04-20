#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen VLM Client（顯式可調整 Prompt 版）
- 介面與原先相容：summarize_image / answer_with_context / extract_field / *_batch
- 移除外力任務推斷；僅以傳入 task 字串顯示，實際遵循『只根據證據作答』原則
- Prompt 全部集中於檔頭，亦可從 init 傳入覆寫，或以環境變數覆寫：
  QWEN_SYS_PROMPT, QWEN_SUM_PROMPT, QWEN_STRUCT_PROMPT, QWEN_ANSWER_RULES
"""
from typing import Dict, Any, List, Optional, Tuple, Union, Sequence
from PIL import Image
import torch
import json
import re
import os

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# ---------------- Default Prompts (可於 __init__ 覆寫，或用環境變數覆寫) ----------------

SYS_PROMPT_DEFAULT = (
    os.getenv("QWEN_SYS_PROMPT")
    or
    "你是嚴謹的金融圖表助理。只能依據提供的『證據圖片與其摘要』回答；不得使用外部知識或主觀推測。能推導就不要 NA"
)

# 查詢圖片的摘要（非索引圖）
SUM_PROMPT_DEFAULT = (
    os.getenv("QWEN_SUM_PROMPT")
    or (
        "請用繁體中文摘要圖片內容，輸出 1–5 句，務必逐字包含："
        "① 圖中出現的指標名/術語（如 EPS、BVPS、FYP、續約率、資本適足率…），"
        "② 期間標籤（如 FY23、FY24、1Q25、9M24），"
        "③ 單位（如 %、NT$BN、元/股），"
        "④ 圖表配置與類型（如『2 個長條圖 + 1 表格』），"
        "⑤ 涉及的公司/部門名稱（如『國泰世華銀行』），"
        "⑥ 本頁目的或重點（如『解釋海外獲利下滑原因』），"
        "⑦ 若有小節標題/章節名稱，也請寫出。"
        "若為封面/目錄/議程頁，請明確標示『封面/目錄/議程』。"
        "避免捏造精確數字，可用相對趨勢描述（上升/下降/穩定）。"
    )
)


# 索引/檢索的可結構化資訊（單行 JSON）
STRUCT_PROMPT_DEFAULT = (
    os.getenv("QWEN_STRUCT_PROMPT")
    or (
        "請只回覆**單一行 JSON**，擷取可檢索欄位（無法判斷可留空）："
        "{\"title\":\"\",\"section\":\"\",\"purpose\":\"\","
        "\"keywords\":[\"EPS\",\"每股盈餘\",\"SME\",\"FYP\",\"續約率\",\"手續費淨收益\",\"外幣資產避險成本\",\"逾放比\"],"
        "\"period_tags\":[\"FY24\",\"FY23\",\"1Q25\",\"9M24\"],"
        "\"units\":[\"%\",\"NT$BN\",\"元/股\"],"
        "\"entities\":[\"國泰人壽\",\"國泰世華銀行\",\"國泰產險\"],"
        "\"chart_types\":[],"
        "\"is_noise\": false}"
    )
)


# 最終回答規則（會嵌入到 answer prompt 中）
ANSWER_RULES_DEFAULT = (
    os.getenv("QWEN_ANSWER_RULES")
    or (
        "【原則】僅依據提供的『證據圖片』與其摘要作答，不得使用外部知識。"
        "【答題優先序】務必嘗試回答：若能從任何證據取得明確數值→輸出數值(含單位)；"
        "若沒有明確數值但方向/結論可判斷→輸出最簡短的定性答案（如「上升」「下降」「較高」）。"
        "【取值規則】有多個數值時，優先選擇：①期間與問題最匹配者；②同指標最新期間；③同頁面標示為總結/重點者。"
        "【計算】只在兩個必要數值都明確可見時才計算：差值、比率、或百分點(pp)。"
        "【一致性】維持原圖單位與小數格式；若單位缺省但圖上明確顯示，補上單位。"
        "若看不到精確數字，請給出可判斷的方向性/相對大小結果（如『上升』『較高』），勿輕易回答 NA。"
    )
)


# ---------------- Helpers ----------------

def _safe_json_extract(text: str) -> Tuple[dict, str]:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.I).strip()
    raw = re.sub(r"```$", "", raw).strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    js = m.group(0) if m else raw
    try:
        return json.loads(js), raw
    except Exception:
        return {}, raw

def _open_pil(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None

# ---------------- Client ----------------

class QwenVLMClient:
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: Optional[str] = None,
        max_new_tokens: int = 300,
        do_sample: bool = False,
        temperature: float = 0.0,
        dtype: Optional[str] = "auto",
        # prompt overrides（可選）
        sys_prompt: Optional[str] = None,
        sum_prompt: Optional[str] = None,
        struct_prompt: Optional[str] = None,
        answer_rules: Optional[str] = None,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.dtype = dtype
        # prompts
        self.SYS_PROMPT = sys_prompt or SYS_PROMPT_DEFAULT
        self.SUM_PROMPT = sum_prompt or SUM_PROMPT_DEFAULT
        self.STRUCT_PROMPT = struct_prompt or STRUCT_PROMPT_DEFAULT
        self.ANSWER_RULES = answer_rules or ANSWER_RULES_DEFAULT
        self._load()

    def _load(self):
        torch_dtype = "auto"
        if isinstance(self.dtype, str) and self.dtype.lower() in ("bf16", "bfloat16"):
            torch_dtype = torch.bfloat16
        elif isinstance(self.dtype, str) and self.dtype.lower() in ("fp16", "float16"):
            torch_dtype = torch.float16

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch_dtype,
            device_map="auto" if self.device == "cuda" else None
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name_or_path)
        if self.device != "cuda":
            self.model.to(self.device)

    # -------- core generate (single) --------
    def _generate(
        self,
        text: str,
        image: Optional[Union[Image.Image, Sequence[Image.Image]]] = None,
        max_new_tokens: Optional[int] = None
    ) -> str:
        # 1) messages
        if image is not None:
            imgs = list(image) if isinstance(image, (list, tuple)) else [image]
            messages = [
                {"role": "user", "content": [
                    *([{ "type": "image", "image": im } for im in imgs]),
                    {"type": "text", "text": text}
                ]}
            ]
        else:
            messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]

        # 2) chat template
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 3) pack
        images_arg = None
        if image is not None:
            images_arg = list(image) if isinstance(image, (list, tuple)) else [image]

        inputs = self.processor(
            text=[chat_text],
            images=images_arg,
            return_tensors="pt"
        ).to(self.model.device)

        # 4) generate
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=self.do_sample,
                temperature=(self.temperature if self.do_sample else None),
            )

        # 5) strip prompt
        gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    # ---------------- 單筆 API ----------------

    def summarize_image(self, image_path: str, mode: str = "summary") -> Dict[str, Any]:
        img = _open_pil(image_path)
        if img is None:
            return {"summary": os.path.basename(image_path), "struct": {}}
        summary = self._generate(self.SUM_PROMPT, image=img, max_new_tokens=180)
        struct = {}
        if mode in ("struct", "both", "summary"):
            raw = self._generate(self.STRUCT_PROMPT, image=img, max_new_tokens=220).strip()
            data, raw_text = _safe_json_extract(raw)
            struct = data if data else {"raw": raw_text}
        return {"summary": summary, "struct": struct}

    def answer_with_context(
        self,
        question: str,
        task: Optional[str],
        query_image_summary: str,
        evidence: List[Dict[str, Any]],
        query_images: Optional[List[str]] = None,
    ) -> str:
        # 使用者提示
        ev_lines = []
        for i, ev in enumerate(evidence or [], 1):
            pg = ",".join([str(p) for p in (ev.get("pages") or [])]) if ev.get("pages") else ""
            ev_lines.append(f"[E{i}] ({ev.get('doc_id','')}) p{pg} :: {ev.get('summary','')}")

        q_sum_block = f"【查詢圖片摘要】{query_image_summary}\n\n" if (query_image_summary or "").strip() else ""

        user_prompt = (
            f"【任務類型】{task or 'Auto'}\n\n"
            f"【問題】{question}\n\n"
            + q_sum_block +
            "【使用說明】下方附上多張相關圖片，請**直接從圖片**讀取數值/百分比；"
            "若圖片已標示『年成長率/較去年同期變化』可直接引用；"
            "只有在圖片真的沒有資訊時才回答 NA。\n\n"
            f"【證據（依相似度排序）】\n" + "\n".join(ev_lines) + "\n\n"
            "請產出最終回答。若屬於 Locate/Extract 類型，請優先給出精確頁碼/數值。"
        )

        # ---- 收集要送進 VLM 的圖片 ----
        imgs: List[Image.Image] = []

        # 1) 先放 query_images（如果有）
        if query_images:
            for p in (query_images or [])[:2]:  # 最多取 2 張查詢側圖片
                if p and os.path.exists(p):
                    im = _open_pil(p)
                    if im is not None:
                        imgs.append(im)

        # 2) 再放 evidence 的前 1–3 張圖片
        for ev in (evidence or [])[:3]:
            p = (ev.get("file_path") or "").strip()
            if p and os.path.exists(p):
                im = _open_pil(p)
                if im is not None:
                    imgs.append(im)

        # --- 小函式 + NA fallback ---
        def _gen_once(images):
            return self._generate(
                text=f"{self.SYS_PROMPT}\n\n{user_prompt}",
                image=(images if images else None),
                max_new_tokens=self.max_new_tokens
            ).strip()

        def _is_bad(ans: str) -> bool:
            t = (ans or "").strip().lower()
            return t in ("", "na", "n/a", "none", "null")

        # 第一次
        ans = _gen_once(imgs)

        # Fallback 1：若 NA 且有 2+ 張圖，改用後兩張
        if _is_bad(ans) and len(imgs) >= 2:
            ans = _gen_once(imgs[1:3])

        # Fallback 2：若還是 NA，清空 evidence 文字，只用圖片
        if _is_bad(ans) and imgs:
            ev_lines = []
            user_prompt_no_ev = (
                f"【任務類型】{task or 'Auto'}\n\n"
                f"【問題】{question}\n\n"
                + q_sum_block +
                "【使用說明】這次只附圖片，不含文字證據，請直接以圖片為準。"
            )
            ans = self._generate(
                text=f"{self.SYS_PROMPT}\n\n{user_prompt_no_ev}",
                image=imgs,
                max_new_tokens=self.max_new_tokens
            ).strip()

        return ans


    def extract_field(self, image_path: str, key: str, unit: str = "", regex: str = "") -> dict:
        img = _open_pil(image_path)
        if img is None:
            return {"field": key, "value": "NA", "unit": unit or "", "raw": ""}
        prompt = (
            f"{self.SYS_PROMPT}\n\n"
            "請從圖片中擷取**指定欄位**的**單一數值**，並只輸出一行 JSON。\n"
            f"【指定欄位】{key}\n"
            + (f"【期望單位】{unit}\n" if unit else "")
            + (f"【格式約束】{regex}\n" if regex else "")
            + "只允許輸出：{\"field\":\"<欄位>\",\"value\":\"<值>\",\"unit\":\"<單位或空字串>\"}"
        )
        text = self._generate(prompt, image=img, max_new_tokens=140)
        data, raw = _safe_json_extract(text)
        out = {"field": key, "value": "NA", "unit": unit or "", "raw": raw}
        if data:
            out["field"] = str(data.get("field", key))
            out["value"] = str(data.get("value", "NA"))
            out["unit"]  = str(data.get("unit", unit or ""))
        else:
            if regex:
                mm = re.search(regex, raw)
                if mm:
                    out["value"] = mm.group(0)
        return out

    # ---------------- 批量（逐筆保守） ----------------

    def summarize_images_batch(self, image_paths: List[str], mode: str = "summary") -> List[Dict[str, Any]]:
        outs: List[Dict[str, Any]] = []
        for p in image_paths:
            outs.append(self.summarize_image(p, mode=mode))
        return outs

    def extract_field_batch(self, image_paths: List[str], key: str, unit: str = "", regex: str = "") -> List[dict]:
        outs: List[dict] = []
        for p in image_paths:
            outs.append(self.extract_field(p, key=key, unit=unit, regex=regex))
        return outs
