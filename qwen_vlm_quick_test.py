#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qwen_vlm_quick_test.py
Quick smoke test for Qwen2.5-VL Instruct with text + (optional) image(s).

Usage examples:
1) Text + single image
   python3 qwen_vlm_quick_test.py \
     --image ./data/pdf_img/25Q1/page_25.png \
     --text "請讀取圖片中的主要數據與趨勢，簡短說明。"

2) Text only
   python3 qwen_vlm_quick_test.py \
     --text "用一句話介紹你自己。"

3) Multiple images
   python3 qwen_vlm_quick_test.py \
     --image ./data/pdf_img/25Q1/page_25.png ./data/pdf_img/25Q1/page_26.png \
     --text "根據這些圖片回答：1Q25 與 1Q24 的避險前經常性投資收益率差多少？"
"""

import argparse
import json
import os
from typing import List, Optional

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

def open_pil(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(description="Quick test for Qwen2.5-VL Instruct (text + image)")
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--image", nargs="*", default=[], help="Path(s) to image(s).")
    ap.add_argument("--text", required=True, help="User prompt")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--json_out", default="", help="Optional: save result to JSON file")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = "auto"
    if args.dtype.lower() == "bf16":
        torch_dtype = torch.bfloat16
    elif args.dtype.lower() == "fp16":
        torch_dtype = torch.float16

    print(f"[INFO] Loading model: {args.model_name} (device={device}, dtype={args.dtype})")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None
    )
    processor = AutoProcessor.from_pretrained(args.model_name)
    if device != "cuda":
        model.to(device)

    images: List[Image.Image] = []
    for p in (args.image or []):
        im = open_pil(p)
        if im is not None:
            images.append(im)
        else:
            print(f"[WARN] Cannot open image: {p}")

    if images:
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": args.text})
        messages = [{"role": "user", "content": content}]
    else:
        messages = [{"role": "user", "content": [{"type": "text", "text": args.text}]}]

    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], images=(images if images else None), return_tensors="pt").to(model.device)

    print("[INFO] Generating...")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=(args.temperature if args.do_sample else None),
        )

    gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    output_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    print("\n========== Qwen2.5-VL Output ==========")
    print(output_text)
    print("=======================================\n")

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        payload = {
            "model": args.model_name,
            "images": args.image,
            "text": args.text,
            "output": output_text,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved JSON → {args.json_out}")

if __name__ == "__main__":
    main()
