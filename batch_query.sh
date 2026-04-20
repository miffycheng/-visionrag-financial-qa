# #!/usr/bin/env bash
# set -euo pipefail

# # === 你可以改的參數 ===
# INDEX_BASE="./index"              # 索引根目錄
# INDEX_SUFFIX="_exp"               # 索引目錄後綴，例如 25Q1_exp
# QA_ROOT="./data/question"         # 題庫 CSV 根目錄：{QA_ROOT}/{Category}.csv
# RUN_ROOT="./runs"                 # 輸出根目錄（會依 Category 分子資料夾）
# TOP_K=5                           # 這次你要 top_k=1
# CUDA_DEVICES="0"                  # 若有多張 GPU，可指定；沒有就留空 ""
# # =======================

# # PDF 與題型
# PDFS=(25Q1 24Q4 24Q3 24Q2 24Q1)
# CATS=(Compare Extract Locate Rank Trend)

# # (PDF_Category) -> pick 範圍 對照表（照你給的表）
# declare -A PICK
# PICK[24Q1_Locate]="51-62"
# PICK[24Q1_Compare]="49-60"
# PICK[24Q1_Extract]="72-86"
# PICK[24Q1_Rank]="67-79"
# PICK[24Q1_Trend]="54-68"

# PICK[24Q2_Locate]="26-50"
# PICK[24Q2_Compare]="34-48"
# PICK[24Q2_Extract]="55-71"
# PICK[24Q2_Rank]="49-66"
# PICK[24Q2_Trend]="41-53"

# PICK[24Q3_Locate]="22-35"
# PICK[24Q3_Compare]="20-33"
# PICK[24Q3_Extract]="33-54"
# PICK[24Q3_Rank]="28-48"
# PICK[24Q3_Trend]="26-40"

# PICK[24Q4_Locate]="11-21"
# PICK[24Q4_Compare]="9-19"
# PICK[24Q4_Extract]="13-32"
# PICK[24Q4_Rank]="12-27"
# PICK[24Q4_Trend]="11-25"

# PICK[25Q1_Locate]="1-10"
# PICK[25Q1_Compare]="1-8"
# PICK[25Q1_Extract]="1-12"
# PICK[25Q1_Rank]="1-11"
# PICK[25Q1_Trend]="1-11"

# # 建輸出目錄
# mkdir -p "${RUN_ROOT}"
# for cat in "${CATS[@]}"; do
#   mkdir -p "${RUN_ROOT}/${cat}"
# done

# total_start=$(date +%s)

# for pdf in "${PDFS[@]}"; do
#   index_dir="${INDEX_BASE}/${pdf}${INDEX_SUFFIX}"
#   if [[ ! -d "${index_dir}" ]]; then
#     echo "❌ 找不到 index：${index_dir}，跳過此 PDF 的所有題型"
#     continue
#   fi

#   for cat in "${CATS[@]}"; do
#     qa_file="${QA_ROOT}/${cat}.csv"
#     if [[ ! -f "${qa_file}" ]]; then
#       echo "❌ 找不到題庫檔(${qa_file})，跳過 ${pdf} / ${cat}"
#       continue
#     fi

#     pick="${PICK[${pdf}_${cat}]:-}"
#     if [[ -z "${pick}" ]]; then
#       echo "⚠️  ${pdf} / ${cat} 沒有設定 pick，將跑整份題庫"
#     fi

#     out_jsonl="${RUN_ROOT}${cat}/${pdf}_exp_results.jsonl"

#     echo ">>> 跑 ${pdf} / ${cat}  (pick=${pick:-ALL})"
#     run_start=$(date +%s)

#     # 指定 GPU（可留空）
#     if [[ -n "${CUDA_DEVICES}" ]]; then
#       export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
#     fi

#     # 實際執行
#     if [[ -n "${pick}" ]]; then
#       python3 chart_rag_qwen_cli.py batch_query \
#         --index_dir "${index_dir}" \
#         --qa_file "${qa_file}" \
#         --out "${out_jsonl}" \
#         --top_k ${TOP_K} \
#         --pick "${pick}"
#     else
#       python3 chart_rag_qwen_cli.py batch_query \
#         --index_dir "${index_dir}" \
#         --qa_file "${qa_file}" \
#         --out "${out_jsonl}" \
#         --top_k ${TOP_K}
#     fi

#     run_end=$(date +%s)
#     echo "✔ 完成 ${pdf} / ${cat}，耗時 $((run_end-run_start)) 秒"
#     echo "    → ${out_jsonl}"
#   done
# done

# total_end=$(date +%s)
# echo "=== 全部完成，總耗時 $((total_end-total_start)) 秒（約 $(( (total_end-total_start)/60 )) 分）==="

#!/usr/bin/env bash
#!/usr/bin/env bash
set -euo pipefail

# === 你可以改的參數 ===
INDEX_BASE="./index"              # 索引根目錄
INDEX_SUFFIX="_exp"               # 索引目錄後綴，例如 25Q1_exp
QA_ROOT="./data/question"         # 題庫 CSV 根目錄：{QA_ROOT}/{Category}.csv
RUN_ROOT="./runs"                 # 輸出 jsonl 的根目錄
TOP_K=1                           # 這次你要 top_k=1
CUDA_DEVICES="0"                  # 若有多張 GPU，可指定；沒有就留空 ""
# =======================

# PDF 與題型
PDFS=(25Q1 24Q4 24Q3 24Q2 24Q1)
CATS=(Compare Extract Locate Rank Trend)

# (PDF_Category) -> pick 範圍 對照表
declare -A PICK
PICK[24Q1_Locate]="51-62";  PICK[24Q1_Compare]="49-60";  PICK[24Q1_Extract]="72-86";  PICK[24Q1_Rank]="67-79";  PICK[24Q1_Trend]="54-68"
PICK[24Q2_Locate]="26-50";  PICK[24Q2_Compare]="34-48";  PICK[24Q2_Extract]="55-71";  PICK[24Q2_Rank]="49-66";  PICK[24Q2_Trend]="41-53"
PICK[24Q3_Locate]="22-35";  PICK[24Q3_Compare]="20-33";  PICK[24Q3_Extract]="33-54";  PICK[24Q3_Rank]="28-48";  PICK[24Q3_Trend]="26-40"
PICK[24Q4_Locate]="11-21";  PICK[24Q4_Compare]="9-19";   PICK[24Q4_Extract]="13-32";  PICK[24Q4_Rank]="12-27";  PICK[24Q4_Trend]="11-25"
PICK[25Q1_Locate]="1-10";   PICK[25Q1_Compare]="1-8";    PICK[25Q1_Extract]="1-12";   PICK[25Q1_Rank]="1-11";   PICK[25Q1_Trend]="1-11"

# 建輸出目錄
mkdir -p "${RUN_ROOT}"
for cat in "${CATS[@]}"; do
  mkdir -p "${RUN_ROOT}/${cat}"
done

total_start=$(date +%s)

for pdf in "${PDFS[@]}"; do
  index_dir="${INDEX_BASE}/${pdf}${INDEX_SUFFIX}"
  [[ ! -d "${index_dir}" ]] && { echo "❌ 找不到 index：${index_dir}"; continue; }

  for cat in "${CATS[@]}"; do
    qa_file="${QA_ROOT}/${cat}.csv"
    [[ ! -f "${qa_file}" ]] && { echo "❌ 找不到題庫檔(${qa_file})，跳過 ${pdf}/${cat}"; continue; }

    pick="${PICK[${pdf}_${cat}]:-}"
    [[ -z "${pick}" ]] && echo "⚠️ ${pdf}/${cat} 未設定 pick，將跑整份題庫"

    out_jsonl="${RUN_ROOT}/${cat}/${pdf}_exp_results.jsonl"

    echo ">>> 跑 ${pdf} / ${cat} (pick=${pick:-ALL})"
    run_start=$(date +%s)

    [[ -n "${CUDA_DEVICES}" ]] && export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"

    # 執行 batch_query
    if [[ -n "${pick}" ]]; then
      python3 chart_rag_qwen_cli.py batch_query \
        --index_dir "${index_dir}" \
        --qa_file "${qa_file}" \
        --out "${out_jsonl}" \
        --top_k ${TOP_K} \
        --pick "${pick}"
    else
      python3 chart_rag_qwen_cli.py batch_query \
        --index_dir "${index_dir}" \
        --qa_file "${qa_file}" \
        --out "${out_jsonl}" \
        --top_k ${TOP_K}
    fi

    run_end=$(date +%s)
    echo "✅ 完成 ${pdf}/${cat} → ${out_jsonl} (耗時 $((run_end-run_start)) 秒)"
  done
done

total_end=$(date +%s)
echo "=== 全部完成，總耗時 $((total_end-total_start)) 秒，約 $(( (total_end-total_start)/60 )) 分 ==="

