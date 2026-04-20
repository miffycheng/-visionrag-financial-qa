#!/usr/bin/env bash
# Run evaluation for all tasks (Compare, Extract, Locate, Rank, Trend)
# across all quarters (25Q1, 24Q4, 24Q3, 24Q2, 24Q1).
# Total: 25 jsonl evaluations.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# load .env for OPENAI_API_KEY
if [[ -f ".env" ]]; then
  export $(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env | xargs -0 -I {} bash -c 'echo {}' 2>/dev/null || true)
fi

PY="python3"
EVAL_PY="${SCRIPT_DIR}/eval_final_answers.py"
QA_ROOT="./data/question"
REPORT_DIR="./reports"
MODEL="gpt-4o-mini"
WORKERS=12

quarters=("25Q1" "24Q4" "24Q3" "24Q2" "24Q1")
tasks=("Compare" "Extract" "Locate" "Rank" "Trend")

mkdir -p "$REPORT_DIR"

for task in "${tasks[@]}"; do
  for quarter in "${quarters[@]}"; do
    in_jsonl="./runs/${task}/exp/${task}_${quarter}_exp_results.jsonl"
    qa_csv="./data/question/${task}.csv"
    out_csv="./reports/${task}/${task}_${quarter}_exp_result.csv"

    if [[ -f "$in_jsonl" ]]; then
      echo "▶ Evaluating $task $quarter"
      mkdir -p "$(dirname "$out_csv")"
      $PY "$EVAL_PY" \
        --jsonl "$in_jsonl" \
        --qa_root "$QA_ROOT" \
        --report_dir "$REPORT_DIR" \
        --model "$MODEL" \
        --workers "$WORKERS"
    else
      echo "⚠️  Missing jsonl: $in_jsonl"
    fi
  done
done

echo "✅ All evaluations finished!"
