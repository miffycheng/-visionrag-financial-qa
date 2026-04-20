for quarter in 24Q4 24Q3 24Q2 24Q1; do
  echo ">>> 開始索引 $quarter ..."
  start=$(date +%s)

  python3 chart_rag_pipeline.py index \
    --image_dir ./data/pdf_img/$quarter \
    --out_dir ./index/${quarter}_exp \
    --doc_id ${quarter}_doc_exp

  end=$(date +%s)
  runtime=$((end-start))

  echo ">>> $quarter 索引完成，用時 ${runtime} 秒"
  
  # 檢查輸出檔案
  out_dir="./index/${quarter}_exp"
  if [ -f "$out_dir/meta.parquet" ] && [ -f "$out_dir/embeddings.npy" ]; then
    echo "✅ $quarter 成功產生索引 (meta.parquet + embeddings.npy)"
    if [ -f "$out_dir/faiss.index" ]; then
      echo "   (包含 FAISS 索引)"
    fi
  else
    echo "❌ $quarter 缺少必要輸出檔案，請檢查！"
  fi

  echo "---------------------------------------------"
done