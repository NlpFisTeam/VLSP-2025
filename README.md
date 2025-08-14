# SOLUTION FOR VLSP 2025

## Pipeline gồm 6 Bước

1. Data thiếu header/title -> augment header/title bằng LLM (Qwen-2.5-7b) ([aug.py](./aug.py))
2. Text quá dài -> Chunking theo cấu trúc dạng cây ([preprocess.py](./preprocess.py))
3. Embedding (https://huggingface.co/villageai-vi/VLSP2025-Legal-Embedding) và lưu trữ với Milvus ([storage.py](./storage.py))
4. Chạy [pipeline.py](./pipeline.py) (gồm semantic search + rerank)
5. Chạy [rerank_llm.py](./rerank_llm.py) và cluster kết quả từ bước 4
6. Tổng hợp bằng [boosting.py](./boosting.py)


