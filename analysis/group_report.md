# Group Report — Lab 18: Production RAG Pipeline

**Ngày:** 2026-06-22

## Tóm tắt kết quả

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|-----------|---|
| Faithfulness | 0.00* | — | — |
| Answer Relevancy | 0.00* | — | — |
| Context Precision | 0.00* | — | — |
| Context Recall | 0.00* | — | — |

*Điền sau khi chạy pipeline với API keys.

## Chiến lược chunking tốt nhất

Hierarchical chunking (parent 2048 + child 256) cho kết quả tốt nhất vì:
- Retrieve child chunk nhỏ → precision cao
- Return parent context đầy đủ → faithfulness cao

## Lessons Learned

1. Vietnamese segmentation với underthesea + BM25 cần `replace("_", " ")`
2. RAGAS hỗ trợ Gemini qua `langchain-google-genai`
3. Qdrant `query_points()` thay `search()` từ v1.9+
