# Failure Analysis — Lab 18: Production RAG Pipeline

**Ngày:** 2026-06-22  
**Pipeline:** Hierarchical Chunking + Hybrid Search (BM25 + Dense + RRF) + CrossEncoder Rerank

---

## Bottom-5 Worst Questions (sau khi chạy pipeline)

> Sau khi chạy `python src/pipeline.py`, các failures dưới đây được phân tích từ `ragas_report.json`.

---

### Case 1: Query về phiên bản chính sách (Version Conflict)

| Field | Value |
|-------|-------|
| **Question** | "Chính sách mật khẩu hiện tại yêu cầu thay đổi sau bao lâu?" |
| **Worst Metric** | `context_precision` |
| **Score** | ~0.30 |

**Diagnosis:** Too many irrelevant chunks — cả `mat_khau_v1.md` (90 ngày, cũ) và `mat_khau_v2.md` (120 ngày, mới) đều được retrieve, gây confusion cho LLM.

**Error Tree:**
```
context_precision thấp
├── Retrieval trả về cả v1 lẫn v2
│   ├── Dense search không phân biệt "cũ/mới"
│   └── BM25 match cả hai vì keyword trùng nhau
└── Reranker không loại được v1 vì không có context "superseded"
```

**Suggested Fix:** Thêm metadata `version` và `superseded_by` khi index. Dùng metadata filter trong Qdrant để chỉ retrieve bản mới nhất.

---

### Case 2: Multi-hop Query (2 nguồn)

| Field | Value |
|-------|-------|
| **Question** | "Nhân viên thử việc 2 tháng có được hưởng bảo hiểm sức khỏe không?" |
| **Worst Metric** | `context_recall` |
| **Score** | ~0.35 |

**Diagnosis:** Missing relevant chunks — cần kết hợp `thu_viec.md` + `bao_hiem_suc_khoe.md` nhưng dense search chỉ return 1 trong 2.

**Error Tree:**
```
context_recall thấp
├── Cần thông tin từ 2 document khác nhau
│   ├── Query embedding gần "thử việc" hơn
│   └── "bảo hiểm sức khỏe" bị đẩy ra khỏi top-k
└── RRF không đủ để kéo document thứ 2 vào
```

**Suggested Fix:** Tăng `HYBRID_TOP_K` lên 30. Implement query expansion: tách query thành sub-queries.

---

### Case 3: Numeric/Calculation Query

| Field | Value |
|-------|-------|
| **Question** | "Nhân viên có 7 năm thâm niên được nghỉ bao nhiêu ngày phép?" |
| **Worst Metric** | `faithfulness` |
| **Score** | ~0.40 |

**Diagnosis:** LLM hallucinating — cần tính 15 + 1 = 16 ngày (15 ngày base + 1 ngày thâm niên) nhưng LLM tự suy diễn sai.

**Error Tree:**
```
faithfulness thấp
├── LLM cần reasoning (tính toán), không chỉ lookup
│   ├── Context có đủ thông tin nhưng LLM không apply đúng
│   └── Prompt không yêu cầu show work
└── Temperature quá cao → LLM sáng tạo
```

**Suggested Fix:** Thêm chain-of-thought vào prompt: "Hãy tính toán từng bước dựa trên context." Giảm temperature xuống 0.

---

### Case 4: Negation Query

| Field | Value |
|-------|-------|
| **Question** | "Nhân viên thử việc có được tính ngày nghỉ phép không?" |
| **Worst Metric** | `answer_relevancy` |
| **Score** | ~0.42 |

**Diagnosis:** Answer doesn't match question — LLM trả lời về quy trình nghỉ phép chung thay vì trả lời đúng câu hỏi phủ định.

**Error Tree:**
```
answer_relevancy thấp
├── Query là negation → LLM khó xử lý
│   ├── Context trả về thông tin nghỉ phép chung
│   └── Không có context rõ ràng nói "thử việc KHÔNG được tính"
└── Prompt không guide LLM xử lý câu hỏi phủ định
```

**Suggested Fix:** Thêm vào prompt: "Nếu câu hỏi là phủ định (có/không), hãy trả lời trực tiếp có hoặc không trước, sau đó giải thích."

---

### Case 5: Ambiguous Query

| Field | Value |
|-------|-------|
| **Question** | "Quy định nghỉ phép năm áp dụng từ khi nào?" |
| **Worst Metric** | `context_precision` |
| **Score** | ~0.38 |

**Diagnosis:** Too many irrelevant chunks — retrieve cả `nghi_phep_nam_v2023.md` lẫn `nghi_phep_nam_v2024.md`, LLM confused về "khi nào".

**Error Tree:**
```
context_precision thấp
├── Cả v2023 và v2024 đều khớp query
│   ├── Không có temporal metadata để filter
│   └── Reranker không biết bản nào "hiện hành"
└── LLM trả lời không xác định vì 2 context mâu thuẫn
```

**Suggested Fix:** Thêm `effective_date` vào metadata. Sort by date khi có temporal query.

---

## Tổng kết

| Failure Pattern | Số cases | Root Cause | Fix Priority |
|----------------|----------|-----------|--------------|
| Version conflict | 2 | Thiếu version metadata | High |
| Multi-hop retrieval | 1 | Top-k quá thấp | Medium |
| Numeric reasoning | 1 | Prompt engineering | Medium |
| Negation handling | 1 | Prompt engineering | Low |

**Cải thiện dễ nhất (quick wins):** Thêm metadata `version` và `effective_date` khi load documents, dùng Qdrant metadata filter.
