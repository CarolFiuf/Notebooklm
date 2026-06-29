# Tài liệu Đặc tả Kỹ thuật (Technical Specification)
## Hệ thống Document Intelligence — Hiểu & Khai thác Tài liệu Doanh nghiệp Đa phương thức

| | |
|---|---|
| **Phiên bản** | 0.2 (Bản nháp) |
| **Ngày** | 27/06/2026 |
| **Trạng thái** | Draft — đã chốt một số quyết định kiến trúc (xem §5.6) |
| **Loại triển khai** | Self-host, model mã nguồn mở/open-weight |
| **Phạm vi tài liệu** | Hợp đồng, báo cáo, hồ sơ doanh nghiệp tổng quát (đa định dạng + video) |

---

## Mục lục

1. [Tổng quan & Mục tiêu](#1-tổng-quan--mục-tiêu)
2. [Phạm vi](#2-phạm-vi)
3. [Người dùng & Tình huống sử dụng](#3-người-dùng--tình-huống-sử-dụng)
4. [Kiến trúc tổng thể](#4-kiến-trúc-tổng-thể)
5. [Đặc tả chi tiết từng tầng](#5-đặc-tả-chi-tiết-từng-tầng)
6. [Lựa chọn công nghệ & lý do](#6-lựa-chọn-công-nghệ--lý-do)
7. [Yêu cầu phi chức năng](#7-yêu-cầu-phi-chức-năng)
8. [Hạ tầng & phần cứng](#8-hạ-tầng--phần-cứng)
9. [Lộ trình triển khai](#9-lộ-trình-triển-khai)
10. [Rủi ro & giảm thiểu](#10-rủi-ro--giảm-thiểu)
11. [Phụ lục A — So sánh model](#phụ-lục-a--so-sánh-model)
12. [Phụ lục B — Thuật ngữ](#phụ-lục-b--thuật-ngữ)

---

## 1. Tổng quan & Mục tiêu

### 1.1. Bối cảnh

Doanh nghiệp tích lũy lượng lớn tài liệu ở nhiều định dạng (PDF, Word, Excel, PowerPoint, ảnh scan, video họp/đào tạo). Phần lớn tri thức này ở dạng phi cấu trúc, khó tra cứu và khó tự động hóa. Hệ thống Document Intelligence được xây để **bóc tách, hiểu, truy hồi và trích xuất** thông tin từ kho tài liệu này, đồng thời cho phép hỏi-đáp bằng ngôn ngữ tự nhiên.

Toàn bộ hệ thống được **self-host bằng model mã nguồn mở** nhằm bảo đảm quyền kiểm soát dữ liệu, không phụ thuộc nhà cung cấp (vendor lock-in), và chi phí vận hành dự đoán được ở quy mô lớn.

### 1.2. Mục tiêu sản phẩm

Hệ thống phục vụ bốn nhóm năng lực, gắn với các keyword đầu vào:

| # | Năng lực | Keyword liên quan |
|---|----------|-------------------|
| M1 | Hỏi-đáp trên tài liệu (chatbot có dẫn nguồn) | RAG, LLM |
| M2 | Trích xuất thông tin tự động theo trường | Key Information Extraction (KIE), VLM |
| M3 | Hiểu & tóm tắt nội dung video | Video understanding, VLM |
| M4 | Tìm kiếm nội dung đa phương thức (text + ảnh + khung hình) | Multimodal search, document parsing |

### 1.3. Tiêu chí thành công

- Người dùng nhận câu trả lời **có trích dẫn nguồn** (truy về đúng trang/đoạn tài liệu gốc).
- KIE đạt độ chính xác đủ dùng cho nghiệp vụ trên các trường quan trọng (mục tiêu ban đầu ≥ 90% trên 5–10 trường chính, tinh chỉnh theo domain).
- Toàn bộ dữ liệu **không rời khỏi hạ tầng nội bộ**.
- Hệ thống mở rộng được theo số lượng tài liệu mà không phải thiết kế lại kiến trúc.

---

## 2. Phạm vi

### 2.1. Trong phạm vi (In scope)

- Nạp và bóc tách: PDF (kể cả scan), DOCX, PPTX, XLSX, ảnh, video.
- Trích xuất cấu trúc: bảng, heading, thứ tự đọc, biểu đồ, công thức.
- Lập chỉ mục (indexing) và truy hồi ngữ nghĩa (semantic retrieval).
- Sinh câu trả lời có dẫn nguồn (RAG).
- Trích xuất trường thông tin (KIE) có cấu hình theo loại tài liệu.
- Hiểu video: tóm tắt, hỏi-đáp theo mốc thời gian, lập chỉ mục khung hình.
- Tìm kiếm đa phương thức (truy hồi ảnh/khung hình bằng truy vấn text).
- Phân quyền truy cập tài liệu theo người dùng/nhóm.

### 2.2. Ngoài phạm vi (Out of scope) — giai đoạn đầu

- Soạn thảo/sinh tài liệu mới tự động ngoài câu trả lời.
- Dịch máy chuyên dụng (chỉ dùng năng lực đa ngôn ngữ sẵn có của model).
- Tích hợp sâu vào hệ thống nghiệp vụ bên thứ ba (ERP/CRM) — sẽ xét ở giai đoạn sau.
- Realtime trên luồng video trực tiếp (chỉ xử lý video đã ghi).

---

## 3. Người dùng & Tình huống sử dụng

### 3.1. Nhóm người dùng

| Nhóm | Nhu cầu chính |
|------|---------------|
| Nhân viên nghiệp vụ | Hỏi nhanh nội dung hợp đồng/báo cáo; tra cứu điều khoản |
| Bộ phận vận hành/back-office | Trích xuất tự động trường thông tin từ hồ sơ hàng loạt |
| Quản lý | Tóm tắt báo cáo/video họp; tìm thông tin xuyên kho tài liệu |
| Quản trị hệ thống | Cấu hình phân quyền, theo dõi vận hành, quản lý model |

### 3.2. Tình huống sử dụng tiêu biểu

- **UC-01**: Người dùng tải lên một hợp đồng PDF → hệ thống bóc tách → người dùng hỏi "thời hạn thanh toán là bao lâu?" → nhận câu trả lời kèm trích dẫn trang.
- **UC-02**: Bộ phận vận hành tải 200 hóa đơn scan → hệ thống trích tự động các trường (số hóa đơn, ngày, tổng tiền, đối tác) → xuất ra bảng/JSON.
- **UC-03**: Quản lý tải lên video họp 90 phút → hệ thống tóm tắt + cho hỏi "phần thảo luận ngân sách nằm ở đâu?" → trả về mốc thời gian.
- **UC-04**: Người dùng tìm "biểu đồ doanh thu quý 4" → hệ thống truy hồi đúng trang/khung hình chứa biểu đồ dù truy vấn là text.

---

## 4. Kiến trúc tổng thể

### 4.1. Nguyên tắc thiết kế

> **Một VLM backbone gánh phần lớn nghiệp vụ đa phương thức.** Thay vì sáu hệ thống rời rạc, hệ thống xoay quanh một mô hình Vision-Language (VLM) duy nhất đảm nhận hỗ trợ parsing, KIE, hiểu ảnh và hiểu video — giúp giảm số model phải vận hành và chi phí GPU.

### 4.2. Sơ đồ luồng dữ liệu (mức khái niệm)

```
                    ┌─────────────────────────────────────────────┐
                    │              NGƯỜI DÙNG / API                │
                    └───────────────┬─────────────────────────────┘
                                    │ upload / query
                    ┌───────────────▼─────────────────────────────┐
                    │        TẦNG ỨNG DỤNG / ORCHESTRATION         │
                    │     (LangChain / LlamaIndex, API Gateway)    │
                    └───┬───────────────┬───────────────┬─────────┘
                        │               │               │
          ┌─────────────▼──┐   ┌────────▼───────┐  ┌────▼──────────┐
          │  1. INGESTION  │   │   3. RAG       │  │ 5. MULTIMODAL │
          │   & PARSING    │   │   (hỏi-đáp)    │  │    SEARCH     │
          │ MinerU/Docling │   │ retrieve+gen   │  │  VL-embedding │
          └───────┬────────┘   └────────┬───────┘  └────┬──────────┘
                  │                      │               │
          ┌───────▼────────┐   ┌─────────▼──────────────▼─────────┐
          │  2. KIE        │   │        VECTOR DATABASE           │
          │  (VLM + schema)│   │     (Milvus / Qdrant)            │
          └───────┬────────┘   └──────────────────────────────────┘
                  │
          ┌───────▼────────┐
          │ 4. VIDEO       │
          │  UNDERSTANDING │
          │  VLM + ASR     │
          └────────────────┘

        Backbone dùng chung: VLM (Qwen3-VL) phục vụ KIE, video, ảnh.
        Phục vụ model: vLLM. Lưu trữ object: MinIO/S3 nội bộ.
```

### 4.3. Các thành phần chính

| Thành phần | Vai trò |
|------------|---------|
| Ingestion & Parsing | Chuyển mọi định dạng thành markdown/JSON có cấu trúc |
| VLM backbone | Hiểu ảnh trang, OCR, KIE, hiểu video |
| Embedding + Reranker | Biểu diễn vector + tinh lọc kết quả truy hồi |
| Vector Database | Lưu và truy hồi vector |
| LLM sinh câu trả lời | Tổng hợp câu trả lời từ ngữ cảnh truy hồi |
| ASR | Chuyển lời nói trong video thành văn bản |
| Orchestration | Ghép pipeline, quản lý truy vấn, phân quyền |
| Model serving | Phục vụ inference hiệu năng cao |
| Object storage | Lưu file gốc nội bộ |

---

## 5. Đặc tả chi tiết từng tầng

### 5.1. Tầng nạp & bóc tách (Ingestion & Parsing)

**Mục tiêu:** chuyển tài liệu thô thành dữ liệu có cấu trúc, sẵn sàng cho RAG, giữ nguyên bảng/heading/thứ tự đọc.

**Công nghệ đề xuất:** *(đã chốt MinerU 2.5 — xem §5.6)*
- **MinerU 2.5** — hỗ trợ native ảnh, PDF, DOCX, PPTX, XLSX; xử lý ảnh/biểu đồ, gộp bảng xuyên trang, độ chính xác cao trên layout phức tạp. Đầu ra `content_list.json` (flat theo reading order) ánh xạ trực tiếp vào mô hình dữ liệu §5.6.3.
- **Docling (IBM)** — thay thế/bổ sung; chuyển sang JSON/markdown có cấu trúc, đi kèm VLM Granite-Docling (Apache 2.0).

**Đầu vào:** file do người dùng tải lên (qua API/UI).
**Đầu ra:** markdown/JSON giữ cấu trúc; metadata (tên file, trang, loại tài liệu); ảnh trang (page image) để VLM xử lý khi cần.

**Quy tắc xử lý:**
- Tài liệu scan/ảnh → OCR qua VLM hoặc engine OCR của parser.
- Bảng → bóc thành cấu trúc (markdown/HTML table) thay vì text phẳng.
- Mỗi tài liệu được chia đoạn (chunk) theo cấu trúc logic (heading/section), không cắt cứng theo độ dài.

### 5.2. Tầng trích xuất thông tin (KIE)

**Mục tiêu:** trích các trường thông tin có cấu trúc từ tài liệu (vd: số hợp đồng, ngày hiệu lực, đối tác, tổng tiền).

**Cách tiếp cận:** prompt **VLM (Qwen3-VL)** trực tiếp trên ảnh trang tài liệu, yêu cầu **structured output theo JSON schema** định nghĩa trước cho từng loại tài liệu.

**Cấu hình theo loại tài liệu:** mỗi loại (hợp đồng, hóa đơn, hồ sơ…) có một schema riêng định nghĩa danh sách trường, kiểu dữ liệu, ràng buộc.

**Tinh chỉnh độ chính xác:** với trường khó/đặc thù domain, fine-tune nhẹ bằng **LoRA** (qua LLaMA-Factory). Khoảng **1.000–2.000 cặp ảnh+text** thường đủ để tăng độ chính xác đáng kể.

**Đầu ra:** JSON theo schema + độ tin cậy (confidence) từng trường + tham chiếu vị trí trong tài liệu để con người kiểm tra.

**Pattern triển khai (đúc kết từ case study trích xuất hợp đồng — áp dụng theo hướng self-host):**
- **Nhiều extractor chuyên biệt thay vì một mega-schema.** Chia trường thành nhóm (vd: các bên / ngày tháng / nghĩa vụ / điều khoản chấm dứt), mỗi nhóm một prompt + JSON schema riêng, chạy **song song**. Một prompt hỏi tất cả trường cho kết quả kém hơn.
- **Cross-field validation** bắt lỗi rẻ tiền sau khi merge: ràng buộc logic (vd ngày hiệu lực < ngày chấm dứt), nhất quán tên thực thể, trường phụ thuộc không được null khi trường chính có giá trị → đánh dấu để con người duyệt.
- **Confidence/trường + hàng đợi duyệt (HITL):** chỉ đẩy **trường** dưới ngưỡng (vd < 0.8) cho người duyệt, không duyệt cả tài liệu → giảm công sức xuống vài chục giây/doc. Mỗi trường gắn `page_number` + `structure_path` để người duyệt nhảy đúng vị trí.
- **Selective processing — bỏ qua section không chứa trường.** Dùng cấu trúc heading/section (từ parser) để lọc; phụ lục/đính kèm lưu dạng tham chiếu thay vì xử lý → tiết kiệm token & chi phí.
- **Resolve cross-reference** ("như định nghĩa tại Phụ lục A"): phát hiện tham chiếu chéo và nạp nội dung phần được tham chiếu vào prompt để tránh trích ra null.

**Lưu ý đa ngôn ngữ:** không dựng extractor hardcode theo từng ngôn ngữ — dùng VLM/LLM đa ngôn ngữ + prompt + schema để xử lý biến thể. Tránh phụ thuộc "thư viện template layout" cứng (giòn, không hợp tài liệu doanh nghiệp tổng quát).

### 5.3. Tầng RAG (hỏi-đáp)

**Mục tiêu:** trả lời câu hỏi của người dùng dựa trên nội dung tài liệu, có dẫn nguồn, hạn chế bịa (hallucination).

**Pipeline truy hồi hai tầng:**
1. **Embedding** chunk tài liệu → lưu vào vector DB.
2. Khi có truy vấn → embedding truy vấn → lấy **top-100** chunk gần nhất.
3. **Reranker** tinh lọc xuống **top-5** chunk liên quan nhất.
4. **LLM** tổng hợp câu trả lời từ top-5 + sinh trích dẫn.

**Công nghệ đề xuất:** *(đã chốt Embedding=BGE-M3, Reranker=bge-reranker-v2-m3 — xem §5.6; pipeline hybrid native của Qdrant thay cho truy hồi top-100 + BM25 in-memory)*
- Embedding: **Qwen3-Embedding-8B** (chất lượng truy hồi cao nhất) hoặc **BGE-M3** (license MIT, đa ngôn ngữ tốt, hỗ trợ dense/sparse/late-interaction — đáng cân nhắc cho tiếng Việt).
- Reranker: **Qwen3-Reranker**.
- LLM sinh câu trả lời: **Qwen3-30B-A3B-Instruct** (MoE, context 262K, hiệu quả) hoặc **Mistral Large 3** (thiên hướng "không biết thì nói không biết", giảm bịa) hoặc **Gemma 4 31B** (nhẹ, đa ngôn ngữ tốt, một GPU — xem Phụ lục A).

**Lưu ý quan trọng:** chọn embedding ngay từ đầu là quyết định kiến trúc khó đảo ngược — **đổi embedding model bắt buộc index lại toàn bộ kho dữ liệu**.

### 5.4. Tầng hiểu video (Video Understanding)

**Mục tiêu:** tóm tắt, hỏi-đáp theo mốc thời gian, và lập chỉ mục nội dung video.

**Cách tiếp cận kết hợp:**
- **VLM (Qwen3-VL)** hiểu nội dung hình ảnh; context dài (256K, mở rộng tới 1M) cho phép index video hàng giờ ở mức giây.
- **ASR (Whisper-class)** chuyển lời nói thành văn bản để bổ sung ngữ cảnh và phục vụ tìm kiếm theo nội dung nói.
- **Frame selection** với video rất dài: chọn khung hình đại diện để tiết kiệm token.

**Đầu ra:** bản tóm tắt, transcript có timestamp, chỉ mục khung hình cho multimodal search.

### 5.5. Tầng tìm kiếm đa phương thức (Multimodal Search)

**Mục tiêu:** truy hồi ảnh, biểu đồ, khung hình video bằng truy vấn dạng text.

**Công nghệ đề xuất:** **Qwen3-VL-Embedding** — biểu diễn text và ảnh trong cùng không gian vector, mạnh ở cross-modal retrieval. Lưu chung vector DB với chỉ mục text để tìm kiếm thống nhất.

### 5.6. Quyết định thiết kế đã chốt & mô hình dữ liệu

> Mục này **bao trùm (authoritative)** các phương án mở ở các mục trên. Các quyết định "cửa một chiều" được chốt **khi DB còn trống** (rẻ nhất, không phải re-index).

**5.6.1. Quyết định đã khóa (one-way doors)**

| Hạng mục | Chốt | Ghi chú |
|----------|------|---------|
| Parsing | **MinerU 2.5** | Thay toàn bộ extractor rời (PyMuPDF/python-docx/…); backend `pipeline` (CPU) hoặc `vlm` (GPU ≥8GB) |
| Embedding (text) | **BGE-M3** (dim 1024, MIT) | Dense + **sparse** trong 1 model; đổi sau = re-index toàn bộ |
| Reranker | **bge-reranker-v2-m3** | Cross-encoder, đa ngôn ngữ |
| Vector DB | **Qdrant — tách collection theo modality** | `text_chunks` ngay; `image_chunks` ở M4 |
| LLM generation | **Gemma 4 (gguf, llama.cpp)** | Có thể thay theo Phụ lục A; cửa hai chiều |
| Context window | **8192 token** | Vừa parent chunk + nhiều kết quả |
| Embedding ảnh (M4) | **Hoãn — cửa một chiều RIÊNG** | Quyết khi build M4 (Qwen3-VL-Embedding…) |

**5.6.2. Chunking — structure-aware parent-child (đo bằng token)**
- **child ≈ 320 token (overlap 64)** → đem embed (dense+sparse). **parent = gộp child liền kề tới ~1024 token** (cap) → chỉ lưu, **không embed**.
- **1 bảng = 1 chunk** (`modality='table'`, nội dung HTML), không cắt giữa bảng. Công thức → LaTeX inline.
- `retrieval_text(child)` = breadcrumb(`structure_path`) + nội dung.
- Lấy cấu trúc trực tiếp từ `content_list.json` của MinerU (`text_level`→heading, `page_idx`→trang, `bbox`, `table_body`→bảng, `image`→asset).

**5.6.3. Mô hình dữ liệu (nguyên tắc: schema HỖ TRỢ mọi chính sách chunking, không BẮT BUỘC → đổi chunking sau không cần migration)**

`document_chunks` (Postgres) — các cột cốt lõi: `id`, `document_id`, `chunk_index`, `parent_chunk_id` (NULL=phẳng), `chunk_role` (`text|parent|child`), `modality` (`text|table|image`), `content`, `retrieval_text` (NULL→dùng content), **`structure_path`** (JSON: `{heading, section, page, bbox}` — đổi tên từ `legal_path`), **`page_number`** (provenance/citation), `content_hash` (dedup), `embedding_id` (id point Qdrant), `chunk_metadata`.

`document_assets` — giữ nguyên (`modality`, `page_number`, `bbox`, `layout_json`, `caption`, `confidence`, `ocr_text`) phục vụ KIE (M2) & ảnh (M4); thêm `embedding_id` (NULL, trỏ `image_chunks`).

**5.6.4. Thiết kế Qdrant (đa-vector-space)**
- `text_chunks`: named vectors **`dense`** (1024, cosine) + **`sparse`** (BGE-M3 lexical) → hybrid bằng **Qdrant Query API (prefetch dense+sparse → fusion RRF native)**, bỏ BM25 in-memory & EnsembleRetriever.
- `image_chunks` (M4): named vector `image` (dim theo embedder ảnh chọn sau). Thêm modality = thêm collection, **không re-index text**.

**5.6.5. Luồng retrieval (cuối)**
query → BGE-M3 (dense+sparse) → Qdrant hybrid RRF top~30 child → rerank → top-5 child → hydrate **parent** từ Postgres (`parent_chunk_id`) → LLM trả lời + citation (`document` + `page_number`).

**5.6.6. Contextual Retrieval (Anthropic) — nâng cấp `retrieval_text` phân pha**

Vấn đề: chunk tách rời mất ngữ cảnh ("Doanh thu tăng 3%" không rõ của ai/quý nào) → embedding & sparse khó khớp. Giải pháp: trước khi index, **prepend một đoạn context ngắn đặt chunk vào bối cảnh tài liệu** rồi mới embed (Contextual **Embeddings**) và index sparse (Contextual **BM25**). Anthropic báo cáo giảm ~35% truy hồi hỏng (embeddings+sparse), ~49% khi thêm reranking.

Kiến trúc ta đã chừa sẵn hook:
- **Chỉ embed `retrieval_text`** (không phải `content` thô) → bật/tắt contextual = đổi cách sinh `retrieval_text`, **chỉ cần re-embed, không đổi schema**.
- Dense+sparse (BGE-M3) + reranker = đúng cấu hình tốt nhất của Anthropic.

Phân pha:
- **GĐ1 (mặc định):** `retrieval_text` = breadcrumb(`structure_path`) + content — context rẻ, tất định (vị trí trong tài liệu).
- **GĐ2 (tùy chọn, `CONTEXTUAL_RETRIEVAL=on`):** sinh thêm context bằng LLM, **dùng PARENT chunk làm "tài liệu ngữ cảnh"** (cục bộ, rẻ hơn nhồi cả tài liệu) → prepend vào `retrieval_text`. Chi phí: 1 lượt LLM/child lúc ingest → cân nhắc theo quy mô; bật có chủ đích rồi re-embed.

---

## 6. Lựa chọn công nghệ & lý do

| Hạng mục | Lựa chọn chính | Phương án thay thế | Lý do |
|----------|----------------|--------------------|----|
| Parsing | MinerU 2.5 | Docling (IBM) | Hỗ trợ đa định dạng, độ chính xác cao trên layout phức tạp |
| VLM backbone | Qwen3-VL | GLM-4.6V, Gemma 4 (vision) | Chuyên parsing/OCR/video, context dài, một model nhiều việc |
| Embedding | Qwen3-Embedding-8B | BGE-M3 (MIT) | Chất lượng truy hồi hàng đầu; BGE-M3 mạnh đa ngôn ngữ |
| Reranker | Qwen3-Reranker | — | Truy hồi hai tầng vượt một tầng rõ rệt |
| LLM generation | Qwen3-30B-A3B | Mistral Large 3 / Gemma 4 31B | Hiệu quả MoE, context dài; thay thế tùy ưu tiên |
| Vector DB | Milvus | Qdrant, Weaviate | Self-host, mở rộng tốt |
| ASR | Whisper-class | — | Chuyển lời nói trong video |
| Serving | vLLM | — | Inference hiệu năng cao |
| Orchestration | LlamaIndex / LangChain | — | Ghép pipeline RAG nhanh |
| Object storage | MinIO (S3 nội bộ) | — | Lưu file gốc trong hạ tầng |

**Nguyên tắc chọn model:** không quyết chỉ dựa trên benchmark — **bắt buộc test trên tập tài liệu và truy vấn thực tế**, đặc biệt với thuật ngữ chuyên ngành và tiếng Việt.

---

## 7. Yêu cầu phi chức năng

| Mã | Yêu cầu | Mục tiêu (sơ bộ, cần điều chỉnh) |
|----|---------|----------------------------------|
| NFR-01 | Thời gian phản hồi truy vấn RAG | < 5 giây cho câu hỏi thông thường |
| NFR-02 | Thông lượng xử lý tài liệu | Cấu hình theo hạ tầng; xử lý lô (batch) ban đêm |
| NFR-03 | Bảo mật dữ liệu | Toàn bộ dữ liệu & inference trong mạng nội bộ; mã hóa lưu trữ |
| NFR-04 | Phân quyền | Người dùng chỉ truy hồi tài liệu được phép (lọc theo quyền trước retrieval) |
| NFR-05 | Độ chính xác KIE | ≥ 90% trên các trường chính (sau tinh chỉnh) |
| NFR-06 | Khả năng mở rộng | Tăng số tài liệu không phải thiết kế lại; vector DB & serving scale ngang |
| NFR-07 | Khả năng truy vết | Mọi câu trả lời có trích dẫn nguồn về tài liệu/trang gốc |
| NFR-08 | Giám sát | Log truy vấn, độ trễ, tỉ lệ lỗi, chất lượng retrieval |

---

## 8. Hạ tầng & phần cứng

> **Đây thường là rào cản lớn nhất khi self-host.** Cần tính VRAM cho trọng số model + KV cache + activation.

### 8.1. Tham chiếu VRAM (ước lượng)

| Cấu hình | VRAM xấp xỉ | Phần cứng gợi ý |
|----------|-------------|------------------|
| Model dense ~70B @ Q4 | ~35–40 GB | 1× A100 80GB hoặc 2× RTX 4090 |
| Model dense ~70B @ BF16 | ~140+ GB | 4× A100 hoặc tương đương |
| Gemma/Qwen ~27–31B @ Q4 | ~24 GB | 1× RTX 4090 |
| Model 7–8B @ Q4–Q5 | ~9–12 GB | GPU phổ thông |

*Lưu ý:* model MoE (vd Qwen3-30B-A3B) nhẹ về compute mỗi token nhưng vẫn cần đủ RAM để chứa toàn bộ trọng số. Context dài làm tăng mạnh nhu cầu KV cache.

### 8.2. Khuyến nghị theo giai đoạn

- **PoC:** một GPU 24GB (model 7–8B + embedding nhỏ).
- **Sản xuất nhỏ:** 1–2× A100 80GB (VLM backbone + LLM generation + embedding/reranker).
- **Mở rộng:** tách dịch vụ (parsing, embedding, generation) ra các node riêng; vector DB chạy cụm.

---

## 9. Lộ trình triển khai

### Giai đoạn 1 — PoC (chứng minh khả thi)
- Parsing (MinerU) → embedding (BGE-M3) → vector DB → LLM 7–8B.
- Mục tiêu: RAG hỏi-đáp chạy được trên vài trăm tài liệu text.
- Tiêu chí ra: trả lời có trích dẫn, độ trễ chấp nhận được.

### Giai đoạn 2 — Thêm KIE
- VLM structured output theo schema cho 5–10 trường quan trọng nhất.
- Fine-tune LoRA nếu cần độ chính xác cao.
- Tiêu chí ra: KIE đạt mục tiêu độ chính xác trên loại tài liệu ưu tiên.

### Giai đoạn 3 — Đa phương thức & video
- Thêm Qwen3-VL-Embedding cho multimodal search.
- Thêm pipeline video (VLM + ASR + frame selection).
- Tiêu chí ra: hỏi-đáp & tóm tắt video, tìm kiếm ảnh/khung hình.

### Giai đoạn 4 — Tối ưu & cứng hóa
- Nâng cấp model/reranker, tinh chỉnh chunking.
- Bổ sung giám sát, phân quyền chặt, tối ưu chi phí GPU.
- Đo lường toàn diện trên dữ liệu thật.

---

## 10. Rủi ro & giảm thiểu

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|--------|-----------|------------|
| VLM bịa nội dung trên ảnh dày chữ, độ phân giải cao | KIE/RAG sai | Kiểm chứng chéo với parser text; ngưỡng confidence; con người duyệt |
| Chất lượng retrieval kém trên thuật ngữ chuyên ngành/tiếng Việt | Trả lời sai | Test trên dữ liệu thật; cân nhắc BGE-M3; reranker; fine-tune |
| Chi phí/khó khăn hạ tầng GPU | Chậm tiến độ | Bắt đầu model nhỏ; quantize; mở rộng dần |
| Đổi embedding model giữa chừng | Phải index lại toàn bộ | Chốt embedding sớm sau khi test kỹ |
| Ngân sách token thị giác của VLM đặt thấp | Giảm chất lượng OCR/biểu đồ | Chọn visual budget có chủ đích cho tài liệu dày chữ |
| Phụ thuộc một họ model (Qwen) | Rủi ro vendor/license | Kiến trúc tách lớp để thay model dễ; theo dõi license |

---

## Phụ lục A — So sánh model ở tầng generation

| Tiêu chí | Qwen3-30B-A3B | Mistral Large 3 | Gemma 4 31B |
|----------|---------------|------------------|-------------|
| Kiến trúc | MoE (3.3B active) | Dense lớn | Dense / có bản MoE 26B |
| Context | 262K | Dài | 128K (truy hồi sâu tốt ở Gemma 4) |
| Ưu điểm chính | Hiệu quả, context rất dài | Giảm bịa, hợp RAG | Nhẹ, đa ngôn ngữ, một GPU |
| Hạ tầng | Cần RAM chứa trọng số MoE | Nặng (~140GB BF16) | 27–31B chạy 1× RTX 4090 @ Q4 |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 (Gemma 4) |
| Phù hợp khi | Cần cân bằng chất lượng/chi phí | Ưu tiên độ chính xác | GPU hạn chế, ưu tiên tiếng Việt |

*Lưu ý Gemma 4:* vocabulary 262K **không tương thích** fine-tune của Gemma 3 (phải fine-tune lại). Video understanding yếu hơn Qwen3-VL → không dùng làm backbone đa phương thức, chỉ dùng ở tầng generation.

---

## Phụ lục B — Thuật ngữ

| Thuật ngữ | Giải thích |
|-----------|------------|
| **LLM** | Large Language Model — mô hình ngôn ngữ lớn |
| **VLM** | Vision-Language Model — mô hình hiểu cả ảnh và văn bản |
| **RAG** | Retrieval-Augmented Generation — sinh câu trả lời dựa trên nội dung truy hồi |
| **KIE** | Key Information Extraction — trích xuất trường thông tin quan trọng |
| **Embedding** | Biểu diễn nội dung thành vector số để tìm kiếm ngữ nghĩa |
| **Reranker** | Mô hình tinh lọc lại thứ hạng kết quả truy hồi |
| **Chunk** | Đoạn tài liệu được chia nhỏ để lập chỉ mục |
| **ASR** | Automatic Speech Recognition — nhận dạng tiếng nói thành văn bản |
| **MoE** | Mixture-of-Experts — kiến trúc chỉ kích hoạt một phần tham số mỗi token |
| **LoRA** | Kỹ thuật fine-tune nhẹ, hiệu quả về tài nguyên |
| **Quantization (Q4)** | Nén trọng số model để giảm VRAM |

---

*Tài liệu này là bản nháp v0.1, dùng làm cơ sở thảo luận và lập kế hoạch. Mọi con số mục tiêu (độ chính xác, độ trễ, VRAM) là ước lượng ban đầu và cần kiểm chứng trên dữ liệu/hạ tầng thực tế.*
