# HANDOFF — LegalGraphRAG cho Bộ luật Hình sự Việt Nam

> **Gửi phiên Claude Code tiếp theo:** đọc hết file này trước khi làm gì.
> Nó thay cho toàn bộ cuộc trò chuyện trước, diễn ra trong một container cloud và không chuyển sang máy này được.
> Đừng hỏi lại những gì đã ghi ở mục "Quyết định đã chốt".

Cập nhật lần cuối: 2026-12-26. Nhánh: `feat/neuro-symbolic-engine`.

---

## HIỆN TRẠNG 2026-12-26 — đọc mục này trước

Mục 0 trở xuống mô tả hệ thống tháng 10/2026; khi mâu thuẫn thì mục này đúng.

- **Hệ chính là F:** `--l4l --consult`, preset web `full_l4l_tu_van`, mô hình Qwen3.6-35B-A3B trên Modal (workspace của nhóm). Đồ thị có 2.136 điều luật từ 9 văn bản.
- **Kết quả, 187 câu luatvietnam (recall / precision điều, %):** không truy xuất 21,6 / 26,1; BM25 45,5 / 54,1; B 62,3 / 63,6; **F 66,5 / 63,4**. F so với B chưa có ý nghĩa thống kê (recall p = 0,076).
- **Lưu ý:** cả 187 câu từng dùng để chỉnh khâu tìm luật (tháng 10) nên không phải tập ngoài mẫu hoàn toàn. Bản mới cần đo trên câu hỏi mới.
- **G và H** (`--route-vote --sentencing-articles`, thêm `--article-notes`): đã thử, không dùng, tắt mặc định.
- **Lỗi đã biết, chưa sửa:** công thức Điều 207 và khoảng 17 điều cùng dạng (cuối `NEURO_SYMBOLIC_2026-12-23.md`); câu trả lời cuối có khi không theo bộ giải.
- **Việc tiếp theo:** người rành luật duyệt 8 kịch bản IRAC mẫu (`outputs/duyet_kich_ban_irac_mau.xlsx`), soạn đủ 180 kịch bản, rồi chấm Weighted IRAC.

Tài liệu: báo cáo hệ F `BAO_CAO_HE_F_2026-12-25.md` (và `.docx`); chi tiết kỹ thuật, lệnh chạy và mọi lượt thử `NEURO_SYMBOLIC_2026-12-23.md`; bản kiểm toán `AUDIT_2026-12-21_paper_readiness.md`.

---

## 0. TÓM TẮT HIỆN TRẠNG (2026-10-11) — đọc mục này trước

Các mục 1–9 là lịch sử từ 2026-10-01 (phạm vi 2 chương, "Claude không chạy LLM"…), **đã lỗi thời**; khi mâu thuẫn thì mục 0 và mục 11.x đúng. Chi tiết từng bước ở mục 11.1–11.12.

### 0.1. Hệ thống làm gì

Tái hiện LegalGraphRAG (ACL 2026, PDF: <https://aclanthology.org/2026.acl-long.1738.pdf>) cho luật hình sự Việt Nam, gồm **hai chức năng**:

| Chức năng | Script | Code | Dùng |
|---|---|---|---|
| **Hỏi–đáp** (phần mở rộng, bài báo không có) | `scripts/run_qa_pilot.py` | `vn_legal_graph/qa/` | Graph luật + tội + văn bản hướng dẫn; **không dùng án** (`--dung-an` để bật lại) |
| **Hỏi án** (đoán tội từ bản án, bài của bài báo) | `scripts/run_case_pipeline.py` | `vn_legal_graph/judge/case_pipeline.py` | Như bài báo: Researcher → Auditor (kiểm tra từng yếu tố, lọc cứng) → Adjudicator (xem điều + án + tội) |

- **Graph** (`outputs/hierargraph.pkl`, có trong git; Neo4j tuỳ chọn ở máy): 1.117 Law (BLHS 2025 hợp nhất 135/VBHN-VPQH, BLTTHS, Luật XLVPHC, NĐ 282), 315 Crime, **2.169 Case** (congbobanan 1.975 + anle 119 + ViCSR 75; 185 tội), **34 Cluster**; 294 đơn vị Công văn/Nghị quyết gắn vào điều luật. Dựng lại 2026-10-12 (mục 11.18): đặc trưng án và tóm tắt cụm bằng GPT-4o-mini. Graph cũ (288 Case, 9 Cluster) ở `data/processed/backup_truoc_cbba/` (không vào git).
- **Dữ liệu test**: hỏi–đáp 187 câu có đáp án chấm tự động (`data/raw/questions.xlsx`, 231 câu; 44 câu luật sư không trích BLHS/BLTTHS nên bỏ); hỏi án **560 án / 112 tội** (5 án/tội như bài báo; `data/processed/cases_vn_test.json`, không có trong graph). Test cũ 55 án ở `backup_truoc_cbba/`; kết quả hỏi án lần 2/3 không so trực tiếp được với test mới.

### 0.2. Quyết định đã chốt (người dùng)

- **Suy luận chỉ bằng Qwen3-8B** (Ollama `qwen3:8b-q8_0`, think tắt) trên **Kaggle** qua `notebooks/qwen_kaggle.ipynb`. **Không dùng DeepSeek nữa**, kể cả chấm điểm. Máy người dùng không có GPU NVIDIA.
- **Xây graph lần sau bằng GPT-4o-mini** như bài báo (người dùng tự đặt OpenAI key vào `.env`). Embedding giữ **bkai vietnamese-bi-encoder** (không đổi sang BGE-m3).
- **Thêm án cho ngang bài báo** (người dùng đổi ý 2026-10-11, thay cho "không thêm án"): cào bản án sơ thẩm từ congbobanan.toaan.gov.vn, mỗi tội đủ quota của bài báo (≤20 án kho + 5 án test). Hỏi–đáp vẫn không dùng tuyến án (`--dung-an` để bật). Xem mục 11.13.
- **Không cho Qwen tự chọn điều trong một bước riêng**: hệ thống đưa điều luật, Qwen trả lời dựa trên đó.
- Không chạy lượt "không graph" nữa; mốc so sánh lấy từ `outputs/kaggle_lan2/`.
- Câu trả lời hỏi–đáp phải đầy đủ: kết luận + căn cứ (điều, khoản, điểm) + phân tích, 80–200 từ; dưới 40 từ thì hỏi lại một lần.
- Chấm hoàn toàn tự động: hỏi–đáp = recall/precision điều luật so với điều luật sư trích (chỉ tính trích dẫn BLHS/BLTTHS); hỏi án = accuracy và micro-F1 (như bài báo).
- Bảo mật: không đọc/in/sửa `.env`; script gọi LLM được phép chạy theo `.claude/settings.json`, luôn `--dry-run` trước (xem `CLAUDE.md`).

### 0.3. Kết quả mới nhất (Qwen3-8B, Kaggle)

| Hỏi–đáp, 187 câu | recall | precision | đúng hết | sai hết | độ dài |
|---|---|---|---|---|---|
| không graph (lần 2, prompt cũ còn lỗi chép ví dụ) | 0,14 | 0,19 | 16 | 149 | 3 từ |
| graph lần 2 | 0,53 | 0,59 | 56 | 33 | 1 từ |
| graph lần 3 (tuyến vấn đề pháp lý, trả lời đầy đủ) | 0,52 | 0,59 | 56 | 44 | 126 từ |

| Hỏi án, 55 án | tội acc | điều acc | điều F1 |
|---|---|---|---|
| không graph (lần 2) | 0,40 | 0,18 | 0,28 |
| như bài báo (lần 3) | 0,40 | 0,36 | 0,67 |
| như bài báo, không tách bị cáo (lần 3) | 0,42 | 0,42 | 0,58 |
| bài báo, Qwen3-8B, CAIL (để so) | 0,409 | 0,479 | — |
| **test mới 560 án, như bài báo (lần 4, mới 471 án, mục 11.19)** | 0,30 | 0,30 | 0,50 |

- Cả hai chức năng: graph đưa được đáp án vào danh sách ứng viên (hỏi án 48/55 án; hỏi–đáp 75% số điều), điểm mất ở bước Qwen chọn cuối.
- Hỏi–đáp lần 3, 355 điều chuẩn: graph bỏ sót 41 điều tội, 66 điều phần chung BLHS, 25 điều BLTTHS; 83 điều có trong ứng viên nhưng Qwen không trích.
- Kết quả thô: `outputs/kaggle_lan2/`, `outputs/results/outputs/` (lần 3; `outputs/` không vào git).

### 0.4. Đang chờ / việc tiếp theo

1. Lần 4 (hỏi–đáp không án) đã chạy, kết quả ở mục 11.13: ngang lần 3. Đã thêm bước diễn đạt lại câu hỏi và sửa tuyến vấn đề pháp lý (mục 11.14); lần 5 đã chạy (mục 11.15): tìm kiếm tốt hơn nhưng điểm cuối trong mức dao động. Sau đó: chống chép prompt (11.16), temperature 0 và phép thử xếp lại điều (11.17); lượt 6/7 đã chạy (mục 11.18): chống chép hiệu quả, xếp lại giúp ít (+5 điều đúng/132 câu); điểm trên 132 câu khó dừng ở 0,35–0,36.
3. Người dùng muốn **tập trung hỏi–đáp trước**, hỏi án làm sau.
4. **Kho án mới xong (mục 11.13 "Cào án", 11.18):** graph và test 560 án đã commit. Lượt 4 (`hoi-an`) chạy được 471/560 án trong 12 giờ (mục 11.19: acc 0,30, lỗi chính là thừa điều do liệt kê sai bị cáo); chạy tiếp 89 án bằng cách thêm `results (3)` làm Input. Sau đó `'hoi-an-khongtach'` (lượt 5) ở phiên riêng. Chưa đo truy xuất không LLM trên test mới (`evaluate_retrieval.py` chạy >1 giờ trên CPU, người dùng bỏ qua).

### 0.5. Cách chạy

- Ở máy: `.venv/bin/python -m pytest tests/ -q` (180 passed, 1 skipped); `--dry-run` cho cả hai script.
- Kaggle: import `notebooks/qwen_kaggle.ipynb` (import lại mỗi khi ô notebook đổi; code Python tự clone từ GitHub), GPU T4 x2, Internet On, chọn `CHUC_NANG`, Save & Run All. Output: `outputs/*.json`, `outputs/luot*.log`, `cache_llm.tar.gz`, `ollama*.log`. Chạy tiếp sau 12 giờ: thêm Output cũ làm Input. Tải từng file từ tab Output (CLI `kaggle kernels output` hay bị 429).
- Chia một lượt cho nhiều GPU/notebook: `--shard K/N`, gộp bằng `--merge … --merge-out` (cả hai script).

---

## 1. Dự án là gì

Áp dụng phương pháp graph của **LegalGraphRAG** (ACL 2026, <https://github.com/XMUDeepLIT/LegalGraphRAG>) cho **Bộ luật Hình sự Việt Nam (BLHS)**.

- **Giai đoạn hiện tại chỉ xây graph.** Chưa làm các agent Researcher / Auditor / Adjudicator.
- **Phạm vi thử nghiệm:** 2 chương, 26 điều, 26 tội.
  - **Chương XVI**: Điều 168–180, các tội xâm phạm sở hữu.
  - **Chương XX**: Điều 247–259, các tội phạm về ma túy.
- **Mở rộng ra toàn bộ BLHS** chỉ làm sau khi Phase 4 cho kết quả đo được.

## 2. Bảo mật API key (người dùng yêu cầu)

- Người dùng **không muốn Claude biết LLM API key**.
- Key nằm trong `.env`. File này đã có trong `.gitignore` và bị chặn đọc bằng `.claude/settings.json`.
- **Claude không đọc, in, hay sửa `.env`.** Claude không chạy các lệnh có gọi LLM thật, chỉ viết code cho các lệnh đó. Người dùng tự chạy trong terminal của mình, ví dụ:
  ```bash
  python scripts/build_law_layer.py --chapters XVI XX
  ```
- **Claude được tự chạy:** các lệnh không cần key, gồm `pytest`, `--dry-run`, parse dữ liệu, thống kê.
- Quy tắc deny trong `.claude/settings.json` chỉ chặn ở mức tốt nhất có thể (Bash có nhiều cách đọc file). Tôn trọng yêu cầu này cả ở những chỗ quy tắc không chặn được.

## 3. Khởi động trên máy local

```bash
git checkout claude/legalgraphrag-framework-hv23z3
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/ -v                                        # kỳ vọng: 122 passed
python scripts/build_law_layer.py --chapters XVI XX --dry-run
#   -> "26 Điều parsed, 26 are crime ('Tội ...') articles."
```

Phiên cloud trước đây bị proxy chặn nhiều trang. **Trên máy local (đã kiểm tra 2026-10-01):**
- `huggingface.co`, `drive.google.com`: vào được.
- `congbobanan.toaan.gov.vn`: HTTP vào được (302), nhưng **HTTPS lỗi chứng chỉ SSL** (chuỗi chứng chỉ không đầy đủ, thường gặp ở các trang `.gov.vn`). Scraper sau này phải xử lý chuyện này.

Khi cào dữ liệu phải giới hạn tốc độ (≥ 1–2 giây mỗi request) để tránh bị chặn IP.

Máy local không có `pip` cho Python hệ thống. Luôn dùng `.venv/bin/python`.

Máy local **không có GPU NVIDIA**. `torch` trong `.venv` là bản CPU, cài bằng:
```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```
Không cài bản CUDA mặc định (~2,5 GB, vô ích ở máy này).

## 4. Kiến trúc graph của bài gốc (đã đọc trực tiếp từ code)

Các file gốc cần tham chiếu:
- `core/graph_construct/graph_db.py`
- `core/graph_construct/feature_graph.py`
- `core/LegalGraphRAG.py`
- `core/utils/util.py`

### 4.1. Một graph duy nhất, không phải 3 graph

- Graph là `networkx.MultiDiGraph`, lưu trong RAM, ghi ra file bằng pickle.
- Đây là **property graph**, không phải triple-store/RDF:
  - Mỗi node là một dict thuộc tính tùy ý.
  - Thuộc tính dạng list như `judge_dep` **không** tách thành các triple riêng.
- Có **4 loại node**:

| Node | Thuộc tính | Trường được embed |
|---|---|---|
| `Cases` | `description` (4 nhóm đặc trưng do LLM trích, ghép thành text), `caseId`, `crime[]`, `law[]` | `description` |
| `Laws` | `entry` (số điều), `description` (toàn văn điều), `crimes[]`, `judge_dep[]`, `related_laws[]`, `insights` (để trống, agent điền sau) | **chỉ** `description` |
| `Crimes` | `description` (chỉ tên tội) | `description` |
| `Cluster` | `summary` (LLM tóm tắt cụm), `top_crimes[]`, `top_crime_counts[]` | `summary` |

- **Các cạnh**:

| Cạnh | Chiều | Cách tạo |
|---|---|---|
| `RELATES_TO_LAW` | Case → Law | khớp số điều |
| `RELATED_CRIME` | Law → Crime | khớp tên tội: exact trước, rồi fuzzy theo chuỗi con; ghi `match_type` |
| `SIMILAR_TO` | Case → Case | kNN cosine top-3, ghi `score`. Code gốc tính O(n²) |
| `BELONGS_TO` | Case → Cluster | Louvain community detection; chọn case đại diện theo PageRank·0.7 + degree·0.3; LLM tóm tắt thành Cluster |

### 4.2. Cách truy vấn của bài gốc (`core/utils/util.py::analyze_case`)

Embedding **không** phải khâu quyết định cuối cùng. Truy vấn chạy qua 5 bước:

1. **Chuẩn hoá đầu vào về cùng khuôn với corpus.**
   - Tách vụ án theo từng bị cáo (`segment_case_text_withname`).
   - `get_features()` trích 4 nhóm đặc trưng.
   - `concat_feature_descriptions()` ghép lại thành text, rồi mới embed. **Không embed câu hỏi thô.**
   - **Đính chính (đọc lại `scripts/prepare_case_features.py`, 2026-10-01):** prompt khi dựng corpus **có kèm tội danh** ("关键词需要围绕被告罪名展开": từ khoá xoay quanh tội danh), còn prompt lúc truy vấn chỉ có diễn biến. Hai bên cùng khuôn đầu ra, nhưng prompt không giống hệt. Bản Việt làm theo đúng như vậy; án test không bao giờ được gợi ý tội danh.
2. **Hai nhánh tìm Case.**
   - `top_retrieve`: tìm top-5 Cluster theo cosine → LLM rerank cluster → tìm Case gần nhất trong cluster được chọn.
   - `direct_retrieve`: kNN trên toàn bộ Case.
   - Gộp kết quả, LLM rerank, giữ lại ≤ 3 case.
   - Đi theo cạnh `RELATES_TO_LAW` để lấy các Law liên quan.
3. **Nhánh "augment" (`retrieve_law`).**
   - LLM đọc fact thô và tự đoán tên tội (`RETRIEVE_LAW_PROMPT`).
   - Embed **tên tội** (cụm từ ngắn), so với node Crime, rồi đi ngược cạnh `RELATED_CRIME` để ra Law.
4. **`judge_law`.** LLM xác minh từng Law ứng viên có thật sự áp dụng cho vụ án không. Law nào không qua thì loại.
5. **`judge_crime_all`.** LLM ra kết luận tội danh.

**Hai bước còn thiếu trong sơ đồ Phase 4 cũ, phải thêm khi code Phase 4:**
- Bước 1: chuẩn hoá truy vấn về 4 nhóm đặc trưng trước khi embed.
- Bước 4: xác minh kiểu `judge_law`.

## 5. Trạng thái các phase

| Phase | Nội dung | Trạng thái |
|---|---|---|
| 0 | Nền tảng: `config.py`, `llm.py` (client OpenAI-compatible, cache đĩa theo hash prompt), `embedding.py`, `prompts/vi.py` | ✅ Xong |
| 1 | Tầng Law + Crime: `law/parse_blhs.py` → `judge_dep.py` → `link_guidance.py` → `build_law_crime.py`, CLI `scripts/build_law_layer.py` | ✅ Code xong và đã kiểm chứng. ⏳ `judge_dep` **chưa chạy thật** (chờ người dùng tự chạy với key) |
| 2 | Thu thập và làm sạch bản án | ✅ **Xong cho phạm vi thu hẹp** (mục 7.1): 257 án corpus + 40 án test, lấy từ ViCSR. Chương XVI (trừ Điều 173) chưa có dữ liệu |
| 3 | Tầng Case: trích đặc trưng, embedding, kNN, Louvain/Cluster, ráp graph hoàn chỉnh | ✅ **Xong** (2026-10-02). `outputs/hierargraph.pkl` có đủ 4 loại node. Còn vấn đề tóm tắt cụm (mục 9.2) |
| **4** | **Truy vấn (mục 4.2) và đo Recall@k của Điều luật và tội danh trên tập test** | 🔄 **Bước 1 xong:** baseline không dùng LLM (mục 9.3). Tiếp theo là các bước LLM |
| 5+ | Agent Researcher / Auditor / Adjudicator; mở rộng toàn bộ BLHS | Chưa làm |

### Kết quả đã kiểm chứng ở Phase 1 (file thật `data/raw/law/100_2015_QH13_296661.docx`)

- Parse được **426/426 Điều**. Trong đó **314 điều** có tiêu đề "Tội ...".
- Phần thứ hai có 4 điều không phải tội: **122, 352, 367, 392**. `is_crime_article` loại đúng 4 điều này.
- Chương XVI có đúng 13/13 điều (168–180). Chương XX có đúng 13/13 điều (247–259).
- **Lỗi dữ liệu đã xử lý:** một số đoạn dùng ký tự `Ð/ð` (Latin Eth, U+00D0/U+00F0) thay cho `Đ/đ` (U+0110/U+0111), ví dụ "Ðiều 317". Nếu không chuẩn hoá thì điều đó **mất mà không báo lỗi**. `normalize_text()` đã xử lý. Với file luật mới, luôn đối chiếu lại số lượng điều.
- **Dẫn chiếu chéo tìm được:**
  - Điều 172, 173, 174, 175 → Điều 168.
  - Điều 256 → Điều 255.
- **Cập nhật 2026-10-04: nguồn luật đã chuyển sang Văn bản hợp nhất** `data/raw/law/11_VBHN-VPQH_650257.docx` (người dùng cung cấp). Chi tiết ở mục 6. Các ghi chú bên dưới là về file bản gốc 2015.
- **Lưu ý về nguồn luật (cũ):** file `100_2015_QH13_296661.docx` là **Luật 100/2015/QH13 bản gốc**, chưa hợp nhất các lần sửa đổi:
  - Luật 12/2017/QH14.
  - Luật 86/2025/QH15, hiệu lực từ 01/7/2025.
  Dùng tạm được để thử cấu trúc, nhưng phải thay bằng bản hợp nhất trước khi dùng nghiêm túc.
- Văn bản hướng dẫn: `data/raw/guidance/guidance_manifest.json` chỉ là **danh sách đề xuất**, mọi mục đều ở trạng thái `can_xac_minh`. Chưa có nội dung text. `guidance_links.json` chưa tồn tại; khi chưa có file này, `link_guidance` chỉ gắn dẫn chiếu chéo.

## 6. Quyết định đã chốt

- **Không copy repo gốc.** Viết code mới, chỉ mượn ý tưởng và cấu trúc.
- **Node Law ở cấp Điều.** Khoản và điểm lưu làm thuộc tính. Ở luật Việt Nam, 1 Điều = 1 Tội, nên `RELATED_CRIME` khớp chính xác, không cần fuzzy.
- **Phần thứ nhất (Điều 1–107) không thành node**, nhưng vẫn được parse và lưu. Điều 51 và 52 (tình tiết giảm nhẹ, tăng nặng) sẽ cần cho tầng agent.
- **LLM gọi qua API OpenAI-compatible** (`llm.py`). Key đọc từ `.env`, xem mục 2.
- **Embedding:** `bkai-foundation-models/vietnamese-bi-encoder` (dẫn xuất từ PhoBERT, đã fine-tune cho retrieval).
  - **Không** dùng `vinai/phobert-base` gốc: đó là masked LM, không cho sentence embedding tốt.
  - Input phải tách từ bằng `pyvi`. Giới hạn 256 token; văn bản dài thì chia chunk rồi lấy trung bình.
  - Giữ backend `bge-m3` để so sánh ở Phase 4.
- **Giữ triết lý property graph** như bài gốc, không chuyển sang triple-store.
- **Luôn viết test trước khi tin số liệu.** Lỗi Ð/đ được phát hiện nhờ đối chiếu số lượng điều.
- **Văn bản hướng dẫn giữ nhãn "cần xác minh"** cho tới khi kiểm tra hiệu lực thật trên vbpl.vn.
- Người dùng trả lời **"không có ưu tiên"** cho cách lấy bản án. Claude tự chọn hướng hợp lý, có giải thích.
- **Nguồn luật = Văn bản hợp nhất số 11/VBHN-VPQH** (`data/raw/law/11_VBHN-VPQH_650257.docx`, chọn ngày 2026-10-04).
  - Gộp Luật 12/2017/QH14 và Luật 59/2024/QH15; **chưa gồm Luật 86/2025/QH15**. Khớp với luật mà các án ViCSR (2017–2022) áp dụng.
  - **20/26 điều trong phạm vi khác bản gốc 2015.** Ví dụ: 173, 174, 176 chỉ còn giống khoảng 40–50%; 249 có tiêu chí tái phạm mới và thêm XLR-11, lá khát vào danh mục.
  - Chỉ đổi tên 1 tội trong phạm vi: Điều 259.
  - Parser đọc ra 407 điều. Các điều 33, 69, 90–107 đã bị bãi bỏ; có thêm Điều 217a.
  - File có 403 chú thích sửa đổi `[n]`. Parser bỏ ký hiệu `[n]` trong câu và dừng đọc ở phần thân chú thích cuối file; trước đó cả 403 chú thích bị dán vào Điều 426.
  - `judge_dep` sinh từ bản 2015 **phải chạy lại**.
- **Dữ liệu bản án = ViCSR. Phạm vi thu hẹp còn 4 tội: 249, 251, 173, 247** (người dùng chọn ngày 2026-10-01: thu hẹp trước, mở rộng sau). Nhãn tội danh lấy lại từ câu tuyên án theo BLHS 2015, không dùng nhãn số gốc của ViCSR.

## 7. Phase 2 — đặc tả

**Mục tiêu:** biến bản án thô thành dữ liệu sạch cho Phase 3. Phase 2 không đụng tới graph.

**Đầu vào:**
- Bản án hình sự sơ thẩm của 26 tội nêu ở mục 1.
- Mục tiêu 50–200 án mỗi tội, tổng khoảng 1.000–3.000 án.
- Tối thiểu chấp nhận được: 20–30 án mỗi tội.

**Các bước:**
1. **Thu thập.**
2. **PDF/DOCX → text**, rồi tách 3 phần: *NỘI DUNG VỤ ÁN*, *NHẬN ĐỊNH CỦA TÒA ÁN*, *QUYẾT ĐỊNH*.
3. **Gắn nhãn** từ phần QUYẾT ĐỊNH: tội danh, điều/khoản/điểm, hình phạt. Dùng regex trước, không được thì dùng LLM.
4. **Chống lộ đáp án.** Xoá hoặc che các cụm như "phạm tội …", "theo Điều …" trong phần diễn biến, giống cách CAIL thay bằng `××`.
5. **Ẩn danh** tên, địa chỉ, CCCD, số tài khoản.
6. **Tách theo bị cáo.** Bài gốc dùng `CASE_SEG_PROMPT`.
7. **Chia tập** corpus/test theo từng tội, không có bản án nào nằm ở cả hai tập. Tham khảo `scripts/sample_source_cases.py` của bài gốc.

**Đầu ra:**
- `data/processed/cases_vn.json` (`vai_tro: "corpus"`)
- `data/processed/cases_vn_test.json` (`vai_tro: "test"`)

Mỗi bản ghi có dạng:
```json
{
  "id": "vn-000123",
  "bi_cao": "ẩn danh",
  "dien_bien": "... đã che đáp án, đã ẩn danh ...",
  "toi_danh": ["Tội trộm cắp tài sản"],
  "dieu_khoan": ["173.2.d"],
  "hinh_phat": {"tu_thang": 30},
  "nguon": "url hoặc tên dataset",
  "vai_tro": "corpus"
}
```

**Tiêu chí xong:**
- Đủ số lượng án tối thiểu cho từng tội.
- Mọi bản ghi đã qua bước 2–6.
- Kiểm tra bằng mắt ~20 bản ghi ngẫu nhiên: không còn lộ đáp án, không còn tên thật.
- Hai tập corpus và test không trùng nhau.

### 7.1. Kết quả Phase 2 (2026-10-01)

**Phạm vi đã chốt với người dùng:** "thu hẹp trước, mở rộng sau". Chỉ dùng 4 tội ViCSR có đủ án: **249, 251, 173, 247**. Các tội còn lại của Chương XVI/XX bổ sung sau, bằng cách cào congbobanan.

**Lệnh chạy** (không gọi LLM, ~30 giây):
```bash
.venv/bin/python scripts/build_cases.py
# tuỳ chọn: --articles 249 251 173 247 --test-per-crime 10 --corpus-max-per-crime 100 --seed 42
```
Code: `vn_legal_graph/cases/build_cases.py`. Đầu ra nằm trong `data/processed/`, thư mục này không commit; muốn có lại thì chạy lại lệnh trên.

**Pipeline thực tế:**
- 10.001 án.
- Loại trùng: −140.
- Loại án phúc thẩm: −363. Lý do: phần nội dung của án phúc thẩm chép lại bản án sơ thẩm.
- Gắn nhãn (`label_case`), giữ án có mọi tội nằm trong phạm vi:
  - −428 không gắn được nhãn;
  - −251 án ngoài phạm vi;
  - −18 án có thêm tội ngoài phạm vi.
- Lấy diễn biến:
  - Dùng phần `noi_dung`. Nếu phần đó lỗi font hoặc ngắn hơn 40 từ thì dùng `case_sumary`. −112 án không có diễn biến dùng được.
  - Cắt trước "cáo trạng số" / "kiểm sát viên" / "đề nghị hội đồng xét xử".
  - Che "tội <tên>" thành "tội ××" và "điều N" thành "điều ××".
- Lấy mẫu theo tội, tội hiếm làm trước: mỗi tội 10 án test, tối đa 100 án corpus.

**Kết quả:**

| Tội | Corpus | Test | Ghi chú |
|---|---|---|---|
| 249 | 159 | 18 | vượt trần 100 vì có án mang cả nhãn 249 và 251, được lấy theo 251 |
| 251 | 100 | 12 | |
| 173 | 41 | 10 | |
| 247 | 16 | 10 | |

Diễn biến dài trung vị ~600 từ, tối đa 4.602 từ. Kiểm tra tự động: không còn "tội <tên>" hay "điều <số>" nào lọt lại.

**Schema bản ghi** (mở rộng so với mục 7):
`id`, `nguon` ("ViCSR#<id>"), `nam`, `bi_cao`, `dien_bien`, `dien_bien_nguon` (`noi_dung` | `tom_tat`), `toi_danh` (tên đầy đủ), `dieu` ([249]), `dieu_khoan` (["249.1.c"]), `hinh_phat`, `cach_gan_nhan`, `nhan_goc` (nhãn số gốc của ViCSR, để đối chiếu), `vai_tro`.

**Lệch so với đặc tả mục 7, có chủ đích:**
- **Không tách theo bị cáo.** Việc này cần LLM (`CASE_SEG_PROMPT`). Mỗi bản án là một bản ghi, mang mọi tội của nó.
- **Không ẩn danh thêm.** ViCSR đã được tòa công bố với tên viết tắt ("phùng thanh h").
- **`hinh_phat` để `None`**, chưa trích xuất.
- Diễn biến là chữ thường, không dấu câu (do ViCSR). Mô tả hành vi như "có hành vi tàng trữ trái phép chất ma túy" được giữ lại, vì đó là tình tiết chứ không phải đáp án.

## 8. Nguồn dữ liệu bản án — đã tìm hiểu

### 8.1. ViCSR — ĐÃ CÓ (thư mục Google Drive người dùng gửi)

- Nguồn: <https://drive.google.com/drive/folders/1heahFSQ2DR5IU6OTuZPsE4z36q7TeICw> (thư mục "Dataset").
- Đã tải về `data/raw/dataset_drive/`. **Thư mục này nằm trong `.gitignore`, không commit** (150 MB).
- Paper: ViCSR, SIGIR 2026, DOI 10.1145/3805712.3808526. Tác giả: Minh-Hien Nguyen, Khanh Huyen Nguyen, Tan-Minh Nguyen, Hoang-Quynh Le, Thi-Hai-Yen Vuong (VNU-UET). License chưa rõ.

**Các file:**

| File | Kích thước | Nội dung |
|---|---|---|
| `law_shorten.txt` | 143 KB | 1.122 điều: số hiệu + tên điều |
| `law_detail.txt` | 1,7 MB | 1.122 điều: toàn văn |
| `case_sumary.txt` | 44 MB | 10.001 án: đoạn tóm tắt, phần lớn là "nội dung vụ án" |
| `case_detail.txt` | 150 MB | 10.001 án: toàn văn |
| `ground_truth.json` | 863 KB | `{case_id: [law_id, ...]}`, trung bình 7,1 nhãn mỗi án |

**Định dạng và ID:**
- Bản ghi có dạng `<id> [---] <text> [-/-]`.
- Văn bản viết thường. `case_detail` đã bị bỏ dấu câu. Tên người đã được viết tắt một phần (ví dụ "vũ tuấn t").
- Law ID 1–426 là BLHS (ID trùng số điều). 427–927 là BLTTHS (501 điều). 928–1122 là Luật Thi hành án hình sự.
- Hơn 90% án xử năm 2017–2019.

**Các vấn đề dữ liệu đã phát hiện (đã đối chiếu trên dữ liệu thật):**
1. **Lỗi ký tự `ð` thay cho `đ`**, y như file BLHS (2.244 chỗ trong `case_detail`), và **`ƣ` (U+01A3) thay cho `ư`** ("đƣợc", 23.907 chỗ). `normalize_text()` xử lý cả hai.
2. **Nhãn số trộn số điều BLHS 1999 và BLHS 2015.**
   - 755 án gắn "194", trong đó 750 án là án ma túy. Đây là Điều 194 của BLHS 1999. Ở BLHS 2015, Điều 194 là tội hàng giả là thuốc chữa bệnh.
   - Tương tự: 138 (trộm cắp, bản 1999), 136, 135, 139, và 46 (giảm nhẹ, bản 1999; 1.074 án).
3. **Nhãn gốc bị thổi phồng.** Có án gắn cả `[248, 249, 250, 251, 252]`, tức tội ma túy gộp của bản 1999 bị tách ra thành cả 4 điều. Vì vậy nhãn gốc của 248, 250, 252 **không đáng tin**.
4. **Cách đặt dấu thanh cũ "ma tuý"** (1.634 án) so với "ma túy" trong BLHS.
5. **Lỗi font cũ TCVN3/ABC** ở khoảng 500 án ("héi ång xđt xö", "ngµy"). Đôi khi chỉ hỏng phần tiêu đề.
6. **Án trùng:** 135 nhóm văn bản giống hệt nhau, thừa 140 án. 14 nhóm trong đó có nhãn gốc khác nhau. **Phải loại trùng trước khi chia corpus/test.**
7. Nhãn gốc đôi khi sai hẳn, ví dụ gắn 251 trong khi bản án không nhắc tới "mua bán".

**Loader `vn_legal_graph/cases/vicsr.py` gắn lại nhãn theo BLHS 2015 (`label_case`):**
- Cắt phần quyết định từ "vì các lẽ trên…". Không dùng chữ "quyết định" đứng một mình, vì nó cũng xuất hiện trong "khi quyết định hình phạt".
- Đọc câu tuyên án "tuyên bố bị cáo … phạm tội <tên>", kể cả câu có nhiều bị cáo, rồi khớp **tên tội dài nhất** với tên tội của BLHS 2015. Có chuẩn hoá dấu thanh, bảng tên rút gọn (247: "trồng cây thuốc phiện / cần sa"), và khớp gần đúng cho lỗi OCR.
- Phương án dự phòng: lấy số điều trong phần quyết định, chỉ chấp nhận khi tên tội theo BLHS 2015 của điều đó có xuất hiện trong bản án. Cách này tự loại số điều của bản 1999.
- Không dùng câu "về tội" (thường là tiền án hoặc tổng hợp hình phạt).

**Kết quả trên 10.001 án** (`.venv/bin/python scripts/vicsr_stats.py`, ghi ra `data/processed/vicsr_stats.json`):
- Gắn được nhãn 9.499 án: 8.307 qua câu tuyên án, 238 qua khớp gần đúng, 954 qua số điều có xác nhận tên. Không gắn được: 502 án.
- Khớp nhãn gốc: 8.095 án. Phần lệch chủ yếu đã giải thích được bằng các vấn đề 2, 3, 7 ở trên.
- Hạn chế đã biết, ngoài phạm vi: tên tội Điều 244 (động vật nguy cấp) bị khớp nhầm thành 410, vì `law_shorten` ghi tên 410 bị cụt ("vi phạm quy định về bảo vệ"), còn tên 244 trong đó là tên sau sửa đổi 2017.

**Số án cho 26 tội mục tiêu (nhãn mới, chưa loại trùng):**

| Chương | Điều | Số án |
|---|---|---|
| XX | 249 tàng trữ ma túy | **9.054** |
| XX | 251 mua bán ma túy | 150 |
| XX | 247 trồng cây có chất ma túy | 32 |
| XX | 248 sản xuất ma túy | 9 |
| XX | 250 vận chuyển ma túy | 5 |
| XX | 256, 258 | 3, 1 |
| XX | 252–255, 257, 259 | 0 |
| XVI | 173 trộm cắp | 51 |
| XVI | 175 lạm dụng tín nhiệm | 6 |
| XVI | 168, 174 | 1 mỗi điều |
| XVI | 169–172, 176–180 | 0 |

**Kết luận:** ViCSR lệch rất mạnh về Điều 249. **Chương XVI gần như không có dữ liệu**, trừ Điều 173. Nếu không cân bằng thì Recall@k vô nghĩa: luôn đoán 249 cũng đúng khoảng 95%. Bài gốc cũng gặp chuyện này và lấy mẫu theo từng tội (corpus tối đa 20 án/tội, test 5–10 án/tội).

### 8.2. `tmquan/anle-toaan-gov-vn` (HuggingFace)

- Cào từ anle.toaan.gov.vn: 1.963 văn bản, trong đó 1.155 là bản án.
- Có các trường `case_type` (gồm `hinh_su`), `pdf_url`, `detail_url`, `doc_code`. Nội dung là markdown.
- Chưa tải. Chỉ có ích nếu cần bổ sung án cho Chương XVI.

### 8.3. congbobanan.toaan.gov.vn

- Nguồn để tự cào nếu cần thêm án cho Chương XVI. Có bộ lọc loại án / cấp xét xử / tội danh, tải được PDF.
- Lưu ý lỗi SSL đã nêu ở mục 3.

## 9. Việc tiếp theo, theo thứ tự

### 9.1. Người dùng chạy (cần key), theo đúng thứ tự

```bash
# (a) Đặc trưng án: ~400k token. Thử trước, đọc kết quả, rồi chạy hết.
.venv/bin/python scripts/extract_case_features.py   # ~447k token; in báo cáo kiểm tra ở cuối

# (b) Dựng graph (không LLM; lần đầu tải model ~540 MB, ~1 phút trên CPU)
.venv/bin/python scripts/build_graph.py

# (c) Tóm tắt cụm: ~9k token
.venv/bin/python scripts/summarize_clusters.py

# (d) Dựng lại để gắn node Cluster (embedding lấy từ cache, rất nhanh)
.venv/bin/python scripts/build_graph.py

# (e) Không bắt buộc ngay: judge_dep thật cho 26 điều (ghi đè bản để trống)
.venv/bin/python scripts/build_law_layer.py --chapters XVI XX
```

Claude được tự chạy các bước không cần key: `--dry-run`, `build_graph.py`, `build_cases.py`, `pytest`.

**Model và nhà cung cấp:**
- **Thứ tự chọn key:** `LLM_API_KEY` (kèm `LLM_PROVIDER`), rồi tới `DEEPSEEK_API_KEY`, rồi tới `OPENAI_API_KEY`.
- **Từ 2026-10-05 người dùng có `DEEPSEEK_API_KEY`, nên các lần chạy LLM mới dùng DeepSeek:**
  - base URL `https://api.deepseek.com`; **model mặc định `deepseek-flash`** (DeepSeek-V4.1-Flash, người dùng chọn); đổi sang `LLM_MODEL=deepseek-v4-pro` (DeepSeek-V4-Pro-0813) nếu cần.
  - Theo tài liệu DeepSeek tra ngày 2026-10-05: không còn `deepseek-chat` hay `deepseek-reasoner`; cả hai model đều bật thinking mặc định.
  - **Thinking được tắt** (`extra_body={"thinking": {"type": "disabled"}}`) trừ khi đặt `LLM_THINKING=enabled`. Lý do: các câu trả lời đều ngắn, thinking bỏ qua `temperature`, và tài liệu không nói `max_tokens` có tính cả phần suy nghĩ hay không.
- Đặc trưng án (Phase 3) và `judge_dep` đã chạy bằng `gpt-4o-mini`. Chỉ các lần chạy judge từ đây mới dùng DeepSeek.
- Kết quả `judge_retrieval.py` giờ ghi vào `outputs/judge_law_<mode>[_khong_huong_dan]_<model>.json`. Các file cũ đã đổi tên thành `..._gpt-4o-mini.json`.

**Quyền chạy:** bộ phân loại an toàn của Claude Code (chế độ auto) **chặn Claude chạy các lệnh gọi LLM**, dù người dùng đã bảo chạy. Người dùng tự chạy, hoặc thêm quy tắc `allow` cho đúng các script đó vào `.claude/settings.json`.

**Lần chạy thử 1 (2026-10-02, `--limit 5`, 10 án, đều là Điều 247) phát hiện LLM bịa thông tin:**
- "không thành khẩn khai báo" ở 6/10 án trong khi diễn biến không hề nói tới việc khai báo. Phần diễn biến bị cắt trước đoạn tại phiên tòa, nên LLM tự đoán.
- "giá trị lớn" chép từ câu ví dụ trong prompt.
- Có chi tiết cá nhân lọt vào ("sinh năm 1968", "có vợ").

→ Đã thêm vào `GET_CASE_FEATURES_PROMPT` một mục "Nguyên tắc bắt buộc": chỉ trích những gì văn bản nêu, không nêu thì để mảng rỗng. **Đây là chỗ khác với prompt gốc.** Cần chạy thử lại (`--per-crime 2`) và đọc kết quả trước khi chạy toàn bộ.

**Sửa bộ cắt diễn biến sau lần thử 1:**
- Cắt tại marker **sớm nhất** trong mọi mẫu. Trước đó code dừng ở mẫu đầu tiên có khớp, nên án 362 giữ lại câu "đại diện viện kiểm sát … truy tố".
- Thêm mẫu "viện kiểm sát … truy tố … về tội".
- Che cả tên tội bị vỡ chữ do OCR, bằng bộ khớp gần đúng.
- Còn 4/297 bản ghi giữ câu truy tố, nhưng tên tội và số điều đã được che: 517, 653, 2625 có câu này nằm trong 40 từ đầu; 4217 có chữ bị vỡ.

**Lần chạy thử 2 (`--per-crime 2`, 32 án), sau khi thêm "Nguyên tắc bắt buộc":**
- "không thành khẩn khai báo" bịa ra: từ 6/10 xuống 0. Thái độ không có trong văn bản: còn 1/32.
- Nhưng **"giá trị lớn" xuất hiện ở 20/32 án**, phần lớn là án ma túy; 9 án trong đó văn bản không hề nêu giá trị. Thêm 3 án có chi tiết cá nhân, trong đó 1 án lộ cả họ tên người thân.
- Nguyên nhân: cả phần ví dụ lẫn phần giải thích trong prompt đều gợi ý "giá trị lớn". Bài gốc làm vậy vì "数额较大" là thuật ngữ pháp lý của Trung Quốc, còn BLHS Việt Nam định khung theo khoảng giá trị (Điều 173) hoặc khối lượng ma túy (Điều 249).
- → **Prompt v3:**
  - ghi giá trị hoặc khối lượng **theo khoảng, đúng như văn bản nêu**;
  - cấm các cụm chung chung như "giá trị lớn";
  - cấm ghi tên người;
  - bỏ "giá trị lớn" và "tự thú" khỏi phần ví dụ.
- Thêm `audit_features()` và `extract_case_features.py --audit` (không gọi LLM) để gắn cờ các đặc trưng không có căn cứ trong văn bản. Đây là bộ lọc theo từ khoá, chỉ dùng để chỉ ra án cần xem lại.

**Lần chạy thử 3 (prompt v3, 32 án):**
- Bộ kiểm tra tự động: corpus 0 cờ; test có 3 án bị cờ `chi_tiet_ca_nhan` ("sinh năm …"). Không còn "giá trị lớn".
- **Đối chiếu tay khối lượng ma túy với văn bản:** khớp ở 13/13 án kiểm tra, kể cả các con số tổng cộng (2078: 0,155 + 0,038 = 0,193 gam).
- **Giá trị tài sản:** LLM tự đặt ranh giới khoảng (6150: "3 đến dưới 15 triệu" cho giá trị thật 13 triệu); có án lẫn giá mua ma túy với giá trị tài sản (440).
- → **Prompt v4:** ghi đúng con số văn bản nêu, không tự đặt khoảng.
- → `sanitize_features()` **lọc bằng code** chi tiết cá nhân (sinh năm, quan hệ gia đình) và biển số xe sau khi LLM trả về. Cách này chắc hơn sửa prompt thêm.
- → Kết luận: đủ tốt để chạy toàn bộ (~447k token). Sau khi chạy xong, đọc báo cáo kiểm tra và lấy mẫu vài án để đọc tay.

**Chạy toàn bộ (2026-10-02, prompt v4, `gpt-4o-mini`):**
- 297/297 án đọc được JSON, 0 án thiếu hành vi phạm tội.
- Bộ kiểm tra tự động chỉ gắn cờ 1 án (4360). Đó là lỗi diễn đạt: "tài sản trị giá 0,8428 gam methamphetamine", con số có thật trong văn bản.
- Đọc tay 5 án ngẫu nhiên: đều đúng trọng tâm.
- Mô tả đặc trưng dài trung vị 47 từ (min 8, max 102).

**Graph dựng từ đặc trưng thật** (`outputs/hierargraph.pkl`, 38 giây trên CPU):
- 26 Law, 26 Crime, 257 Case; 316 cạnh `RELATES_TO_LAW`, 771 cạnh `SIMILAR_TO`.
- **Chất lượng kNN:** 92,2% cạnh `SIMILAR_TO` nối 2 án có chung tội, so với 53,1% nếu ghép ngẫu nhiên. Theo tội: 247 đạt 100%, 173 đạt 97%, 249 đạt 94%, 251 đạt 90%.
- **10 cụm Louvain** (11–42 án):
  - Cụm 9 thuần Điều 247 (16/16 án).
  - Cụm 6 phần lớn là Điều 173 (35/37), cộng các án vừa trộm cắp vừa ma túy.
  - Án 249 và 251 chia ra 7 cụm trộn lẫn nhau. Điều này dễ hiểu, vì hành vi gần nhau và có 59 án mang cả hai nhãn.

**Tóm tắt cụm (người dùng chạy, 10 cụm, ~8k token) — vấn đề cần xử lý ở Phase 4:**
- 8/10 cụm nhận tóm tắt gần như giống hệt nhau ("Nhóm hành vi phạm tội: Tội phạm liên quan đến (chất) ma túy"). Cosine giữa các node Cluster của 8 cụm ma túy là 0,92–1,0 (trung bình 0,958).
- Hai cụm còn lại có tóm tắt riêng: cụm 6 "chiếm đoạt tài sản và tàng trữ trái phép chất ma túy", cụm 9 "trồng cây chứa chất ma túy".
- Nguyên nhân: prompt gốc yêu cầu "một loại khái quát ở mức cao". Với CAIL có hàng trăm tội, cách này phân biệt được các cụm. Ở phạm vi 4 tội, trong đó 3 tội là ma túy, các bản tóm tắt bị dồn về cùng một câu.
- **Hệ quả:** nhánh `top_retrieve` (truy vấn → Cluster → Case) gần như không chọn được cụm ma túy nào cụ thể. Gánh nặng dồn hết sang nhánh `direct_retrieve`.
- **Đề xuất cho Phase 4:**
  - Giữ bản tóm tắt theo đúng bài gốc làm baseline.
  - Thêm một biến thể "nêu đặc điểm phân biệt cụm này với các cụm khác" làm ablation, rồi đo xem có cải thiện không.
  - Chi phí thêm khoảng 8k token.

### 9.2. Phase 3 — các quyết định và kết quả chạy thử

- **Code:** `vn_legal_graph/graph/graph_db.py` (class `HierarGraph`), `vn_legal_graph/graph/build.py`, CLI `scripts/build_graph.py` và `scripts/summarize_clusters.py`.
- **ID node** cố định theo loại: `law:249`, `crime:249`, `case:vicsr-123`, `cluster:3`.
- **Embedding:** một ma trận chuẩn hoá cho mỗi loại node; tìm kiếm bằng phép nhân ma trận.
- **Cache embedding** ở `.cache/emb/`, khoá theo (model, văn bản).
- **Giữ y như bài gốc:**
  - bỏ các án không có "hành vi phạm tội";
  - chọn đại diện cụm theo 0,7·PageRank + 0,3·degree (trong thực tế degree lấn át);
  - chạy Louvain và PageRank trên toàn graph (gồm cả Law và Crime);
  - degree tính trên multigraph có hướng.
- **An toàn dữ liệu:**
  - `build_base_graph` từ chối án có `vai_tro != "corpus"`.
  - Bản tóm tắt cụm chỉ được gắn khi đầu vào khớp nguyên văn, để tránh gắn nhầm bản tóm tắt cũ sau khi graph thay đổi.
- **Model embedding** (đã đọc model card): PhoBERT-base-v2, 768 chiều, Apache-2.0, có huấn luyện trên Zalo Legal 2021. Đầu vào phải tách từ trước (đã làm bằng `pyvi`).
  - Đoạn 180 từ của các điều luật dài tối đa 216 token, dưới giới hạn 256, nên không bị cắt ngầm.
  - Kiểm tra thô: câu về ma túy gần Điều 249 hơn Điều 173 (0,42 so với 0,24), câu về trộm cắp thì ngược lại.
- **Chạy thử với đặc trưng giả** (40 từ đầu của diễn biến, chỉ để kiểm tra code):
  - 309 embedding; 26 Law, 26 Crime, 257 Case;
  - 316 cạnh `RELATES_TO_LAW` (59 án có 2 tội), 771 cạnh `SIMILAR_TO`;
  - 12 cụm; sau khi gắn tóm tắt giả thì có 12 node Cluster và 257 cạnh `BELONGS_TO`.
  - **Số cụm và chất lượng cụm phải xem lại khi có đặc trưng thật.**

### 9.3. Phase 4 — bước 1: baseline không dùng LLM (2026-10-02)

**Lệnh** (không LLM, ~1 phút): `.venv/bin/python scripts/evaluate_retrieval.py` → `outputs/retrieval_eval.json`.
**Code:** `vn_legal_graph/retrieval/search.py`, `vn_legal_graph/retrieval/metrics.py`.

**Thiết lập:**
- **Truy vấn:** đặc trưng LLM của án test (không gợi ý tội danh), embed cùng model và cùng định dạng với node Case.
- **Lấy án:** top-5 án. Điều luật xếp theo thứ tự hạng của án, như bài gốc.
- **Đi qua cụm:** lấy top-2 cụm theo cosine. Bài gốc dùng LLM để xếp hạng lại cụm.
- **Dữ liệu test:** 40 án; theo điều: 173: 10, 247: 10, 249: 18, 251: 12. Có 8 án nhiều tội.

| Cách | R@1 | R@2 | R@3 | Hit@1 | R@1: 173 / 247 / 249 / 251 |
|---|---|---|---|---|---|
| Tần suất (không nhìn án) | 0,34 | 0,57 | 0,75 | 0,45 | 0 / 0 / 1,00 / 0 |
| **Tìm án trực tiếp** | **0,79** | **0,96** | 0,97 | **0,90** | 0,70 / 1,00 / 0,56 / 0,75 |
| Đi qua cụm | 0,72 | 0,96 | 1,00 | 0,82 | 0,70 / 1,00 / 0,61 / 0,42 |
| So thẳng với điều luật | 0,44 | 0,45 | 0,64 | 0,45 | 0,40 / 1,00 / 0,06 / 0,25 |
| Tìm án trực tiếp, diễn biến thô (bỏ trích đặc trưng) | 0,69 | 0,96 | 0,99 | 0,80 | 0,70 / 1,00 / 0,56 / 0,42 |

**Đọc kết quả:**
- **Mọi lỗi top-1 đều là nhầm giữa 249 (tàng trữ) và 251 (mua bán).**
  - Tìm án trực tiếp: 4 án đúng là 249 bị đoán thành 251.
  - Đi qua cụm: lỗi theo cả hai chiều (249→251 4 án, 251→249 3 án).
  - Ở án một tội, tìm án trực tiếp đúng top-1 28/32. Ở án nhiều tội, top-1 luôn thuộc tập điều đúng.
- **Bước trích đặc trưng có tác dụng:** R@1 tăng từ 0,69 lên 0,79, chủ yếu nhờ Điều 251 (0,42 lên 0,75).
- **Đi qua cụm kém hơn tìm trực tiếp**, đúng như dự đoán: 8 bản tóm tắt cụm ma túy gần như giống hệt nhau (mục 9.2).
- **So thẳng với điều luật rất kém ở 249** (0,06). Đó là lý do bài gốc đi qua án tương tự chứ không so trực tiếp với điều luật.
- **Cảnh báo:**
  - Tập test nhỏ (40 án); một án đổi kết quả là R@1 của một điều đổi 6–10 điểm.
  - Nhánh đi qua án chỉ trả về được 4 điều có án trong corpus. R@3 gần 1 phần lớn là do không gian ứng viên hẹp. **R@1 mới là chỉ số có ý nghĩa.**

### 9.4. Phase 4 — bước 2: judge_law (code xong, chờ người dùng chạy)

**`judge_dep` thật, lần chạy đầu (người dùng, 2026-10-02):**
- 23/26 điều có câu hỏi, chất lượng tốt. Ví dụ Điều 173 có đủ các mốc 2 triệu và 50 triệu cùng các trường hợp tái phạm.
- **Điều 249, 250, 252 bị cắt cụt** ở giới hạn 1.024 token (~3.180 ký tự): điều luật ma túy sinh ra 30–40 câu hỏi.
- Đã sửa (commit `19aa1e1`):
  - `judge_dep` được trả lời tới 4.096 token.
  - **`llm.py` không cache câu trả lời bị cắt** (`finish_reason == "length"`). Trước đó bản bị cắt nằm trong cache và lần chạy lại sẽ nhận lại đúng bản đó.
  - **→ Người dùng cần chạy lại** `build_law_layer.py --chapters XVI XX`. Cả 26 điều được gọi lại vì khoá cache đã đổi; tốn rất ít.

**Code:**
- `vn_legal_graph/judge/judge_law.py` và các prompt `JUDGE_*` trong `prompts/vi.py`, port từ `core/judge/judge_law.py` của bài gốc.
- CLI `scripts/judge_retrieval.py`. Đầu vào là xếp hạng của `outputs/retrieval_eval.json`.

**Cách chạy:**
- Xét top-3 điều của cách "tìm án trực tiếp".
- Xếp lại danh sách: điều được chấp nhận lên trước, điều bị bác xuống sau; thứ tự trong mỗi nhóm giữ nguyên.
- So Recall@k trước và sau. Báo thêm bảng chéo: điều đúng/sai (theo nhãn) × chấp nhận/bác.

**Hai chế độ:**
- `trung-thanh`: đúng bài gốc, 1 lần gọi cho mỗi yếu tố `judge_dep`, cộng 1 lần quyết định cuối.
- `gop`: biến thể, hỏi mọi yếu tố của một điều trong 1 lần gọi, trả về mảng JSON.

**Ước lượng chi phí** (40 án, 72 lần xét, khi chưa có `judge_dep` của 249):
- `trung-thanh`: 1.208 lần gọi, ~2,5 triệu token.
- `gop`: 116 lần gọi, ~0,26 triệu token.

**Khác bài gốc:**
- Câu trả lời yếu tố không phải true/false được giữ riêng là "không rõ". Bài gốc coi là "không true".
- Văn bản vụ án là `dien_bien`, cắt ở 6.000 ký tự.

**Lệnh cho người dùng:**
```bash
.venv/bin/python scripts/build_law_layer.py --chapters XVI XX     # sửa judge_dep 249/250/252
.venv/bin/python scripts/judge_retrieval.py --dry-run             # xem lại chi phí
.venv/bin/python scripts/judge_retrieval.py --mode gop --per-crime 2
```

**Lần chạy lại `judge_dep` (2026-10-04):** đủ 26 điều; 249: 41, 250: 45, 252: 43 câu hỏi.

**Lần thử `judge_law --mode gop --per-crime 2` (16 án, 31 lần xét) — lỗi định dạng:**
- R@1 không đổi (0,67 → 0,67), vì **22/31 câu trả lời gộp không đọc được**. `gpt-4o-mini` trả đúng dạng JSON nhưng **đếm sai số phần tử** (43/41, 35/36, 34/36), mà code đòi đúng số lượng nên bỏ cả câu trả lời.
- Hậu quả: LLM ra kết luận cuối gần như mù, và 8 điều đúng bị bác.
- Ở 9 lần đọc được: 8/9 điều đúng được chấp nhận.
- → **Sửa:** prompt gộp trả về object có khoá theo số thứ tự (`{"1": true, ...}`); parser `parse_numbered_bools` coi khoá thiếu là "không rõ" thay vì bỏ cả câu trả lời. Cần chạy thử lại.
- Lưu ý: R@1 trước khi xét của mẫu 16 án này là 0,67, thấp hơn 0,79 của cả 40 án, vì `--per-crime` lấy mẫu theo tổ hợp nhãn nên có nhiều án nhiều tội hơn.

**Lần thử 2 (định dạng có số thứ tự):**
- 0 lỗi đọc, 0/1.050 yếu tố "không rõ".
- Nhưng **R@1 giảm từ 0,67 xuống 0,60** (1 án bị hỏng: 2078), và **8/23 điều đúng bị bác**.
- Ở cả 8 lần bác sai, yếu tố cơ bản ("Có tàng trữ trái phép chất ma túy không?") được trả lời **true**, nhưng 37–39 câu về tình tiết định khung tăng nặng là false, nên bước kết luận cuối ra "không áp dụng".
- → **Sửa `JUDGE_LAW_FINAL_PROMPT`:** điều luật áp dụng khi thoả yếu tố cấu thành cơ bản (khoản 1); tình tiết định khung không bắt buộc. **Đây là chỗ khác prompt gốc.**
- Phần trả lời từng yếu tố đã có trong cache, nên chạy lại chỉ tốn 31 lần gọi kết luận.

**Lần thử 3 (sau khi sửa prompt kết luận):**
- R@1 0,67 → 0,67 (không đổi).
- Điều đúng: chấp nhận 18 / bác 5. **Điều sai: chấp nhận 6 / bác 2**, tức là judge_law gần như chấp nhận mọi thứ.
- **Không phân biệt được 249 và 251**, nơi tập trung mọi lỗi của retrieval. Hai nguyên nhân thấy được trong các câu trả lời:
  1. Án mua ma túy về để tự dùng (1385, 1463; nhãn 249) vẫn được trả lời true cho "Có mua bán trái phép chất ma túy không?". LLM coi "mua để dùng" là "mua bán".
  2. Án 783 (nhãn 251): yếu tố "Có nhằm mục đích mua bán … không?" của Điều 249 được trả lời **true**, nhưng bước kết luận vẫn chấp nhận 249. Câu hỏi đã mất đi ý phủ định của điều luật ("**mà không** nhằm mục đích mua bán …").
- Điều này gợi ý rằng thứ thiếu là **kiến thức hướng dẫn áp dụng** (phân biệt tàng trữ và mua bán theo mục đích). Ở bài gốc, phần này đến từ `related_laws` (giải thích tư pháp). Ở đây `guidance_links.json` vẫn còn trống.
- **Cần người dùng quyết định hướng đi tiếp** (xem các phương án trong cuộc trò chuyện).

**Nguồn luật mới (2026-10-04), xem mục 6:**
- Phải chạy lại `build_law_layer.py --chapters XVI XX` (LLM, người dùng chạy), vì nội dung điều luật đã đổi.
- Sau đó Claude chạy lại `build_graph.py` (embedding của node Law đổi; node Case dùng lại cache) và `evaluate_retrieval.py`.
- Cách "so thẳng với điều luật" sẽ đổi kết quả; cách "tìm án trực tiếp" thì không.

**Câu hỏi còn mở về phân biệt 249 và 251** (tra cứu ngày 2026-10-04):
- **Không có văn bản hướng dẫn nào đang có hiệu lực** cho BLHS 2015 về định nghĩa "mua bán" và "tàng trữ" chất ma túy.
  - TTLT 17/2007 (sửa bởi TTLT 08/2015) hướng dẫn BLHS 1999, đã hết hiệu lực nhưng vẫn được tham khảo trong thực tiễn.
  - Nghị quyết HĐTP về tội phạm ma túy vẫn ở dạng dự thảo; có góp ý tới tháng 11/2024.
  - Tạp chí Kiểm sát viết: "chưa có hướng dẫn cụ thể đối với các tội phạm về ma túy của BLHS năm 2015".
- **Người dùng đã chốt (2026-10-04):** dùng câu chữ Điều 249 cộng với định nghĩa "mua bán" và "tàng trữ" của TTLT 17/2007, gắn nhãn "hướng dẫn BLHS 1999, chỉ tham khảo".
  - **Đã có file**, do người dùng tải về: `data/raw/guidance/17_2007_TTLT-BCA-VKSNDTC-TANDTC-BTP_m_61683.docx` và `08_2015_TTLT-BCA-VKSNDTC-TANDTC-BTP_m_295981.docx`.
    - Lần tải đầu, người dùng lấy nhầm `01_2017_TTLT-VKSNDTC-TANDTC-BCA-BTP` (văn bản về giám định tư pháp vụ án tham nhũng, kinh tế). File này **không dùng**, vẫn nằm untracked trong `data/raw/law/`.
  - **`vn_legal_graph/law/guidance_ttlt.py`** trích **nguyên văn theo số mục** phần II mục 3 (Điều 194 của BLHS 1999) vào `data/raw/guidance/guidance_links.json`:
    - 3.1 (tàng trữ, "mà không nhằm mục đích mua bán…") → Điều 249;
    - 3.2 (vận chuyển; giữ hộ mà biết mục đích mua bán thì là đồng phạm mua bán) → Điều 250, 251;
    - 3.3 (7 hành vi "mua bán", đều "nhằm bán") → Điều 251, 249;
    - 3.4 (chiếm đoạt) → Điều 252;
    - 3.7 điểm c (mua hộ ma túy để sử dụng) → Điều 249, 251; điểm d → Điều 249, 250.
  - **TTLT 08/2015 không sửa các mục trên.** Nó chỉ sửa mục I.1.1, I.1.4 và bãi bỏ điểm đ mục 3.7; điểm đ không được dùng.
  - Trường `from` của mỗi bản ghi đều ghi rõ: "hướng dẫn BLHS 1999 Điều 194, nay tương ứng Điều 249–252 BLHS 2015; văn bản đã hết hiệu lực, chỉ dùng tham khảo".
  - **Đã gắn vào tầng Law** bằng cách chạy `link_guidance` và `build_law_crime` trực tiếp, không gọi LLM.
  - **Sửa lỗi:** phần tài liệu bổ trợ của Điều 249 mở đầu bằng toàn văn Điều 248 (điều được dẫn chiếu, ~2.000 ký tự), nên khi cắt ở 2.000 ký tự thì mất hết phần TTLT. `render_related` giờ đặt văn bản hướng dẫn lên trước và cắt ở 6.000 ký tự.
  - Thêm `judge_retrieval.py --no-guidance` (bỏ phần TTLT) để so sánh có và không có hướng dẫn.
  - **Đã làm (từ câu chữ Điều 249):** thêm quy tắc 4 vào `JUDGE_LAW_FINAL_PROMPT`. Nếu điều luật có điều kiện loại trừ và vụ án thoả đúng yếu tố bị loại trừ, thì điều luật không áp dụng.
- **Sau khi đổi sang nguồn luật mới (Claude đã chạy):**
  - `judge_dep` mới đủ 26 điều (249: 42 câu hỏi, có XLR-11).
  - Graph dựng lại; 21 embedding phải tính mới.
  - Retrieval: các cách đi qua án không đổi (tìm trực tiếp R@1 0,79). "So thẳng với điều luật": R@1 0,44 → 0,45, R@2 0,45 → 0,65.
- **Ablation đề xuất:** chạy `judge_law --mode gop --per-crime 2` (a) chỉ với quy tắc loại trừ, (b) sau khi thêm TTLT, rồi so sánh.

**Lần thử 4 (có quy tắc loại trừ; có và không có TTLT, `--per-crime 2`, 16 án):**
- Cả hai cấu hình đều cho R@1 0,67 → 0,67. Các thay đổi ở top-1 chỉ xảy ra trong án nhiều tội và vẫn nằm trong tập điều đúng.
- Quy tắc loại trừ làm judge chặt hơn: điều sai được chấp nhận giảm từ 6 xuống 1, nhưng điều đúng bị bác tăng từ 5 lên 10–11.
- **TTLT không tạo khác biệt đo được** (13 so với 12 điều đúng được chấp nhận).
- **9/11 điều đúng bị bác thuộc án nhiều tội**, chủ yếu là 249 trong án có cả 249 và 251. Nguyên nhân là **không tách theo bị cáo**: bài gốc chạy `segment_case_text_withname` (mỗi bị cáo một mô tả) trước khi judge, còn ở đây judge xét cả bản án. Bị cáo A tàng trữ, bị cáo B mua bán, nên quy tắc loại trừ bác nhầm 249.
- **Mẫu `--per-crime 2` không phù hợp để đo sửa lỗi 249/251:** trong 4 án sai top-1 trên cả 40 án (1463, 2119, 2196, 8265; đều là 249 bị đoán thành 251), mẫu chỉ có 1463.
- → Bước tiếp theo: chạy judge trên đủ 40 án, và/hoặc port bước tách theo bị cáo.

**Chạy đủ 40 án (`judge_law --mode gop`, có TTLT, `gpt-4o-mini`, 2026-10-05):**

| | trước khi xét | sau khi xét |
|---|---|---|
| R@1 | 0,792 | **0,767** |
| R@2 | 0,963 | 0,963 |
| Hit@1 | 0,900 | 0,875 |
| R@1 theo điều 173 / 247 / 249 / 251 | 0,70 / 1,00 / 0,56 / 0,75 | 0,80 / 1,00 / **0,39** / 0,83 |

- **Không sửa được án nào trong 4 án sai top-1** (1463, 2119, 2196, 8265). **Làm hỏng thêm 1 án** (3110: 249 đang đúng, sau khi xét thì 251 lên đầu).
- **Chẩn đoán: bước trả lời từng yếu tố làm đúng, bước kết luận cuối làm sai.**
  - Ở cả 4 án sai và án 3110, các yếu tố của 249 đều đúng như văn bản: "Có tàng trữ…" là true; "Heroine/Methamphetamine… từ 0,1 gam đến dưới 05 gam" là true; "Có nhằm mục đích mua bán…" là false; các tình tiết tăng nặng là false.
  - Dù vậy `JUDGE_LAW_FINAL_PROMPT` vẫn trả "false": 2 yếu tố đúng giữa 40 yếu tố sai bị đọc thành "không áp dụng", kể cả khi prompt đã dặn tình tiết định khung không bắt buộc.
  - Lỗi ở mức yếu tố còn lại: án 1463 và 2196 vẫn chấp nhận 251. LLM coi "mua về để sử dụng" là "mua bán", dù có TTLT mục 3.3.
- Tổng hợp quyết định, chia theo án một tội / án nhiều tội:
  - án một tội: điều đúng nhận 24 / bác 8, điều sai nhận 5 / bác 18;
  - án nhiều tội: điều đúng nhận 6 / bác 9, điều sai bác 2.
- **Kết luận tạm:** với `gpt-4o-mini`, bước judge_law như đã port không cải thiện truy xuất. Điểm yếu chính là lời gọi tổng hợp cuối.
- **Các hướng có thể làm** (chờ người dùng chọn):
  - (a) Thay lời gọi tổng hợp bằng luật trong code, dựa trên nhãn của từng câu hỏi `judge_dep` (cơ bản / định khung / loại trừ). Khác bài gốc.
  - (b) Dùng model mạnh hơn cho judge (đổi `LLM_MODEL`), như một ablation.
  - (c) Ghi nhận kết quả và chuyển sang các bước khác (rerank, `retrieve_law`, tách theo bị cáo).

**Chạy đủ 40 án với `deepseek-flash` (gop, có TTLT, thinking tắt, 2026-10-05) — KẾT QUẢ CHÍNH:**

| | chỉ retrieval | + judge `gpt-4o-mini` | **+ judge `deepseek-flash`** |
|---|---|---|---|
| R@1 | 0,792 | 0,767 | **0,892** |
| R@2 | 0,963 | 0,963 | 0,963 |
| Hit@1 | 0,900 | 0,875 | **1,000** (40/40) |
| R@1 điều 249 | 0,56 | 0,39 | **0,78** |
| điều sai được chấp nhận | — | 5/25 | **0/25** |
| điều đúng bị bác | — | 17/47 | **6/47** |

- **Sửa được cả 4 án sai top-1** (1463, 2119, 2196, 8265): bác 251, chấp nhận 249. Không làm hỏng án nào.
- 6 điều đúng bị bác: 5 nằm trong án nhiều tội (do chưa tách theo bị cáo), 1 trong án một tội (2078, Điều 251; top-1 vẫn đúng).
- R@1 riêng điều 173 giảm 0,70 → 0,60 chỉ vì cách đo: ở án 10971 (3 tội), 251 lên đầu thay 173. Hit@1 vẫn 40/40.
- **Kết luận:** lỗi ở bước tổng hợp cuối của `gpt-4o-mini` là lỗi **năng lực model**, không phải lỗi thiết kế. Với `deepseek-flash`, judge_law như bài gốc (cộng 2 quy tắc đã thêm và TTLT) cải thiện R@1 thêm 10 điểm.
- **Lưu ý:** chỉ có 40 án test, 18 trong số đó là Điều 249; một án đổi kết quả làm R@1 tổng đổi 2,5 điểm.
- Các phần khác của pipeline (đặc trưng, `judge_dep`) vẫn chạy bằng `gpt-4o-mini`.

**Ablation hướng dẫn với `deepseek-flash` (`--no-guidance`, 40 án, 2026-10-05):**

| cấu hình | R@1 | R@2 | Hit@1 | R@1 249 | R@1 251 | điều sai nhận | điều đúng bác |
|---|---|---|---|---|---|---|---|
| chỉ retrieval | 0,792 | 0,963 | 0,900 | 0,56 | 0,75 | — | — |
| `gpt-4o-mini` + TTLT | 0,767 | 0,963 | 0,875 | 0,39 | 0,83 | 5/25 | 17/47 |
| `deepseek-flash`, không TTLT | 0,867 | 0,963 | 0,975 | 0,78 | 0,75 | 1/25 | 6/47 |
| `deepseek-flash` + TTLT | **0,892** | 0,963 | **1,000** | 0,78 | 0,83 | 0/25 | 6/47 |

- **Phần lớn mức tăng đến từ judge_law với model đủ mạnh.** Không có TTLT vẫn sửa được cả 4 án sai 249 → 251.
- **TTLT chỉ đổi kết quả ở đúng 1 án** (2078, nhãn 251):
  - Không có TTLT: 249 bị chấp nhận nhầm.
  - Có TTLT: cả 249 lẫn 251 đều bị bác, nên thứ tự quay về thứ tự retrieval (251 đứng đầu, đúng).
  - → Với 40 án test, **chưa đủ bằng chứng để kết luận TTLT có ích**. Cần tập test lớn hơn.

### 9.5. Sau đó

1. Port bước LLM xếp hạng lại án và cụm (`RERANK_*`), cùng nhánh `retrieve_law` (LLM đoán tên tội → Crime node → Law).
2. Ablation tóm tắt cụm theo kiểu "nêu đặc điểm phân biệt" (mục 9.2).
3. **Mở rộng:** cào congbobanan cho Chương XVI và các tội ma túy hiếm. Lưu ý lỗi SSL ở mục 3.

## 11. Thử nghiệm hỏi–đáp pháp luật (questions.xlsx) — từ 2026-10-05

**Bối cảnh:**
- Người dùng thêm `data/raw/questions.xlsx`: 231 câu hỏi–đáp của luatvietnam.vn (197 câu thuộc mục Hình sự), gồm tiêu đề, câu hỏi, đáp án của luật sư và URL.
- File này **chưa commit**, chờ người dùng quyết định.
- Yêu cầu: làm giống bài báo nhưng trước tiên **thử 5 câu đầu**.
- **Tiêu chí đúng:** trích đúng điều (khoản, điểm); đúng tội/luật; kết luận đúng; càng ngắn càng tốt.

**Khác với bài toán của bài báo:** bài báo đoán tội danh từ tình tiết vụ án; đây là hỏi–đáp, có cả câu hỏi về thủ tục (câu 1 hỏi BLTTHS). Đáp án trích:
- BLHS: 183/231 câu (riêng Điều 51 và 52: 62 câu);
- Nghị định: 51; Nghị quyết: 49; BLDS: 23; BLTTHS: 20; Thông tư: 20;
- Công văn TANDTC/VKSTC: 11.

**Đã làm:**
- **Tầng Luật = toàn bộ BLHS hợp nhất**: 407 điều, kể cả Phần chung (`build_law_layer.py --all-articles`). 314 điều tội phạm có node Tội danh.
  - `judge_dep` sinh bằng `deepseek-flash`, chạy song song 8 luồng (`--workers`).
  - 313/314 điều có câu hỏi. Điều 232 (khai thác rừng, 91 tình tiết) vẫn bị cắt ở 4.096 token.
- **Graph:** 407 Law, 314 Crime, 257 Case (ViCSR), 10 Cluster, đã tóm tắt lại cụm.
- **Mã node theo bộ luật:** BLHS giữ `law:249`; luật khác thành `law:bltths:155`. `build_law_layer.py --bo-luat BLTTHS` cho ra `law_bltths_vn.json`, nạp vào graph bằng `build_graph.py --extra-laws`.
- **Quy trình** (`vn_legal_graph/qa/pipeline.py`):
  1. đặc trưng câu hỏi;
  2. 4 nhánh ứng viên: qua án, qua cụm, `retrieve_law` (LLM đoán tên tội), **so với nội dung điều luật** (nhánh thêm mới);
  3. `judge_law` (dùng `JUDGE_LAW_SIMPLE_PROMPT` cho điều không có `judge_dep`);
  4. **sinh câu trả lời ngắn** có tội danh và điều luật dạng có cấu trúc, thay cho `judge_crime_all`.
  - Không tách theo bị cáo.
- **Chấm điểm** (`vn_legal_graph/qa/scoring.py`): recall/precision theo điều (phân biệt BLHS và BLTTHS); khớp khoản/điểm; tên tội; LLM chấm kết luận so với đáp án của luật sư; số từ. Gold nằm ở `data/qa/pilot_gold.json`. **Đáp án không được đưa vào graph.**
- CLI: `scripts/run_qa_pilot.py` (`--dry-run`). Kết quả ở `outputs/qa_pilot_<model>.json`.

**Lần chạy 1 (5 câu, `deepseek-flash`, chưa có BLTTHS và Công văn):** 1 đúng, 2 đúng một phần, 2 sai. Điều: recall 0,60 / precision 0,70; khoản/điểm 0,50; tội danh 0,40; trung bình 65 từ.

| câu | kết quả | nguyên nhân |
|---|---|---|
| 1. rút đơn khởi tố (BLTTHS 155) | một phần | graph không có BLTTHS; LLM tự trích "BLTTHS 155" từ trí nhớ và thêm điều kiện "thời hiệu" sai |
| 2. đánh bạc qua app | một phần | trích đúng điểm c khoản 2 Điều 321 nhưng trả lời nước đôi ("có thể khoản 1… cần xác minh") |
| 3. mang hung khí tìm đánh nhau | sai (318) | 134 có trong ứng viên nhưng judge_law cho **0/34** yếu tố đúng: tình huống ở mức chuẩn bị (khoản 6), còn câu hỏi yếu tố hỏi về thương tích đã xảy ra. Thiếu Công văn 163/250 |
| 4. CCCD giả để lừa đảo | **đúng** | 174 (điểm a k4) và 341 (điểm b k3) đều đúng |
| 5. nhân viên hộ kinh doanh | sai (353 k1) | judge_law bác **cả 8** ứng viên (175 được 0/20); câu trả lời dựa trên 3 ứng viên đầu và chọn tham ô. Thiếu kiến thức "hộ kinh doanh không phải doanh nghiệp" (Luật DN 2020) |

**Nhận xét:**
- Điều đúng **luôn có trong danh sách ứng viên** (trừ câu 1), nhờ nhánh LLM đoán tên tội.
- Nhánh qua án và qua cụm vô dụng vì ViCSR chỉ có án ma túy và trộm cắp. Nhánh so với nội dung điều luật trả về nhiều điều nhiễu.
- **judge_law là chỗ hỏng chính**: bộ câu hỏi yếu tố viết cho tình tiết vụ án đã xảy ra, không hợp với câu hỏi giả định hay tình huống chuẩn bị phạm tội.

**Đề xuất cho lần chạy 2 (chờ người dùng):**
1. Nạp BLTTHS và Công văn 163/TANDTC-PC (2024), 250/TANDTC-PC, 01/TANDTC-PC (2026).
2. Bước trả lời nhận tất cả ứng viên, kèm kết quả judge làm gợi ý thay vì lọc cứng.
3. Prompt trả lời: kết luận dứt khoát khi đủ dữ kiện; chỉ trích văn bản có trong tài liệu được cung cấp.
4. Cân nhắc thêm Luật Doanh nghiệp 2020 (định nghĩa doanh nghiệp, hộ kinh doanh).

### 11.1. Nguồn luật mới (2026-10-05) và lần chạy 2

**Nguồn (theo yêu cầu người dùng):**
- **BLTTHS hợp nhất 2026** (17/VBHN-VPQH): `data/raw/law/2026_17_VBHN-VPQH_BLTTHS.docx`, 492 điều.
  - Người dùng tưởng đây là BLHS.
  - Các điều 413–430 và 446 không còn trong văn bản.
  - File có tên thành phần dạng `\`; `parse_blhs._docx_source` xử lý được.
- **3 Công văn TANDTC** trong `data/raw/guidance/`: 163/TANDTC-PC (10/09/2024), 250/TANDTC-PC (28/04/2026), 01/TANDTC-PC (05/01/2026).
  - `guidance_congvan.py` tách thành 31 mục hình sự, rồi gắn vào điều luật theo cách phân biệt bộ luật (`BLHS:134`, `BLTTHS:155`).
- **Đã xoá theo yêu cầu:** BLHS bản gốc 2015, TTLT 17/2007 và 08/2015 (cùng code trích TTLT), file tải nhầm 01/2017.
- **BLHS đã thay bằng 135/VBHN-VPQH (2025)**, xem mục 11.2. `11_VBHN` đã xoá. (Lần chạy 2 bên dưới vẫn dùng `11_VBHN`.)

**Sửa ở bước trả lời:**
- Mọi ứng viên đều được đưa vào bước trả lời, mỗi điều kèm kết quả judge làm gợi ý (`loc_theo_judge=False`; tuỳ chọn `--loc-theo-judge` giữ cách lọc cứng của bài gốc).
- Prompt yêu cầu: kết luận dứt khoát; chỉ trích văn bản được cung cấp; ưu tiên Công văn.

**Lần chạy 2** (`outputs/qa_pilot_deepseek-flash_lan2.json`; lần 1 lưu ở `..._lan1.json`):

| | lần 1 | lần 2 |
|---|---|---|
| kết luận đúng (LLM chấm) | 1 đúng / 2 một phần / 2 sai | **5/5 đúng** |
| điều: recall / precision | 0,60 / 0,70 | **1,00 / 0,90** |
| khoản/điểm | 0,50 | **1,00** |
| tội danh | 0,40 | 0,80 |
| số từ trung bình | 65 | 74 |

**Lưu ý khi đọc kết quả:**
- **Câu 2:** câu đầu "Không khởi tố theo khoản 2" mâu thuẫn với kết luận "khoản 2 Điều 321". LLM chấm vẫn cho "dung". → Cần sửa prompt: câu đầu tiên phải trả lời thẳng câu hỏi.
- **Câu 3, 4, 5 trích nguyên Công văn** (250 mục 17; 163 mục 6; 163 mục 4). Các câu hỏi luatvietnam này được lấy từ chính các Công văn đó, nên **kết quả lạc quan**. Nó chứng minh cơ chế gắn văn bản hướng dẫn hoạt động, nhưng chưa nói lên khả năng với câu hỏi không có Công văn giải đáp sẵn.
- Tội danh 0,80 là do câu 1 nêu thêm "Tội làm nhục người khác". Điều này hợp lý với tình huống, nhưng gold của câu hỏi thủ tục không có tội danh.
- Mẫu chỉ có 5 câu.

**Bước tiếp theo đề xuất:**
1. Sửa prompt để câu đầu trả lời thẳng.
2. Mở rộng đánh giá lên 20–50 câu: gold tự động (trích "Điều N … BLHS/BLTTHS" từ đáp án luật sư) và LLM chấm kết luận, có người duyệt mẫu. Báo riêng nhóm câu có và không có Công văn giải đáp sẵn.
3. Thay BLHS bằng bản 2025 đầy đủ khi có file.

### 11.2. BLHS 2025 và đánh giá 40 câu (2026-10-06)

**BLHS = Văn bản hợp nhất 135/VBHN-VPQH ngày 05/09/2025** (Luật 12/2017, 59/2024, 86/2025).
- File người dùng đưa chỉ là Công báo 1351+1352. Claude tải đủ 4 số (1351+1352 … 1357+1358) từ congbao.chinhphu.vn (trang văn bản 46165). Server g7.cdnchinhphu.vn thiếu chứng chỉ trung gian GlobalSign, nên tải bằng `curl --cacert` có thêm chứng chỉ đó (vẫn kiểm tra SSL). Phần 1 trùng md5 với file của người dùng.
- `.doc` → `data/raw/law/2025_135_VBHN-VPQH_BLHS_p1..p4.docx` (LibreOffice). `parse_blhs.join_gazette_parts` nối các số: bỏ dòng "(Xem tiếp…)" và khối đầu số tiếp theo; nhận tiêu đề "Mục N" in trên 2 dòng (tên có thể xuống dòng).
- Kết quả: **408 điều** (thêm 256a). Cấu trúc của 407 điều chung khớp hoàn toàn bản cũ; 55 điều khác nội dung (ma túy 248–259, bỏ tử hình ở 109, 110, 114, 194, 250, 353, 354, 421 …).
- Sửa lỗi `crime_title_index` bỏ mất hậu tố (256a → 256).
- judge_dep: 315 điều tội, thiếu **232** (LLM trả quá 4096 token; bản cũ cũng thiếu) → dùng judge đơn giản.
- Graph: **900 Law** (408 + 492 BLTTHS), 315 Crime, 257 Case, 10 Cluster (đã tóm tắt lại).
- Lưu ý: án ViCSR (2017–2022) xử theo luật trước Luật 86/2025.

**Prompt:** câu đầu `cau_tra_loi` phải trả lời thẳng (Có/Không, tội + khung, việc phải làm); không mở đầu bằng ý bị bác bỏ sau đó.

**Đáp án chuẩn tự động** (`vn_legal_graph/qa/auto_gold.py`, `run_qa_pilot.py --auto-gold`):
- Điều BLHS/BLTTHS luật sư trích trong lời của mình (bỏ dòng chép nguyên văn luật; "khoản 2 Điều 321" không ghi bộ luật chỉ tính khi điều đó đã được ghi bộ luật ở chỗ khác; "Điều 1 Luật sửa đổi…" không tính). Đối chiếu 5 câu gán tay: không sót điều nào, nhưng tính cả điều luật sư nêu để loại trừ (vd 353 ở 12856) → recall hơi bi quan.
- Nhóm `co_cong_van`: đáp án trích Công văn có trong graph, hoặc câu hỏi trùng một mục Công văn (cụm 3 từ ≥ 0,5; thật sự trùng ≥ 0,77, còn lại ≤ 0,35), hoặc có trong `data/qa/cong_van_tay.json` (12856, viết lại khác chữ; embedding cũng không bắt được).
- Tội danh: không gán được tội bắt buộc, chỉ đo precision (tội của các điều luật sư trích).
- 187/231 câu có trích BLHS/BLTTHS. Chọn 40: cả 6 câu có Công văn + 34 câu đầu file.

**Kết quả** (`outputs/qa_pilot_deepseek-flash_tudong40.json`, deepseek-flash):

| | 40 câu | có Công văn (6) | không Công văn (34) |
|---|---|---|---|
| kết luận đúng / một phần / sai | 24 / 5 / 11 | **6 / 0 / 0** | 18 / 5 / 11 |
| điều: recall / precision | 0,65 / 0,67 | 0,78 / 0,92 | 0,62 / 0,62 |
| tội danh precision | 0,74 | 0,92 | 0,71 |
| số từ TB | 56 | 59 | 55 |

khoản/điểm (chỉ tính khi luật sư có ghi khoản của điều đó): 11 câu, đều khớp.

**Phân tích 11 câu sai** (đã đọc từng câu):
- **Thiếu văn bản (5):** 15/40 đáp án dựa vào Nghị quyết HĐTP (04/2025 về tình tiết tăng nặng/giảm nhẹ; 03/2024; 03/2020), chưa có trong graph. Câu hỏi "Như thế nào là…" (12344, 12330, 12317) → hệ thống trả "không đủ căn cứ" (đúng theo prompt). 12110 thiếu cả Điều 63 trong ứng viên. Trong 15 câu có NQ: 6 đúng, 3 một phần, 6 sai; 25 câu còn lại: 18 đúng, 2 một phần, 5 sai.
- **Truy xuất trượt (2):** 12133 (BLTTHS 206/127/132/133 không vào ứng viên); 12131 (có Điều 268 nhưng không thấy định nghĩa).
- **Lập luận sai (4–5):** 13038 (lần 2 đúng, giờ kết luận khoản 1, bỏ qua điểm c khoản 2 "sử dụng mạng internet"); 12130 (áp Công văn 163 về hộ kinh doanh cho nhân viên doanh nghiệp viễn thông → lạm dụng tín nhiệm thay vì tham ô); 12100, 12263, 12286 (khác đánh giá của luật sư).
- **Nhiễu ứng viên:** 249/251/247 (ma túy) gần như luôn có mặt, đến từ tuyến `qua_cum` (cụm án ma túy lớn).

**Bước tiếp theo đề xuất:**
1. Thêm Nghị quyết HĐTP 04/2025, 03/2024 (văn bản hướng dẫn, cùng cách Công văn) → nhắm 5–6 câu sai.
2. Giảm nhiễu tuyến `qua_cum` (ngưỡng cosine hoặc bỏ cụm khi câu hỏi không về ma túy) và tăng `top_k_laws_text` cho BLTTHS.
3. Prompt: khi Công văn nói về chủ thể khác (hộ kinh doanh vs doanh nghiệp) phải so điều kiện trước khi áp dụng; xét đủ các điểm của khoản cao hơn (13038).
4. Người duyệt mẫu ~10 câu để kiểm tra LLM chấm.

### 11.3. Thêm Nghị quyết HĐTP và Công văn; chạy lại 40 câu (2026-10-06)

**Nguồn mới** (chi tiết trong `data/raw/guidance/guidance_manifest.json`):
- Nghị quyết HĐTP 04/2025, 03/2025, 03/2024, 03/2020, 06/2019, 02/2019 và VBHN 02/VBHN-TANDTC (án treo; gộp NQ 02/2018 + 01/2022).
- Công văn 64/TANDTC-PC, 89/TANDTC-PC, 196/TANDTC-PC. File "136" người dùng tải là văn bản năm 2021 về án lệ, không phải bản đính chính Công văn 89 → đã bỏ.
- Luật XLVPHC (171/2026/VBHN), NĐ 282/2025 (thay NĐ 144/2021), BLTTHS chuyển sang 172/2026/VBHN (thêm Luật 11/2026/QH16; 15 điều khác về câu chữ).
- Claude tự tải được từ Công báo; vbpl.vn chỉ đọc được qua API công khai `doc/{id}` (tìm kiếm bị chặn chống bot, không vượt qua). NQ 01/2017 mà luật sư trích là biểu mẫu tố tụng dân sự (trích nhầm).

**Code:**
- `law/guidance_nghiquyet.py`: tách Nghị quyết theo khoản của từng Điều; gắn vào điều BLHS được nhắc (dạng liệt kê "khoản 1 Điều 141, … của Bộ luật Hình sự"); bỏ "Điều N của Nghị quyết này", "Điều 4 Luật sửa đổi…", số Điều tiêu đề của chính Nghị quyết. 03/2025 không nhắc điều BLHS → gắn mặc định Điều 40.
- Tổng **294 mục hướng dẫn**, gắn vào 78 điều BLHS (Điều 65: 42, 51: 40, 52: 26…).
- Pipeline: nhánh `huong_dan` (mục hướng dẫn gần câu hỏi → điều luật được gắn); mỗi điều chọn các mục gần câu hỏi nhất cho đủ 4.000 ký tự (trước đây cắt theo thứ tự nên mất mục đúng).
- Graph: **1.117 Law** (408 BLHS + 492 BLTTHS + 146 XLVPHC + 71 NĐ 282), 315 Crime, 257 Case, 10 Cluster.
- `run_qa_pilot.py --ids-from`: chạy lại đúng bộ câu cũ, in câu tốt hơn / kém hơn; thêm nhóm `co_nghi_quyet`.

**Kết quả** (`outputs/qa_pilot_deepseek-flash_tudong40_nq.json`, cùng 40 câu với 11.2):

| | lần 11.2 | lần này |
|---|---|---|
| kết luận đúng / một phần / sai | 24 / 5 / 11 | **35 / 4 / 1** |
| điều: recall / precision | 0,65 / 0,67 | 0,80 / 0,63 |
| tội danh precision | 0,74 | 0,84 |
| số từ TB | 56 | 64 |

13 câu tốt hơn, 1 kém hơn (12134: đúng → một phần). Nhóm `co_nghi_quyet` (15 câu): 13 đúng, 2 một phần.

**Đọc kết quả cho đúng — phần lớn mức tăng là lạc quan:**
- Chia theo mức trùng của câu hỏi với văn bản hướng dẫn (cụm 3 từ):
  - **trùng ≥ 0,3 (21 câu, câu hỏi được viết lại từ Nghị quyết/Công văn):** 11 → **21 đúng**.
  - **trùng < 0,3 (19 câu, câu hỏi độc lập):** 13 → **14 đúng**, sai 3 → 1, một phần 3 → 4.
- luatvietnam viết nhiều câu hỏi từ chính ví dụ trong NQ 04/2025 (12263 phòng vệ, 12286 trộm xe máy) và Công văn 196 (12130, 12131: trùng 0,80–0,85). Hệ thống đúng là nhờ tìm ra đúng mục — chứng minh cơ chế hoạt động — nhưng không đo được khả năng với tình huống mới.
- LLM không ổn định: 13038 đúng (lần 2) → sai (11.2) → đúng (lần này) dù phần liên quan không đổi; sai khác ±1–2 câu là nhiễu.
- Precision điều luật giảm nhẹ: trả lời trích thêm Điều 51/52 và điều từ nhánh hướng dẫn.
- Còn sai: 12133 (không tìm ra BLTTHS về giám định; nhánh hướng dẫn kéo về Điều 60/65).

**Bước tiếp theo đề xuất:**
1. Báo cáo cố định theo nhóm "câu hỏi độc lập / lấy từ hướng dẫn" (đưa phép chia trùng cụm 3 từ vào script); mở rộng tập câu độc lập (chọn từ 187 câu) để có số đáng tin.
2. Chạy lặp 2–3 lần để đo nhiễu của LLM.
3. Giảm nhiễu tuyến `qua_cum` (cụm toàn án ma túy).

### 11.4. Lưu graph trong Neo4j (2026-10-07, người dùng chọn)

- `docker-compose.yml`: `neo4j:5.26-community`, cổng chỉ mở 127.0.0.1 (7474 web, 7687 bolt), dữ liệu ở `data/neo4j/` (gitignore). Mật khẩu `NEO4J_PASSWORD`, mặc định `legalgraph-local`. Lưu ý: docker compose tự đọc `.env` để thay biến; code Python chỉ đọc biến môi trường, không đọc `.env`.
- `vn_legal_graph/graph/neo4j_store.py`: `export_graph` (pkl → Neo4j) và `Neo4jGraph` có cùng các hàm truy vấn với `HierarGraph` (`node`, `nodes_of`, `neighbors`, `predecessors`, `search`, `stats`). `scripts/export_neo4j.py` chép và tự kiểm tra; `run_qa_pilot.py --backend neo4j`.
- `build_graph.py` vẫn dựng graph trong bộ nhớ rồi ghi pkl; Neo4j là nơi lưu và truy vấn. Dựng lại graph thì chạy lại `export_neo4j.py`.
- Các chỗ phải sửa để kết quả giống hệt:
  - vector index mặc định bật quantization → điểm lệch ~0,002: tắt;
  - HNSW là tìm gần đúng → sót node top-5 ở 6/160 truy vấn: `search` mặc định tính chính xác bằng Cypher (`vector.similarity.cosine`, điểm Neo4j là (1+cos)/2 nên đổi về cos);
  - 4 cụm cùng tóm tắt "Các tội phạm về ma túy" có điểm chênh ~1e-7 → làm tròn 5 chữ số rồi phân định bằng id (đổi cả `HierarGraph.search`; 40 câu không đổi kết quả);
  - thứ tự cạnh và node: lưu `out_seq`, `in_seq` trên cạnh và `ord` trên node.
- Kiểm chứng: 160 truy vấn ngẫu nhiên top-1/top-5 giống 160/160, cạnh giống; 40 câu hỏi–đáp qua Neo4j giống bản pkl ở cả truy xuất, judge, câu trả lời và điểm chấm (40/40).
- Test: `tests/test_neo4j_store.py`; bài chạy với Neo4j thật cần `NEO4J_TEST=1` (xoá dữ liệu trong DB, phải chạy lại `export_neo4j.py` sau đó).

### 11.5. Kho án mọi tội (ViCSR + anle.toaan.gov.vn) và LLM rerank (2026-10-07)

**Vì sao:** ViCSR ~95% là Điều 249 (9.074 án); ngoài ra chỉ 173 (52), 321 (12), các tội khác 1–6 án. Graph cũ có 10 cụm đều "ma túy", nhánh án chỉ trả 247/249/251.

**Nguồn mới:** HuggingFace `tmquan/anle-toaan-gov-vn` (CC-BY-4.0), 459 bản án hình sự (307 phúc thẩm, 111 giám đốc thẩm, 40 sơ thẩm), 2020–2025. File `data/raw/anle/documents.parquet` (gitignore; lệnh tải ghi trong `.gitignore`).
- `vn_legal_graph/cases/anle.py`:
  - nhãn = điều tội trích trong **phần quyết định** (dùng `span` trích dẫn có sẵn của dataset, sau "Vì các lẽ trên"/"QUYẾT ĐỊNH:"); trước đó còn lẫn tiền án, tội bị bác;
  - diễn biến = "nội dung vụ án" đến "nhận định", cắt trước cáo trạng / bản án sơ thẩm / kháng cáo / tuyên án — so trên văn bản đã bỏ hết khoảng trắng vì PDF tách chữ ("cáo tr ạng s ố", "tuyên ố các ị cáo");
  - che tên tội cả dạng rút gọn ("tội cố ý gây thương tích"). Kiểm tra: 0 án còn tên tội / số điều.
  - 276 bản ghi, 55 tội.
- `scripts/build_cases.py --all-crimes --anle ... --corpus-max-per-crime 20 --test-per-crime 5 --test-min-cases 10` (như bài gốc ≤20 án/tội). Bỏ nhãn ViCSR 410 (lỗi khớp 244, mục 8.1).
- Kết quả: **corpus 291 án / 62 tội** (113 ViCSR, 178 anle), **test 55 án / 11 tội** (123, 173, 174, 175, 247, 249, 250, 251, 321, 322, 341). Trích đặc trưng: 289/291 đọc được; graph có 288 Case (bỏ án không có "hành vi phạm tội" như bài gốc).
- Cụm: 9 cụm có nghĩa (giết người/thương tích; lừa đảo/tham ô; đánh bạc; tín dụng đen; xuất nhập cảnh trái phép; ma túy; trồng cây có chất ma túy; …).
- Sửa: `direct_laws`, `frequency_prior` chỉ xét Law BLHS (BLTTHS/XLVPHC/NĐ 282 trùng số điều đã ghi đè số liệu).

**Truy xuất trên 55 án test** (`scripts/evaluate_retrieval.py`, không LLM):

| cách | R@1 | R@3 | Hit@1 | Hit@3 |
|---|---|---|---|---|
| tần suất (luôn đoán 249) | 0,17 | 0,38 | 0,25 | 0,49 |
| án tương tự trực tiếp | **0,51** | **0,78** | **0,65** | **0,82** |
| qua cụm | 0,45 | 0,70 | 0,58 | 0,75 |
| so thẳng với điều luật | 0,17 | 0,43 | 0,20 | 0,55 |
| án tương tự, diễn biến thô | 0,45 | 0,65 | 0,58 | 0,73 |

Yếu: 175, 341 (R@1 0); 321 qua đặc trưng 0,22 nhưng diễn biến thô 0,67.

**LLM rerank** (`pipeline.reranked_cases`, `run_qa_pilot.py --rerank`): port `top_retrieve` + `direct_retrieve` + rerank của bài gốc (top-5 cụm → LLM giữ 2 → án trong cụm + án trực tiếp → LLM giữ ≤3). Prompt `RERANK_*` có sẵn từ trước nhưng chưa dùng.

**Hỏi–đáp 40 câu** (cùng bộ câu): cũ (án ma túy) / án mới / án mới + rerank đều **35 đúng / 4 một phần / 1 sai**.
- Kho án mới đổi ứng viên ở 16/40 câu, câu trả lời đổi ở 14 câu, nhưng điểm chấm không đổi: mỗi câu ≤8 ứng viên và nhánh án xếp sau cùng, chỉ góp ~0,75 điều/câu.
- Điều do nhánh án đóng góp đúng với đáp án luật sư: cũ 1/130 (1%, 1 câu); mới 14/341 (4%, 13 câu); mới + rerank **11/97 (11%, 10 câu)**.
- Kết luận: với câu hỏi tư vấn, kiến thức đến từ điều luật + văn bản hướng dẫn; graph án có tác dụng rõ ở bài toán của bài gốc (dự đoán điều luật từ vụ án: R@1 0,51 so với 0,17).

**Còn lại so với bài gốc:** tách vụ án theo bị cáo; ba agent Researcher / Auditor / Adjudicator (ghi `insights` lên Law); `judge_crime_all` trên tập án test.

### 11.6. Pipeline vụ án Researcher → Auditor → Adjudicator (2026-10-07)

**Đối chiếu code gốc** (clone `XMUDeepLIT/LegalGraphRAG` @a3c9c30): không có class agent nào. Researcher / Auditor / Adjudicator trong bài (hình `images/method.png`) là các bước của `core/utils/util.py::analyze_case`:
- Researcher = `get_features` + `query_similar_nodes` (cụm + án trực tiếp + LLM rerank) + `retrieve_law`;
- Auditor = `judge_law` (lọc cứng) + `filter_facts`;
- Adjudicator = `judge_crime_all` (`JUDGE_CRIME_ALL_PROMPT`); tham số án tương tự được truyền nhưng không dùng trong prompt.
- `update_insights_in_graph` được import nhưng không gọi → `insights` luôn rỗng, không cần làm.

**Code:** `vn_legal_graph/judge/case_pipeline.py`, `scripts/run_case_pipeline.py` (đã thêm vào allow list theo yêu cầu người dùng).
- Thêm `LIST_DEFENDANTS_PROMPT` (CAIL có sẵn tên bị cáo, án Việt Nam không) rồi `CASE_SEG_PROMPT` theo từng bị cáo; tối đa 4 bị cáo; trung bình 2,1 bị cáo/án.
- Ứng viên: chỉ điều tội BLHS (Law có cạnh Crime), như bài gốc.
- Chấm như `evaluation/evaluate_results.py` (accuracy khớp cả tập, micro-F1) ở **cấp bản án** (nhãn của mình theo bản án: hợp kết quả các bị cáo); điều phần chung (51, 52, 38…) không tính.
- Tuỳ chọn: `--auditor loc` (bài gốc) / `goi-y` (mọi ứng viên + kết quả judge làm gợi ý) / `bo-qua` (mọi ứng viên, không judge); `--without-graph [--segment]`.

**Kết quả 55 án test** (deepseek-flash):

| cấu hình | tội acc | tội F1 | điều acc | điều F1 |
|---|---|---|---|---|
| không graph, không tách bị cáo | **0,69** | **0,84** | **0,67** | **0,84** |
| không graph, tách bị cáo | 0,67 | 0,84 | 0,62 | 0,81 |
| graph: ứng viên, bỏ Auditor | 0,60 | 0,80 | 0,60 | 0,80 |
| graph: Auditor gợi ý | 0,51 | 0,74 | 0,51 | 0,74 |
| graph: Auditor lọc cứng (bài gốc) | 0,53 | 0,75 | 0,53 | 0,75 |

**Phân tích:**
- Tách bị cáo gây hại ít (−0,02 tội acc).
- **Auditor (`judge_law`) là chỗ hại nhất**: lượt lọc cứng sai 26 án, trong đó 13 do Auditor bác điều đúng (vd 284299: 123 bị bác ở 3 bị cáo; 284362: bác 175, nhận 353), 7 do Adjudicator thêm điều thừa, 5 do Researcher không tìm ra điều đúng. Chế độ gợi ý cũng không cứu được: Adjudicator vẫn nghe theo "không thỏa mãn".
- Danh sách ứng viên từ graph vừa giúp vừa hại (so với không graph có tách): sửa 7 án (số điều BLHS 1999 "138", "140" → 173, 175; tìm đủ 174 + 341), làm hỏng 8 án (bị kéo sang điều gần: 123 → 134, 175 → 353/174, 249 → 251).
- Lỗi chung cả hai: 322 + 321 (người tổ chức và người chơi đánh bạc) — 0/5 ở mọi cấu hình; nhãn ViCSR nhiễu (2882 nhãn 321 nhưng diễn biến ma túy; 1562, 370 diễn biến sơ sài).
- Lưu ý: 55 án, chênh 3–4 án là trong phạm vi nhiễu. deepseek-flash biết BLHS khá tốt; bài gốc dùng Qwen3-8B, nơi tri thức từ graph có ích hơn.

### 11.7. Mở rộng: cho Adjudicator xem án tương tự và văn bản hướng dẫn (2026-10-07, người dùng đề xuất)

Bài gốc không cho Adjudicator xem án tương tự (`judge_crime_all` bỏ qua `retrieved_facts`). Tuỳ chọn `--adjudicator-context`:
- `an`: thêm các án tìm được (đặc trưng ≤800 ký tự, tội danh, điều). Với `loc` là án còn lại sau `filter_facts`; với `bo-qua`/`goi-y` là mọi án sau rerank.
- `an+huong-dan`: thêm đơn vị Công văn/Nghị quyết gắn với các điều đưa vào, gần đặc trưng nhất trước, ≤2000 ký tự.

| cấu hình | tội acc | tội F1 | điều acc | điều F1 |
|---|---|---|---|---|
| không graph (để so) | **0,69** | **0,84** | **0,67** | **0,84** |
| bỏ Auditor | 0,60 | 0,80 | 0,60 | 0,80 |
| bỏ Auditor + án | 0,62 | 0,79 | 0,62 | 0,79 |
| bỏ Auditor + án + hướng dẫn | 0,58 | 0,77 | 0,60 | 0,78 |
| lọc cứng (bài gốc) | 0,53 | 0,75 | 0,53 | 0,75 |
| lọc cứng + án + hướng dẫn | 0,56 | 0,77 | 0,58 | 0,80 |

- Án tương tự sửa được: 251 vs 249 (7680), thiếu 249 (7953), 321 không phải 322 (198738), thêm đủ 173 + 249 + 175 (4443). Nhưng kéo 175 → 174 khi án tìm được là án lừa đảo (3009, 342504).
- Văn bản hướng dẫn không giúp thêm (ròng −1 đến −2 án so với chỉ thêm án).
- Mọi chênh lệch đều 2–5 án trên 55, trong phạm vi nhiễu; vẫn dưới mức không graph. 322 vẫn 0/5.

### 11.8. Chạy Qwen3-8B trên Kaggle/Colab (2026-10-07, người dùng chọn)

Máy người dùng không có GPU NVIDIA (Intel Arc tích hợp), nên Qwen3-8B (mô hình của bài báo) chạy trên GPU Kaggle (Claude chọn: chạy nền 12 giờ, 30 giờ GPU/tuần; Colab vẫn chạy được) qua Ollama (`qwen3:8b-q8_0`, ngữ cảnh 16k); graph đọc từ `outputs/hierargraph.pkl` (người dùng bỏ Neo4j Aura cho lượt này; `--backend neo4j` vẫn dùng được ở máy).
- `notebooks/qwen_kaggle.ipynb` (tự nhận Kaggle/Colab; hướng dẫn từng bước ở ô đầu): clone repo (graph pkl, án test, questions.xlsx và cache embedding được commit theo ý người dùng, xem `.gitignore`; dựng lại graph thì commit lại), rồi chạy 5 lượt: hỏi–đáp không graph / có graph (187 câu, `--rerank`), vụ án không graph / lọc cứng / bỏ Auditor + án. Chọn lượt bằng `RUNS`. Cache LLM: Kaggle gom thành `cache_llm.tar.gz` trong Output (chạy tiếp: thêm output version trước làm Input), Colab để trên Drive.
- Qwen3: `vn_legal_graph/llm.py` thêm "/no_think" vào prompt và bỏ khối `<think>` (như tắt thinking của DeepSeek).
- Hỏi–đáp: `--without-graph` (prompt `QA_ANSWER_NO_DOCS_PROMPT`, cùng cách chấm), `--no-grade`, `--grade-only FILE`: chấm kết luận sau, ở máy, bằng deepseek, để mọi mô hình trả lời có cùng người chấm.
- **Lần chạy Kaggle 1 (2026-10-07→08, 12 giờ, bị cắt):** GPU T4 có dùng (ollama.log), nhưng qua cổng OpenAI `/no_think` không tắt được suy nghĩ: lượt 2 có 1.681 lời gọi bị cắt vì hết token (1.028 lời judge true/false giới hạn 16), trả lời rỗng; 2.446 lời gọi, trung bình 17,6 s. Lượt 1 xong (187 câu; Qwen không graph: điều recall 0,17, precision 0,22, trả lời TB 6 từ, hay chép ví dụ "321 khoản 2 điểm c" trong prompt); lượt 2 được 132/187.
- Sửa: Ollama gọi `/api/chat` với `"think": false` (`num_predict` tối thiểu 128; khoá cache có `ollama_native` nên không dùng lại cache lần 1); kết quả ghi sau mỗi câu/án; notebook chạy 2 server Ollama trên 2 GPU (lượt 2 một GPU, lượt 1,3,4,5 GPU kia), lưu 15 phút/lần, dừng ngay nếu lời gọi thử còn suy nghĩ.
- Chạy song song nhiều notebook (người dùng muốn, 2026-10-09): `--shard K/N` (`vn_legal_graph/shard.py`, phần K lấy mỗi câu thứ N) và `--merge … --merge-out` cho cả `run_qa_pilot.py` và `run_case_pipeline.py`; notebook có `NOTEBOOK = 'A' | 'B' | 'C' | 'TATCA'`: A, B chạy lượt 2 chia 4 phần (mỗi GPU một phần), C chạy lượt 1, 3 (GPU 0) và 4, 5 (GPU 1). Gộp 2 phần của lượt 3 (deepseek, từ cache) ra đúng số của lượt chạy đủ (0,69 / 0,67).

### 11.9. Kết quả Kaggle lần 2 và sửa theo bài báo (2026-10-11; từ đây chỉ dùng Qwen3-8B, người dùng chọn)

Kết quả lần 2 (`outputs/kaggle_lan2/`, Qwen3-8B, think tắt): hỏi–đáp điều recall/precision 0,14/0,19 (không graph) → 0,53/0,56 (graph); vụ án tội/điều acc 0,40/0,18 (không graph) → 0,42/0,40 (như code gốc) và 0,40/0,40 (bỏ Auditor + án). Graph đưa điều đúng vào ứng viên ở 49/55 án (43 còn sau Auditor) nhưng Qwen chọn đúng hết 22; 12 án sai vì thừa điều. Qwen gần như chỉ chọn trong danh sách (0–6/200 điều ngoài danh sách).
- Lỗi prompt: Qwen chép ví dụ: "Điều 173" (24/55 án không graph), "321" (47/187 câu), "9.775.000 đồng" vào đặc trưng (13 lần); trả lời hỏi–đáp một chữ "Có"/"Không" (176/187). Sửa: ví dụ thành chỗ điền `<...>` (đặc trưng, QA_ANSWER(_NO_DOCS), JUDGE_CRIME_ALL), `sanitize_features` bỏ mục chép nguyên chỗ điền, bắt 2-4 câu, Adjudicator chỉ nêu điều quy định tội đã kết luận.
- Bài báo (ACL 2026, đọc PDF): chỉ có bài đoán bản án (CAIL 568, CMDL 572 án); Qwen3-8B + LegalGraphRAG CAIL tội acc 40,9%, điều acc 47,9% (Qwen3-8B một mình ~28% / 35,9%). Hai chỗ code gốc khác bài báo, nay theo bài báo trong `case_pipeline.DEFAULTS`: Auditor kiểm tra từng yếu tố (`judge_mode trung-thanh`, Algorithm 1) và Adjudicator nhận điều + án + tội danh (`adjudicator_context an`, eq. 12). Hỏi–đáp giữ `gop` (15,7 yếu tố/điều × 8 ứng viên ≈ 23.000 lời gọi cho 187 câu).
- Thêm `--no-segment` (cả bản án một lần) vì gộp nhiều "bị cáo" (Qwen liệt kê 2,8/án) sinh điều thừa. Notebook: lượt 4 = như bài báo (chia đôi 2 GPU, gộp bằng `--merge`), lượt 5 = như 4 + `--no-segment`; không chấm kết luận bằng LLM.
- Từ 2026-10-11 notebook chỉ chạy các lượt có graph (người dùng chọn): 2 (hỏi–đáp), 4 (như bài báo, chia đôi 2 GPU), 5 (như 4 + `--no-segment`); mốc không graph lấy từ `outputs/kaggle_lan2/`.

### 11.10. Hỏi–đáp: tuyến "vấn đề pháp lý", chỗ riêng cho điều chung, trả lời đầy đủ (2026-10-11, người dùng yêu cầu)

- Phân tích lần 2 (graph): trong 355 điều luật sư trích, graph không đưa vào ứng viên 85/127 điều phần chung BLHS (1-107) và 27/30 điều BLTTHS (điều tội: 40/198); thiếu nhiều nhất BLTTHS 155, BLHS 2, 12, 51, 52, 9, 65. Kết quả theo câu: đúng hết 51/187, đủ nhưng thừa 28, trúng một phần 50, sai hết 33, không trích 25 (không graph: 16 / 0 / 22 / 149 / 0).
- Tuyến mới `van_de_phap_ly` (`LEGAL_ISSUES_PROMPT`, `llm_issue_laws`): Qwen nêu ≤3 vấn đề pháp lý chung, mỗi vấn đề so với **tên điều** của 579 điều chung (BLHS 1-107 + BLTTHS), lấy 2 điều gần nhất. Thử trên graph thật: 9/10 vấn đề ra đúng điều ở vị trí 1.
- Các điều này được thêm sau `max_candidates` điều khác, tối đa `general_slots` = 3, để không bị điều tội chiếm chỗ.
- Trả lời: `cau_tra_loi` bắt buộc gồm kết luận (câu đầy đủ), căn cứ (điều, khoản, điểm và nội dung), phân tích; 80-200 từ. Câu dưới `min_answer_words` = 40 từ được hỏi lại một lần (`QA_ANSWER_TOO_SHORT_NOTE`), giữ câu dài hơn.
- Đọc diễn biến: `case_pipeline.fact_chars` 4.000 → 10.000 ký tự (cả trích đặc trưng truy vấn và `judge_law.CASE_MAX_CHARS`); 24/55 án test dài hơn 4.000 (không graph đúng 1/24, có graph 8/24). `JUDGE_ELEMENT_PROMPT` đặt vụ án, điều luật, tài liệu bổ trợ trước yếu tố để ~16 lời gọi của một điều dùng chung tiền tố (server giữ cache). Ollama trên Kaggle: ngữ cảnh 24.576 token.

### 11.11. Kết quả Kaggle lần 3 (2026-10-11, `outputs/results/`)

Cấu hình: prompt không còn ví dụ, trả lời 80-200 từ, tuyến `van_de_phap_ly`, đọc 10.000 ký tự, vụ án như bài báo. Chấm hỏi–đáp đã sửa: precision chỉ tính trích dẫn BLHS/BLTTHS (`scoring.SCORED_CODES`); Qwen trích 54 Nghị quyết/Công văn, trước bị tính sai. Số dưới đây chấm lại cả lần 2 theo cách mới.

| hỏi–đáp (187 câu) | recall | precision | đúng hết | đủ+thừa | một phần | sai hết | không trích | độ dài |
|---|---|---|---|---|---|---|---|---|
| không graph (lần 2, prompt cũ) | 0,14 | 0,19 | 16 | 0 | 22 | 149 | 0 | 3 từ |
| graph lần 2 | 0,53 | 0,59 | 56 | 23 | 50 | 33 | 25 | 1 từ |
| graph lần 3 | 0,52 | 0,59 | 56 | 19 | 53 | 44 | 15 | 126 từ |

- Lần 3: điều chuẩn có trong ứng viên 0,70 → 0,75; recall điều phần chung 31 → 39/127, BLTTHS 3 → 4/30, điều tội 104 → 98/198. Câu trả lời đầy đủ (126 từ) mà điểm điều luật giữ nguyên.

| vụ án (55 án) | tội acc | tội F1 | điều acc | điều F1 | đáp án trong ứng viên | còn sau Auditor | đúng |
|---|---|---|---|---|---|---|---|
| như code gốc (lần 2) | 0,42 | 0,66 | 0,40 | 0,65 | 49 | 43 | 22 |
| như bài báo (lần 3) | 0,40 | 0,68 | 0,36 | 0,67 | 48 | 46 | 20 |
| như bài báo, không tách bị cáo | 0,42 | 0,58 | 0,42 | 0,58 | 45 | 41 | 23 |

- Không tách bị cáo: hết lỗi thừa điều (0/32 lỗi), nhưng thiếu điều ở án nhiều tội nên F1 thấp hơn. Auditor kiểm tra từng yếu tố nhẹ tay hơn (46/48 còn lại). Cả hai bài, chỗ mất điểm vẫn là bước Qwen chọn cuối.

### 11.12. Tách hai chức năng; hỏi–đáp chỉ dùng graph luật + tội (2026-10-11, người dùng chọn)

- Hai chức năng: **hỏi–đáp** (`scripts/run_qa_pilot.py`, `vn_legal_graph/qa/`) và **hỏi án** (`scripts/run_case_pipeline.py`, `vn_legal_graph/judge/case_pipeline.py`). Notebook chọn bằng `CHUC_NANG = 'hoi-dap' | 'hoi-an' | 'ca-hai'`.
- Người dùng không muốn Qwen tự chọn điều luật trong một bước riêng (không làm "tách chọn điều / viết trả lời"): hệ thống đưa điều luật, Qwen chỉ trả lời dựa trên đó.
- Hỏi–đáp bỏ tuyến án (`dung_an` = False, bật lại bằng `--dung-an`): lần 3 tuyến án tìm ra 49 điều đúng, cả 49 đều có tuyến khác tìm ra (0 riêng), tốn 3 lời gọi/câu; bỏ luôn bước trích đặc trưng. Đóng góp riêng của các tuyến khác: đoán tội 33, hướng dẫn 18, vấn đề pháp lý 17, văn bản luật 11.
- Tuyến đoán tội lấy 2 node Tội danh gần nhất cho mỗi tên Qwen nêu (`crime_nodes_per_guess`; hỏi án giữ 1 như gốc). Tuyến vấn đề pháp lý: tối đa 5 vấn đề, nhắc rõ thủ tục tố tụng (BLTTHS mới đúng 4/30), `general_slots` 4.
- Không thêm án: 18/41 điều tội hỏi–đáp bỏ sót không có án nào, nhưng án không đóng góp riêng cho hỏi–đáp; người dùng thấy thêm án không khả thi.

### 11.13. Cào án congbobanan.toaan.gov.vn cho ngang bài báo (2026-10-11, người dùng chọn)

**Vì sao:** bài báo dựng kho 14.049 án (CAIL 3.512 + JuDGE 5.752 + CMDL 4.785; CAIL/CMDL `--max-per-charge 20`), test CAIL 568 án (5 án/tội), CMDL 1.374 (`docs/TABLE2_REPRODUCTION.md` của repo gốc). Mình có kho 291 án / 62 tội, test 55 án / 11 tội. Người dùng chọn "cào thêm, đủ 20 án/tội" (không chọn "bỏ trần, dùng hết ViCSR": 93% là Điều 249).

**Trang** (kiểm tra 2026-10-11): ASP.NET WebForms, mọi thao tác là postback mang `__VIEWSTATE` trong cùng một phiên (view state của phiên khác báo "Validation of viewstate MAC failed"). Server không gửi chứng chỉ trung gian → `vn_legal_graph/cases/certs/globalsign_rsa_ov_ssl_ca_2018.pem` ghép vào bundle certifi (vẫn kiểm tra SSL). Không có robots.txt.
- Luồng: GET `/` → GET `/0t15at1cvn1/Tra-cu-ban-an` → postback Loại án = Hình sự (`50`) để nạp danh sách 601 "quan hệ pháp luật" (BLHS 1999 + 2015; lấy 316 mục BLHS 2015/2025) → chọn tội + Bản án (`0`) + `cmd_search_banner` → 20 án/trang, `cmdnext`. Bộ lọc cấp xét xử không có lựa chọn → lọc "Sơ thẩm" từ danh sách. PDF: `/3ta<id>t1cvn/`, dự phòng link `/5ta<id>t1cvn/<file>.pdf` ở trang chi tiết.
- PDF là văn bản đã ẩn danh ("Nguyễn Tấn H"), cấu trúc NỘI DUNG VỤ ÁN → NHẬN ĐỊNH → QUYẾT ĐỊNH; án 2025–2026 xử theo BLHS sau Luật 86/2025, khớp graph luật (135/VBHN). **Khoảng 30% PDF là ảnh quét** (Điều 180: 11/36), máy không có OCR → bỏ qua (cài `tesseract-ocr-vie` nếu muốn lấy lại). Một số PDF lỗi 500/404 cả hai đường.
- Nhãn tội trên trang không tin được với tội hiếm (tìm Điều 117 ra án 249/251; 108 → 201) → nhãn lấy từ phần quyết định.

**Code:**
- `vn_legal_graph/cases/congbobanan.py`: đọc form/danh sách/số kết quả, `Client` (một request mỗi lần, chờ 2 giây, thử lại 5xx/timeout), `pdf_to_text` (poppler), `record_from_text` (cùng schema ViCSR/anle, id `cbba-<id>`): văn bản → dạng ViCSR (NFC, bỏ số trang, chữ thường) → `split_sections`; nhãn = câu "tuyên bố bị cáo … phạm tội <tên>" (`ten_toi`), dự phòng `dieu_luat_xac_nhan` = điều tội được trích **thuộc BLHS** trong phần quyết định (bỏ BLTTHS 331/333…) và có "tội <2 chữ đầu tên>" hoặc trùng nhãn trang; diễn biến như ViCSR (`extract_facts`, che tên tội cả dạng rút gọn); bỏ án phúc thẩm, PDF < 200 từ.
- `scripts/crawl_congbobanan.py`: mỗi tội đọc trang và tải xen kẽ đến khi đủ `--per-crime` (30) án sơ thẩm có chữ (ảnh quét, lỗi tải không tính); ghi `data/raw/congbobanan/{progress.json, listings.jsonl, txt/<id>.txt, crawl.log}` (gitignore; không giữ PDF); chạy lại thì làm tiếp. `--count-only`, `--articles`, `--redo`.
- `scripts/build_cases.py --congbobanan data/raw/congbobanan`.
- Test: `tests/test_congbobanan.py` (HTML chép theo markup thật, client giả).

**Tiến độ khi dừng (2026-10-11, sau 4 giờ 54 phút, Điều 108–254):** 147/315 tội; 2.065 án sơ thẩm có chữ, 1.789 PDF ảnh quét (~46%), 212 lỗi tải; 3.895 file trong `txt/`, 5.890 dòng `listings.jsonl` (69 MB). Theo tội: đủ 30 án 53 tội, 25–29: 2, 10–24: 18, 1–9: 42, 0 án: 32 (chủ yếu tội an ninh quốc gia và tội hiếm). Tốc độ ~2 phút/tội → còn ~5,5 giờ. Ước tính khi xong: ~4.000–4.500 án có chữ, ~110–120 tội đủ quota → kho ~3.000 án, test ~600 án (chưa kiểm chứng; số thật sau `build_cases.py`).
- Dừng bằng Ctrl+C / kill an toàn: `progress.json` ghi sau mỗi tội, file txt ghi qua `.tmp` rồi đổi tên; tội đang dở sẽ được cào lại, file đã tải dùng lại.
- Lưu ý khi dừng: đừng `pkill -f crawl_congbobanan.py` trong một lệnh bash có chứa chính chuỗi đó (pkill giết luôn shell).
**Cào xong (2026-10-12):** 315/315 tội; 3.502 án có chữ, 2.996 ảnh quét (46%), 401 lỗi tải; 6.498 file txt (118 MB). Theo tội: đủ 30 án 87, 25–29: 4, 10–24: 33, 1–9: 91, 0 án: 100.

**`build_cases.py --all-crimes --anle … --congbobanan … --corpus-max-per-crime 20 --test-per-crime 5 --test-min-cases 10`** (mới chạy ra thư mục tạm, chưa ghi đè `data/processed/`):
- congbobanan: 3.340 bản ghi (loại 2.996 ảnh quét, 130 không gắn được nhãn, 23 diễn biến ngắn, 9 phúc thẩm).
- **Kho 2.169 án / 185 tội** (ViCSR 75, anle 119, cbba 1.975; 77 tội đủ 20 án; 160 án nhiều tội). **Test 560 án / 112 tội** (93 tội đúng 5 án; 38 án nhiều tội), gần 568 án CAIL của bài báo. Diễn biến trung vị 1.193 từ (~5.000 ký tự; ViCSR ~600 từ), 483/2.729 án dài hơn 10.000 ký tự (pipeline cắt ở 10.000, trích đặc trưng cắt ở 6.000).
- Test cũ 55 án: chỉ 2 án còn ở test mới, 20 án sang kho → **kết quả lần 2/3 không so trực tiếp được** với test mới.
- Kiểm chứng nhãn: 94% án cbba có nhãn khớp tội đã dùng để tìm; nhãn dự phòng `dieu_luat_xac_nhan` (40% án) khớp 975/1.005. Phần lệch là án trang xếp nhầm tội.
- Rò rỉ tên tội rút gọn ("tội tàng trữ lưu hành tiền giả", "tội bắt giữ người trái pháp luật", "tội hủy hoại tài sản"): thêm `anle.mask_subsequence_names` (che "tội" + ≥3 chữ có theo thứ tự trong một tên tội, trừ "tội phạm …"), dùng cho anle và cbba. Sau khi sửa: test 0 án lộ; còn lại toàn cụm chữ thường ("phạm tội mà có"); kho còn 1 án dùng tên BLHS 1999 ("mua bán phụ nữ").
- Dry-run trích đặc trưng: 2.729 lời gọi, ~5,57 triệu token đầu vào (kho 4,43 triệu, test 1,13 triệu) + ~150 token ra/án.

- **Còn bàn với người dùng:** (a) lượt cào thứ hai lấy án **nhiều bị cáo** (tiêu đề "và đồng phạm", "+ ĐP") tách theo bị cáo, ứng với CMDL (4.785 bản ghi bị cáo trong kho bài báo + test 1.374); (b) có đưa toàn bộ ViCSR (~9.000 án, 93% Điều 249) vào kho như bài báo đưa nguyên JuDGE (5.752 án, không giới hạn theo tội) không; (c) OCR ảnh quét (`tesseract-ocr-vie`, phải tải lại PDF); (d) giới hạn cỡ tập test vì chi phí Qwen trên Kaggle.

### 11.13. Kết quả Kaggle lần 4: hỏi–đáp không dùng án (2026-10-11, `outputs/results (1)/`)

| hỏi–đáp, 187 câu | recall | precision | đúng hết | đủ+thừa | một phần | sai hết | không trích | ứng viên TB |
|---|---|---|---|---|---|---|---|---|
| lần 3 (có án) | 0,52 | 0,59 | 56 | 19 | 53 | 44 | 15 | 10,8 |
| lần 4 (không án, 2 node tội, ≤5 vấn đề, 4 chỗ) | 0,50 | 0,59 | 55 | 16 | 52 | 53 | 11 | 11,9 |

- Điều chuẩn trong ứng viên: 223/355 cả hai lần (tội 157 → 161, phần chung 61 → 58, BLTTHS 5 → 4). Bỏ án không mất độ phủ, bớt 3 lời gọi/câu. Từng câu: lần 4 tốt hơn 18, kém hơn 25 (phần lớn là dao động của Qwen).
- Tuyến đoán tội (2 node) thành tuyến chính: riêng nó tìm ra 55 điều (lần 3: 33).
- **Lỗi tuyến vấn đề pháp lý: Qwen chép danh sách ví dụ trong `LEGAL_ISSUES_PROMPT`**: "độ tuổi chịu trách nhiệm hình sự" 146/187 câu, "thẩm quyền điều tra" 93, "tình tiết tăng nặng" 92, "lỗi" 91. Các điều chung chung này chiếm 4 chỗ riêng, đẩy ra 16 điều đúng mà tuyến đã tìm ra (8 BLTTHS, 8 BLHS), ví dụ BLTTHS 155 ở câu "rút đơn yêu cầu khởi tố".
- Đáp án tự động có nhiễu: luật sư hay nhắc BLTTHS 155 cho cả câu "giao cấu với người dưới 16 tuổi phạm tội gì".

### 11.14. Hỏi–đáp: diễn đạt lại câu hỏi bằng ngôn ngữ pháp lý; chạy lại riêng câu sai (2026-10-12, người dùng đề xuất)

- Người dùng: câu hỏi đời thường khác xa câu chữ luật nên so vector yếu; nên làm như bước "mapping to legal essence" (OntologyAlign) của bài báo. Researcher của bài báo cũng gọi LLM (trích đặc trưng; đoán tội O(q), công thức 11).
- Bước mới `rewrite_question` (`QA_REWRITE_PROMPT`, 1 lời gọi, `dien_dat_lai` = True, tắt bằng `--khong-dien-dat-lai`): Qwen diễn đạt lại câu hỏi bằng thuật ngữ BLHS/BLTTHS, giữ đủ tình tiết, không kết luận, không ghi số điều. Câu này dùng cho tìm theo nội dung luật, văn bản hướng dẫn, xếp hạng chỗ riêng; tuyến đoán tội và vấn đề pháp lý đọc cả câu gốc lẫn câu diễn đạt lại. Bước viết câu trả lời vẫn dùng câu gốc.
- `LEGAL_ISSUES_PROMPT`: bỏ danh sách ví dụ cụ thể (Qwen đã chép), chỉ mô tả hai loại; dặn chỉ nêu vấn đề chính câu hỏi đặt ra.
- 4 chỗ riêng: các điều của tuyến vấn đề pháp lý xếp theo cosine giữa tên điều và câu đã diễn đạt lại (trước: theo thứ tự Qwen nêu).
- `--chi-cau FILE` (danh sách qa_number, hoặc file kết quả: lấy câu chưa đúng hết). `data/qa/cau_sai_lan4.json`: 132 câu lần 4 chưa đúng hết. Notebook `CHUC_NANG = 'hoi-dap-cau-sai'` (lượt 6, chia 2 GPU, tag `causai`).

### 11.15. Kết quả lần 5: diễn đạt lại, chỉ 132 câu sai của lần 4 (2026-10-12, `outputs/results copy/`)

So trên đúng 132 câu đó (lần 3 cũng chạy 132 câu này nhưng không chọn theo nó, nên là mốc "chạy lại thì dao động bao nhiêu"):

| 132 câu | recall | precision | đúng hết | sai hết | điều chuẩn trong ứng viên (tội / chung / BLTTHS) | Qwen trích đúng (tội / chung / BLTTHS) |
|---|---|---|---|---|---|---|
| lần 3 (có án) | 0,38 | 0,48 | 16 | 43 | 162/293 (114 / 46 / 2) | 61 / 25 / 2 |
| lần 4 | 0,29 | 0,42 | 0 | 53 | 161/293 (118 / 42 / 1) | 50 / 22 / 1 |
| lần 5 (diễn đạt lại) | 0,33 | 0,45 | 14 | 51 | **173/293** (123 / 45 / 5) | 60 / 20 / 3 |

- Diễn đạt lại giúp tìm kiếm: +12 điều chuẩn vào ứng viên so với lần 4 (BLTTHS 1 → 5, tội 118 → 123). Nhưng điểm cuối (recall 0,33, 14 câu đúng hết) không hơn mức dao động khi chạy lại (lần 3 trên cùng 132 câu: 0,38, 16 câu). Từng câu so lần 4: tốt hơn 26, kém hơn 15.
- Qwen lại chép chữ trong phần mô tả của `LEGAL_ISSUES_PROMPT`: "điều kiện chịu trách nhiệm hình sự" 36/132 câu, "trường hợp loại trừ trách nhiệm hình sự" 14.
- Chỗ mất điểm vẫn là bước Qwen trích điều trong câu trả lời. Qwen chạy với temperature 0,1 nên mỗi lần chạy dao động; so sánh giữa các lần cần chạy đủ 187 câu hoặc đặt temperature 0.

### 11.16. Chống Qwen chép chữ của prompt (2026-10-12, người dùng yêu cầu)

- Đo lần 5 (cụm 3 từ của đầu ra có trong prompt mà không có trong câu hỏi): diễn đạt lại 0; đoán tội 8 tên dính "Bộ luật Hình sự" (vô hại); vấn đề pháp lý chép nặng ("điều kiện chịu trách nhiệm hình sự" 73 cụm, "trường hợp loại trừ" 14).
- Ba lớp: (1) `LEGAL_ISSUES_PROMPT` viết lại không còn cụm danh từ để chép, chỉ mô tả cách làm; (2) mỗi vấn đề phải kèm `trich` = đoạn chép nguyên văn từ câu hỏi, đầu ra JSON `[{"van_de", "trich"}]` (`parse_issues`); (3) `grounded_issues` bỏ vấn đề có trích dẫn < 70% từ nằm trong câu hỏi + câu diễn đạt lại, hoặc có cụm 3 từ của prompt mà câu hỏi không có (`copied_from_prompt`, trừ tên luật `LAW_NAME_GRAMS`). Vấn đề bị bỏ ghi trong `llm_van_de` với `bo`; `run_qa_pilot.py` in số bị lọc theo lý do.
- Thử bộ lọc chép trên 660 vấn đề của lần 5 (với prompt lần 5): lọc 135 (36 "điều kiện chịu trách nhiệm hình sự", 14 "trường hợp loại trừ…").

### 11.17. Temperature 0 và phép thử xếp lại điều (2026-10-12, người dùng yêu cầu)

- Notebook đặt `LLM_TEMPERATURE=0` (khoá cache có temperature nên cache cũ không dùng lại).
- Tín hiệu đo trên lần 5 (1.575 điều đưa cho Qwen): điều chỉ 1 tuyến tìm ra đúng 6%, 2 tuyến 35%, ≥3 tuyến 54%; judge "thỏa mãn" đúng 46%, "không thỏa mãn" 8%; vị trí 1-3 đúng 25%, 9-12 đúng 6%. Không cắt điều nào (nhóm 1 tuyến vẫn có 80 điều đúng, nhóm "không thỏa mãn" 109).
- `--xep-lai` (`xep_theo_do_chac`, `order_by_confidence`): trong prompt trả lời, điều judge "thỏa mãn" trước, rồi theo số tuyến cùng tìm ra; mặc định tắt (thứ tự cũ: "thỏa mãn" trước, rồi theo thứ tự tuyến).
- Notebook `CHUC_NANG = 'hoi-dap-cau-sai-ab'`: 132 câu sai của lần 4, lượt 6 (không xếp) rồi lượt 7 (`--xep-lai`, tag `causai_xep`) trên cùng GPU; lượt 7 dùng lại cache của 6, chỉ bước viết câu trả lời là mới.

### 11.18. Dựng graph với kho congbobanan (2026-10-12, người dùng chọn chạy Kaggle ngay)

- `build_cases.py --all-crimes --anle data/raw/anle/documents.parquet --congbobanan data/raw/congbobanan --corpus-max-per-crime 20 --test-per-crime 5 --test-min-cases 10` → kho 2.169 / test 560 (số liệu ở mục 11.13 "Cào án").
- Trích đặc trưng GPT-4o-mini (`extract_case_features.py --workers 8`, thêm `--workers`): 2.729 án, 0 lỗi JSON; 2 án test không có "hành vi phạm tội". Bộ kiểm tra gắn cờ 7% án cbba (giá trị/thái độ không có trong văn bản): đọc mẫu thấy là lỗi diễn đạt do prompt viết cho tội tài sản ("tài sản trị giá 0 đồng", "tài sản trị giá 72 phần trăm tổn thương"), không phải bịa nặng.
- Ép dùng OpenAI mà không đọc `.env`: `LLM_API_KEY= DEEPSEEK_API_KEY= LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini .venv/bin/python scripts/...` (`load_dotenv(override=False)` không ghi đè biến đã đặt, kể cả rỗng); kiểm tra bằng in `provider, model, base_url` của `AppConfig`.
- `build_graph.py --extra-laws data/processed/law_bltths_vn.json data/processed/law_xlvphc_vn.json data/processed/law_nd282_vn.json` (6 phút CPU): 6.507 cạnh SIMILAR_TO, **63% nối hai án chung điều** (ghép ngẫu nhiên 0,9%); Louvain 34 cụm (16–220 án). Tóm tắt cụm GPT-4o-mini (34 lời gọi): mỗi cụm một nhóm tội riêng (thương tích, tham nhũng, thuế/hóa đơn, đánh bạc, ma túy, mại dâm, tiền giả, giao thông, rừng/động vật…), không còn trùng như các lần trước.
- Dry-run hỏi án 560 án như bài báo: ~122.566 lời gọi (~368 triệu token vào). Log Ollama lần 3: ~6.000 lời gọi/giờ/GPU T4 → ~10 giờ cho lượt 4 trên 2 GPU. Notebook: `hoi-an` = lượt 4 chia đôi; `hoi-an-khongtach` = lượt 5 chia đôi (phiên riêng).
- Test: 180 passed, 1 skipped.

### 11.18. Kết quả lượt 6/7: chống chép + temperature 0, không xếp / xếp lại (2026-10-14, `outputs/results (2)/`)

132 câu sai của lần 4:

| | recall | precision | đúng hết | sai hết | điều chuẩn trong ứng viên (tội / chung / BLTTHS) | Qwen trích đúng |
|---|---|---|---|---|---|---|
| lần 3 | 0,38 | 0,48 | 16 | 43 | 162 (114 / 46 / 2) | 88 |
| lần 4 | 0,29 | 0,42 | 0 | 53 | 161 (118 / 42 / 1) | 73 |
| lần 5 (diễn đạt lại) | 0,33 | 0,45 | 14 | 51 | 173 (123 / 45 / 5) | 83 |
| lượt 6 (chống chép, temp 0) | 0,35 | 0,48 | 12 | 46 | 167 (123 / 40 / 4) | 88 |
| lượt 7 (= 6 + `--xep-lai`) | 0,36 | 0,48 | 14 | 47 | 167 | 93 |

- Chống chép có tác dụng: vấn đề chung chung biến mất; 52/630 vấn đề bị lọc, gần hết vì chép cụm "quy định chung (của Bộ luật Hình sự)" trong prompt mới; không vấn đề nào bị lọc vì trích dẫn sai. Đổi lại điều phần chung trong ứng viên giảm 45 → 40 (luật sư hay trích Điều 2, 12 kiểu chung chung, các vấn đề chép trước đây tình cờ trúng).
- Xếp lại: cùng danh sách ứng viên (132/132), Qwen trích đúng 88 → 93 điều; từng câu tốt hơn 7, kém hơn 5, giống 120. Tác dụng nhỏ nhưng là thật (temperature 0).
- 12 lời gọi vấn đề pháp lý bị cắt ở 512 token (JSON có trích dẫn dài hơn): nâng lên 1.024.
- Trên 132 câu khó, mọi cấu hình nằm trong 0,29–0,38: graph đưa được ~57% điều chuẩn vào ứng viên, Qwen trích được ~55% số đó.

### 11.19. Kết quả hỏi án lần 4 trên test mới (2026-10-14, `outputs/results (3)/`, chưa xong)

Lượt 4 (như bài báo) bị cắt ở 12 giờ: **471/560 án** (phần 1: 242/280, phần 2: 229/280); `cache_llm.tar.gz` (210 MB) đủ để chạy tiếp. Tốc độ thật ~5.000 lời gọi/giờ/GPU (58.630 + 61.803 lời gọi trong 12 giờ). Gộp: `outputs/case_pipeline_qwen3_8b-q8_0_baibao_lan4_471.json`.

- **Tội acc 0,30 / micro-F1 0,51; điều acc 0,30 / micro-F1 0,50** (bài báo Qwen3-8B CAIL: 0,409 / 0,479).
- Lỗi theo bước (471 án): đúng hết 138 (29%); **đủ nhưng thừa điều 159 (34%)**; đáp án không vào ứng viên 103 (22%); Auditor bác điều đúng 28 (6%); chọn sai hẳn 35 (7%); thiếu một phần 8.
- **Nguyên nhân thừa điều = liệt kê bị cáo:** Qwen liệt kê nhiều người ở 350/471 án (TB 2,56/án) trong khi 439/471 án chỉ có 1 tội; mỗi người được đoán riêng rồi lấy hợp. Ở án congbobanan nhiều tên, chỉ 482/978 tên có dấu hiệu là bị cáo trong bản án (còn lại là bị hại, người liên quan, cả "đồng chí …" công an). Gộp lại theo đa số bị cáo trên chính kết quả này cho acc 0,49 (bị cáo đầu tiên 0,50), nhưng đó là chỉnh sau khi xem test. Cách sửa không dựa vào nhãn: lấy tên bị cáo từ phần đầu bản án ("Bị cáo: …", như CAIL có sẵn tên), chỉ dùng LLM liệt kê khi không có.
- Ứng viên: 402/507 điều đúng (79%) được tìm ra; tuyến án tìm riêng 118 điều, đoán tội riêng 113, cả hai 171; 105 điều không tuyến nào ra, rải rác nhiều tội (không phải do kho thiếu án: mọi điều bị sót đều có ≥5 án trong kho). Khác hỏi–đáp: ở đây tuyến án có đóng góp riêng.
- 126 câu trả lời bị cắt ở `max_tokens=1024` (không cache).

**Phân tích sâu (2026-10-14, người dùng hỏi vì sao thấp hơn bài báo):**
- Bài báo (Table 2, Qwen3-8B, đọc lại PDF): LegalGraphRAG CAIL acc 40,9 / F1 52,8; CMDL acc ~58–70 (theo nhóm tội); Qwen3-8B một mình CAIL ~28 acc. Mình: acc 0,30 / F1 0,51 → **F1 gần bằng CAIL, acc thấp 11 điểm vì thừa điều** (acc là khớp nguyên tập).
- Khác bài báo về dữ liệu: bài báo lọc diễn biến < 1.024 ký tự chữ Hán (TB 655), test 1,72 bị cáo/án do dataset cho sẵn tên; kho 14.049 án dài TB 400 ký tự. Mình: diễn biến trung vị 5.037 ký tự (90/560 án > 10.000), tên bị cáo do Qwen tự liệt kê.
- **Lỗi code 1 — tóm tắt cụm rỗng:** `qa/pipeline.reranked_cases` ghi danh sách cụm bằng `g.node(c).get('description')`, nhưng node Cluster lưu ở `summary` → Qwen nhận "1. 2. 3. 4. 5." trống. Có từ khi thêm rerank (11.5); ảnh hưởng hỏi án lần 3, 4 (và hỏi–đáp có `--rerank`).
- **Lỗi 2 — Qwen chép ví dụ `[3,1,2]` của `RERANK_CLUSTERS_PROMPT`:** 1.152/1.206 lượt giữ cụm số 3 và 1 (dựng lại danh sách ứng viên khớp 1.197/1.206 lượt). `RERANK_CASES_PROMPT` cũng có `[3, 1, 2]`; án giữ lại lệch về code3. Hệ quả: 3 án embedding trực tiếp có điều đúng ở 67% lượt, sau rerank còn 36% (mất 428, cứu 50); cụm được chọn có án cùng điều 28%.
- Từng bước (1.206 lượt bị cáo): Qwen đoán tội ra điều đúng 45%; Auditor nhận 89% điều đúng, 27% điều sai; khi điều đúng đã qua Auditor, Adjudicator chọn trúng 83%.
- **Lỗi 3 — Adjudicator khi Auditor bác hết:** 165 lượt Auditor bác mọi ứng viên, 163 lượt Adjudicator vẫn nêu điều (169 điều sai); 152/1.238 điều Adjudicator nêu nằm ngoài danh sách ứng viên. Bỏ các lượt đó trên kết quả này cho acc 0,376 (chỉnh sau khi xem test).
- Ví dụ cbba-1010623 (đáp án 351 xúc phạm Quốc kỳ): 3 án embedding đều 351, Qwen giữ 2 án 133; "bị cáo" thứ hai (Qwen tự thêm) bị Auditor bác hết nhưng Adjudicator vẫn nêu 134, 156, 139, 155 → dự đoán [351, 134, 156, 139, 155].

## 10. Tham chiếu

- Sơ đồ tiến độ và kiến trúc truy vấn: <https://claude.ai/artifact/BMLpjNNcp1J9sgwnoyUX11> (artifact riêng của người dùng). Lưu ý: sơ đồ truy vấn trong đó còn thiếu 2 bước đã nêu ở mục 4.2.
- Repo gốc: <https://github.com/XMUDeepLIT/LegalGraphRAG>. Có thể clone ra một thư mục ngoài repo này để đọc. `docs/TABLE2_REPRODUCTION.md` của họ mô tả cách dựng corpus 14.049 án từ CAIL, JuDGE và CMDL.
