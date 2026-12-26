# Kiểm toán trước khi viết bài báo — LegalGraphRAG hỏi–đáp (2026-12-21)

> Đọc sau `docs/HANDOFF_v4_stability.md`. File này liệt kê những gì **chưa đủ chuẩn cho một bài hội nghị/tạp chí tốt**, kèm số liệu đã đo lại trên chính kết quả trong `outputs/` và cache LLM trong `.cache/`, và những gì đã sửa trong code hôm nay. Mọi con số dưới đây đều tính lại được bằng file trong repo (không có số ước lượng, trừ chỗ ghi rõ "ước tính").

---

## 0. Tóm tắt một trang

| # | Vấn đề | Mức | Trạng thái |
|---|---|---|---|
| 1 | Tập 106 câu vừa là tập phát triển vừa là tập test: luật/từ khóa trong code được viết từ chính các câu sai của 106 câu | **Chặn bài báo** | Cần tập test mới (mục 6) |
| 2 | Kết quả không lặp lại: cùng prompt, cùng temperature 0 → câu trả lời khác | **Chặn bài báo** | Đã sửa phần code; cần 1 lần thử GPU (mục 5) |
| 3 | Điểm v4 (80/106, 79/106) không có điểm từng câu lưu lại; người chấm là AI, không mù, không có đáp án chuẩn | **Chặn bài báo** | Cần chấm lại (mục 6) |
| 4 | Không có baseline cùng model và không có ablation từng module | **Chặn bài báo** | Cần chạy (mục 6) |
| 5 | Câu hỏi Facebook (dữ liệu cá nhân) nằm nguyên văn trong file đã commit của repo **public** | **Chặn bài báo** (đạo đức dữ liệu) | Nhóm quyết định (mục 4) |
| 6 | Ba quy tắc pháp lý "bắt buộc" sai so với chính văn bản luật trong đồ thị; tuổi tính theo ngày chạy | Sai nội dung | **Đã sửa** (mục 3) |
| 7 | Bug cũ còn sống: rerank cụm đọc nhầm trường → LLM nhận danh sách cụm rỗng | Sai code (nhánh hỏi án) | **Đã sửa** (mục 3) |
| 8 | Thiếu thông tin tái lập: 33 file chưa commit, không ghi cấu hình server, ID canary để ở `/tmp` (đã mất) | Tái lập | **Đã sửa phần code** (mục 3) |
| 9 | Điểm dev sạch (tắt luật dev, 106 câu, AI chấm): 65/106 ok khi không sửa, 63/106 khi có 3 sửa chung; số câu "not" giảm 21 → 13 (p = 0,021) | Số liệu thật | Mục 14 |
| 10 | Nhánh `feat/neuro-symbolic-engine`: bộ máy suy luận ký hiệu làm ok giảm 63 → 54/106 (p = 0,049); cách làm kiểu JurisMA (phiếu yếu tố + tìm luật theo bản nháp) lên 69/106 (so với B p = 0,35) | Số liệu thật | `docs/NEURO_SYMBOLIC_2026-12-23.md` mục 5–6 |

---

## 1. Rò rỉ tập test (106 câu) vào hệ thống

**Bằng chứng trực tiếp — v3 (commit `7f62ade`, `planner.py::_deterministic_gap_lookups`):** 12 luật từ khóa chứa nguyên văn, kể cả lỗi chính tả, của câu hỏi trong tập 106:

| Từ khóa trong code | Câu (STT) chứa đúng chuỗi đó |
|---|---|
| `quýnh` | 58, 100 |
| `súc phạm danh dự sĩ nhục đánh` | 44 |
| `đá ngã xe` | 76 |
| `ngâm đơn`, `ỉm hồ sơ` | 35, 63 |
| `bằng thpt giả` | 55 |
| `không giấy` + `mua xe` | 75 |
| `lưu ký` | 57 |
| `rửa tiền` | 25 |

→ **Kết quả v3 85/106 (97,7% câu rõ) không được báo cáo như kết quả test.**

**v4 đã bỏ các chuỗi trên, nhưng vẫn còn rò rỉ gián tiếp:** các "bất biến" trong `reasoning/symbolic.py` và luật kiểm tra trong `reasoning/verifier.py` được viết để chữa đúng danh sách câu tụt điểm của v2 (sheet "Tổng hợp" của `outputs/so_sanh_35b_truoc_sau_fix_106_cau.xlsx`):

| Câu sai của v2 | Luật được thêm sau đó |
|---|---|
| 5 (nói công an truy tố) | bất biến "Thẩm quyền tố tụng" + verifier #2 (kích hoạt ở 20/106 câu) |
| 6 (Điều 51 điểm x cho ông bà) | bất biến Điều 51 (kích hoạt ở 6, 19, 42) |
| 17, 87 (rút đơn, Điều 155) | luật Điều 155 + verifier #3, #4 |
| 19 (321 ↔ 322) | bất biến đánh bạc + verifier #5 |
| 49 (171 ↔ 168) | bất biến cướp giật |
| 51 (khám nghiệm tử thi) | verifier #1 |
| 55 (341 ↔ 342) | bất biến giấy tờ giả |
| 61 (1/3 của 15 tháng) | `check_sentence_reduction_ratio` (kích hoạt đúng 1 câu: 61) |

Ví dụ trong prompt IRAC (`syllogism.py`, "gia_thuyet_doi_lap") liệt kê đúng các cặp này. Đây là thiết kế hợp lý cho một sản phẩm, nhưng trong bài báo, 106 câu chỉ còn là **tập phát triển (dev)**.

---

## 2. Kết quả không ổn định — đo lại từ cache

Hai lượt 106 câu (`.cache/llm_v4_static_fresh` và `_r2`) dùng cache riêng, nên có thể so **cùng một prompt, từng chữ, ở hai lượt**:

| Loại lời gọi (cùng prompt ở cả hai lượt) | Số prompt chung | Câu trả lời giống hệt |
|---|---:|---:|
| Tất cả | 1.683 | **83,7%** |
| Bước 1 diễn đạt lại (`QA_REWRITE_PROMPT`) | 106 | **12,3%** |
| Chấm yếu tố cấu thành (`QA_JUDGE_ELEMENTS_PROMPT`) | 466 | 67,8% |
| true/false (`JUDGE_LAW_SIMPLE`, `JUDGE_LAW_FINAL`) | 1.071 | 97,9–99,4% |

Canary 15 câu, `PARALLEL=1`: 323 prompt chung, 93,8% giống. **Lệch ngay ở lời gọi thứ 2 của lượt** (đoán tội: `["Tội cố ý gây thương tích…"]` ở lượt 1, `[]` ở lượt 2). Server greedy, một luồng, vẫn không lặp lại được.

Hệ quả ở mức câu hỏi (106 câu, hai lượt):
- Tập điều luật trích dẫn (mã văn bản + điều) giống nhau: **25/106**, Jaccard trung bình 0,50; **13 câu không có điều nào chung**.
- Câu trả lời giống từng chữ: 0/106. CoVe sửa câu trả lời ở 30 và 32 câu.
- Kể cả khi Bước 1 giống hệt (13 câu), tập trích dẫn vẫn chỉ giống ở 2/13: nhiễu nằm ở **mọi bước**, không chỉ Bước 1.

**Về giải thích nguyên nhân trong HANDOFF_v4** ("sai số 1e-5 đổi expert #8 ↔ #9"): chưa có phép đo nào (không có log logit/router). Trong bài báo chỉ được viết điều đã đo: *server không trả cùng đáp án cho cùng prompt*. Nguyên nhân đã được tài liệu hóa, khớp với cấu hình này:
- Kernel GPU phụ thuộc kích thước batch, nên temperature 0 vẫn ra kết quả khác: Thinking Machines, "Defeating Nondeterminism in LLM Inference" (2025).
- Dùng lại prefix cache: đường tính khác đường tính mới. arXiv 2609.04748 đo được trên llama.cpp: tắt dùng lại prefix thì mọi token lặp lại; bật lên thì lệch, và lệch nhiều hơn ở 4-bit. Ollama chính là llama.cpp chạy bản Q4_K_M, bật cache prompt.

**Thiết kế thí nghiệm canary** cũng không đủ để kết luận:
- Chọn 15 câu "khó/lệch nhất" theo chính kết quả, nên chạy lại kiểu gì cũng có xu hướng bớt lệch (hồi quy về trung bình).
- Đổi 6 thứ một lúc (PARALLEL, KV f16, FA, seed, RRF, số shard).
- 9/15 so với 6/15: Fisher p = 0,47. 4/15 so với 0/15: p = 0,10.

**Về câu "75,0% ± 0,5%":** đó là n = 2 lượt, và che mất 14 câu đổi kết quả. Khoảng tin cậy 95% (Wilson) của 80/106 là [66,5%; 82,7%]. Hai lượt giống hệt nhau về hệ thống đã lệch ~14 câu, nên các mức 85/82/80/79 (v3, v4_clean, r1, r2) **không khác nhau có ý nghĩa**.

**"97,7% / 88,9% câu rõ"** bỏ các câu "cần hỏi" khỏi mẫu số. Chỉ số chính phải là ok/106.

---

## 3. Đã sửa trong code hôm nay (279 test passed, 1 skipped)

| Sửa | File | Test |
|---|---|---|
| Bỏ **Điều 226** khỏi danh sách Điều 155 khoản 1 BLTTHS. Văn bản BLTTHS trong đồ thị chỉ liệt kê 9 điều (134, 135, 136, 138, 139, 141, 143, 155, 156). Code cũ đưa 226 vào "QUY TẮC BẮT BUỘC" cho LLM | `reasoning/symbolic.py`, `graph/legal_links.py` | `test_victim_request_list_matches_bltths_155_text_in_graph` (đối chiếu trực tiếp văn bản trong đồ thị) |
| Mốc **14 tuổi** (tuổi chịu TNHS, BLHS Điều 12). Nhóm cũ "từ đủ 13 đến dưới 16" che mất mốc này | `symbolic.py` | `test_age_bracket_separates_14_…` |
| **Kháng cáo khi vắng mặt**: 15 ngày tính từ ngày nhận/niêm yết bản án (Điều 333 khoản 1). Code cũ khẳng định "đã hết thời hạn" | `symbolic.py` | `test_appeal_window_notes_absent_defendant_…` |
| **Ngày tham chiếu cố định** `--ref-date MM/YYYY`. Trước đây prompt ghi `date.today()`, nên cùng câu hỏi chạy tháng 11 và tháng 12 ra prompt khác và tuổi tính khác (câu 96: tuổi tính tới 12/2026) | `scripts/answer_batch.py`, `run_on_modal.py` | `test_ref_date_and_rewrites_from` |
| **Bước 1 cố định** `--rewrites-from RUN.json`: dùng lại câu diễn đạt lại của một lượt, không gọi LLM. Mọi lượt/ablation có cùng đầu vào tìm kiếm | `qa/pipeline.py` (`answer_question(rewrite=…)`), `answer_batch.py` | `test_stored_rewrite_skips_step1_…` |
| **Cache phát lại được**: câu trả lời bị cắt ở giới hạn token tường minh nay được cache (gắn `"truncated": true`). Trước đây 29 câu bị cắt trong hai lượt luôn bị hỏi lại, nên chạy lại từ cache vẫn khác | `llm.py` | `test_cut_answer_with_explicit_limit_is_cached_…` |
| **Manifest** `<kết quả>.manifest.json`: commit, số file chưa commit + hash diff, hash đồ thị, hash file prompt, cấu hình, model, cấu hình server, danh sách ID | `vn_legal_graph/run_manifest.py`, `answer_batch.py` | `test_manifest_records_…` |
| **Provider vLLM** (OpenAI-compatible, tắt thinking bằng `chat_template_kwargs`, header proxy Modal), `raw_chat()` không cache | `llm.py`, `config.py` | `test_vllm_provider_…`, `test_raw_chat_is_never_cached` |
| **Server vLLM batch-invariant** trên Modal (chưa chạy) | `modal_vllm_app.py` | `test_vllm_app_constants_and_server_env` |
| **Máy đo độ lặp lại** của server | `scripts/determinism_probe.py`, `run_on_modal.py --probe-cache` | `tests/test_determinism_probe.py` |
| Bug 2026-10-14 **còn sống**: `reranked_cases` đọc `description` của Cluster, trong khi 34/34 cụm lưu ở `summary`, nên LLM nhận "1. 2. 3. 4. 5." rỗng. Ảnh hưởng nhánh hỏi án (`case_pipeline.py` dùng hàm này) | `qa/pipeline.py` | `test_cluster_rerank_shows_cluster_summaries_…` |
| Danh sách 15 ID canary (mất cùng `/tmp`) lấy lại từ file kết quả | `outputs/canary15_ids.txt` (git bỏ qua) | — |

**Chưa làm, cần nhóm quyết:**
- `outputs/hierargraph.pkl` vẫn còn 2 cạnh `LEGAL_DEP` BLTTHS 155 ↔ BLHS 226 (`scripts/enrich_graph_links.py` chỉ thêm, không xóa). Gỡ trước lượt chạy báo cáo:
  ```bash
  .venv/bin/python -c "
  from vn_legal_graph.graph.graph_db import HierarGraph
  g=HierarGraph.load('outputs/hierargraph.pkl'); G=g.graph
  bad=[(u,v,k) for u,v,k,d in G.edges(keys=True,data=True) if d.get('relation')=='LEGAL_DEP' and {u,v}=={'law:bltths:155','law:226'}]
  G.remove_edges_from(bad); g.save('outputs/hierargraph.pkl'); print('removed',len(bad))"
  ```
- Prompt rerank vẫn có ví dụ `[3, 1, 2]` mà Qwen từng chép (HANDOFF 11.19). Nếu báo cáo nhánh hỏi án thì phải sửa và chạy lại.

---

## 4. Dữ liệu cá nhân trong repo public

`gh repo view` báo repo **PUBLIC**. `.gitignore` ghi rõ câu hỏi Facebook là dữ liệu cá nhân, không được commit. Nhưng nguyên văn các câu này (so khớp ≥ 8 từ liên tiếp) đang nằm trong file **đã commit**:
- `app/service.py`: câu 38, 53, 59, 61
- `app/api.py`: câu 26
- `tests/test_symbolic.py`, `tests/test_syllogism_verifier.py`, `tests/test_decompose.py`, `tests/test_reasoning_pipeline.py`: câu 5, 19, 38, 61

Việc cần làm:
1. Thay bằng câu viết lại hoặc câu tổng hợp.
2. Quyết có viết lại lịch sử git hay chuyển repo sang private không. Việc này khó đảo ngược, nên nhóm tự quyết.
3. Bài báo cần mục *data statement*: nguồn, sự đồng ý, cách ẩn danh.

---

## 5. Cách sửa lỗi không ổn định — thứ tự làm

**Mục tiêu:**
- *Tái lập* (cùng đầu vào → cùng đầu ra) để số trong bài kiểm chứng được.
- *Đo độ bền* riêng: chạy nhiều seed/lượt, báo cáo trung bình ± độ lệch và tỷ lệ đồng ý từng câu.

**Bước A — đã xong (code, $0):** ngày cố định, Bước 1 cố định, cache phát lại, manifest, probe.

**Bước B — 1 lần thử GPU (cần người dùng đồng ý chi):**
```bash
# B1. Server hiện tại (Ollama, Q4_K_M, A100): đo mức lặp lại thật
.venv/bin/python scripts/run_on_modal.py --probe-cache .cache/llm_canary15_det_r1 --tag probe_ollama --skip-pull
# B2. vLLM batch-invariant (FP8, H100): tải trọng số lần đầu bằng CPU (pull), rồi đo
.venv/bin/python scripts/run_on_modal.py --app-file modal_vllm_app.py --probe-cache .cache/llm_canary15_det_r1 --tag probe_vllm
```
- Mỗi lần: 120 prompt × 3 lượt, xáo thứ tự, 8 request song song. Kết quả ở `outputs/determinism_probe_<tag>.json`.
- Chi phí **ước tính**: mỗi lần 10–25 phút GPU (gồm khởi động) ≈ 0,5–1,7 USD (A100 0,000694 USD/s, H100 0,001097 USD/s theo bảng giá trong `run_on_modal.py`).
- Tài liệu vLLM ghi Qwen3.6-35B-A3B-FP8 nằm trong danh sách đã kiểm thử batch invariance ("CUDA only"), GPU compute capability ≥ 8.0. `modal_vllm_app.py` **chưa chạy lần nào**: probe là phép kiểm tra.

**Bước C — chọn server theo kết quả probe:**
- vLLM đạt ~100% giống hệt → mọi lượt báo cáo chạy trên vLLM. Lưu ý FP8 là bản model khác Q4_K_M, nên chạy lại cả baseline.
- Không đạt → giữ Ollama, báo cáo **trung bình ± độ lệch của ≥ 3 lượt độc lập** kèm tỷ lệ đồng ý từng câu, không viết "deterministic". Cache của mỗi lượt là bản ghi để kiểm chứng.

**Bước D — giảm độ nhạy của pipeline:** chỉ đo được sau Bước C, trên tập test mới:
- CoVe sửa 30/106 câu và nhận bản sửa khi số lỗi tầng 1 **không tăng** (`<=`), tức nhận cả bản sửa không bớt lỗi nào. Chạy ablation `--no-cove` (đã có cờ).
- Hop-2 thêm ~385 điều/lượt, 87% bị judge bác. Nhưng điều bị bác lại được trích **nhiều hơn** điều được nhận (37–40 so với 13–17 mỗi lượt). Không lọc hop-2 theo judge được; judge yếu ở điều tố tụng/không có `judge_dep`.

---

## 6. Thí nghiệm còn thiếu cho bài báo

1. **Tập test mới, khóa trước khi xem:**
   - (a) 100–150 câu hỏi mới, chưa ai trong nhóm đọc. Gán đáp án chuẩn (điều luật + kết luận) bởi ≥ 2 người có chuyên môn luật, báo cáo Cohen's κ.
   - (b) Song song: 187 câu luatvietnam có đáp án luật sư (`data/raw/questions.xlsx`, chấm tự động recall/precision điều luật). Bộ này từng dùng để chỉnh truy xuất với Qwen3-8B (tháng 10), nên chỉ gọi là "bán độc lập".
2. **Chấm mù, lưu từng câu:**
   - Rubric ok/cần hỏi/not viết trước.
   - Người chấm không biết câu trả lời của phiên bản nào.
   - Lưu điểm từng câu trong repo.
   - Nếu dùng LLM làm giám khảo: ghi model và prompt, đo độ khớp với người trên một mẫu.
3. **Baseline cùng Qwen3.6-35B:**
   - không truy xuất (`answer_without_graph`);
   - RAG thường (BM25 và/hoặc dense trên cùng văn bản luật);
   - pipeline v2.
4. **Ablation từng module:** các preset `v2`, `m1_m2`, `m1_m2_m3`, `full`, `full --no-cove` đã có. Mỗi cấu hình ≥ 3 lượt nếu server không lặp lại được.
5. **Kiểm định thống kê:**
   - McNemar từng cặp cấu hình. Ví dụ trên 106 câu dev: 35B gốc → v2 lợi 23/thiệt 9, p = 0,02 (nhưng người chấm khác nhau giữa hai lần).
   - Khoảng tin cậy 95% cho mọi tỷ lệ.
6. **Nhánh hỏi án** (nếu đưa vào bài):
   - Khử trùng lặp giữa nguồn: 13/560 án test trùng ≥ 50% cụm 8 từ với một án trong kho, ví dụ `vicsr-356` ↔ `cbba-142796` (99%), cùng bản án ở hai nguồn.
   - Sửa prompt rerank `[3,1,2]`.
   - Chạy lại.

**Ước tính chi phí GPU** cho mục 3–4 trên vLLM H100: ~8 lượt × ~1 giờ ≈ 30 USD. Đây là ước tính theo thời lượng lượt Ollama cũ (~55 phút); con số thật đo ở lượt đầu.

---

## 7. Lệnh hữu ích

```bash
.venv/bin/python -m pytest tests/ -q                       # 279 passed, 1 skipped
.venv/bin/python scripts/determinism_probe.py --cache-dir .cache/llm_canary15_det_r1 --dry-run
.venv/bin/python scripts/run_on_modal.py --input outputs/so_sanh_3_model_106_cau.xlsx \
  --id-col "Mã câu" --text-col "Câu hỏi" --ids outputs/canary15_ids.txt --tag canary15_fixed \
  --reasoning-mode full --no-actor-decomposition --ref-date 12/2026 \
  --rewrites-from outputs/answers_qwen3.6_35b-a3b_canary15_det_r1.json \
  --cache-dir .cache/llm_canary15_fixed --dry-run
```

Nguồn đã đọc (2026-12-21):
- vLLM batch invariance: https://docs.vllm.ai/en/latest/features/batch_invariance/
- SGLang deterministic inference: https://docs.sglang.io/docs/advanced_features/deterministic_inference
- arXiv 2609.04748 (đọc phần tóm tắt): https://arxiv.org/abs/2609.04748
- Thinking Machines (qua bài tóm tắt của Simon Willison): https://simonwillison.net/2025/Sep/11/defeating-nondeterminism

---

## 8. Rà soát code nhánh `fix/deterministic-stability` (2026-12-21, lần 2)

Phạm vi: toàn bộ thay đổi chưa commit so với `cda87e2`, gồm 35 file (+1.595/−254 dòng, có cả phần sửa ở mục 3). Không có commit hay nhánh mới trên remote. Ngoài các file đã sửa ở mục 3, file đổi trong hôm nay chỉ có dữ liệu Neo4j (`data/neo4j/`, 18:16).

**Không thấy lỗi đúng/sai** ở các phần:
- nút Guidance tĩnh + cạnh INTERPRETS (`graph/build.py`): 337 nút khớp đúng số mục từng văn bản mà UI ghi (51, 42, 40, 35, 31, 31, 24, 22, 20, 14, 9, 8, 8, 2); 1 nút không có cạnh (CV 64 phần I mục 9, như HANDOFF_v4 ghi);
- `Neo4jGraph.embedding/edges_of`, `_law_subgraph` chạy trên cả hai kiểu đồ thị;
- vector gộp 0,55/0,45 + RRF, cổng CJK, chuẩn hóa tên văn bản (thống nhất giữa `citations`, `batch`, `scoring`);
- verifier luật #7, dựng lại prompt sau khi CoVe kéo thêm điều;
- frontend build xanh (`npm run build`).

**Đã đo — không bị cắt ngữ cảnh ở các lượt 23 văn bản:** dùng tokenizer của chính Qwen3.6-35B-A3B (commit HF `c653bba`), prompt trả lời dài nhất 15.275 token. Cộng 3.072 token trả lời vẫn dưới `OLLAMA_CONTEXT_LENGTH` 24.576.

**Phát hiện — kết quả `v4_clean` (82/106) mà UI và API đang hiển thị:**
- Commit `5b07e7f` (16/12, ngay sau lượt chạy 15/12) ghi `OLLAMA_CONTEXT_LENGTH = 16384`. Không có manifest nên không chứng minh được giá trị lúc chạy.
- Nếu là 16.384 thì prompt trả lời của câu **75, 77, 94** dài hơn cả cửa sổ ngữ cảnh. Câu **8, 59, 81, 96, 103, 106** chỉ còn chỗ cho dưới 2.304 token trả lời (khớp ghi chú "cắt cụt JSON ở #106").
- Con số này đang nằm ở `app/ui.py` (4 ô chỉ số + bảng) và `app/api.py` (`UPDATED_BENCHMARK`). Hai lượt sạch với 23 văn bản cho 80 và 79.
- Nên hiển thị 80/79 (hoặc trung bình kèm khoảng) và ghi rõ đó là tập phát triển.

**Thiết kế cần ablation (không phải bug):**
- CoVe nhận bản sửa khi lỗi tầng 1 không tăng (`<=`).
- Lần hỏi lại chọn câu dài hơn khi số lỗi bằng nhau.

---

## 9. Chấm kết quả canary 20/12 (`canary15_det_r1`, `_r2`) — sơ bộ bởi AI

Chi tiết từng câu: `outputs/cham_canary15_det_r1_r2.xlsx` (git bỏ qua vì chứa câu hỏi FB). Có cột trống để người chấm xác nhận. Mọi điểm đã đối chiếu với văn bản luật trong đồ thị.

| 15 câu khó | ok | cần hỏi | not |
|---|---:|---:|---:|
| R1 (19:06–19:24) | 8 | 4 | 3 |
| R2 (19:26–19:43) | 6 | 4 | 5 |
| v3 cũ, cùng 15 câu (code còn luật từ khóa rò rỉ) | 10 | 3 | 2 |

**Độ lặp lại:** cùng điểm ở 9/15 câu.

**Lỗi luật cụ thể:**
- 41: "Đ171 có ngưỡng 50 triệu" (sai, k1 không có ngưỡng).
- 16 (R2): bịa ngưỡng 31–60% cho Đ260.
- 77: nói Đ142 và Đ145 khởi tố theo yêu cầu bị hại (Đ155 không gồm hai điều này).
- 76 (R2): trích BLDS Đ687 (luật áp dụng có yếu tố nước ngoài).
- 29: "bắt buộc báo gia đình khi gia hạn tạm giam" (Đ119 k6 chỉ quy định khi tạm giam).

**CoVe** sửa 5 câu mỗi lượt. Đối chiếu bản nháp trước CoVe (lấy từ cache):

| Kết quả | Câu |
|---|---|
| Làm hỏng câu đúng | 30 ở **cả hai lượt** (nháp có Đ321 k2c; CoVe cho rằng "chuyển tiền vào tài khoản đánh bạc chưa phải đánh bạc" và dẫn "Điều 62 BLHS" cho đầu thú), 47 R2 (CoVe phản bác điều mà Đ357 k1e quy định nguyên văn), 77 R1 (CoVe thêm lỗi Đ155) |
| Giúp | 96 R1 (nháp hỏng JSON), 19 R2 (sửa điểm x, nhưng vẫn lộ chữ Hán) |
| Không đổi | 76 R1, 106 hai lượt (riêng 106 R1: lời phê của CoVe bịa "ngưỡng 100 triệu" và một nghị quyết không có thật, nhưng câu trả lời giữ đúng) |

→ Ablation `--no-cove` là thí nghiệm đầu tiên nên chạy.

**Lộ chữ Hán trong câu trả lời cuối:**
- `canary15_det_r2` câu 19 ("原则上"), lượt 106 câu `_r2` (cùng câu), `v4_clean` câu 41 ("远低于").
- Câu "0/106 rò rỉ CJK" không đúng với các lượt này.
- Code hiện tại vẫn có thể lọt: cổng CJK của CoVe chỉ từ chối bản sửa; nếu bản nháp cũng có chữ Hán thì bản nháp vẫn được giữ.
- Cần một bước cuối: hỏi lại riêng cho lỗi chữ Hán, hoặc đánh dấu câu là lỗi định dạng.

---

## 10. Kiểm tra "code sửa riêng cho 106 câu" (2026-12-21)

**Mốc thời gian:**
- 106 câu được chấm lần đầu ngày 26/11.
- Mọi commit hỏi–đáp sau đó (28/11 → 16/12) đều làm trong khi xem kết quả của chính 106 câu này.
- Các commit tháng 11 còn tinh chỉnh trên lượt chạy "FB" 294 câu (ghi chú trong `pipeline.py`). Không kiểm được 106 câu có nằm trong đó không, vì `data/raw/fb/` không có trên máy này.

**Không có (đã kiểm):**
- ID câu hoặc số STT trong code chạy thật. Chỉ có trong chữ demo của `app/service.py`.
- Đường tắt trả câu trả lời đã lưu cho câu đã biết. UI chỉ đọc kết quả v3 cho tab "106 câu"; hỏi trực tiếp luôn chạy pipeline.
- Luật từ khóa ở `planner.py`: đã bỏ từ `5b07e7f`.

**Có — chuỗi chép nguyên văn từ câu hỏi, vẫn nằm trong code ĐÃ COMMIT (HEAD, repo public):**

| Chuỗi | File | Câu |
|---|---|---|
| `ngâm đơn`, `ỉm hồ sơ` | `symbolic.py` | 35, 63 |
| `bố là bệnh binh` | `symbolic.py` | 6 |
| `cướp tiệm vàng`, `sơ hở rồi bỏ chạy` | `symbolic.py` | 49 |
| `bằng thpt giả` | `symbolic.py`, `verifier.py` | 55 |

- Bản đã xóa chỉ có trong working tree, **chưa commit**.
- Lượt `v4_clean` (82/106, đang hiện trên UI) chạy với các chuỗi này: prompt của lượt đó còn câu luật Điều 51 kích hoạt bởi "bố là bệnh binh".
- Hai lượt 19/12 (80, 79) đã dùng bản sạch.

**Có — luật viết để chữa đúng câu sai của tập 106, vẫn đang chạy:**
- `verifier.py`: cả 7 luật. Bản HEAD ghi chú thẳng "catches STT 51, 5, 17, 87, 19/49/55, 61, 81". Vòng dọn chỉ xóa ghi chú, luật giữ nguyên.
- `symbolic.py` (đo trên 106 câu dev so với 230 câu luatvietnam bên ngoài):

  | Luật | Dev 106 | Ngoài 230 | Ghi chú |
  |---|---:|---:|---|
  | Đ63 1/3 | 1 (câu 61) | 0 | |
  | Đ333 15 ngày | 1 (câu 38) | 0 | |
  | Tính tuổi | 1 (câu 96) | 2 | |
  | Đ51 điểm x | 3 (6, 19, 42) | 3 | |
  | Thẩm quyền truy tố | 19% | 8% | sinh từ câu 5 |
  | 321/322, 171/168, 341/342 | — | — | sinh từ câu 19, 49, 55 |

  Các câu kích hoạt đều là câu đã sai ở v1/v2.
- `legal_links.py` (thêm ngày 2/12, 3 ngày sau lượt chấm v2):
  - **11/16** cặp tội dễ nhầm khớp đúng một câu dev mà nhận xét chấm cũ nêu cả hai điều: 168/171 (49), 134/138 (76), 141/142/145 (87, 96), 321/322 (19), 341/342 (55), 173/323 (75), 22/24 (58), 174/175 (2, 24, 68), 155/156 (3, 33, 45, 92), 134/123 (86).
  - **10/12** cụm phụ thuộc cũng khớp: 70 (53), 147 (63, 65), 333 (47, 97), 119 (29, 57), 54/51 (106), 229/208 (88)…
- Prompt:
  - Cấm thuật ngữ "khởi kiện vụ án hình sự" (thêm 28/11, sau khi thấy lỗi ở câu 34).
  - Ví dụ "giả thuyết đối lập" trong IRAC liệt kê đúng các cặp trên.
  - Regex chấp nhận "đc/dc/thg/15thang" theo cách viết của câu 61.

**Kết luận:**
- Không có code bám theo ID, nhưng có khoảng 20 luật/cạnh/ví dụ được viết từ lỗi cụ thể của 106 câu.
- 106 câu chỉ được báo cáo như **tập phát triển**.
- Kết quả bài báo phải lấy từ tập test mới khóa trước (mục 6).
- Muốn đo phần đóng góp "chung" thì chạy thêm ablation: tắt `use_symbolic`, `use_legal_verifier`, `use_cove_verifier`, và bỏ cạnh `LEGAL_DEP` (hiện chưa có cờ riêng).
- Trước khi bảo vệ, commit bản đã xóa chuỗi chép, hoặc ghi rõ trong báo cáo rằng HEAD còn các chuỗi này.

---

## 11. Gỡ "code sửa riêng" khỏi pipeline: `dev_rules` (2026-12-21)

**Quy tắc:**
- Lượt nào báo cáo đều chạy với `DEFAULTS["dev_rules"] = False` (mặc định, mọi preset, cả web demo).
- `--dev-rules` (`answer_batch.py`, `run_on_modal.py`) chỉ dùng cho ablation "có luật rút từ tập phát triển".
- Mỗi lượt ghi `dev_rules` vào trace và manifest.

**Khi tắt (mặc định):**

| Thành phần | Khi `dev_rules` tắt |
|---|---|
| Prompt trả lời, diễn đạt lại, vấn đề pháp lý | Dùng `*_PRE_DEV` = văn bản ngày 25/11 (commit `e4475a6`, trước khi chấm 106 câu). Chỉ khác 2 điểm kỹ thuật: dặn viết 100% tiếng Việt; nêu phạm vi kho luật có thi hành án / tạm giữ, tạm giam |
| `symbolic.py` | Không chạy |
| `verifier.py` | Chỉ còn kiểm tra trích dẫn (điều không có trong tài liệu, đoạn trích sai, lệch khoản/điểm, chữ Hán); tắt 7 luật nội dung |
| CoVe | Chỉ kích hoạt khi có lỗi trích dẫn hoặc vụ nhiều chủ thể; prompt kế hoạch/đối chiếu/phán xét bản trung tính |
| Hop-2 | PPR và `expand_law_deps` chỉ đi cạnh `REFERS_TO` (dẫn chiếu tự động từ văn bản luật), không dùng `LEGAL_DEP` tự soạn; Coverage Critic dùng bản không gợi ý số điều |
| IRAC | Giữ phương pháp (IRAC + 4 yếu tố cấu thành theo giáo trình + 1 giả thuyết đối lập), bỏ các cặp ví dụ |

**Giữ lại** (thay đổi kỹ thuật, không mang đáp án của câu nào):
- cách truy xuất (RRF, vector gộp);
- ngân sách token, kiểm tra trích dẫn, cổng chữ Hán;
- các văn bản luật / hướng dẫn đã thêm vào kho (công khai trong báo cáo là kho được mở rộng trong giai đoạn phát triển).

**Kiểm thử:** `tests/test_no_dev_rules.py`
- Chạy preset `full` với LLM giả, gom mọi prompt và khẳng định không còn gợi ý hay cụm chép từ 106 câu.
- Kiểm tra PPR không đi theo cạnh tự soạn.
- Quét toàn bộ code chạy thật để không còn cụm chép.

Kết quả: 284 passed, 1 skipped.

**Chưa đổi:**
- `outputs/hierargraph.pkl` vẫn chứa cạnh `LEGAL_DEP` (không dùng khi tắt), hiển thị trên UI/Neo4j.
- `_MULTI_ACTOR_IRAC_RULES` (nhánh actor-act, tắt trong các lượt KLTN) vẫn có ví dụ cụ thể.
- Các chuẩn hóa prompt tháng 11 (lượt chạy "FB") giữ nguyên vì không xác minh được tập FB có chứa 106 câu hay không.

---

## 12. Chạy lại 35 câu "có code sửa riêng" khi đã tắt luật dev (2026-12-21)

**Cách chạy:**
- Lệnh: `run_on_modal.py --ids outputs/fixcode35_ids.txt --tag fixcode35_nodev --reasoning-mode full --no-actor-decomposition --ref-date 12/2026`.
- Môi trường: Ollama A100, PARALLEL=8; 15 phút, tối đa ~0,60 USD.
- 35 câu = mọi câu mà một luật/gợi ý/cạnh đã gỡ được viết cho nó (mục 10).
- Các lời gọi có prompt không đổi được phát lại từ cache lượt 19/12 R1: khóa cache được chuyển sang dạng có `greedy_seed`; greedy nên kết quả tương đương. 686 lời gọi mới.
- Manifest: `outputs/answers_qwen3.6_35b-a3b_fixcode35_nodev_phan*-4.manifest.json` (`dev_rules: false`).

**Chấm (AI, đối chiếu văn bản luật; `outputs/cham_fixcode35_khong_luat_dev.xlsx`):**

| 35 câu | ok | cần hỏi | not |
|---|---:|---:|---:|
| Không luật dev (21/12) | 15 | 7 | 13 |
| Có luật dev, R1 (19/12) | 21 | 9 | 5 |
| Có luật dev, R2 (19/12) | 24 | 8 | 3 |

**Kiểm định McNemar** (ok so với không ok):
- không luật dev vs R2: 1 câu chỉ bên không-luật-dev ok, 10 câu chỉ bên R2 ok, p = 0,012;
- vs R1: 3/9, p = 0,15;
- R1 vs R2 (độ dao động giữa hai lượt có luật): 5/8, p = 0,58.

**5 câu hai lượt có luật đều ok mà lượt không luật sai.** Câu nào cũng ứng với đúng một thành phần đã gỡ:

| Câu | Lỗi khi không có luật dev | Thành phần đã gỡ |
|---|---|---|
| 6 | Đ322 thay Đ321 | bất biến Đ321/322 và Đ51 x |
| 38 | bỏ hạn kháng cáo 15 ngày | symbolic Đ333 |
| 53 | Đ89 (pháp nhân) thay Đ70 | cụm `LEGAL_DEP` xóa án tích |
| 68 | Đ355 thay Đ174/175 | cặp 174/175 |
| 88 | không biết Đ208 | cạnh 229–208 |

Cùng kiểu: câu 19 (Đ322), 49 ("cướp giật cần vũ lực"), 76 (ngưỡng 31% của Đ138), 5 (bỏ Đ147).

**Không cần luật vẫn đúng:** câu 61 (1/3 thời hạn), 17, 97, 106.

**Kết luận:**
- Một phần đáng kể điểm v4 trên 106 câu đến từ luật viết riêng cho chính các câu đó.
- Con số trung thực trên tập phát triển phải lấy từ một lượt 106 câu với `dev_rules` tắt.
- Con số cho bài báo phải lấy từ tập test mới (mục 6).

**Lỗi còn lại:**
- Câu 57 vẫn lộ chữ Hán ("被告知") dù có cổng CJK. Cổng chỉ hỏi lại một lần rồi giữ bản ít lỗi hơn; cần bước cuối bắt buộc không có chữ Hán.
- Một số câu trích điều sai chương (thủ tục rút gọn, pháp nhân). Đây là điểm yếu truy xuất thật của hệ thống khi không có cạnh tự soạn.

---

## 13. Vì sao lượt không luật dev sai nhiều, và cách sửa chung (2026-12-21)

**Truy từng câu sai trong 20 câu (13 not + 7 cần hỏi) xem điều đúng mất ở bước nào:**

| Bước mất điều đúng | Câu | Ghi chú |
|---|---|---|
| Không truy xuất được (9) | 5, 38, 47, 53, 57, 58, 87, 88, 92 | Với luật dev, R1 có 53, 58, 88, 47 nhờ cạnh `LEGAL_DEP` tự soạn |
| Có trong ứng viên nhưng judge loại (3) | 33, 75, 76 (Đ134) | |
| Đã đưa cho model, model chọn điều bên cạnh (5) | 6 và 19 (Đ322 thay Đ321), 68 (Đ355), 76, 86 | |
| Trích đúng điều nhưng suy luận sai | 24, 29, 47, 49, 96 | quá chắc, suy diễn gia hạn tạm giam, đọc nhầm án 2 năm, tính tuổi |

**Thêm:** nhiều câu trích nhầm điều ở chương đặc thù, vì node Law chỉ có tên điều, không có chương. Ví dụ "Xóa án tích" Đ89 thuộc chương pháp nhân thương mại; BLTTHS 459/460 thuộc thủ tục rút gọn; THAHS 163 thuộc thi hành án pháp nhân; BLTTHS 443 thuộc thủ tục pháp nhân.

**Thử offline (không gọi LLM)** trên 187 câu luatvietnam, đáp án là điều luật sư trích. Các sửa dưới đây không thiết kế trên bộ này. Chỉ tính các tuyến không cần LLM:

| Cấu hình | Điều đúng truy xuất được | Ứng viên/câu |
|---|---|---|
| Hiện tại | 183/355 = 51,5% | 13,5 |
| Đối chứng: +2 kết quả vector | 190/355 = 53,5% | 15,2 |
| Chỉ giới hạn chương | 182/355 = 51,3% | 13,3 (57 → 0 điều chương đặc thù lọt vào) |
| Chỉ tìm theo tên điều trên mọi văn bản | 218/355 = 61,4% | 15,3 |
| Cả hai | 217/355 = 61,1% | 15,1 (0 điều chương đặc thù) |

Trên 20 câu dev sai, chỉ dùng câu hỏi gốc: 29% → 42%.

**Kiểm tra tên tội (chung):** nếu câu hỏi nêu đúng tên một tội đã có trong tài liệu, mà câu trả lời trích một điều tội khác cùng họ, thì cảnh báo để model xét lại. Chạy trên 353 câu trả lời đã lưu:
- bắt được câu 6 và 19 (Đ322 thay Đ321) của lượt không luật dev;
- bắt được câu 11 của R1/R2: người hỏi nêu Đ175, câu trả lời chuyển sang Đ174 mà không bàn Đ175;
- không có báo động sai.

**Hướng sửa (không chứa đáp án của câu nào, phải đánh giá trên dữ liệu chưa dùng để chỉnh):**
1. Gắn chương/phần vào node Law. Hiện tên chương trong nhãn đưa cho model. Bỏ điều thuộc chương đặc thù (pháp nhân, rút gọn, bắt buộc chữa bệnh, quân nhân, người dưới 18) trừ khi câu hỏi nói tới chủ thể đó.
2. Tìm theo tên điều trên mọi văn bản (hiện chỉ áp dụng cho điều phần chung và tố tụng).
3. Kiểm tra tên tội như trên, đưa vào tầng 1 dưới dạng cảnh báo để hỏi lại.
4. Cần đo thêm:
   - judge loại điều đúng khi câu hỏi thiếu dữ kiện (giữ điều top-1 hoặc nhiều tuyến cùng tìm, đánh dấu "chưa đủ dữ kiện");
   - bỏ phiếu 3 lần cho câu trả lời (giảm dao động kiểu câu 29, 96);
   - công cụ tính ngày/tuổi chung, không kèm kết luận pháp lý.

---

## 14. Chạy đủ 106 câu khi tắt luật dev: có và không có 3 sửa chung (2026-12-22)

**Hai lượt** (Qwen3.6-35B-A3B Q4_K_M, Ollama trên Modal, `dev_rules` tắt, cùng câu diễn đạt lại):
- **A** `answers_qwen3.6_35b-a3b_nodev106_base.json`: `--no-general-fixes`. 29 phút, ≤ $1,21. 35 câu trùng với lượt 35 câu ở mục 12 cho kết quả y hệt (phát lại từ cache), nên điểm A của 35 câu đó lấy lại từ mục 12.
- **B** `answers_qwen3.6_35b-a3b_nodev106_fixes.json`: bật 3 sửa ở mục 13 (chương + lọc chương đặc thù, tìm theo tên điều trên mọi văn bản, kiểm tra tên tội). 23 phút, ≤ $0,97.
- Lỗi định dạng: 0 và 0. Tập điều trích khác nhau giữa A và B ở 64/106 câu. Tuyến tên điều đưa được ít nhất một điều vào prompt trả lời ở 94/106 câu.

**Điểm** (AI chấm, đối chiếu văn bản luật trong đồ thị, theo chuẩn ghi chú v1/v3 của người chấm trước). File: `outputs/cham_nodev106_base_vs_fixes.xlsx`.

| Tập | A: ok / cần hỏi / not | B: ok / cần hỏi / not |
|---|---|---|
| 106 câu | 65 / 20 / 21 | 63 / 30 / 13 |
| 35 câu từng có luật sửa riêng | 15 / 7 / 13 | 13 / 12 / 10 |
| 71 câu còn lại | 50 / 13 / 8 | 50 / 18 / 3 |

- Tỷ lệ ok (Wilson 95%): A 61,3% [51,8–70,1]; B 59,4% [49,9–68,3]. Để so: lượt `v4_clean` (82/106 trên UI) có dùng luật dev, nên không phải điểm sạch.
- McNemar A và B, tính "ok": chỉ A đúng 13, chỉ B đúng 11, p = 0,84 → không khác.
- McNemar, tính "ok hoặc cần hỏi" (tức không bị "not"): chỉ A 1, chỉ B 9, p = 0,021 → sửa chung giảm câu sai hẳn (21 → 13), nhưng phần lớn chỉ lên tới "cần hỏi".
- Tốt hơn ở B (16): 4, 6, 11, 19, 22, 27, 38, 39, 58, 65, 67, 73, 79, 87, 101, 102. Kém hơn ở B (13): 3, 7, 23, 46, 55, 64, 69, 77, 83, 95, 99, 100, 106.
- 20 câu sai của mục 12: ở B có 4 câu từ not lên cần hỏi (6, 19, 38, 87) và 1 câu từ cần hỏi lên ok (58). Còn 9 câu vẫn not: 5, 29, 49, 53, 68, 76, 86, 88, 96.

**Đọc kết quả cho đúng:**
- Prompt trả lời của B khác A ở hầu hết câu (thêm tên chương, thêm điều từ tuyến tên điều), nên B là lượt sinh mới. Chênh lệch A–B gồm cả tác dụng của sửa lẫn dao động ngẫu nhiên. Hai lượt cùng cấu hình ở mục 12 (R1, R2) cũng lệch nhau mà p = 0,58. Muốn tách hai phần này thì phải chạy lặp (3 lượt mỗi cấu hình) hoặc chạy trên backend tất định (mục 5).
- AI chấm, không mù (biết lượt nào là A, B), không phải luật sư. Bài báo cần người chấm mù hoặc luật sư, trên tập chưa dùng để chỉnh.
- Đây là điểm trên tập dev. Ba sửa chung được kiểm trên 187 câu luatvietnam (mục 13), nhưng việc chọn thử chúng xuất phát từ lỗi trên dev.

**Hai lỗi còn lại tìm được khi chấm:**
1. **Chữ Trung Quốc vẫn lọt:** A câu 57 (`tinh_tiet[1]`); B câu 58 (`suy_luan_irac.gia_thuyet_doi_lap`) và 89 (`suy_luan_irac.van_de`). Không nằm trong `cau_tra_loi`, nhưng vẫn nằm trong JSON đầu ra, và phần IRAC được hiện trên giao diện (`app/service.py` `shape_trace`). Cần một bước kiểm tra cuối: thấy ký tự CJK ở bất kỳ trường nào thì hỏi lại hoặc sửa trường đó.
2. **Câu 53 (xóa án tích):** tuyến tên điều tìm trên "câu hỏi + câu diễn đạt lại". Câu diễn đạt lại đổi "xoá án tích" thành "thời điểm chấm dứt tình trạng còn án tích ... pháp luật thi hành án hình sự", thêm nhiều từ chung (tù có thời hạn, cải tạo không giam giữ, chấp hành, bản án), nên Đ69–73 bị Đ38, Đ36, THAHS 96/102, BLTTHS 260 đẩy xuống. Tìm trên câu hỏi gốc thì ra Đ70, 71, 72, 73 và BLTTHS 369. Thử offline trên 187 câu (mục 13) cũng chỉ dùng câu hỏi gốc, nên code đang chạy khác cấu hình đã kiểm. Hướng sửa: tuyến tên điều dùng câu hỏi gốc (hoặc tìm riêng câu hỏi và câu diễn đạt lại rồi gộp RRF), rồi kiểm lại trên tập ngoài trước khi chạy dev.

Ghi chú nhỏ: `_norm_vi_title` đổi cả "khoản" thành "khỏan" (quy tắc "oả" → "ỏa" áp cho cả âm tiết có phụ âm cuối). Câu hỏi và tên điều cùng bị đổi như nhau nên không làm sai kết quả khớp, nhưng nên chỉ áp cho âm tiết mở.
