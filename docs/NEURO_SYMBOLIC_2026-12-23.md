# Nhánh `feat/neuro-symbolic-engine`: Ontology + bộ máy suy luận ký hiệu (2026-12-23)

> Đọc sau `docs/AUDIT_2026-12-21_paper_readiness.md`. Nhánh này tách từ `fix/deterministic-stability`
> (mang theo các thay đổi chưa commit của nhánh đó) và thêm những phần đề cương còn thiếu.

## 1. Bài báo tham khảo và lấy gì từ mỗi bài

| Bài | Nơi đăng | Cách làm | Lấy vào hệ thống |
|---|---|---|---|
| Logic-LM (Pan và cộng sự) | Findings of EMNLP 2023 | LLM chuyển bài toán sang dạng ký hiệu → bộ giải tất định suy luận → diễn giải lại; lỗi của bộ giải được đưa lại cho LLM sửa (self-refinement) | LLM chỉ trích dữ kiện vào một mẫu JSON; bộ máy tự áp dụng luật; JSON hỏng thì hỏi lại 1 lần kèm lỗi |
| Language Models and Logic Programs for Trustworthy Tax Reasoning (Jurayj, Holzenberger, Van Durme) | AAAI 2026 (theo ghi chú trên arXiv 2508.21051) | Luật viết sẵn thành chương trình Prolog (“gold statutes”), LLM chỉ dịch tình tiết vụ việc; chương trình không chạy được thì coi là từ chối trả lời. Cấu hình tốt nhất là luật viết sẵn + LLM dịch tình tiết | Luật phần chung là chương trình viết sẵn, nhưng mọi tham số đọc từ văn bản luật trong đồ thị; thiếu dữ kiện thì bộ máy không đoán mà ghi “thiếu dữ kiện” và hỏi lại |
| Chain of Logic (Servantez và cộng sự) | Findings of ACL 2024 | 6 bước: nhập có cấu trúc (luật, sự kiện, vấn đề) → tách luật thành yếu tố → biểu thức logic giữa các yếu tố → trả lời từng yếu tố → thay câu trả lời vào biểu thức → giải biểu thức | Xác định khoản: mỗi điểm là một yếu tố; LLM trả lời “đúng / chưa rõ” cho từng điểm kèm trích dẫn; biểu thức là “HOẶC” các điểm trong một khoản, lấy khoản nặng nhất có điểm đúng; bộ máy giải biểu thức, không phải LLM |
| SAT-Graph RAG (de Martim) | arXiv 2505.00039 (bản thảo, chưa bình duyệt) | Ontology kiểu LRMoo: văn bản/thành phần là tác phẩm trừu tượng, phiên bản theo thời gian là biểu hiện có khoảng hiệu lực, sự kiện lập pháp (Action) kết thúc phiên bản cũ và mở phiên bản mới; truy vấn theo thời điểm chọn phiên bản có hiệu lực | Lớp `TemporalVersion`, `Action` trong ontology; đọc chú thích sửa đổi của văn bản hợp nhất thành Action có ngày hiệu lực; quy tắc Điều 7 kiểm tra điều luật có bị sửa sau ngày thực hiện hành vi |
| Kang và cộng sự, IRAC | Findings of EMNLP 2023 | Chú giải và chấm theo từng phần IRAC | Thước đo Weighted IRAC (`scripts/irac_score.py`) chấm riêng I, R, A, C |

Bài SAT-Graph RAG chỉ là bản thảo trên arXiv, không có kết quả định lượng, nên trong bài báo chỉ nên trích như ý tưởng mô hình hóa.

## 2. Đối chiếu với đề cương

| Đề cương | Trước nhánh này | Nhánh này |
|---|---|---|
| Ontology + đồ thị tri thức | Schema đồ thị, không có ontology hình thức | `vn_legal_graph/ontology/schema.py`: 16 lớp, 15 quan hệ, 18 thuộc tính dữ liệu; xuất T-Box và A-Box Turtle (`outputs/ontology/*.ttl`, 31.609 bộ ba, đọc được bằng rdflib, truy vấn SPARQL theo thời điểm chạy được) |
| Bước 1: câu hỏi → Đồ thị truy vấn (Query Graph) chuẩn hóa | Không (câu hỏi chỉ được diễn đạt lại bằng ngôn ngữ luật) | `vn_legal_graph/reasoning/query_graph.py` (2026-12-25, mục 8): 9 loại nút, 14 loại cạnh, dựng bằng code từ phiếu yếu tố; nút điều luật dùng chung id với đồ thị tri thức. Khác đề cương: đồ thị này là **đầu ra** của lượt chạy, truy xuất vẫn dùng câu hỏi và câu diễn đạt lại, chưa đọc từ đồ thị truy vấn |
| Quy tắc IF…THEN định nghĩa trong Ontology | Không | 10 cá thể `InferenceRule` trong A-Box, mỗi quy tắc có điều kiện, kết luận, căn cứ và tham số đọc từ luật |
| Bộ máy suy luận ký hiệu, suy luận diễn dịch đa bước | Vài bộ kiểm tra viết từ câu dev, đang tắt | `vn_legal_graph/reasoning/engine.py`: Điều 9, 12, 14, 27, 28, 55, 57, 76, Điều 7; xác định khoản theo Chain of Logic; mỗi kết luận là một bước chứng minh có tiền đề |
| So khớp vi sai thuộc tính thời gian | Không | Phiên bản theo thời gian + Action từ chú thích văn bản hợp nhất (397 sự kiện ở 210 điều BLHS; Luật 12/2017/QH14 hiệu lực 01/01/2018 và Luật 86/2025/QH15 hiệu lực 01/07/2025); quy tắc Điều 7. Văn bản cũ không có trong dữ liệu, nên hệ thống biết điều luật đã đổi và đổi khi nào, chưa so được nội dung cũ với mới |
| Thiếu dữ kiện thì hỏi thêm người dùng | Không | Bộ máy liệt kê “dữ kiện còn thiếu”; prompt yêu cầu trả lời theo từng trường hợp và đề nghị người hỏi bổ sung |
| Mâu thuẫn → gắn cờ cho Admin | Không | `vn_legal_graph/ontology/validate.py` (ràng buộc C1–C9) → `outputs/ontology/validation_report.json`; API `GET/POST /api/admin/review` (ghi quyết định cần `ADMIN_TOKEN`) |
| Proof Roadmap dạng cây | Không | `proof_tree()` + component `ProofRoadmap` trong `frontend/src/App.jsx`; chế độ web `full_ky_hieu` |
| Weighted IRAC Accuracy | Không | `scripts/irac_score.py` (mẫu chấm + tính điểm, trọng số mặc định I 0,2 / R 0,3 / A 0,3 / C 0,2 do nhóm chọn) |
| Bộ 180 kịch bản IRAC | Không | 8 kịch bản mẫu do AI soạn, **chưa ai duyệt**; nguồn ứng viên và công cụ duyệt đã có (mục 10) |

## 3. Bộ máy hoạt động thế nào

1. Sau bước mở rộng đồ thị, lấy tối đa 2 điều về tội phạm (Phần thứ hai BLHS) trong các điều sẽ đưa vào prompt trả lời.
2. **Trích dữ kiện** (`reasoning/facts.py`, prompt `SYMBOLIC_FACTS_PROMPT`): LLM điền mẫu JSON gồm vấn đề người hỏi muốn biết, chủ thể, ngày sinh/tuổi, ngày thực hiện hành vi, giai đoạn, các hình phạt đã tuyên, và câu trả lời cho từng điểm của các khoản. Mỗi dữ kiện phải kèm đoạn trích nguyên văn; trích không có trong câu hỏi thì bỏ dữ kiện, điểm “đúng” mà trích sai thì hạ thành “chưa rõ”.
3. **Áp dụng luật** (`reasoning/engine.py`): ngưỡng Điều 9, thời hiệu Điều 27, các trường hợp không áp dụng thời hiệu Điều 28, danh sách điều ở Điều 12 khoản 2, Điều 14 khoản 2–3, mức 20 năm và 3/4 ở Điều 57 khoản 3, mức 3 năm/30 năm ở Điều 55, danh sách 33 điều ở Điều 76 — tất cả đọc từ văn bản luật trong đồ thị (`load_general_part`). Văn bản đổi thì quy tắc đổi theo; đọc không được thì ghi vào `problems` và báo trong kiểm tra ràng buộc C7.
4. Chỉ khi có ít nhất một quy tắc áp dụng được, khối “KẾT QUẢ SUY LUẬN KÝ HIỆU” và các điều phần chung làm căn cứ mới được đưa vào prompt trả lời. Không có quy tắc nào áp dụng thì prompt giữ nguyên như khi tắt bộ máy (đã kiểm: 106/106 câu cho câu trả lời giống hệt lượt B khi tắt bộ máy, 0 lời gọi mới).
5. Kết quả lưu trong `suy_luan_ky_hieu` của mỗi câu: dữ kiện, các bước, dữ kiện còn thiếu, cây lộ trình.

Không quy tắc nào được viết từ 106 câu dev. Danh sách điều luật lấy từ mục 5 của đề cương (đã nộp ngày 20/08/2026) và báo cáo giữa kỳ. Các tình huống trong test do nhóm tự đặt từ văn bản luật.

## 4. Lệnh

```bash
.venv/bin/python scripts/build_ontology.py --dry-run     # đếm, không ghi
.venv/bin/python scripts/build_ontology.py               # gắn cau_truc/khung_hinh_phat/sua_doi vào đồ thị (sao lưu trước), xuất .ttl và báo cáo kiểm tra
.venv/bin/python scripts/answer_batch.py ... --symbolic-engine   # bật bộ máy (mặc định tắt)
.venv/bin/python scripts/run_on_modal.py ... --symbolic-engine
.venv/bin/python scripts/irac_score.py template outputs/answers_X.json outputs/cham_irac_X.xlsx
.venv/bin/python scripts/irac_score.py score outputs/cham_irac_X.xlsx
```

Đồ thị trước khi gắn ontology: `outputs/hierargraph.before_ontology.pkl` (sha 0b6c3c5c780441e3). Sau: sha 1cbf3cd158ca867a.

## 5. Kết quả trên 106 câu (2026-12-23)

**Lượt C** `outputs/answers_qwen3.6_35b-a3b_nodev106_engine.json`: giống lượt B (mục 14 của bản kiểm toán: tắt luật dev, bật 3 sửa chung), thêm `--symbolic-engine`. Cùng cache `.cache/llm_nodev_106`, nên câu nào bộ máy không đưa gì vào prompt thì phát lại đúng câu trả lời của B. 30 phút, tối đa ≈ $1,23.

- Bộ máy chạy ở 86/106 câu (có điều về tội phạm trong prompt) và đưa lộ trình vào prompt ở 81 câu. 81 câu này đều có câu trả lời mới; 25 câu còn lại giống hệt B.
- JSON hỏng 2 câu (đã hỏi lại); 51 dữ kiện bị loại vì trích dẫn không có trong câu hỏi.
- Quy tắc áp dụng: xác định khung 142 lần, phân loại Điều 9 142, thời hiệu 4, tuổi 2, chưa đạt 1. Không lần nào dùng Điều 7, 55, 76. 70 câu có “dữ kiện còn thiếu”.

**Điểm** (AI chấm theo cùng chuẩn với lượt A/B; câu không đổi giữ điểm của B). File: `outputs/cham_nodev106_engine_vs_fixes.xlsx`.

| Lượt | ok | cần hỏi | not | ok % (Wilson 95%) |
|---|---|---|---|---|
| A: không sửa | 65 | 20 | 21 | 61,3% (51,8–70,0) |
| B: 3 sửa chung | 63 | 30 | 13 | 59,4% (49,9–68,3) |
| C: B + bộ máy suy luận ký hiệu | 54 | 33 | 19 | 50,9% (41,6–60,3) |

- McNemar B và C, tính “ok”: chỉ B 13, chỉ C 4, p = 0,049 → **bộ máy làm kết quả kém đi có ý nghĩa thống kê**. (Sửa ngày 24/12: câu 81 đổi từ cần hỏi sang ok, vì mốc khối lượng Điều 251 trong văn bản hợp nhất 2025 đúng như câu trả lời; chuẩn chấm cũ dựa trên văn bản trước sửa đổi.)
- Tính “không bị not”: chỉ B 11, chỉ C 5, p = 0,21.
- Tốt hơn (6): 47, 48, 59, 68, 96, 106 (câu 106 lần đầu đúng điểm c khoản 2 Điều 353). Kém hơn (20): 6, 7, 11, 12, 21, 25, 27, 43, 51, 55, 58, 65, 66, 67, 72, 73, 83, 85, 89, 104.
- 81 câu là lượt sinh mới, nên một phần chênh lệch là dao động ngẫu nhiên (xem mục 14 bản kiểm toán). Nhưng các lỗi dưới đây do chính bộ máy gây ra, đọc được trong lộ trình.

**Vì sao kém đi:**
1. **Ghép yếu tố thiếu điều kiện cơ bản.** Khoản 2 trở đi (“Phạm tội thuộc một trong các trường hợp sau đây”) chỉ áp dụng khi đã đủ yếu tố của tội ở khoản 1. Bộ máy chỉ lấy HOẶC các điểm của khoản rồi ghi “đã chứng minh”. Câu 104: “có cồn” → khoản 2 Điều 260 dù chưa có hậu quả từ 61%; câu 83: “nạp tiền chơi” → khoản 2 Điều 321/322. Biểu thức đúng phải là (yếu tố khoản 1) VÀ (HOẶC các điểm của khoản k).
2. **Tin câu trả lời từng điểm của LLM như dữ kiện đã chứng minh.** Trích dẫn có thật trong câu hỏi nhưng gán sai điểm: “3 người cùng đánh” → điểm b khoản 2 Điều 134 (điểm b nói về 02 nạn nhân trở lên), câu 21; “2 thằng” → khoản 2 Điều 134 và Điều 171, câu 51. Kiểm tra trích dẫn chỉ bắt được dữ kiện bịa, không bắt được dữ kiện gán nhầm.
3. **Chạy trên mọi điều về tội phạm trong prompt**, kể cả điều sai (Điều 171 cho vụ đánh người, Điều 141/142 cho câu 27, Điều 138 cho hành vi cố ý). Lộ trình có vẻ “đã chứng minh” làm điều sai thêm sức nặng.
4. **Đưa lộ trình vào cả khi người hỏi không hỏi về khung hình phạt** (câu hỏi về thủ tục, giấy triệu tập, tịch thu tiền: 83, 85, 89), làm câu trả lời lệch sang khung và thời hiệu.
5. Danh sách “cần hỏi thêm” quá dài (mỗi điểm chưa rõ một câu), có ở 70/106 câu.

**Hướng sửa (chưa làm; mọi thay đổi sau khi đã xem 106 câu này phải được đo trên tập khác, ví dụ 187 câu luatvietnam, không đo lại trên 106 câu):**
- Biểu thức khoản: thêm điều kiện khoản 1 (cũng là các yếu tố LLM trả lời); thiếu thì kết luận “có điều kiện”, không “đã chứng minh”.
- Chỉ đưa lộ trình vào prompt khi `van_de_hoi` có vấn đề bộ máy giải được, và chỉ cho điều mà judge xác nhận áp dụng.
- Gom “cần hỏi thêm” theo khoản (tối đa 2–3 câu).
- Kết luận dựa trên điểm do LLM trả lời ghi “theo dữ kiện trích”, không ghi “đã chứng minh”.

Mặc định của pipeline (`symbolic_engine: False`) và của web (`mode = 'full'`) giữ nguyên vì kết quả này.

## 6. Thử theo JurisMA trên 106 câu (2026-12-24)

Các bài ở mục 1 làm trên đề bài có sẵn điều luật và đủ dữ kiện, khác bài toán của nhóm. Các bài làm trên câu hỏi tư vấn thật của người dân:

| Bài | Nơi đăng | Lấy gì |
|---|---|---|
| From Query to Counsel / JurisMA (Lu và cộng sự) | ACL 2026 main | Phiếu yếu tố (nhân vật, sự kiện, quan hệ, yêu cầu người hỏi, tình tiết then chốt, vấn đề pháp lý) làm ngữ cảnh; viết nháp; tìm luật dựa trên bản nháp; viết lại |
| LeCoDe | arXiv 2505.19667 (chưa xác nhận nơi đăng) | Câu hỏi thật thiếu tình tiết; GPT-4 chỉ hỏi ra 35,9% tình tiết then chốt |
| Intelligent Legal Assistant | WWW 2025 Companion | Phát hiện câu hỏi thiếu thông tin, hỏi lại kèm lựa chọn |
| STARD | Findings of EMNLP 2024 | Tìm điều luật từ câu hỏi của người không chuyên |

**Cài đặt** (`vn_legal_graph/reasoning/consult.py`, cờ `consult_elements` + `draft_law_search`, CLI `--consult`, preset `full_tu_van`; mặc định tắt, khi tắt cho đúng 106/106 câu trả lời của B). Không huấn luyện DPO như bài gốc.
1. Phiếu yếu tố: 1 lời gọi; đưa vào prompt trả lời như ngữ cảnh, có dòng “không phải kết luận pháp lý”; trường “Tình tiết còn thiếu” kèm yêu cầu trả lời theo từng trường hợp.
2. Sau bản nháp: LLM nêu tối đa 3 căn cứ còn thiếu (văn bản, số điều nếu biết, nội dung); tìm trong đồ thị (tra số điều, nếu không có thì tìm theo tên điều + vector trong đúng văn bản, có lọc chương đặc thù); thêm tối đa 4 điều; viết lại 1 lần kèm bản nháp.

**Lượt D** `outputs/answers_qwen3.6_35b-a3b_nodev106_tuvan.json`: như B + `--consult`. 41 phút, tối đa ≈ $1,71. Phiếu yếu tố lỗi JSON 1 câu; tìm luật theo bản nháp thêm điều ở 102/106 câu (BLTTHS 117, BLDS 55, BLHS 44, XLVPHC 30, khác 19) và viết lại cả 102. Chữ Trung Quốc lọt ở câu 49. Chỉ 3 câu trả lời hỏi lại người dùng.

**Điểm** (AI chấm, cùng chuẩn; file `outputs/cham_nodev106_tuvan_vs_fixes.xlsx`):

| Lượt | ok | cần hỏi | not | ok % (Wilson 95%) |
|---|---|---|---|---|
| A: không sửa | 65 | 20 | 21 | 61,3% (51,8–70,0) |
| B: 3 sửa chung | 63 | 30 | 13 | 59,4% (49,9–68,3) |
| C: B + bộ máy ký hiệu | 54 | 33 | 19 | 50,9% (41,6–60,3) |
| **D: B + kiểu JurisMA** | **69** | 23 | 14 | **65,1% (55,6–73,5)** |

- B và D, tính “ok”: chỉ B 11, chỉ D 17, p = 0,35 → D cao hơn nhưng **chưa có ý nghĩa thống kê**. Tính “không bị not”: 9 và 8, p = 1,0.
- C và D, tính “ok”: chỉ C 8, chỉ D 23, p = 0,011.
- Tốt hơn B (20): 3, 5, 9, 20, 23, 41, 46, 47, 49, 53, 59, 64, 68, 75, 83, 86, 92, 95, 100, 106. Câu 53 (xóa án tích) lần đầu đúng nhờ tìm luật theo bản nháp kéo được Điều 70.
- Kém hơn B (17): 4, 6, 7, 8, 12, 19, 22, 27, 33, 37, 43, 52, 58, 66, 85, 101, 102. Lỗi gặp nhiều: nói rút đơn thì đình chỉ cho tội không thuộc Điều 155 BLTTHS (22, 102); bịa hoặc nhầm khung (19: khoản 2 Điều 321 “05–10 năm”, 52: gần 200 triệu “khoản 3”); áp Điều 142 cho người 17 tuổi (27).
- Như mọi lượt sinh mới, một phần chênh lệch là dao động. AI chấm, không mù. 106 câu là tập dev (nhóm chọn chạy trên tập này).

**Phát hiện về chuẩn chấm:** chuẩn v1/v3 của câu 81 (“sai mốc khối lượng thể rắn”) không khớp văn bản Điều 251 hợp nhất 2025 đang có trong đồ thị (khoản 1: 03–07 năm; khoản 4: 300 gam đến dưới 09 kg). Câu 9: Điều 290 loại trừ trường hợp thuộc Điều 173, 174, nên trả lời theo Điều 174 là đúng dù chuẩn cũ ghi Điều 290. Chuẩn chấm cũ cần rà lại theo văn bản hiện hành trước khi dùng cho bài báo.

## 7. Thử theo L4L trên 106 câu (2026-12-24)

**Bài gốc:** Chen, Cai, Hou, Dong (NUS, Griffith), *Towards Trustworthy Legal AI through LLM Agents and Formal Reasoning*, arXiv:2511.21033 (preprint, v2 03/2026; tên khung là **L4L**). Bài chạy trên bản án Trung Quốc (LeCaRDv2, LEEC) với GPT-5.2; bỏ bộ giải Z3 thì S-F1 giảm 78,99 → 61,01 (Bảng 6).

**Cách làm của bài và chỗ tương ứng trong code:**

| Bước của L4L | Ở đây | File |
|---|---|---|
| §2.1 Hình thức hóa luật: mỗi điều = điều kiện của điều (art guard) + điều kiện của từng khoản (clause guard), dạng Horn `art ∧ cl → khung hình phạt`; kiểm bằng lint và bằng án có kết quả đã biết | Code tự đọc lời văn điều luật: hành vi ở đầu khoản 1 là điều kiện của điều; các điểm của một khoản nối bằng HOẶC; khoản ≥ 2 cần thêm "đã cấu thành tội" (điều kiện khoản 1 bỏ mức trên); khoản "không thuộc các trường hợp tại khoản N" là phủ định của khoản N; "một trong các hành vi sau đây" thì các điểm khoản 1 là hành vi, áp cho mọi khoản. Tiền (đồng), tỷ lệ thương tật (%), khối lượng và thể tích ma túy là đại lượng có ngưỡng, bộ giải so sánh. Mọi điều kiện khác là mệnh đề, lời văn chép nguyên từ luật. Không dùng LLM nên không tốn tiền và luôn ra cùng công thức. | `reasoning/formalize.py`, `scripts/formalize_statutes.py` |
| §2.2 Hai bên trích dữ kiện: kiểm sát viên (buộc tội) và luật sư (bào chữa), cùng một mẫu, mỗi dữ kiện có độ tin cậy | Hai lời gọi LLM, cùng mẫu JSON: mệnh đề đúng/sai, đại lượng (số), dữ kiện phần chung (tuổi, ngày, giai đoạn…). Mỗi mục phải có trích dẫn nguyên văn; số phải viết trong trích dẫn (code đọc "60 triệu", "1,5 kg"). | `reasoning/l4l.py`, prompt `L4L_EXTRACT_PROMPT` |
| §2.3 Z3: bước I xét điều, bước II xét từng khoản; không thỏa thì lấy unsat core, sửa rồi giải lại | Z3 xét mỗi khoản theo 3 mức: **chứng minh** (dữ kiện buộc khoản đúng), **loại** (dữ kiện loại khoản), **mở** (còn tùy dữ kiện câu hỏi chưa nói). Áp dụng khoản nặng nhất đã chứng minh. Dữ kiện mâu thuẫn (mệnh đề có số mà số trích lại khác) cho unsat core → bỏ nhãn của LLM, giữ số, giải lại (tối đa 3 vòng). | `reasoning/solver.py` |
| §2.4 Judge viết câu trả lời từ lời giải | Lời giải (dữ kiện, từng bước, mức chắc chắn, dữ kiện còn thiếu) được đặt trước prompt IRAC; các quy tắc phần chung (Đ9, 12, 14, 27, 28, 55, 57, 76, 7) chạy tiếp trên khoản bộ giải chọn | `qa/pipeline.py`, `reasoning/engine.py` (`frames=`) |

**Hai chỗ bài không nói, nhóm tự chọn (cần ghi trong báo cáo):**
- *Gộp hai bên:* bài chỉ gắn tên tác tử và độ tin cậy vào từng dữ kiện, không nêu quy tắc gộp. Ở đây, dữ kiện bất lợi cho người bị xem xét chỉ được nhận khi cả hai bên cùng nêu. Dữ kiện có lợi (ví dụ "lần đầu vi phạm") nhận từ một bên nếu bên kia không phản bác, theo nguyên tắc suy đoán vô tội (Điều 13 BLTTHS). Hai bên đưa hai con số khác nhau thì lấy khoảng giữa hai số, để bộ giải chỉ ra khoản nào còn tùy vào con số đó. Dưới 0,5 độ tin cậy thì bỏ.
- *Thiếu dữ kiện:* bài đọc hồ sơ án đầy đủ nên chỉ cần thỏa/không thỏa. Câu hỏi tư vấn thường thiếu dữ kiện nên cần thêm mức "mở"; các mục "mở" thành điều kiện trong câu trả lời và câu hỏi lại người dùng (đề cương bước 4).

**Kiểm tra công thức (không tốn tiền):** 314/315 điều tội phạm hình thức hóa được (Điều 391 không có khung cho cá nhân), gồm 2.474 mệnh đề và 349 đại lượng (197 tiền, 98 tỷ lệ, 46 khối lượng, 8 thể tích). Có hai bước kiểm:
- *Lint:* lời văn mọi mệnh đề và mọi con số trong công thức đều có trong điều luật.
- *Tự kiểm bằng Z3:* với mỗi điểm, dựng dữ kiện chỉ thỏa điểm đó (các mệnh đề khác sai, đại lượng nhỏ nhất); bộ giải phải chọn đúng khoản của điểm đó.

Lần đầu tự kiểm, 27 điều sai. Nguyên nhân là khoản 1 viết "từ X đến dưới Y **hoặc** đã bị xử phạt…": vế "hoặc" bị gộp vào một mệnh đề có kèm mức trên, nên các khoản nặng hơn không bao giờ thỏa được. Đã sửa; hiện 0 lỗi lint và 0 lỗi tự kiểm (`outputs/ontology/statutes_formal_report.json`). Công thức xuất ra `statutes_formal.json` và `statutes_formal.smt2` (SMT-LIB, dùng làm phụ lục được). Bước kiểm trên bản án có kết quả đã biết như bài làm chưa chạy (cần LLM trích dữ kiện từ 560 bản án `data/processed/cases_vn_test.json`).

**Lệnh:**
```bash
.venv/bin/python scripts/formalize_statutes.py            # hình thức hóa + lint + tự kiểm, không gọi LLM
.venv/bin/python scripts/run_on_modal.py --input outputs/so_sanh_3_model_106_cau.xlsx --id-col "Mã câu" \
    --text-col "Câu hỏi" --tag nodev106_l4l --reasoning-mode full --no-actor-decomposition --l4l \
    --ref-date 12/2026 --cache-dir .cache/llm_nodev_106 --skip-pull --shards 4
```
Preset web: `full_l4l`. Cờ `l4l_engine` mặc định tắt. Chỉ chạy trên các điều tội phạm mà bước sàng lọc (judge_law) đã chấp nhận, tối đa 2 điều; lượt C trước đó chạy trên mọi điều được hiển thị. Danh sách "cần hỏi thêm" tối đa 3 mục.

**Lượt E** `outputs/answers_qwen3.6_35b-a3b_nodev106_l4l.json`: như B, thêm `--l4l`. Chạy 21 phút, chi phí tối đa khoảng 0,88 USD.
- Bước L4L chạy ở 55/106 câu (câu có điều tội phạm được sàng lọc chấp nhận). Kết quả được đưa vào prompt ở 47 câu, và cả 47 câu này đều đổi câu trả lời. 59 câu còn lại phát lại đúng câu trả lời của B.
- Không câu nào lỗi JSON. 3 câu hai bên hiểu khác nhau. 21 mệnh đề chỉ một bên nêu nên không được nhận. Bộ giải không gặp mâu thuẫn nào, nên vòng sửa theo unsat core không chạy lần nào.
- Tính theo từng điều: 41 lượt chọn được khoản, 5 lượt kết luận "chưa cấu thành tội", 33 lượt còn mở.

**Điểm** (AI chấm, cùng chuẩn; file `outputs/cham_nodev106_l4l_vs_fixes.xlsx`):

| Lượt | ok | cần hỏi | not | ok % (Wilson 95%) |
|---|---|---|---|---|
| B: 3 sửa chung | 63 | 30 | 13 | 59,4% (49,9–68,3) |
| C: B + bộ máy ký hiệu | 54 | 33 | 19 | 50,9% (41,6–60,3) |
| D: B + kiểu JurisMA | 69 | 23 | 14 | 65,1% (55,6–73,5) |
| **E: B + kiểu L4L** | **60** | 34 | **12** | **56,6% (47,1–65,6)** |

- So B với E: tính "ok" thì chỉ B đạt 8 câu, chỉ E đạt 5 câu, p = 0,58. Tính "không bị not" thì 4 và 5, p = 1,0. Vậy E **không tốt hơn và cũng không kém hơn B một cách có ý nghĩa**. Khác lượt C, E không làm tăng số câu "not" (12 so với 13).
- So C với E: tính "ok" thì 7 và 13 (p = 0,26); tính "không bị not" thì 3 và 10 (p = 0,09). So D với E: tính "ok" thì 17 và 8 (p = 0,11).
- Tốt hơn B (7 câu): 47, 49, 59, 68, 69, 86, 106. Ví dụ câu 49: bộ giải loại Điều 173, câu trả lời đúng Điều 171 khoản 1. Câu 106: đúng điểm c khoản 2 Điều 353.
- Kém hơn B (11 câu): 6, 8, 22, 27, 45, 52, 55, 65, 73, 85, 90.

**Lỗi do chính bước L4L:**
1. *Số xấp xỉ:* "gần 200 triệu" được cả hai bên ghi là 200.000.000, nên bộ giải chọn khoản 3 thay vì khoản 2 (câu 52). Cần đổi "gần / hơn / khoảng" thành một khoảng giá trị.
2. *Tuổi do LLM tự tính:* ở câu 27, nạn nhân sinh 15/11/2010, nhưng cả hai bên đều cho là "dưới 13 tuổi". Tuổi nạn nhân nên là một đại lượng do code tính từ ngày sinh và ngày thực hiện hành vi, như đang làm với tuổi người phạm tội.
3. *Đọc nhầm ai làm gì:* ở câu 73, "bị bạn bè xúi giục" bị đọc thành "xúi giục người khác gây rối".
4. Cả ba lỗi trên đều là hai bên cùng sai giống nhau, nên quy tắc gộp không chặn được. Bài L4L cũng nêu hạn chế này: lỗi chủ yếu đến từ khâu trích dữ kiện.
5. *Lỗi hình thức hóa phát hiện sau khi chạy (câu 83):* điều kiện "đã cấu thành tội" bỏ mất các vế "hoặc đã bị xử phạt…" của khoản 1, nên khoản 2 điểm c Điều 321 được coi là đã chứng minh khi chưa có số tiền. Lỗi đã sửa trong `relax()` và có test. Chạy lại bộ giải trên dữ kiện đã trích (không gọi LLM) thì kết luận đổi ở 6 câu: 6, 19, 22, 28, 43, 83. **Lượt E chạy bằng code trước bản sửa này và không chạy lại**, vì 106 câu là tập dev.
6. Code chưa đọc được cách viết số "2 tỉ9" và "53tr300", nên những số này bị loại (câu 69, 106).

**Lỗi khác:** các câu 6, 55, 85, 90 kém đi do bước viết câu trả lời lập luận sai (ví dụ cho cháu liệt sĩ hưởng điểm x khoản 1 Điều 51, hay coi mua bằng giả là "làm giả"), không phải do kết luận của bộ giải.

**Kết luận:** làm theo L4L không làm tăng điểm trên 106 câu, nhưng cũng không làm hỏng như lượt C. Về mặt đề cương, bản này là phần gần đúng nhất với bước 3–4:
- có bộ luật IF…THEN trên ontology, có thể kiểm chứng (lint và tự kiểm trên 314 điều);
- có so khớp số bằng chương trình;
- có xử lý mâu thuẫn;
- có danh sách cần hỏi lại người dùng;
- có lộ trình chứng minh dạng cây.

Muốn đánh giá công bằng thì phải sửa các mục 1, 2, 5, 6 rồi chạy trên một tập **không phải tập dev** (187 câu luatvietnam, hoặc kiểm luật trên 560 bản án như bài làm). AI chấm, không mù.

### 7.1 Sửa lỗi 1, 2, 5, 6 và chạy lại 106 câu (lượt E2, 2026-12-24)

**Sửa** (`reasoning/l4l.py`, `reasoning/solver.py`; test trong `tests/test_l4l.py`, câu hỏi tự viết, không lấy từ 106 câu):
- *Số viết tắt:* chữ số viết liền sau đơn vị là phần thập phân của đơn vị đó: "3 tỉ5" = 3,5 tỷ, "41tr200" = 41,2 triệu.
- *Số ước lượng thành khoảng giá trị:* "gần X" = [0,9X; X), "khoảng / tầm / xấp xỉ X" = [0,9X; 1,1X] (độ rộng 10% là quy ước của nhóm), còn "hơn / trên / dưới / ít nhất / tối đa X" hiểu đúng theo chữ. Chữ ước lượng được tìm trong câu trích và trong câu hỏi, ngay trước con số đó. Bộ giải nhận cận trên vô cùng. Một đại lượng chỉ có khoảng giá trị vẫn bị hỏi lại, nhưng chỉ khi một ngưỡng của điều luật rơi vào bên trong khoảng.
- *Tuổi do code tính:* với mệnh đề có đúng một điều kiện tuổi (ví dụ "người dưới 13 tuổi") và câu trích của hai bên có đúng một ngày sinh hoặc một số tuổi, code tính tuổi lúc thực hiện hành vi bằng `age_range` của bộ máy. Thời điểm hành vi lấy theo thứ tự: ngày LLM trích; nếu câu hỏi có "có thai N tháng" thì lấy N ± 1 tháng trước ngày tham chiếu; nếu không có thì chỉ biết thời điểm hành vi muộn nhất là ngày tham chiếu. Giá trị code tính thay giá trị LLM ghi. Nếu tuổi còn nằm vắt qua ngưỡng thì để "chưa rõ". Mệnh đề có hai điều kiện tuổi (người phạm tội và nạn nhân, như Điều 145) chưa xử lý. Tuổi người phạm tội do LLM ghi phải có đúng con số trong câu trích.
- Lỗi 5 (`relax()`) đã sửa trước lượt này.

**Chạy:** cùng lệnh với lượt E, tag `nodev106_l4l_v2`, cùng bộ nhớ đệm. Chạy 7 phút, tốn tối đa $0,30. Phần trích dữ kiện lấy lại từ bộ nhớ đệm (prompt không đổi), nên chỉ những câu đổi kết luận mới được viết lại câu trả lời: 15 câu.

**Điểm** (AI chấm 15 câu đổi, cùng chuẩn v1/v3, không mù; các câu còn lại giữ điểm E; file `outputs/cham_nodev106_l4l_v2.xlsx`):

| Lượt | ok | cần hỏi | not | ok % (Wilson 95%) |
|---|---|---|---|---|
| B: 3 sửa chung | 63 | 30 | 13 | 59,4% (49,9–68,3) |
| D: B + kiểu JurisMA | 69 | 23 | 14 | 65,1% (55,6–73,5) |
| E: B + kiểu L4L | 60 | 34 | 12 | 56,6% (47,1–65,6) |
| **E2: E + các sửa trên** | **62** | 31 | 13 | **58,5% (49,0–67,4)** |

- E → E2: tốt lên 3 câu, tệ đi 2 câu.
  - Tốt lên: 52 (khoản 2 Điều 174 với "gần 200 triệu"), 68 (khoản 2 với 75 triệu), 83 (hết dẫn khoản 2 điểm c Điều 321 khi chưa có số tiền).
  - Tệ đi: 19 (nhầm sang Điều 322), 69 (đọc đúng 2,9 tỷ nên bộ giải chứng minh khoản 4, câu trả lời mất ý "chủ yếu là tranh chấp dân sự"; lỗi gốc là cả hai bên đều nhận "thủ đoạn gian dối" với hàng giao không đúng mẫu).
- Câu 27: code tính đúng nạn nhân 15 tuổi và bỏ Điều 142, nhưng câu trả lời chuyển sang Điều 145 dù bé trai mới 17 tuổi (Điều 145 cần người đủ 18 tuổi). Điều 145 không nằm trong các điều đưa vào L4L, và mệnh đề có hai điều kiện tuổi thì chưa được kiểm.
- So E2 với B: tính "ok" thì chỉ B đạt 7 câu, chỉ E2 đạt 6 câu, p = 1,0. So E2 với D: 15 và 8, p = 0,21. So E2 với E: 1 và 3, p = 0,63.

**Kết luận:** các sửa đúng ở phần tính toán (số, tuổi), nhưng điểm hầu như không đổi. Phần sai còn lại nằm ở các khâu trước và sau bộ giải: trích sai dữ kiện mà hai bên cùng nhận (câu 69, 73), chọn sai điều luật (câu 19, 27), và lập luận khi viết câu trả lời (câu 6, 8, 22). Bài L4L cũng ghi đây là hạn chế chính của cách làm này. Lượt này vẫn là điểm trên tập dev.

Thử chạy B trên 187 câu luatvietnam đã dừng sau 30 câu: tập này chưa có gì trong bộ nhớ đệm, chạy khoảng 2 câu/phút, cả lượt sẽ tốn khoảng $4–4,6 (GPU A100-80GB), vượt trần chi phí đã đặt. 30 câu đã chạy nằm trong `.cache/llm_lv187`. Chấm tự động 187 câu: `scripts/score_luatvietnam.py` (đáp án lấy từ điều luật luật sư trích, file `outputs/luatvietnam_187.xlsx` và `outputs/luatvietnam_187_gold.json`).

### 7.2 B và E2 trên 74 câu luatvietnam có trích khoản (2026-12-24)

**Tập:** 74 trong 187 câu luatvietnam mà luật sư trích tới khoản (`outputs/lv74_ids.txt`). Bộ này chưa dùng khi làm L4L. Nó chỉ "bán độc lập" vì tháng 10 từng dùng để chỉnh phần tìm điều luật. Hai lượt dùng cùng lệnh với B và E2 ở trên, tag `lv74_fixes` và `lv74_l4l`, bộ nhớ đệm `.cache/llm_lv187`. Code chốt trước khi chạy, không sửa gì sau khi xem kết quả. Ngoại lệ: lượt E2 bị vỡ ở 2 câu vì LLM trả tuổi dưới dạng danh sách; đã sửa để dữ kiện sai dạng bị loại kèm ghi chú (`facts.validate_facts`, có test), rồi chạy tiếp từ bộ nhớ đệm.

**Chấm tự động** (`scripts/score_luatvietnam.py`, đáp án là điều luật luật sư trích; file `outputs/cham_lv74_fixes_vs_l4l.xlsx`):

| Chỉ số | B | E2 (L4L) | E2 tốt hơn / kém hơn | p (sign test) |
|---|---|---|---|---|
| Điều luật luật sư trích mà câu trả lời có | 51,6% | 51,9% | 4 / 5 | 1,0 |
| Điều luật câu trả lời trích mà luật sư cũng trích | 60,8% | 56,3% | 5 / 13 | 0,10 |
| Khoản luật sư trích mà câu trả lời trích đúng | 41,4% | **45,3%** | 7 / 3 | 0,34 |
| Khoản câu trả lời trích (trên điều luật sư trích) mà đúng | 71,2% | **78,4%** | 6 / 2 | 0,29 |

- L4L chạy ở 46/74 câu; 42 câu có câu trả lời khác B. B lỗi 1 câu (6396), E2 không lỗi câu nào; bỏ câu này ra thì khoản đúng là 41,9% → 44,5%.
- Tỷ lệ điều luật trích đúng giảm vì E2 trích thêm Điều 9 BLHS (phân loại tội phạm) ở 17 câu: bước "mức cao nhất của khung → loại tội phạm" của bộ máy được câu trả lời dẫn lại, còn luật sư không trích điều này. Tính lại không kể Điều 9 thì B 60,8%, E2 65,8%. Đây là phân tích sau khi xem kết quả, code không đổi.
- **Kết luận:** trên tập ngoài, L4L trích đúng khoản nhiều hơn (khoảng +4 điểm phần trăm ở tỷ lệ khoản luật sư trích, +7 điểm ở tỷ lệ khoản trích ra mà đúng), không làm giảm khả năng tìm điều luật, nhưng chưa có ý nghĩa thống kê với 74 câu. Kết quả cùng chiều với mục đích của bước này: chọn đúng khoản.
- **Chi phí:** dòng ước tính của script báo $1,70 + $0,98 + $0,38. Chi phí thật của Modal cao hơn khoảng 30% (CPU, RAM, nạp model, thời gian chờ tắt; xem `modal billing report`), khoảng $4.

### 7.3 Baseline LLM không truy xuất trên 74 câu, và câu trả lời mất điểm ở khâu nào (2026-12-24)

**Tài khoản Modal:** từ lượt này, mọi lượt chạy dùng workspace của nhóm (tài khoản cũ đã hết credit). Lệnh như cũ, thêm `MODAL_PROFILE=của nhóm và `--env-file .modal_proxy_duc.env` (khóa proxy của workspace này; file không commit).

**Lượt baseline** `outputs/answers_qwen3.6_35b-a3b_lv74_nograph.json`:
- Cùng Qwen3.6-35B và cùng 74 câu. LLM tự trả lời bằng kiến thức của mình, không có đồ thị và không có văn bản luật (`answer_batch.py --no-graph`, gọi `pipeline.answer_without_graph`). Prompt `QA_ANSWER_NO_DOCS_PROMPT` dùng cùng mẫu JSON nên chấm được bằng cùng thước đo.
- Chạy 6 phút. Chi phí Modal thật là $0,35 cho app, trả bằng credit. 1 câu lỗi định dạng (11915).

| Chỉ số | Không truy xuất | B | E2 (L4L) | B so với không truy xuất: tốt hơn / kém hơn, p |
|---|---|---|---|---|
| Điều luật luật sư trích mà câu trả lời có | 22,5% | 51,6% | 51,9% | 37 / 3, p < 0,001 |
| Điều luật câu trả lời trích mà luật sư cũng trích | 29,7% | 60,8% | 56,3% | 38 / 6, p < 0,001 |
| Khoản luật sư trích mà câu trả lời trích đúng | 6,1% | 41,4% | 45,3% | 32 / 0, p < 0,001 |

Tỷ lệ khoản trích ra mà đúng không so được với baseline: baseline chỉ có 8 câu trích khoản trên điều luật sư trích. Bảng điểm: `outputs/cham_lv74_nograph_vs_fixes_vs_l4l.xlsx`.

**Câu trả lời mất điểm ở khâu nào** (lượt E2; đếm trên mọi trích dẫn của luật sư, không lấy trung bình theo câu; chỉ đọc file kết quả, không gọi LLM):

| Loại điều (số lượt luật sư trích) | Không tìm thấy | Tìm thấy rồi bị loại trước prompt | Có trong prompt nhưng không trích | Câu trả lời trích |
|---|---|---|---|---|
| Điều tội phạm, Điều 108 trở đi (87) | 10% | 22% | 15% | 53% |
| Phần chung BLHS (84) | 54% | 15% | 5% | 26% |
| BLTTHS (11) | 55% | 27% | 9% | 9% |

- Với 124 khoản luật sư trích, E2 trích đúng 37% (B: 33%) và trích đúng điều nhưng sai khoản 10% (B: 12%). 53% còn lại sai vì câu trả lời không có điều đó.
- Bước L4L chỉ tác động tới nhóm "đúng điều, sai khoản". Kể cả khi bước này đúng tuyệt đối thì khoản đúng cũng chỉ lên khoảng 47%. Đây là lý do điểm tăng ít.
- Phần chung bị sót nhiều nhất: Điều 51 (7 lượt), Điều 52 (6), Điều 2 (6). Các điều còn lại mỗi điều bị sót 1–2 lượt.
- 19 điều tội phạm đúng bị sàng lọc (judge_law) loại. 10 điều có yếu tố bị LLM ghi là "sai"; 9 điều toàn yếu tố "chưa rõ". Nếu nhận luôn các điều toàn "chưa rõ" thì cũng nhận thêm 154 điều không phải luật sư trích.

### 7.4 Ghép L4L với kiểu JurisMA (lượt F = E2 + D) trên 106 câu (2026-12-24)

**Chạy:** lệnh như E2, thêm `--consult`. Tag `nodev106_l4l_tuvan`, bộ nhớ đệm `.cache/llm_nodev_106`, tài khoản của nhóm. Chạy 20 phút; chi phí Modal thật khoảng $1,0, trả bằng credit. Không câu nào lỗi.
- Thứ tự trong pipeline: tìm luật → sàng lọc → L4L → phiếu yếu tố → viết nháp (prompt có cả kết quả L4L và phiếu yếu tố) → tìm thêm luật theo bản nháp → viết lại. Không sửa code: hai cờ độc lập.
- Điều do bước tìm theo bản nháp thêm vào không được L4L kiểm khoản (L4L chạy trước bước này).
- 59 câu cho câu trả lời giống hệt D, giữ điểm của D. Đây là các câu L4L không đưa gì vào prompt. 47 câu có câu trả lời mới, chấm lại theo chuẩn v1/v3 (AI chấm, không mù). File `outputs/cham_nodev106_l4l_tuvan.xlsx`.

| Lượt | ok | cần hỏi | not | ok % (Wilson 95%) |
|---|---|---|---|---|
| B: 3 sửa chung | 63 | 30 | 13 | 59,4% (49,9–68,3) |
| D: B + kiểu JurisMA | 69 | 23 | 14 | 65,1% (55,6–73,5) |
| E2: B + L4L | 62 | 31 | 13 | 58,5% (49,0–67,4) |
| **F: E2 + kiểu JurisMA** | **67** | 26 | 13 | **63,2% (53,7–71,8)** |

- So F với D, tính "ok": chỉ D đạt 11 câu, chỉ F đạt 9 câu, p = 0,82. So F với E2: chỉ E2 đạt 12, chỉ F đạt 17, p = 0,46. So F với B: 13 và 17, p = 0,59. Không cặp nào có ý nghĩa thống kê. Số câu "not" bằng nhau (13).
- **F tốt hơn D (10 câu):** 8, 19, 22, 24, 27, 43, 52, 77, 85, 86. Nhiều câu là nhờ L4L sửa khung mà D sai:
  - câu 19: khoản 2 Điều 321 là 03–07 năm;
  - câu 27: người 17 tuổi không phạm Điều 145;
  - câu 52: "gần 200 triệu" là khoản 2;
  - câu 77: khoản 2 Điều 142 là 12–20 năm.
- **F kém D (12 câu):** 3, 45, 47, 55, 60, 65, 67, 68, 73, 82, 83, 92.
  - Phần lớn là lỗi lập luận khi viết lại câu trả lời:
    - câu 60: cho rằng lừa đảo cần yếu tố bỏ trốn;
    - câu 73: nói khó hưởng án treo vì khung 02–07 năm;
    - câu 82: nói Điều 191 có thể do lỗi vô ý;
    - câu 83: nói qua 2 năm thì khó truy cứu.
  - Ở câu 45 và 92, L4L xét hai điều (Điều 155, 156), nhưng câu trả lời bỏ mất một điều mà D có.
- Như mọi lượt sinh mới, một phần chênh lệch là dao động. 106 câu là tập dev.

### 7.5 Lượt F (E2 + kiểu JurisMA) trên 74 câu luatvietnam (2026-12-25)

**Chạy:** lệnh như lượt E2 trên 74 câu, thêm `--consult`, tag `lv74_l4l_tuvan`, bộ nhớ đệm `.cache/llm_lv187`, tài khoản của nhóm. Code giữ nguyên như lượt F trên 106 câu. 35 phút, chi phí Modal thật khoảng $2,0 (trả bằng credit), không câu nào lỗi. Cả 74 câu trả lời đều khác E2, vì phiếu yếu tố nằm trong mọi prompt trả lời.

| Chỉ số | Không truy xuất | B | E2 (L4L) | **F (E2 + D)** | F so với E2: tốt hơn / kém hơn, p | F so với B |
|---|---|---|---|---|---|---|
| Điều luật luật sư trích mà câu trả lời có | 22,5% | 51,6% | 51,9% | **56,5%** | 9 / 3, p = 0,15 | 7 / 2, p = 0,18 |
| Điều luật câu trả lời trích mà luật sư cũng trích | 29,7% | 60,8% | 56,3% | **61,0%** | 15 / 8, p = 0,21 | 10 / 14, p = 0,54 |
| Khoản luật sư trích mà câu trả lời trích đúng | 6,1% | 41,4% | 45,3% | **46,8%** | 6 / 4, p = 0,75 | 9 / 4, p = 0,27 |
| Khoản câu trả lời trích (trên điều luật sư trích) mà đúng | 62,5% (8 câu) | 71,2% (46 câu) | **78,4%** (46 câu) | 76,3% (51 câu) | 2 / 4, p = 0,69 | 5 / 3, p = 0,73 |

- F cao nhất ở 3/4 chỉ số, nhưng không cặp nào giữa B, E2 và F có ý nghĩa thống kê. So với không truy xuất thì F hơn rõ: điều 40/2, khoản 38/0, đều p < 0,001.
- Trên 182 lượt điều luật luật sư trích, F trích được 75 (E2 và B: 69). Trên 124 khoản: F đúng 48, E2 46, B 41.
- Bước tìm luật theo bản nháp thêm 160 điều ở 70 câu, chỉ 6 điều trùng điều luật sư trích (đáp án chỉ tính BLHS và BLTTHS), 4 điều trong đó được câu trả lời trích.
- D chưa chạy riêng trên tập này, nên bảng cho biết thêm D vào E2 được gì, không cho biết F so với D.
- File chấm: `outputs/cham_lv74_4_ban.xlsx`.

## 8. Đồ thị truy vấn (Query Graph), 2026-12-25

**Cài đặt:** `vn_legal_graph/reasoning/query_graph.py`, không gọi LLM. Đầu vào là phiếu yếu tố của bước tư vấn (`phieu_yeu_to`: nhân vật, sự kiện, quan hệ, tình tiết, vấn đề pháp lý, điều người hỏi muốn, dữ kiện còn thiếu) và các điều luật pipeline giữ lại cho câu trả lời. Chỉ có khi bật `--consult` (D, F).

- Nút: CauHoi, NhanVat, SuKien, QuanHe, TinhTiet, VanDe, YeuCau, DuKienThieu, DieuLuat. Nút DieuLuat mang id của đồ thị tri thức (ví dụ `law:173`), đó là chỗ hai đồ thị nối vào nhau.
- Cạnh từ câu hỏi tới điều luật: `ap_dung` (judge_law chấp nhận), `xet` (có xét nhưng không chấp nhận), `trich_dan` (câu trả lời trích).
- Nhân vật chỉ được nối với sự kiện khi câu mô tả sự kiện nêu tên vai đó. Vai đứng đầu câu là người thực hiện; nếu theo sau là "bị"/"được" thì là người chịu tác động và vai đứng ngay sau từ đó mới là người thực hiện. Hai nhân vật trùng tên vai thì không nối.
- Kết quả lưu ở trường `do_thi_truy_van`. Preset web của hệ chính: `full_l4l_tu_van`. Giao diện chưa vẽ đồ thị này; hàm `to_mermaid()` xuất hình cho báo cáo.

**Trên các lượt F đã chạy** (`scripts/build_query_graphs.py`, không chạy lại LLM):

| Tập | Câu có đồ thị | Lỗi cấu trúc | File |
|---|---|---|---|
| 106 câu | 105/106 (1 câu phiếu yếu tố hỏng) | 0 | `outputs/query_graph_nodev106_l4l_tuvan.json` |
| 74 câu luatvietnam | 74/74 | 0 | `outputs/query_graph_lv74_l4l_tuvan.json` |

"Lỗi cấu trúc" chỉ gồm loại nút/cạnh lạ, id lặp, cạnh trỏ sai, nút rời. Chưa ai chấm nội dung đồ thị (vai, sự kiện, quan hệ) đúng hay sai so với câu hỏi.

## 9. Baseline RAG thường (BM25), 2026-12-25

**Cài đặt:** `vn_legal_graph/qa/bm25_baseline.py`, cờ `--bm25`. BM25 trên văn bản 2.136 điều luật, truy vấn là câu hỏi gốc, 10 điều đầu vào cùng mẫu prompt trả lời, một lần trả lời. Không dùng đồ thị, bản án, hướng dẫn, diễn đạt lại, judge_law, L4L, phiếu yếu tố và các bước kiểm sau. k1 = 1,5, b = 0,75, top 10 được chọn trước khi xem điểm (số điều F đưa vào prompt: trung vị 11).

**Khâu tìm luật (không gọi LLM):** tỉ lệ điều BLHS/BLTTHS luật sư trích có mặt trong prompt trả lời, tính gộp trên các điều:

| Tập | BM25 top 10 | B | F |
|---|---|---|---|
| 74 câu (182 điều) | 32,4% | 47,8% (trung bình 8,3 điều mỗi câu) | 51,1% (trung bình 10,9 điều mỗi câu) |
| 113 câu (173 điều) | 45,7% | 69,9% (trung bình 7,9 điều mỗi câu) | 73,4% (trung bình 10,4 điều mỗi câu) |
| 187 câu (355 điều) | 38,9% | 58,6% | 62,0% |

## 10. Bộ kịch bản IRAC (2026-12-25)

**Cách làm:** đáp án I/R/A/C được soạn từ câu trả lời đã đăng của luật sư (luatvietnam) hoặc từ phần nhận định và quyết định của bản án (congbobanan), rồi người có chuyên môn duyệt. Mỗi kịch bản có mục "điểm cần kiểm tra" ghi chỗ người soạn thêm vào hoặc nguồn chưa chắc. Kịch bản chỉ được tính khi trạng thái là "duyệt" và có tên người duyệt.

| Nhóm trong đề cương | Cần | Câu luatvietnam ứng viên | Bản án ứng viên (không nằm trong đồ thị) | Đã soạn mẫu | Đã duyệt |
|---|---|---|---|---|---|
| 1. Cấu thành, định tội danh | 65 | 107 | | 2 | 0 |
| 2. Khung hình phạt, tăng nặng, giảm nhẹ | 45 | 47 | | 2 | 0 |
| 3. Thời hiệu, hiệu lực thời gian | 42 | 1 | 24 đã đọc đoạn trích + 12 chưa đọc | 2 | 0 |
| 4. Đồng phạm, giai đoạn phạm tội, pháp nhân | 28 | 9 | 94 (lọc bằng từ khóa) | 2 | 0 |

- 23 câu luatvietnam còn lại: 21 câu thủ tục hoặc không thuộc nhóm nào, 2 câu trùng. Phân nhóm do AI đọc tiêu đề, chưa ai duyệt (`data/irac/ung_vien.json`).
- Nhóm 3 thiếu ít nhất 5 kịch bản kể cả khi cả 12 bản án chưa đọc đều dùng được; nhóm 4 chưa có bản án nào về pháp nhân thương mại phạm tội (chỉ có 1 câu luatvietnam). Hai phần này phải tìm thêm nguồn hoặc tự viết.
- Câu luatvietnam đã dùng để đo truy xuất và trích dẫn, nên nhóm 1 và 2 không phải tập hoàn toàn mới. Kịch bản từ bản án thì chưa dùng ở đâu.

**Công cụ:** `scripts/irac_set.py check` (đếm theo nhóm, kiểm tra điều khoản trích có trong luật hiện hành), `export` (phiếu duyệt .xlsx), `import` (đọc phiếu đã duyệt về). Phiếu mẫu: `outputs/duyet_kich_ban_irac_mau.xlsx`.

## 11. Kết quả trên 187 câu luatvietnam (2026-12-25)

**Dữ liệu:** 74 câu có khoản do luật sư trích (đã xem lỗi từng câu) và 113 câu chỉ có điều. Code của B, F và bản không truy xuất giữ nguyên từ trước khi chạy 113 câu. **Tuy vậy 113 câu này không phải tập ngoài mẫu hoàn toàn:** cả 187 câu từng dùng để chỉnh khâu truy xuất vào tháng 10/2026 (HANDOFF §11.13–11.16) và để kiểm các sửa chung vào tháng 12/2026 (bản kiểm toán §13). BM25 và bản không truy xuất không được chỉnh như vậy, nên mức hơn của B và F so với hai hệ này có thể lạc quan. Đáp án là điều, khoản luật sư trích, chấm tự động bằng `scripts/score_luatvietnam.py`; điểm này đo trích dẫn, không đo lập luận.

| Chỉ số (%) | Tập | Không truy xuất | BM25 | B | F |
|---|---|---|---|---|---|
| Recall điều | 74 câu | 22,7 | 41,3 | 51,6 | 56,5 |
| | 113 câu | 20,9 | 48,2 | 69,2 | 73,1 |
| | 187 câu | 21,6 | 45,5 | 62,3 | 66,5 |
| Precision điều | 74 câu | 31,1 | 55,9 | 60,8 | 61,0 |
| | 113 câu | 22,9 | 52,9 | 65,4 | 65,0 |
| | 187 câu | 26,1 | 54,1 | 63,6 | 63,4 |
| Recall khoản | 74 câu | 6,1 | 32,8 | 41,4 | 46,8 |

- F và B đều hơn bản không truy xuất ở recall và precision điều (sign test, p < 0,001 trên cả 113 câu và 187 câu).
- F so với BM25 trên 187 câu: recall điều tốt hơn 67 câu, kém hơn 12 câu (p < 0,001); precision điều tốt hơn 61, kém hơn 44 (p = 0,12); recall khoản (74 câu) tốt hơn 17, kém hơn 5 (p = 0,017). Riêng 113 câu: recall điều 42 và 5 (p < 0,001), precision điều 37 và 20 (p = 0,033).
- B so với BM25 trên 187 câu: recall điều 61 và 15 (p < 0,001), precision điều 58 và 35 (p = 0,022), recall khoản 13 và 6 (p = 0,17).
- Các giá trị p chưa hiệu chỉnh cho nhiều phép so sánh.
- F so với B trên 187 câu: recall điều tốt hơn 18 câu, kém hơn 8 câu, p = 0,076; precision điều tốt hơn 27, kém hơn 32, p = 0,60. Chưa đủ để nói L4L và phiếu yếu tố giúp tìm điều tốt hơn.
- Số câu lỗi (không đọc được câu trả lời, sau khi sửa đọc JSON ở §13): không truy xuất 0, BM25 0, B 2, F 1; vẫn tính vào trung bình. Bảng từng câu: `outputs/cham_lv187_4_he.xlsx`.

**Điều luật sư trích mất ở đâu (F, 187 câu, 355 điều):** 25% không tìm ra, 12% tìm ra nhưng bị loại trước khi trả lời, 10% có trong prompt nhưng không được trích, 53% được trích. Riêng 113 câu: 18%, 8%, 9%, 65%.

## 12. Sửa khâu chọn điều luật (bản G, 2026-12-25)

**Lỗi:** trên 74 câu, các điều ứng viên chứa 64% điều luật sư trích, nhưng bước lọc giữ lại còn 39%. judge_law loại 71 trong 117 ứng viên đúng; nhiều điều bị loại chỉ vì câu hỏi không nêu yếu tố nào (0 đúng, 0 sai), và điều phần chung bị ghi "không thỏa mãn" dù không có yếu tố cấu thành.

**Sửa (hai cờ, mặc định tắt):**
- `--route-vote`: giữ mọi điều được chấp nhận và 5 điều bị loại có nhiều tuyến tìm ra nhất (điều người hỏi nêu tên đứng đầu). Kết luận chỉ ghi "không thỏa mãn" khi có yếu tố sai; không có yếu tố sai thì ghi "chưa đủ dữ kiện".
- `--sentencing-articles`: câu hỏi về mức phạt được đưa thêm Điều 51, 52 BLHS (Điều 50 buộc tòa cân nhắc cả hai).

Quy tắc và số 5 được chọn trên 74 câu, rồi đo trên 113 câu một lần (chỉ số tổng, không xem lỗi từng câu). Tỉ lệ điều luật sư trích có trong prompt, tính lại từ kết quả F đã lưu:

| Tập | F | + route-vote | + route-vote + Đ51, 52 |
|---|---|---|---|
| 74 câu (dùng để chọn quy tắc) | 51,1% (10,9 điều mỗi câu) | 62,6% (11,9) | 68,1% (12,8) |
| 113 câu (kiểm tra) | 73,4% (10,4) | 76,9% (11,5) | 76,9% (12,3) |

Mức tăng trên 113 câu nhỏ hơn nhiều so với 74 câu, nên số dùng để báo cáo là số của 113 câu. Tiêu chí đặt trước khi chạy thật: chỉ chạy tiếp 113 câu nếu recall điều trên 74 câu tăng và precision điều không giảm quá 5 điểm.

**Kết quả chạy thật trên 74 câu:**

| Chỉ số (%) | F | G |
|---|---|---|
| Recall điều | 56,5 | 57,1 |
| Precision điều | 61,0 | 64,4 |
| Recall khoản | 46,8 | 52,1 |
| Precision khoản | 76,3 (51 câu) | 82,6 (56 câu) |

- Mọi chỉ số đều nhích lên nhưng không cặp nào có ý nghĩa (recall điều: tốt hơn 10 câu, kém hơn 7, p = 0,63).
- Điều luật sư trích có trong prompt tăng từ 51% lên 67%, nhưng được trích chỉ từ 41% lên 43%. Mỗi câu trả lời vẫn trích trung bình 2,1 điều, dù prompt có 10,9 hay 12,2 điều.
- Recall điều tăng 0,6 điểm nên tiêu chí ở trên đạt về hình thức, nhưng mức này nằm trong nhiễu. Chưa chạy G trên 113 câu để dành lần đo đó cho bản cuối.

## 13. Xét từng điều trước khi trả lời (bản H, 2026-12-25)

**Lỗi:** prompt trả lời yêu cầu 80–200 từ, một hướng đối lập, và không yêu cầu xét từng điều được đưa vào. 44 trong 182 điều luật sư trích đã có trong prompt của G mà không được trích (Điều 52: 6 lần, Điều 51: 5, Điều 134: 4).

**Sửa:** cờ `--article-notes`, theo Chain-of-Note (Yu và cộng sự, EMNLP 2024, https://aclanthology.org/2024.emnlp-main.813). Trước khi suy luận, mô hình ghi vai trò của từng điều (áp dụng, liên quan, không) kèm lý do ngắn; câu trả lời dài 120–300 từ. Máy đối chiếu ghi chú với trích dẫn: điều ghi "áp dụng" mà không trích thì yêu cầu trả lời lại một lần (`reasoning/verifier.py`, `note_issues`). Khác bài gốc: dùng prompt, không huấn luyện lại mô hình.

**Tiêu chí đặt trước khi chạy:** so với F trên 74 câu, recall điều tăng ít nhất 3 điểm và precision điều không giảm quá 5 điểm thì mới chạy 113 câu.

**Kết quả trên 74 câu:**

| Chỉ số (%) | F | G | H |
|---|---|---|---|
| Recall điều | 56,5 | 57,1 | 60,2 |
| Precision điều | 61,0 | 64,4 | 59,2 |
| Recall khoản | 46,8 | 52,1 | 53,6 |
| Precision khoản | 76,3 (51 câu) | 82,6 (56 câu) | 82,6 (55 câu) |
| Số điều trích mỗi câu | 2,07 | 2,08 | 2,39 |

- H so với F: recall điều tốt hơn 11 câu, kém hơn 5 (p = 0,21); precision điều tốt hơn 14, kém hơn 23 (p = 0,19). Chưa có ý nghĩa, nhưng đạt tiêu chí đặt trước (+3,7 và −1,8 điểm) nên chạy H trên 113 câu.
- Ghi chú phân biệt được điều đúng: điều ghi "áp dụng" trùng luật sư 58% (66/114), "liên quan" 20% (25/128), "không" 4% (5/127). Mô hình chỉ ghi 45% số điều dù được yêu cầu ghi hết; điều không ghi trùng luật sư 5% (27/541), tức gần như là "không".

**Kết quả trên 113 câu kiểm tra (chạy một lần, chỉ xem số tổng):**

| Chỉ số (%) | Tập | BM25 | F | H | H so với F: tốt hơn / kém hơn, p |
|---|---|---|---|---|---|
| Recall điều | 113 câu | 48,2 | 73,1 | 75,7 | 10 / 3, p = 0,092 |
| | 187 câu | 45,5 | 66,5 | 69,5 | 21 / 8, p = 0,024 |
| Precision điều | 113 câu | 52,9 | 65,0 | 57,3 | 14 / 33, p = 0,008 |
| | 187 câu | 54,1 | 63,4 | 58,0 | 28 / 56, p = 0,003 |
| Số điều trích mỗi câu | 113 câu | – | 1,84 | 2,30 | – |

- **Không dùng H làm hệ chính; F giữ nguyên.** Áp cùng ngưỡng đã đặt cho 74 câu, H không đạt trên 113 câu: recall chỉ tăng 2,6 điểm (ngưỡng 3 điểm, p = 0,092) còn precision giảm 7,7 điểm (ngưỡng 5 điểm, p = 0,008). Các cờ của G và H vẫn tắt mặc định.
- Số 187 câu gồm cả 74 câu đã dùng để thiết kế H, nên p = 0,024 của recall không phải bằng chứng ngoài mẫu.
- Điều luật sư trích và H cũng trích: 119/173 (69%), so với 112/173 (65%) của F. H thêm được 7 điều đúng nhưng trích tổng cộng nhiều hơn khoảng một phần tư.
- Phần còn mất nhiều nhất trên 113 câu là điều không được tìm ra (F 18%, H 19%). H và G không sửa khâu này.
- G chưa được đo trên 113 câu. Không chỉnh thêm dựa trên 113 câu này; muốn đo phiên bản mới cần bộ câu hỏi mới. So F với H thì công bằng, vì hai hệ dùng chung khâu truy xuất đã chỉnh.

**Sửa đọc JSON (cùng ngày):** vài câu trả lời đầy đủ nhưng bị tính là lỗi vì có dấu ngoặc kép không thoát ký tự trong câu văn. `parse_answer` nay thoát các dấu này (`escape_inner_quotes`, không đổi chữ), và `score_luatvietnam.py` đọc lại theo cùng quy tắc cho mọi hệ. Lượt H trên 74 câu dùng code trước khi sửa, lượt H trên 113 câu dùng code sau khi sửa.

**Lỗi công thức tìm thấy khi viết báo cáo (chưa sửa, vì F đã khóa để báo cáo):** ở Điều 207, khoản 2 và 3 đòi cả ngưỡng tiền lẫn một mệnh đề chỉ nhắc lại ngưỡng đó ("trong trường hợp tiền giả có trị giá tương ứng từ 50.000.000 đồng trở lên"). LLM không ghi mệnh đề này thì khoản 3 vẫn "mở" dù đã biết số tiền (câu 6390: 1 tỷ đồng nhưng chỉ ra khoản 1). Lọc bằng biểu thức chính quy thấy 31 mệnh đề ở 17 điều có dạng tương tự (176, 177, 188, 189, 196, 200, 205, 207, 208, 213, 225, 226, 227, 242, 321, 365, 419); chưa kiểm từng điều.
