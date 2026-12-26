# Báo cáo hệ thống hỏi đáp luật hình sự Việt Nam dựa trên đồ thị tri thức

Ngày 25/12/2026

Đề tài: *Nghiên cứu giải pháp suy luận pháp lý trên mô hình ngôn ngữ lớn sử dụng đồ thị tri thức dựa trên Ontology*. Sinh viên: Trần Hữu Đức (23520320), Bùi Lê Nhật Tri (23521634). Giảng viên hướng dẫn: ThS. Đặng Việt Dũng.

## 1. Tóm tắt

Trên 187 câu hỏi đã có luật sư trả lời, hệ thống trích được trung bình 66,5% số điều luật mà luật sư trích. RAG thường đạt 45,5%, LLM tự trả lời đạt 21,6%. Cả ba dùng cùng một mô hình, Qwen3.6-35B-A3B.

- **Hệ thống:** người dùng hỏi bằng tiếng Việt đời thường. Hệ thống tìm điều luật trên đồ thị tri thức, dùng bộ giải logic Z3 kiểm tra khoản áp dụng, rồi trả lời kèm căn cứ và lộ trình suy luận.
- **Kết quả rõ nhất:** hệ thống tìm được nhiều điều luật đúng hơn RAG thường và LLM không truy xuất (p < 0,001).
- **Chưa chứng minh được:** phần suy luận ký hiệu và phiếu yếu tố chưa cho mức tăng có ý nghĩa thống kê so với bản nền không có hai phần này (p = 0,076).
- **Điều cần lưu ý khi đọc số:** khâu tìm luật từng được chỉnh trên chính 187 câu này vào tháng 10/2026, còn RAG thường thì không. Mức chênh vì vậy có thể cao hơn thực tế, cần đo lại trên câu hỏi mới.
- **Còn thiếu so với đề cương:** bộ 180 kịch bản IRAC mới có 8 bản nháp chưa duyệt, nên chưa đo được Weighted IRAC. Con số 66,5% ở trên đo việc trích điều luật, không phải mục tiêu Weighted IRAC trên 66%.

## 2. Bài toán và phạm vi

Hệ thống nhận một câu hỏi hình sự viết bằng lời thường và trả về kết luận, điều khoản làm căn cứ, phân tích và lộ trình suy luận.

Bài toán khó ở ba điểm:

- **Lời hỏi khác câu chữ của luật.** Người dân viết “bùng tiền”, còn luật viết “chiếm đoạt tài sản”.
- **Câu hỏi thường thiếu dữ kiện.** Nhiều câu không nêu số tiền, tỷ lệ thương tật hay tuổi, trong khi đây là mốc quyết định khoản áp dụng.
- **Một câu trả lời cần nhiều điều luật.** Ngoài điều về tội danh còn có các điều phần chung về tuổi, thời hiệu, tình tiết giảm nhẹ.

Phạm vi là Bộ luật Hình sự hiện hành theo Văn bản hợp nhất số 135/VBHN-VPQH ngày 05/9/2025, cùng các văn bản tố tụng, thi hành án và hướng dẫn liên quan. Kiến trúc phát triển từ [LegalGraphRAG](https://aclanthology.org/2026.acl-long.1738/) (ACL 2026). Bài gốc dự đoán tội danh từ hồ sơ vụ án; nhóm chuyển sang hỏi đáp và thêm phần suy luận ký hiệu.

## 3. Dữ liệu

### 3.1. Đồ thị tri thức pháp luật

Đồ thị có 2.136 điều luật từ 9 văn bản, 315 tội danh và 337 mục hướng dẫn.

| Văn bản | Số điều |
| --- | --- |
| Bộ luật Dân sự | 689 |
| Bộ luật Tố tụng hình sự | 492 |
| Bộ luật Hình sự | 408 |
| Luật Thi hành án hình sự | 207 |
| Luật Xử lý vi phạm hành chính | 146 |
| Luật Thi hành tạm giữ, tạm giam | 73 |
| Nghị định 282/2025/NĐ-CP | 71 |
| Nghị định 250/2025/NĐ-CP | 32 |
| Thông tư liên tịch 01/2017 | 18 |

- **Liên kết:** 1.172 cạnh dẫn chiếu giữa các điều, 480 cạnh nối mục hướng dẫn với điều luật, 315 cạnh nối điều luật với tội danh.
- **Ontology:** 16 lớp, 15 quan hệ, 18 thuộc tính dữ liệu, xuất được ra định dạng Turtle và truy vấn bằng SPARQL.
- **Luật ở dạng logic:** 314 trong 315 điều về tội phạm đã được chuyển thành công thức. Điều 391 không chuyển được vì không có khung hình phạt cho cá nhân.
- **Bản án:** đồ thị còn có 2.169 bản án, nhưng hệ chính không dùng khi trả lời. Thử nghiệm trước đó cho thấy mọi điều luật đúng mà bản án tìm ra đều đã được cách khác tìm ra.

### 3.2. Câu hỏi dùng để đánh giá

| Bộ câu hỏi | Số câu | Đáp án | Đã dùng khi phát triển |
| --- | --- | --- | --- |
| Mạng xã hội | 106 | AI chấm ba mức theo tiêu chí viết sẵn | Có, đây là tập phát triển |
| LuatVietnam, nhóm có khoản | 74 | Điều và khoản luật sư trích | Chỉnh khâu tìm luật tháng 10/2026 |
| LuatVietnam, nhóm chỉ có điều | 113 | Điều luật sư trích | Chỉnh khâu tìm luật tháng 10/2026 |

Code của hệ chính được giữ nguyên trong suốt lượt chạy trên 187 câu LuatVietnam.

## 4. Hệ thống hoạt động thế nào

LLM lo phần hiểu và viết tiếng Việt, đồ thị cung cấp điều luật, còn bộ giải Z3 quyết định khoản nào thỏa điều kiện theo dữ kiện đã trích.

![Các bước xử lý một câu hỏi trong hệ chính (F)](hinh/he_F_cac_buoc.png)

### 4.1. Phần suy luận ký hiệu

Phần này làm theo [L4L](https://arxiv.org/abs/2511.21033), có sửa cho câu hỏi tư vấn vốn hay thiếu dữ kiện.

- **Luật thành công thức:** code đọc lời văn điều luật và chuyển mỗi khoản thành điều kiện logic. Số tiền, tỷ lệ thương tật và khối lượng ma túy thành các ngưỡng số.
- **Hai vai trích dữ kiện:** mỗi dữ kiện phải kèm đoạn trích nguyên văn. Dữ kiện bất lợi chỉ được nhận khi cả hai vai cùng nêu. Dữ kiện có lợi chỉ cần một vai nêu nếu vai kia không phản bác, theo nguyên tắc suy đoán vô tội.
- **Ba kết luận cho mỗi khoản:** đã chứng minh, bị loại, hoặc còn mở vì thiếu dữ kiện. Khoản còn mở trở thành điều kiện trong câu trả lời và câu hỏi thêm cho người dùng.
- **Quy tắc phần chung:** tuổi, thời hiệu, giai đoạn phạm tội, phân loại tội phạm và tổng hợp hình phạt được tính bằng code từ văn bản luật.
- **Phiếu yếu tố:** theo [JurisMA](https://aclanthology.org/2026.acl-long.776/), LLM ghi lại nhân vật, sự kiện, quan hệ và điều người hỏi muốn biết. Đồ thị truy vấn được dựng từ phiếu này; hiện nó là kết quả đầu ra, khâu tìm luật chưa dùng.

### 4.2. Ví dụ một câu hỏi

[Câu hỏi trên LuatVietnam](https://luatvietnam.vn/luat-su-tu-van/su-dung-tien-am-phu-de-mua-hang-bi-xu-ly-ve-toi-gi-141152-faqs.html): một người mua 1 tỷ đồng tiền âm phủ, dùng số tiền đó trả cho chiếc ô tô trị giá 700 triệu đồng và bị bắt ngay sau khi giao tiền.

| Bước | Kết quả |
| --- | --- |
| Điều luật đưa vào bộ giải | Điều 174 (lừa đảo chiếm đoạt tài sản), Điều 207 (tiền giả) |
| Dữ kiện trích được | Dùng thủ đoạn gian dối; xe trị giá 700 triệu đồng; tiền âm phủ 1 tỷ đồng; ngày 27/8/2021 |
| Bộ giải, Điều 174 | Khoản 4 điểm a đã chứng minh, vì 700 triệu vượt mốc 500 triệu đồng |
| Bộ giải, Điều 207 | Khoản 1, có điều kiện |
| Câu trả lời của hệ thống | Nghiêng về Điều 207 khoản 3, có nêu thêm Điều 174 khoản 4 |
| Luật sư trả lời | Điều 174 khoản 4 |

Bộ giải chọn đúng khoản như luật sư, nhưng câu trả lời cuối lại ưu tiên tội danh khác. Cách chấm trích dẫn vẫn tính câu này là tìm đúng Điều 174. Vì vậy cần thêm Weighted IRAC để chấm cả lập luận và kết luận.

## 5. Cách đánh giá

Bốn hệ dùng cùng mô hình, cùng câu hỏi và cùng cách chấm, chỉ khác phần tìm luật và suy luận.

| Hệ | Tìm luật | Phần suy luận thêm |
| --- | --- | --- |
| LLM không truy xuất | Không | Không |
| RAG thường | BM25, lấy 10 điều | Không |
| Bản nền (B) | Đồ thị tri thức | Không |
| Hệ chính (F) | Đồ thị tri thức | Bộ giải Z3 và phiếu yếu tố |

**Chỉ số trên 187 câu LuatVietnam** được chấm tự động, chỉ tính điều thuộc Bộ luật Hình sự và Bộ luật Tố tụng hình sự:

- **Recall điều:** trong các điều luật sư trích, câu trả lời có bao nhiêu phần trăm.
- **Precision điều:** trong các điều câu trả lời trích, luật sư cũng trích bao nhiêu phần trăm.
- **Recall khoản:** như recall điều nhưng phải đúng cả khoản. Chỉ đo được trên 74 câu.

**Trên 106 câu mạng xã hội,** AI đọc từng câu trả lời và xếp vào ba mức: đạt, cần hỏi thêm, không đạt. Bên chấm biết câu trả lời thuộc hệ nào.

Các hệ được so theo từng cặp trên cùng câu hỏi, dùng kiểm định dấu (sign test) cho 187 câu và McNemar cho 106 câu. Giá trị p chưa hiệu chỉnh cho việc so sánh nhiều lần.

## 6. Kết quả

### 6.1. Trên 187 câu LuatVietnam

Hệ chính tìm được nhiều điều luật đúng nhất, còn precision ngang bản nền.

![Recall và precision điều của bốn hệ trên 187 câu LuatVietnam](hinh/he_F_ket_qua_187.png)

Tách theo từng nhóm câu hỏi:

| Chỉ số (%) | Nhóm câu | LLM không truy xuất | RAG thường | Bản nền (B) | Hệ chính (F) |
| --- | --- | --- | --- | --- | --- |
| Recall điều | 74 câu | 22,7 | 41,3 | 51,6 | **56,5** |
| Recall điều | 113 câu | 20,9 | 48,2 | 69,2 | **73,1** |
| Precision điều | 74 câu | 31,1 | 55,9 | 60,8 | **61,0** |
| Precision điều | 113 câu | 22,9 | 52,9 | **65,4** | 65,0 |
| Recall khoản | 74 câu | 6,1 | 32,8 | 41,4 | **46,8** |

So từng cặp trên 187 câu, “hơn / kém” là số câu hệ đứng trước tốt hơn hoặc kém hơn:

| Cặp so sánh | Recall điều, hơn / kém | p | Precision điều, hơn / kém | p |
| --- | --- | --- | --- | --- |
| Hệ chính và LLM không truy xuất | 112 / 5 | < 0,001 | 114 / 19 | < 0,001 |
| Hệ chính và RAG thường | 67 / 12 | < 0,001 | 61 / 44 | 0,12 |
| Bản nền và RAG thường | 61 / 15 | < 0,001 | 58 / 35 | 0,022 |
| Hệ chính và bản nền | 18 / 8 | 0,076 | 27 / 32 | 0,60 |

- **Đồ thị tri thức có đóng góp rõ.** Cả bản nền và hệ chính đều hơn RAG thường về recall điều. Hệ chính cũng hơn về recall khoản: 17 câu tốt hơn, 5 câu kém hơn, p = 0,017.
- **Bộ giải Z3 và phiếu yếu tố chưa cho thấy đóng góp rõ.** Recall điều cao hơn bản nền 4,2 điểm, nhưng mức này chưa có ý nghĩa thống kê.

### 6.2. Trên 106 câu mạng xã hội

Không hệ nào hơn hệ khác một cách có ý nghĩa. Bản chỉ thêm phiếu yếu tố có tỉ lệ đạt cao nhất, hơn hệ chính 2 câu.

| Hệ | Đạt | Cần hỏi thêm | Không đạt | Tỉ lệ đạt (khoảng tin cậy 95%) |
| --- | --- | --- | --- | --- |
| Bản nền (B) | 63 | 30 | 13 | 59,4% (49,9–68,3) |
| B và bộ giải Z3 | 62 | 31 | 13 | 58,5% (49,0–67,4) |
| B và phiếu yếu tố | 69 | 23 | 14 | 65,1% (55,6–73,5) |
| Hệ chính (F), có cả hai | 67 | 26 | 13 | 63,2% (53,7–71,8) |

## 7. Phân tích lỗi và các hướng đã thử

### 7.1. Điều luật đúng bị mất ở khâu nào

Mất nhiều nhất là ở khâu tìm luật. Tính gộp 355 lượt điều luật mà luật sư trích trong 187 câu:

- 53% được hệ thống trích trong câu trả lời.
- 25% không được tìm ra.
- 12% được tìm ra nhưng bị bước sàng lọc loại.
- 10% đã đưa cho mô hình nhưng câu trả lời không trích.

Tỉ lệ 53% thấp hơn recall 66,5% vì ở đây tính gộp trên mọi điều luật, còn recall lấy trung bình theo câu. Các điều phần chung, như Điều 51 và 52 về tình tiết giảm nhẹ và tăng nặng, bị sót nhiều hơn các điều về tội danh.

### 7.2. Lỗi ở phần suy luận

- **Trích sai dữ kiện.** Khi cả hai bên cùng hiểu sai câu hỏi, bộ giải không phát hiện được.
- **Câu trả lời không theo bộ giải.** Ví dụ ở mục 4.2 cho thấy mô hình có thể chọn tội danh khác dù bộ giải đã đúng.
- **Công thức đòi thừa điều kiện.** Ở Điều 207, biết số tiền vẫn chưa đủ để bộ giải kết luận khoản 3. Rà sơ bộ thấy khoảng 17 điều có dạng công thức tương tự, cần kiểm từng điều.

### 7.3. Các hướng đã thử nhưng không đưa vào hệ chính

| Hướng thử | Kết quả | Lý do không dùng |
| --- | --- | --- |
| Bộ máy quy tắc phiên bản đầu, chưa có Z3 | 106 câu: tỉ lệ đạt giảm từ 59,4% xuống 50,9% (p = 0,049) | Kém hơn bản nền, đã thay bằng cách làm theo L4L |
| Giữ lại điều luật bị sàng lọc loại nếu nhiều cách tìm cùng ra | 74 câu: recall tăng 0,6 điểm, precision tăng 3,4 điểm | Mức tăng nằm trong dao động ngẫu nhiên |
| Như trên, thêm bước ghi chú từng điều trước khi trả lời ([Chain-of-Note](https://aclanthology.org/2024.emnlp-main.813)) | 113 câu: recall tăng 2,6 điểm (p = 0,092), precision giảm 7,7 điểm (p = 0,008) | Trích thừa nhiều hơn phần tìm thêm được |

## 8. Hạn chế

- **Bộ 187 câu không hoàn toàn mới với hệ thống.** Khâu tìm luật được chỉnh trên bộ này vào tháng 10/2026 và được kiểm lại trên bộ này vào tháng 12/2026. RAG thường không được chỉnh như vậy, nên mức chênh có thể cao hơn thực tế.
- **Điểm tự động chỉ đo việc trích điều luật.** Một câu trích đúng điều vẫn có thể kết luận sai. Ngược lại, điều luật đúng mà luật sư không nhắc tới vẫn bị tính là sai.
- **106 câu do AI chấm và chấm không mù.** Đây cũng là tập phát triển, nên chỉ dùng để so các bản với nhau.
- **Bộ giải Z3 không chạy ở mọi câu.** Nó chỉ xét điều về tội danh mà bước sàng lọc chấp nhận, tức 60% trong 187 câu.
- **Chưa có nội dung luật cũ.** Hệ thống chưa tự so được luật cũ với luật mới để chọn quy định có lợi hơn theo Điều 7.
- **RAG so sánh mới có loại tìm theo từ khóa (BM25).** Chưa có bản tìm theo vector.

## 9. Đối chiếu đề cương và việc còn lại

Hệ thống đã có đủ năm bước của đề cương, trong đó ba bước mới làm một phần. Phần thiếu lớn nhất là bộ 180 kịch bản và điểm Weighted IRAC.

| Nội dung trong đề cương | Trạng thái | Chi tiết |
| --- | --- | --- |
| Ontology và đồ thị tri thức trên Neo4j | Đã làm | 2.136 điều luật. Cần kiểm lại bản Neo4j, vì lần kiểm giữa kỳ làm trên 1.117 điều |
| Bước 1: Đồ thị truy vấn | Làm một phần | Đã dựng được từ câu hỏi, nhưng khâu tìm luật chưa đọc từ đồ thị này |
| Bước 2: Truy xuất KG-RAG | Đã làm | Sáu cách tìm kết hợp, có mở rộng trên đồ thị |
| Bước 3: Suy luận bằng quy tắc IF…THEN | Làm một phần | Có cho 314 điều tội phạm và các Điều 7, 9, 12, 14, 27, 28, 55, 57, 76. Chưa có quy tắc đồng phạm (Điều 17, 58) |
| Bước 4: So khớp thời gian, hỏi thêm, gắn cờ | Làm một phần | Biết điều nào đã sửa và sửa khi nào, nhưng chưa có nội dung luật cũ để so. Có liệt kê dữ kiện thiếu và API cho quản trị duyệt cờ |
| Bước 5: Trả lời và Proof Roadmap | Đã làm | Giao diện hiện lộ trình dạng cây |
| Web demo ReactJS và FastAPI | Đã làm | Đã chạy được. Bản trực tuyến đang tắt để tiết kiệm GPU |
| Bộ 180 kịch bản IRAC | Làm một phần | 8 bản nháp do AI soạn, chưa ai duyệt |
| Weighted IRAC trên 66% | Chưa làm | Công cụ chấm đã có, còn chờ bộ kịch bản |

Khác đề cương ở phần mô hình: nhóm dùng Qwen3.6-35B-A3B thay cho GPT-4o.

**Việc cần làm, theo thứ tự ưu tiên:**

1. Nhờ người có chuyên môn luật duyệt 8 kịch bản IRAC mẫu.
2. Soạn tiếp cho đủ 180 kịch bản. Nhóm 3 (thời hiệu) còn thiếu ít nhất 5 nguồn; phần pháp nhân thương mại chưa tìm được bản án nào.
3. Chấm Weighted IRAC cho cả bốn hệ.
4. Đo lại việc tìm luật trên bộ câu hỏi mới, chưa từng dùng khi phát triển.
5. Chấm lại 106 câu mạng xã hội bằng người, không cho biết câu trả lời thuộc hệ nào.

## 10. Tài liệu tham khảo

1. Chen và cộng sự, [LegalGraphRAG: Multi-Agent Graph Retrieval-Augmented Generation for Reliable Legal Reasoning](https://aclanthology.org/2026.acl-long.1738/), ACL 2026. Kiến trúc nền.
2. Chen, Cai, Hou, Dong, [Towards Trustworthy Legal AI through LLM Agents and Formal Reasoning](https://arxiv.org/abs/2511.21033) (L4L), arXiv 2511.21033, chưa xác nhận nơi đăng. Phần suy luận bằng Z3.
3. Lu, Zhang, Wu, Feng, [From Query to Counsel: Structured Reasoning with a Multi-Agent Framework and Dataset for Legal Consultation](https://aclanthology.org/2026.acl-long.776/) (JurisMA), ACL 2026. Phiếu yếu tố và tìm luật theo bản nháp.
4. Pan, Albalak, Wang, Wang, [Logic-LM: Empowering Large Language Models with Symbolic Solvers for Faithful Logical Reasoning](https://aclanthology.org/2023.findings-emnlp.248), Findings of EMNLP 2023.
5. Servantez, Barrow, Hammond, Jain, [Chain of Logic: Rule-Based Reasoning with Large Language Models](https://aclanthology.org/2024.findings-acl.159), Findings of ACL 2024.
6. Kang và cộng sự, [Can ChatGPT Perform Reasoning Using the IRAC Method in Analyzing Legal Scenarios Like a Lawyer?](https://aclanthology.org/2023.findings-emnlp.929), Findings of EMNLP 2023. Cơ sở để chấm theo IRAC.
7. Yu và cộng sự, [Chain-of-Note](https://aclanthology.org/2024.emnlp-main.813), EMNLP 2024. Hướng đã thử ở mục 7.3.
