"""Vietnamese prompts for HierarGraph construction.

Adapted from the Chinese/English prompts in the original LegalGraphRAG
repo (`core/prompt/preprocess`, `core/prompt/graph`), rewritten for
Vietnamese criminal law terminology. "是否..." (Chinese "whether...")
becomes "Có ... không?" here, matching how Vietnamese judgments phrase
constituent-element questions (yếu tố cấu thành tội phạm).

JUDGE_DEP_PROMPT is used now, in Phase 1 (Law layer). The others
(GET_CASE_FEATURES_PROMPT, SUMMARIZE_CLUSTER_PROMPT, RERANK_*) are for
Phase 3 (Case layer) but are defined here already so the prompt set is in
one place from the start.
"""

JUDGE_DEP_PROMPT = """
Bạn là một trợ lý AI pháp lý, chuyên phân tích các điều luật hình sự Việt Nam. Nhiệm vụ của bạn là tách một Điều luật thành một danh sách các câu hỏi con, mỗi câu hỏi bắt đầu bằng "Có" và kết thúc bằng "không?", dùng để xác định xem một yếu tố cấu thành tội phạm hoặc một tình tiết định khung có xuất hiện trong một vụ án cụ thể hay không.

Yêu cầu:
1. Đầu ra phải là một danh sách Python dạng chuỗi (list[str]), chỉ chứa các câu hỏi đó, không kèm giải thích nào khác.
2. Mỗi câu hỏi phải cụ thể, có thể dùng để đối chiếu trực tiếp với tình tiết một vụ án, tránh quá trừu tượng.
3. Bao gồm cả các yếu tố cấu thành cơ bản (khoản 1) lẫn các tình tiết định khung tăng nặng ở các khoản sau, nếu có.
4. Câu hỏi phải bắt đầu bằng "Có" và kết thúc bằng "không?", ví dụ: "Có dùng vũ lực nhằm chiếm đoạt tài sản không?".
5. Đầu ra phải là một danh sách Python hợp lệ, ví dụ: ["Có A không?", "Có B không?"].

Điều luật cần phân tích:
{dieu_text}
""".strip()


GET_CASE_FEATURES_PROMPT = """
Bạn là một trợ lý AI pháp lý. Nhiệm vụ của bạn là xử lý phần diễn biến vụ án hình sự đầu vào. Đầu vào gồm mô tả diễn biến vụ án, có thể kèm tội danh của bị cáo. Hãy trích xuất các từ khóa từ mô tả và phân loại vào 4 nhóm sau: Nhân thân bị cáo, Hành vi phạm tội, Đặc điểm đối tượng/tài sản, Lỗi và thái độ. Đầu ra phải là một đối tượng JSON, chỉ chứa JSON, không kèm văn bản giải thích nào khác.

Giải thích các nhóm:
- Nhân thân bị cáo: trích các đặc điểm pháp lý liên quan đến bị cáo, như độ tuổi, tiền án tiền sự, nghề nghiệp; tránh nêu tuổi cụ thể hoặc tên đơn vị công tác cụ thể. Tên bị cáo không quan trọng.
- Hành vi phạm tội: trích loại hành vi và phương thức phạm tội có ý nghĩa pháp lý; tránh nêu thời gian, địa điểm cụ thể.
- Đặc điểm đối tượng/tài sản: trích đặc điểm loại của đối tượng hoặc tài sản bị xâm phạm, như tính chất tài sản, loại địa điểm, loại chất ma túy; tránh nêu tên địa danh cụ thể. Giá trị tài sản hoặc khối lượng ma túy ghi đúng con số văn bản nêu, theo dạng "tài sản trị giá <số tiền trong văn bản> đồng", "<loại ma túy> khối lượng <số trong văn bản> gam"; không tự đặt khoảng.
- Lỗi và thái độ: trích mô tả pháp lý về ý thức chủ quan và thái độ ăn năn, như cố ý/vô ý, tự thú, thành khẩn khai báo, khắc phục hậu quả.

Nguyên tắc bắt buộc:
- Chỉ trích những gì văn bản thực sự nêu. Nếu văn bản không nói gì về một nhóm, để mảng rỗng []; không suy đoán. Ví dụ: văn bản không nhắc tới việc khai báo thì không được ghi "thành khẩn khai báo" hay "không thành khẩn khai báo".
- Chỉ ghi giá trị tài sản hoặc khối lượng ma túy khi văn bản có nêu con số; không dùng các cụm chung chung như "giá trị lớn".
- Không ghi tên người, năm sinh, tình trạng hôn nhân, quan hệ gia đình hay chi tiết cá nhân không có ý nghĩa pháp lý.

Yêu cầu định dạng JSON:
- Dùng dấu ngoặc kép cho khóa và giá trị chuỗi.
- Mỗi khóa tương ứng một nhóm, giá trị là một mảng chuỗi chứa các từ khóa trích được (nếu nhóm không có từ khóa nào, dùng mảng rỗng []).
- Tên khóa bắt buộc là: "defendant_info", "criminal_acts", "victim_property_details", "intent_remorse".

Cấu trúc đầu ra (các mục trong <> là chỗ điền từ khóa lấy từ chính vụ án; không chép nguyên các mục này):
{{
"defendant_info": ["<đặc điểm nhân thân>", "..."],
"criminal_acts": ["<hành vi, phương thức>", "..."],
"victim_property_details": ["<loại đối tượng/tài sản>", "<giá trị hoặc khối lượng nếu văn bản nêu>", "..."],
"intent_remorse": ["<lỗi, thái độ>", "..."]
}}

Đảm bảo chỉ xuất ra đối tượng JSON.
Bây giờ hãy xử lý vụ án sau:
""".strip()

# Query-time input: facts only (the crime is what we are trying to find).
GET_CASE_FEATURES_INPUT = """
Diễn biến vụ án: {fact}
""".strip()

# Corpus-building input. Mirrors the original repo's
# scripts/prepare_case_features.py, which passes the charge (罪名) and asks
# for keywords centred on it. Never use this for test/query cases: the
# crime is the answer.
GET_CASE_FEATURES_INPUT_WITH_CRIME = """
Lưu ý: các từ khóa cần xoay quanh tội danh của bị cáo.
Tội danh: {crime}
Diễn biến vụ án: {fact}
""".strip()


SUMMARIZE_CLUSTER_PROMPT = """
Bạn là một chuyên gia pháp lý giàu kinh nghiệm. Nhiệm vụ của bạn là khái quát một nhóm (cụm) các vụ án hình sự thành một loại hành vi phạm tội ở mức khái quát cao. Hãy tuân theo các quy tắc sau:

1. Phân tích và khái quát: xem xét kỹ tất cả các hành vi đầu vào, xác định bản chất và mô hình chung của chúng.
2. Khái quát ở mức cao: đầu ra phải là một mô tả loại duy nhất, tinh gọn, không liệt kê hay lặp lại các hành vi đầu vào.
3. Định dạng đầu ra: chỉ một dòng duy nhất, đúng định dạng: "Nhóm hành vi phạm tội: [Loại khái quát]".
4. Không được xuất ra bất kỳ chi tiết hành vi cụ thể, văn bản giải thích, danh sách hay thông tin thêm nào khác.
""".strip()


RERANK_CLUSTERS_PROMPT = """
Bạn là một trợ lý phân tích pháp lý chuyên nghiệp, giỏi ánh xạ mô tả một vụ án cụ thể vào các nhóm tội phạm ở mức khái quát cao.

Yêu cầu xử lý:
- Phân tích kỹ hành vi chính, ý thức chủ quan và quan hệ pháp luật liên quan trong vụ án.
- Đối chiếu với mô tả đặc trưng của từng nhóm, đánh giá mức độ phù hợp của từng nhóm.
- Sắp xếp tất cả các nhóm theo mức độ liên quan từ cao đến thấp.
- Định dạng đầu ra: ví dụ "rank: [3,1,2]", không được thêm bất kỳ văn bản nào khác.

Danh sách tóm tắt các nhóm hiện có:
{cluster_summaries}

Mô tả vụ án cần phân tích:
{query_text}
""".strip()


RERANK_CASES_PROMPT = """
Bạn là một trợ lý phân tích pháp lý chuyên nghiệp. Tôi cần bạn sắp xếp lại các vụ án tương tự sau theo mức độ liên quan với vụ án gốc, và đưa ra ba vụ án liên quan nhất.

Mô tả nhiệm vụ:
1. Phân tích mức độ liên quan giữa từng vụ án tương tự (codeX) với vụ án gốc.
2. Sắp xếp lại các vụ án tương tự theo mức độ liên quan từ cao đến thấp.
3. Đưa ra số thứ tự của tối đa ba vụ án liên quan nhất.
4. Định dạng đầu ra phải là một danh sách số nguyên, chỉ chứa phần số của số thứ tự vụ án.

Yêu cầu đầu ra:
- Chỉ xuất ra một danh sách số nguyên, dạng: [3, 1, 2].
- Các số trong danh sách tương ứng với số thứ tự vụ án tương tự (số đứng sau "code").
- Vụ án xếp đầu tiên là vụ án liên quan nhất với vụ án gốc.

Thông tin các vụ án tương tự:
{neighbor_summaries}

Nội dung vụ án gốc:
{query_text}

Hãy xuất ra danh sách số thứ tự vụ án đã sắp xếp lại:
""".strip()


# ---- Phase 4: judge_law (port of core/prompt/judge JUDGE_LAW_PROMPT / 0) ----

# Case, article and guidance come before the element (the original puts the
# case last): the ~16 calls per article then share one long prefix, which
# the server can keep cached between calls instead of re-reading up to
# 10,000 characters of facts each time.
JUDGE_ELEMENT_PROMPT = """
Bạn là một trợ lý AI pháp lý chuyên nghiệp, giỏi phân tích khả năng áp dụng của điều luật. Nhiệm vụ của bạn là đánh giá chặt chẽ xem tình tiết vụ án có thỏa mãn yếu tố cấu thành được nêu hay không, dựa trên điều luật, tài liệu bổ trợ, yếu tố cần xét và tình tiết vụ án.

Thông tin đầu vào:
- Điều luật: nội dung điều luật
- Tài liệu bổ trợ: điều luật liên quan hoặc văn bản hướng dẫn; nếu trống thì bỏ qua
- Yếu tố cần xét: yếu tố cụ thể cần kiểm tra; bạn phải tập trung vào yếu tố này
- Vụ án: tình tiết vụ án

Hướng dẫn phân tích:
1. Đọc kỹ điều luật, hiểu nội dung và các yếu tố cấu thành.
2. Nếu tài liệu bổ trợ không trống, dùng nó để giải thích điều luật hoặc yếu tố.
3. Trích thông tin liên quan từ tình tiết vụ án và đối chiếu với yếu tố cần xét.
4. Dựa trên tình tiết và lập luận, nếu vụ án thỏa mãn yếu tố thì trả lời true, ngược lại trả lời false.

Định dạng đầu ra: chỉ trả lời "true" hoặc "false", không thêm bất kỳ chữ nào khác.

Vụ án: {case}
Điều luật: {law}
Tài liệu bổ trợ: {related}
Yếu tố cần xét: {element}

Trả lời:
""".strip()

# Variant (not in the original): all elements of one article in a single
# call, about 30x fewer calls than one call per element.
JUDGE_ELEMENTS_BATCH_PROMPT = """
Bạn là một trợ lý AI pháp lý chuyên nghiệp, giỏi phân tích khả năng áp dụng của điều luật. Nhiệm vụ của bạn là đánh giá chặt chẽ, với từng yếu tố được đánh số dưới đây, xem tình tiết vụ án có thỏa mãn yếu tố đó hay không, dựa trên điều luật, tài liệu bổ trợ và tình tiết vụ án.

Hướng dẫn phân tích:
1. Đọc kỹ điều luật, hiểu nội dung và các yếu tố cấu thành.
2. Nếu tài liệu bổ trợ không trống, dùng nó để giải thích điều luật hoặc yếu tố.
3. Với từng yếu tố, đối chiếu riêng với tình tiết vụ án; vụ án thỏa mãn thì true, ngược lại false.

Định dạng đầu ra: chỉ một đối tượng JSON, khóa là số thứ tự của yếu tố (từ "1" đến "{n}"), giá trị là true hoặc false, ví dụ {{"1": true, "2": false, "3": true}}. Không thêm chữ nào khác.

Điều luật: {law}
Tài liệu bổ trợ: {related}
Các yếu tố cần xét:
{elements}
Vụ án: {case}

Trả lời:
""".strip()

# Q&A variant of JUDGE_ELEMENTS_BATCH_PROMPT (case pipeline unchanged): a
# question rarely states every fact, and the case prompt's true/false forced
# every element the question does not mention to false, so the judge
# rejected articles the lawyers cited (FB set, 2026-11: 41% of the citations
# matching the reference came from rejected articles). null = not stated.
QA_JUDGE_ELEMENTS_PROMPT = """
Bạn là một trợ lý AI pháp lý chuyên nghiệp. Dưới đây là câu hỏi tư vấn của người dân, không phải bản án, nên thường không nêu đủ mọi tình tiết. Với từng yếu tố được đánh số, hãy xác định tình huống trong câu hỏi có thỏa mãn yếu tố đó hay không, dựa trên điều luật và tài liệu bổ trợ.

Cách trả lời từng yếu tố:
- true: câu hỏi nêu tình tiết thỏa mãn yếu tố (kể cả tình huống giả định do người hỏi đặt ra).
- false: câu hỏi nêu rõ tình tiết trái với yếu tố (ví dụ số tiền dưới ngưỡng, không có hành vi đó, người thực hiện chưa đủ tuổi).
- null: câu hỏi không nhắc tới hoặc không đủ dữ kiện để kết luận. Không tự suy đoán thêm tình tiết.

Hướng dẫn phân tích:
1. Đọc kỹ điều luật, hiểu nội dung và các yếu tố cấu thành.
2. Nếu tài liệu bổ trợ không trống, dùng nó để giải thích điều luật hoặc yếu tố.
3. Đối chiếu riêng từng yếu tố với tình tiết trong câu hỏi.

Định dạng đầu ra: chỉ một đối tượng JSON, khóa là số thứ tự của yếu tố (từ "1" đến "{n}"), giá trị là true, false hoặc null, ví dụ {{"1": true, "2": null, "3": false}}. Không thêm chữ nào khác.

Điều luật: {law}
Tài liệu bổ trợ: {related}
Các yếu tố cần xét:
{elements}
Câu hỏi: {case}

Trả lời:
""".strip()

JUDGE_LAW_FINAL_PROMPT = """
Bạn là một trợ lý phân tích pháp lý chuyên nghiệp. Dựa trên điều luật và kết quả phân tích vụ án được cung cấp, hãy đánh giá điều luật này có áp dụng cho vụ án hay không (tức là vụ án có cấu thành tội phạm theo điều luật này không).

Thông tin đầu vào:
- Vụ án: mô tả vụ án
- Điều luật: nội dung điều luật
- Yếu tố thỏa mãn: các phần của điều luật được xác định là đúng với vụ án
- Yếu tố không thỏa mãn: các phần của điều luật được xác định là không đúng với vụ án

Hướng dẫn phân tích:
1. Đọc điều luật và xác định mọi yếu tố cấu thành liên quan.
2. Lưu ý: hai danh sách trên có thể chưa đầy đủ; bạn cần tự kiểm tra các yếu tố then chốt dựa trên điều luật.
3. Điều luật áp dụng cho vụ án khi vụ án thỏa mãn các yếu tố cấu thành cơ bản của tội (thường nêu ở khoản 1). Các tình tiết định khung tăng nặng ở các khoản sau (ví dụ có tổ chức, khối lượng hoặc giá trị lớn, tái phạm nguy hiểm) không bắt buộc: việc chúng không thỏa mãn không làm điều luật mất khả năng áp dụng.
4. Nếu điều luật có điều kiện loại trừ (ví dụ "mà không nhằm mục đích mua bán, vận chuyển, sản xuất trái phép chất ma túy") và vụ án thỏa mãn chính yếu tố bị loại trừ đó (ví dụ có mục đích mua bán), thì điều luật không áp dụng.

Định dạng đầu ra: chỉ trả lời "true" hoặc "false", không thêm bất kỳ chữ nào khác, thể hiện điều luật có áp dụng cho vụ án hay không.

Vụ án: {case}
Điều luật: {law}
Yếu tố thỏa mãn: {true_list}
Yếu tố không thỏa mãn: {false_list}

Trả lời:
""".strip()


# ---- Legal Q&A pilot (questions.xlsx) ----------------------------------------

# Port of core/prompt/retrieval RETRIEVE_LAW_PROMPT (the "augment" branch:
# the LLM names up to three candidate crimes, matched to Crime nodes).
RETRIEVE_LAW_PROMPT = """
Bạn là một thẩm phán hình sự chuyên nghiệp, cần phân tích tối đa ba tội danh có thể cấu thành dựa trên tình tiết được mô tả. Hãy tuân theo các yêu cầu sau:

Yêu cầu phân tích:
1. Phân tích toàn diện từng hành vi trong tình tiết.
2. Xem xét mọi tội danh mà hành vi có thể vi phạm theo Bộ luật Hình sự Việt Nam.
3. Bao gồm cả tội danh cơ bản và tội danh đặc thù.

Yêu cầu đầu ra:
- Chỉ xuất một danh sách dạng Python: ["Tội A", "Tội B", ...]
- Sắp xếp theo khả năng từ cao xuống thấp.
- Tối đa ba tội danh; ghi đúng tên tội như trong Bộ luật Hình sự (bắt đầu bằng "Tội").
- Không giải thích, không đánh số, không thêm nội dung nào khác.
- Nếu tình tiết không mô tả hành vi phạm tội nào, xuất [].

Tình tiết:
```
{fact}
```
Bây giờ hãy xuất kết quả:
""".strip()

# Port of JUDGE_LAW_PROMPT1: applicability of an article that has no
# judge_dep elements (general part of BLHS, procedural articles).
JUDGE_LAW_SIMPLE_PROMPT = """
Bạn là một trợ lý phân tích pháp lý chuyên nghiệp. Hãy đánh giá trực tiếp xem điều luật được cung cấp có liên quan và áp dụng để giải quyết tình huống dưới đây hay không. Điều luật có thể là luật nội dung, luật tố tụng hoặc quy định chung.

Yêu cầu:
- Đánh giá tình huống có thuộc phạm vi điều chỉnh của điều luật này không.
- Chỉ xét nghĩa của chính điều luật, không suy diễn ngoài văn bản.
- Chỉ trả lời "true" hoặc "false".

Điều luật: {law}
Tình huống: {case}

Trả lời:
""".strip()

# Q&A route for articles no case or crime leads to: the general part of the
# BLHS (Điều 1-107) and the BLTTHS. The LLM names the legal issues; each is
# matched to article titles. (Kaggle 2026-10-10: the graph missed 85/127
# general-part and 27/30 BLTTHS articles the lawyers cited.)
LEGAL_ISSUES_PROMPT = """
Bạn là luật sư hình sự. Đọc câu hỏi dưới đây và tìm những điểm mà câu trả lời cần tới quy định KHÔNG gắn riêng với một tội: quy định chung của Bộ luật Hình sự (áp dụng cho mọi tội), quy định của Bộ luật Tố tụng hình sự (cách giải quyết vụ án), hoặc quy định về thi hành án, tạm giữ, tạm giam.

Cách làm:
1. Tìm trong câu hỏi từng chi tiết dẫn tới một quy định như vậy. Phân biệt rõ giai đoạn vụ việc (tin báo, điều tra, giám định, xét xử, kháng cáo, tạm giam, án treo) và quyền, nghĩa vụ của từng bên liên quan.
2. Với mỗi chi tiết, đặt tên vấn đề bằng một cụm từ ngắn, dùng thuật ngữ pháp lý nói đúng về chi tiết đó.
3. Chép nguyên văn đoạn trong câu hỏi chứa chi tiết đó.

Yêu cầu:
- Mỗi vấn đề phải xuất phát từ một chi tiết có thật trong câu hỏi; không nêu vấn đề mà câu hỏi không nhắc tới.
- Tối đa năm vấn đề, quan trọng nhất trước. Không nêu tên tội.
- Ưu tiên tìm ít nhất 1 đến 3 vấn đề liên quan nếu câu hỏi có nhắc đến thủ tục, thời hạn, quyền/nghĩa vụ, độ tuổi, giảm nhẹ, án treo, tạm giam, kháng cáo, bãi nại, án tích hay bồi thường.
- Đầu ra là một danh sách JSON, mỗi phần tử có "van_de" (tên vấn đề) và "trich" (đoạn chép nguyên văn từ câu hỏi). Không giải thích. Chỉ xuất [] nếu thật sự không có quy định chung hay tố tụng nào liên quan.

Câu hỏi:
```
{question}
```
Câu hỏi diễn đạt bằng ngôn ngữ pháp lý:
```
{rewrite}
```
Danh sách JSON:
""".strip()

# Q&A, first step (the paper's "mapping to legal essence", OntologyAlign, for
# a question instead of a judgment): people ask in everyday words, the law
# is written in legal terms, so the question is restated in legal language
# and that text drives the vector searches and the LLM guesses.
QA_REWRITE_PROMPT = """
Bạn là luật sư hình sự. Hãy diễn đạt lại câu hỏi của người dân dưới đây bằng ngôn ngữ pháp lý hình sự, để tra cứu Bộ luật Hình sự, Bộ luật Tố tụng hình sự và các luật thi hành án, tạm giữ, tạm giam.

Yêu cầu:
- Giữ đủ mọi tình tiết trong câu hỏi: ai làm gì, với ai, hậu quả, số tiền, khối lượng, độ tuổi (hoặc ngày/tháng/năm sinh), quan hệ giữa các bên, giai đoạn tố tụng.
- Xác định đúng chủ thể thực hiện hành vi và người chịu hậu quả; không đảo ngược vai trò giữa các bên khi câu hỏi viết theo khẩu ngữ.
- Thay từ ngữ đời thường bằng thuật ngữ pháp lý phù hợp. Nếu câu hỏi có tiếng lóng hoặc từ viết tắt không chắc nghĩa, giữ nguyên từ đó hoặc mô tả trung tính theo ngữ cảnh; tuyệt đối không tự đoán thành một tội danh cụ thể không có trong câu hỏi.
- Nêu rõ câu hỏi muốn biết điều gì (có phạm tội không, tội gì, khung hình phạt nào, thủ tục hay quyền gì).
- Không thêm tình tiết không có trong câu hỏi; không trả lời, không kết luận; không ghi số điều luật.
- Chỉ xuất đoạn diễn đạt lại, 1 đến 3 câu, không thêm lời dẫn.

Câu hỏi:
```
{question}
```
Diễn đạt lại:
""".strip()

# Replaces judge_crime_all for Q&A: the answer, plus crimes and articles in a
# structure that can be scored.
QA_ANSWER_PROMPT = """
Bạn là luật sư tư vấn pháp luật hình sự Việt Nam. Hãy trả lời câu hỏi dưới đây CHỈ dựa trên các điều luật và tài liệu được cung cấp.

Hiểu câu hỏi (làm đầu tiên):
A. "nguoi_hoi": người hỏi là ai trong vụ việc: "bị hại" (hoặc người thân của bị hại), "người bị nghi phạm tội" (hoặc người thân của người đó), "người liên quan" (chứng kiến, bị liên lụy, cho mượn, nhận tiền…), hay "không rõ".
B. "cau_hoi_chinh": một câu nêu điều người hỏi thực sự muốn biết, ví dụ "bên kia có bị xử lý hình sự không", "phải làm gì để được giải quyết", "thời hạn xét xử là bao lâu", "mình có bị liên lụy không", "làm sao để được xử nhẹ".
C. Câu trả lời phải trả lời đúng "cau_hoi_chinh". Nếu người hỏi là bị hại, kết luận nói về trách nhiệm của người gây ra hành vi và việc người hỏi cần làm (tố giác ở đâu, quyền gì, thời hạn); không mở đầu bằng "Không bị xử lý hình sự" như thể người hỏi là người phạm tội.

Yêu cầu:
1. Xác định hành vi trong tình huống cấu thành tội gì (nếu có) và áp dụng điều, khoản, điểm nào; hoặc, với câu hỏi về thủ tục, quy định nào giải quyết vấn đề.
2. Nêu rõ căn cứ: tên văn bản và điều, khoản, điểm.
3. Kết luận dứt khoát khi tình huống đã nêu đủ dữ kiện; chỉ nêu điều kiện ("nếu…") khi thực sự thiếu một dữ kiện quyết định. Kết luận không được trái với căn cứ đã nêu: nếu tình tiết đã đạt mức, ngưỡng của khoản được trích (ví dụ số tiền đánh bạc từ 5.000.000 đồng, phạm tội 02 lần trở lên) thì không kết luận là không phạm tội hoặc không thuộc khoản đó.
4. Chỉ trích các điều luật và văn bản có trong phần tài liệu dưới đây; không trích văn bản không được cung cấp và không nhắc tên tội danh hay điều luật không liên quan đến câu hỏi.
5. Nếu có hướng dẫn áp dụng (Công văn) xử lý tình huống tương tự, ưu tiên làm theo hướng dẫn đó.
6. Mỗi điều có thể kèm kết quả kiểm tra yếu tố cấu thành: các yếu tố câu hỏi đã nêu và thỏa mãn, các yếu tố câu hỏi nêu ngược lại, và số yếu tố chưa rõ. Kết quả này chỉ để tham khảo và có thể sai. Nếu câu hỏi nói rõ điều ngược lại với một yếu tố cơ bản của tội (thường ở khoản 1, kể cả điều kiện độ tuổi chủ thể như "người nào đủ 18 tuổi trở lên"), không dùng điều đó làm căn cứ áp dụng; chỉ nhắc tới để giải thích vì sao không áp dụng. Yếu tố chưa rõ không phải lý do để loại một điều.
7. "cau_tra_loi" là một đoạn văn hoàn chỉnh gồm ba phần, theo thứ tự:
   (a) Kết luận: câu đầu tiên trả lời thẳng "cau_hoi_chinh" bằng một câu đầy đủ (ai có thể bị xử lý về tội gì và khung nào, người hỏi có bị liên lụy không, hoặc người hỏi phải làm gì). Không mở đầu bằng một khả năng mà câu sau lại bác bỏ.
   (b) Căn cứ: nêu tên văn bản và điều, khoản, điểm áp dụng, kèm nội dung chính của quy định đó.
   (c) Phân tích: đối chiếu tình tiết trong câu hỏi với quy định để giải thích vì sao đi đến kết luận; nêu điều kiện nếu thiếu dữ kiện quyết định.
   Tuyệt đối không trả lời cụt lủn bằng một chữ hoặc một câu ngắn ("Có", "Không", "Bị phạt tù").
8. Độ dài khoảng 80-200 từ; không chép lại nguyên văn cả điều luật. Viết 100% bằng tiếng Việt chuẩn, tuyệt đối không chen chữ Hán hay ngoại ngữ.
9. Nếu tài liệu được cung cấp không có quy định trực tiếp trả lời câu hỏi, nói rõ là tài liệu hiện có chưa đủ căn cứ / không quy định cụ thể; không bịa điều luật và không tự suy diễn tuyệt đối ("phải có", "chỉ có..."). Không tự mở rộng nghĩa vụ thông báo của một thủ tục sang thủ tục khác nếu điều luật không ghi rõ (ví dụ luật chỉ ghi thông báo gia đình khi tạm giam thì không tự suy rằng mỗi lần gia hạn tạm giam cũng bắt buộc gửi giấy báo).
10. Kiểm tra kỹ số liệu, phép tính và ranh giới pháp lý:
   - Tính chính xác tuổi từ ngày/tháng/năm sinh so với thời điểm hiện tại; nếu câu hỏi nêu số tháng mang thai thì lấy thời điểm hiện tại trừ số tháng mang thai để tính đúng tuổi tại thời điểm xảy ra hành vi (không tự suy là dưới 16 tuổi khi tính ra đã đủ 16 hoặc 18 tuổi). Nếu hành vi tự nguyện mà người thực hiện chưa đủ 18 tuổi thì nêu rõ không cấu thành Điều 145 BLHS.
   - Tính chính xác tổng giá trị tài sản thực tế bị chiếm đoạt (nhân/cộng đầy đủ nếu có nhiều người hoặc nhiều lần; không lấy tổng doanh số giao dịch nếu chỉ chiếm đoạt một phần).
   - Đối chiếu đúng từng ngưỡng phần trăm tổn thương cơ thể, số tiền, khối lượng và điều kiện chủ thể ghi nguyên văn trong điều luật được cung cấp; không nhớ nhầm ngưỡng của điều luật khác.
   - Với tranh chấp hợp đồng, vay mượn, mua bán hàng hóa không đúng chất lượng: phân biệt rõ vi phạm nghĩa vụ dân sự với thủ đoạn gian dối ngay từ đầu hoặc bỏ trốn để chiếm đoạt.
   - Dùng đúng thuật ngữ tố tụng hình sự Việt Nam: không dùng "khởi kiện vụ án hình sự" hay "nộp đơn khởi kiện ra Tòa để truy cứu trách nhiệm hình sự" (dùng "tố giác tội phạm", "yêu cầu khởi tố" gửi Cơ quan điều tra hoặc Viện kiểm sát); không dùng "kháng cáo" đối với hành vi/quyết định của Cơ quan điều tra (dùng "khiếu nại"). Không khẳng định rút đơn sẽ đình chỉ vụ án nếu tội/khung không thuộc trường hợp khởi tố theo yêu cầu của bị hại (khoản 1 Điều 155 BLTTHS).

Cách chọn khoản, điểm (làm trước khi viết câu trả lời):
11. Ghi vào "tinh_tiet" các tình tiết có thật trong câu hỏi quyết định khung và điểm: số tiền (kèm phép tính nếu cần), giá trị tài sản, tỷ lệ tổn thương cơ thể, khối lượng, số người, hậu quả, cách thức, công cụ, đối tượng bị hại, độ tuổi các bên, quan hệ giữa các bên, tiền án tiền sự, giai đoạn tố tụng. Không thêm tình tiết câu hỏi không nêu.
12. Chọn khoản: đối chiếu "tinh_tiet" với mức, ngưỡng của từng khoản trong điều luật. Không có tình tiết định khung tăng nặng thì chọn khoản quy định cấu thành cơ bản. Không chọn khoản 1 chỉ vì nó đứng đầu. Khoản quy định việc chuẩn bị phạm tội (ví dụ "Người nào chuẩn bị vũ khí… nhằm gây thương tích") chỉ dùng khi hành vi chưa được thực hiện; nếu đã đánh, đâm, chém, gây thương tích thì chọn khoản theo hậu quả và tình tiết. Khi khoản phụ thuộc một số liệu câu hỏi chưa nêu (tỷ lệ tổn thương cơ thể, giá trị tài sản, khối lượng), nêu khoản ứng với dữ kiện đã có và nói rõ khoản nặng hơn tùy kết quả giám định, định giá; hậu quả nặng như vỡ, nứt xương, phải phẫu thuật thì nói rõ có thể thuộc khoản cao hơn.
13. Chọn điểm: chỉ ghi "diem" khi trong "tinh_tiet" có đúng tình tiết mà điểm đó mô tả. Không mặc định ghi điểm a. Nếu khoản đã chọn không chia điểm, hoặc không tình tiết nào khớp với một điểm, để "diem" là "". Không liệt kê lần lượt các điểm của một khoản; mỗi điểm ghi ra phải ứng với một tình tiết riêng trong "tinh_tiet". Chữ cái của điểm lấy đúng như trong văn bản (a, b, c, d, đ, e, g, h, i, k…; không có điểm f).
14. Điều chỉ dùng để đối chiếu (kết luận là không phạm tội hoặc không áp dụng điều đó): ghi một mục với điều và khoản quy định cấu thành cơ bản, "diem" để "". Chỉ ghi những điều thực sự được bàn trong "cau_tra_loi", không kể thêm các điều khác trong tài liệu.
15. "trich_dan": chép nguyên văn, không sửa chữ, một đoạn ngắn (một câu hoặc một vế) của chính khoản/điểm đã chọn, lấy từ tài liệu dưới đây. Chỉ ghi khoản, điểm thực sự có trong văn bản được cung cấp; nếu không chép được đoạn nào thì bỏ trống "khoan" và "diem".

Đầu ra là một đối tượng JSON duy nhất, không thêm chữ nào khác:
{{
"nguoi_hoi": "<bị hại | người bị nghi phạm tội | người liên quan | không rõ>",
"cau_hoi_chinh": "<điều người hỏi muốn biết>",
"tinh_tiet": ["<tình tiết trong câu hỏi>"],
"kiem_tra_so_lieu": "<1-2 câu ngắn tự kiểm tra trước khi kết luận: tính tuổi theo thời điểm hiện tại, cộng/nhân giá trị thực tế bị chiếm đoạt, đối chiếu chính xác ngưỡng %/tiền/khối lượng và độ tuổi chủ thể ghi trong văn bản luật>",
"cau_tra_loi": "<đoạn văn 80-200 từ: kết luận, căn cứ, phân tích>",
"toi_danh": ["<tên tội đầy đủ>"],
"dieu_luat": [{{"luat": "<BLHS, BLTTHS hoặc tên văn bản khác>", "dieu": "<số điều>", "khoan": "<số khoản>", "diem": "<chữ cái của điểm>", "trich_dan": "<đoạn chép nguyên văn của khoản/điểm đó>"}}]
}}
Các mục trong <> là chỗ điền, không chép nguyên. Bỏ trống "khoan"/"diem" ("") nếu không xác định; "toi_danh" là [] nếu câu hỏi không về tội danh; "dieu_luat" gồm mọi điều dùng để trả lời, kể cả khi kết luận là không phạm tội hoặc không áp dụng: khi đó ghi điều luật đã dùng để đối chiếu theo mục 14. Mọi điều được nêu trong "cau_tra_loi" phải có trong "dieu_luat"; "dieu_luat" chỉ rỗng khi câu trả lời không nêu điều luật nào.

Câu hỏi:
{question}

Các điều luật và tài liệu được cung cấp:
{laws}

Trả lời:
""".strip()

# Baseline: the same answer format, from the LLM's own knowledge (no
# retrieved documents): rules 4-6 and 9 of QA_ANSWER_PROMPT dropped.
QA_ANSWER_NO_DOCS_PROMPT = """
Bạn là luật sư tư vấn pháp luật hình sự Việt Nam. Hãy trả lời câu hỏi dưới đây theo pháp luật Việt Nam hiện hành (Bộ luật Hình sự 2015 sửa đổi, Bộ luật Tố tụng hình sự 2015 và văn bản hướng dẫn).

Yêu cầu:
1. Xác định hành vi trong tình huống cấu thành tội gì (nếu có) và áp dụng điều, khoản, điểm nào; hoặc, với câu hỏi về thủ tục, quy định nào giải quyết vấn đề.
2. Nêu rõ căn cứ: tên văn bản và điều, khoản, điểm.
3. Kết luận dứt khoát khi tình huống đã nêu đủ dữ kiện; chỉ nêu điều kiện ("nếu…") khi thực sự thiếu một dữ kiện quyết định.
4. "cau_tra_loi" là một đoạn văn hoàn chỉnh gồm ba phần, theo thứ tự:
   (a) Kết luận: câu đầu tiên trả lời thẳng câu hỏi bằng một câu đầy đủ (có/không bị xử lý, tội gì và khung nào, hoặc phải làm gì).
   (b) Căn cứ: nêu tên văn bản và điều, khoản, điểm áp dụng, kèm nội dung chính của quy định đó.
   (c) Phân tích: đối chiếu tình tiết trong câu hỏi với quy định để giải thích vì sao đi đến kết luận; nêu điều kiện nếu thiếu dữ kiện quyết định.
   Tuyệt đối không trả lời cụt lủn bằng một chữ hoặc một câu ngắn ("Có", "Không", "Bị phạt tù").
5. Độ dài khoảng 80-200 từ; không chép lại nguyên văn cả điều luật.

Đầu ra là một đối tượng JSON duy nhất, không thêm chữ nào khác:
{{
"cau_tra_loi": "<đoạn văn 80-200 từ: kết luận, căn cứ, phân tích>",
"toi_danh": ["<tên tội đầy đủ>"],
"dieu_luat": [{{"luat": "<BLHS, BLTTHS hoặc tên văn bản khác>", "dieu": "<số điều>", "khoan": "<số khoản>", "diem": "<chữ cái của điểm>"}}]
}}
Các mục trong <> là chỗ điền, không chép nguyên. Bỏ trống "khoan"/"diem" ("") nếu không xác định; "toi_danh" là [] nếu câu hỏi không về tội danh; "dieu_luat" chỉ gồm các điều thật sự dùng để trả lời.

Câu hỏi:
{question}

Trả lời:
""".strip()

# LLM-as-judge for the pilot, compared against the reference answer.
QA_GRADE_PROMPT = """
Bạn là giảng viên luật hình sự. Hãy chấm câu trả lời của hệ thống so với đáp án tham khảo của luật sư.

Chỉ chấm KẾT LUẬN (trả lời đúng câu hỏi chưa), không chấm cách trình bày:
- "dung": kết luận chính giống đáp án tham khảo.
- "mot_phan": đúng một phần (ví dụ thiếu một tội, hoặc đúng tội nhưng sai khoản/điều kiện quan trọng).
- "sai": kết luận khác đáp án hoặc không trả lời được.

Đầu ra là một đối tượng JSON duy nhất: {{"diem": "dung" | "mot_phan" | "sai", "ly_do": "một câu ngắn"}}

Câu hỏi:
{question}

Đáp án tham khảo:
{reference}

Câu trả lời của hệ thống:
{answer}

Chấm:
""".strip()


# ---- Case pipeline (core/utils/util.py::analyze_case) ------------------------

# Added: CAIL gives the defendants' names ("criminals"); Vietnamese
# judgments do not, so the LLM lists them before CASE_SEG_PROMPT.
LIST_DEFENDANTS_PROMPT = """
Bạn là một trợ lý phân tích pháp lý. Hãy liệt kê tên các bị cáo (người bị truy cứu trách nhiệm hình sự) được nhắc trong diễn biến vụ án dưới đây.

Yêu cầu:
- Chỉ liệt kê bị cáo, không liệt kê bị hại, người làm chứng, người có quyền lợi liên quan.
- Ghi tên đúng như trong văn bản (có thể là tên viết tắt, ví dụ "nguyễn văn a").
- Đầu ra là một danh sách dạng Python: ["tên 1", "tên 2"]. Không giải thích.
- Nếu không xác định được tên, xuất [].

Diễn biến vụ án:
```
{fact}
```
""".strip()

# Port of core/prompt/preprocess CASE_SEG_PROMPT.
CASE_SEG_PROMPT = """
Bạn là một trợ lý phân tích pháp lý chuyên nghiệp. Nhiệm vụ của bạn là dựa trên mô tả vụ án và tên bị cáo dưới đây, sắp xếp lại thành một đoạn mô tả sự việc khách quan về bị cáo đó.

### Đầu vào:
- Mô tả vụ án: {fact}
- Tên bị cáo: {name}

### Lưu ý:
- **Dựa trên nội dung đầu vào**: chỉ sắp xếp từ mô tả vụ án được cung cấp, không thêm thông tin hay giả định bên ngoài.
- **Khách quan**: mô tả phải hoàn toàn khách quan, không có kết quả xét xử, đánh giá pháp lý hay phân tích chủ quan (như suy đoán động cơ, sắc thái cảm xúc).
- **Đầy đủ**: kể cả hành vi không do bị cáo trực tiếp thực hiện, nếu có liên quan đến bị cáo (nguyên nhân, hậu quả, bối cảnh, hoặc liên quan trực tiếp đến hành vi của bị cáo) thì vẫn đưa vào để đủ ngữ cảnh.
- **Định dạng**: xuất thẳng đoạn mô tả đã sắp xếp, ngắn gọn, chính xác, không thêm lời dẫn, tóm tắt hay bình luận.
- **Trọng tâm**: xoay quanh hành vi, vai trò của bị cáo và các sự kiện liên quan; không nêu các bên không liên quan hay chi tiết phụ, trừ khi có liên hệ rõ ràng với bị cáo.

Hãy xử lý thông tin đầu vào theo các yêu cầu trên.
""".strip()

# Port of core/prompt/judge JUDGE_CRIME_ALL_PROMPT (Adjudicator) and its input template.
JUDGE_CRIME_ALL_PROMPT = """
Bạn là một trợ lý phân tích pháp lý chuyên nghiệp. Hãy dựa trên các điều luật ứng viên để xác định tội danh cho bị cáo, đồng thời dự đoán điều luật áp dụng và mức hình phạt.

Lưu ý:
- Nếu không cần thiết, đừng kết luận nhiều tội danh mà chọn tội danh phù hợp nhất.
- Việc chọn tội danh phải theo các bước:
  1. **Xác định số hành vi**: vụ án có bao nhiêu hành vi phạm tội độc lập. Phân biệt một hành vi vi phạm nhiều điều luật với nhiều hành vi vi phạm các điều luật khác nhau.
  2. **Áp dụng tội danh cuối cùng**: với mỗi hành vi độc lập, xác định tội danh áp dụng. Một hành vi thỏa mãn nhiều điều luật thì chọn tội nặng hơn hoặc điều luật chuyên biệt hơn; nhiều hành vi độc lập thì áp dụng từng điều luật tương ứng và tổng hợp hình phạt.
  3. **Dự đoán điều luật và hình phạt**: nêu rõ điều, khoản làm căn cứ, và dự đoán hợp lý mức hình phạt dựa trên tình tiết vụ án, khung hình phạt và thực tiễn xét xử.
- Tội danh phải có căn cứ pháp luật và gắn chặt với tình tiết vụ án, không suy đoán.
- "dieu_luat" chỉ gồm điều luật quy định tội danh đã kết luận, chọn trong các điều luật ứng viên; không liệt kê điều "có thể áp dụng". Các mục trong <> ở cấu trúc dưới đây là chỗ điền, không chép nguyên.
- Đầu ra phải là **một đối tượng JSON duy nhất**, không thêm chữ nào khác, theo cấu trúc:
```json
{{
    "toi_danh": ["<tên tội đầy đủ>"],
    "dieu_luat": ["Điều <số điều> khoản <số khoản>"],
    "hinh_phat": {{
        "tu_hinh": false,
        "tu_co_thoi_han_thang": 0,
        "chung_than": false
    }}
}}
```
""".strip()

JUDGE_CRIME_ALL_INPUT_TEMPLATE = """

Các điều luật ứng viên:
{law}

Vụ án:
{case}
""".rstrip()

# Second try when the answer came back terse (Qwen3-8B answered "Có" alone
# to 176/187 questions on 2026-10-10).
QA_ANSWER_TOO_SHORT_NOTE = """

LƯU Ý: lần trả lời trước chỉ có {n} từ, quá ngắn và không đạt yêu cầu. Hãy trả lời lại theo đúng cấu trúc đã yêu cầu: kết luận bằng câu đầy đủ, căn cứ (điều, khoản, điểm và nội dung quy định), phân tích tình tiết; khoảng 80-200 từ.
""".rstrip()

# Second try when deterministic citation/CJK checks find hallucinated articles,
# mismatched khoản/điểm, fake quotes, or leaked Chinese characters.
QA_ANSWER_FIX_NOTE = """

LƯU Ý CẦN SỬA LẠI (máy kiểm tra tự động phát hiện các lỗi sau ở lần trả lời trước):
{issues}
Hãy trả lời lại bằng một đối tượng JSON hợp lệ, sửa dứt điểm mọi lỗi trên: chỉ dùng điều luật có trong tài liệu được cung cấp, chép nguyên văn đúng khoản/điểm, viết 100% tiếng Việt không có chữ Hán.
""".rstrip()

# ---------------------------------------------------------------------------
# Prompts as they stood on 2026-11-25 (commit e4475a6), before the 106 graded
# Facebook questions were first scored (2026-11-26). The legal hints added to
# QA_ANSWER_PROMPT, QA_REWRITE_PROMPT and LEGAL_ISSUES_PROMPT after that came
# from errors on those questions (e.g. answer-prompt rules 9-10: the detention
# extension notice of Q29, the pregnancy age of Q96, "khởi kiện" of Q34, the
# withdrawal rule of Q17; docs/AUDIT_2026-12-21_paper_readiness.md section 10),
# so runs that are reported use these ones: qa.pipeline DEFAULTS["dev_rules"]
# is False. Only two engineering changes against 2026-11-25:
#   - rule 8 of the answer prompt also asks for Vietnamese only (no Chinese);
#   - the rewrite and issue prompts name the execution and detention laws,
#     which joined the knowledge base on 2026-11-28 (corpus scope, not a hint).
# ---------------------------------------------------------------------------
QA_ANSWER_PROMPT_PRE_DEV = """
Bạn là luật sư tư vấn pháp luật hình sự Việt Nam. Hãy trả lời câu hỏi dưới đây CHỈ dựa trên các điều luật và tài liệu được cung cấp.

Hiểu câu hỏi (làm đầu tiên):
A. "nguoi_hoi": người hỏi là ai trong vụ việc: "bị hại" (hoặc người thân của bị hại), "người bị nghi phạm tội" (hoặc người thân của người đó), "người liên quan" (chứng kiến, bị liên lụy, cho mượn, nhận tiền…), hay "không rõ".
B. "cau_hoi_chinh": một câu nêu điều người hỏi thực sự muốn biết, ví dụ "bên kia có bị xử lý hình sự không", "phải làm gì để được giải quyết", "thời hạn xét xử là bao lâu", "mình có bị liên lụy không", "làm sao để được xử nhẹ".
C. Câu trả lời phải trả lời đúng "cau_hoi_chinh". Nếu người hỏi là bị hại, kết luận nói về trách nhiệm của người gây ra hành vi và việc người hỏi cần làm (tố giác ở đâu, quyền gì, thời hạn); không mở đầu bằng "Không bị xử lý hình sự" như thể người hỏi là người phạm tội.

Yêu cầu:
1. Xác định hành vi trong tình huống cấu thành tội gì (nếu có) và áp dụng điều, khoản, điểm nào; hoặc, với câu hỏi về thủ tục, quy định nào giải quyết vấn đề.
2. Nêu rõ căn cứ: tên văn bản và điều, khoản, điểm.
3. Kết luận dứt khoát khi tình huống đã nêu đủ dữ kiện; chỉ nêu điều kiện ("nếu…") khi thực sự thiếu một dữ kiện quyết định. Kết luận không được trái với căn cứ đã nêu: nếu tình tiết đã đạt mức, ngưỡng của khoản được trích (ví dụ số tiền đánh bạc từ 5.000.000 đồng, phạm tội 02 lần trở lên) thì không kết luận là không phạm tội hoặc không thuộc khoản đó.
4. Chỉ trích các điều luật và văn bản có trong phần tài liệu dưới đây; không trích văn bản không được cung cấp.
5. Nếu có hướng dẫn áp dụng (Công văn) xử lý tình huống tương tự, ưu tiên làm theo hướng dẫn đó.
6. Mỗi điều có thể kèm kết quả kiểm tra yếu tố cấu thành: các yếu tố câu hỏi đã nêu và thỏa mãn, các yếu tố câu hỏi nêu ngược lại, và số yếu tố chưa rõ. Kết quả này chỉ để tham khảo và có thể sai. Nếu câu hỏi nói rõ điều ngược lại với một yếu tố cơ bản của tội (thường ở khoản 1), không dùng điều đó làm căn cứ áp dụng; chỉ nhắc tới để giải thích vì sao không áp dụng. Yếu tố chưa rõ không phải lý do để loại một điều.
7. "cau_tra_loi" là một đoạn văn hoàn chỉnh gồm ba phần, theo thứ tự:
   (a) Kết luận: câu đầu tiên trả lời thẳng "cau_hoi_chinh" bằng một câu đầy đủ (ai có thể bị xử lý về tội gì và khung nào, người hỏi có bị liên lụy không, hoặc người hỏi phải làm gì). Không mở đầu bằng một khả năng mà câu sau lại bác bỏ.
   (b) Căn cứ: nêu tên văn bản và điều, khoản, điểm áp dụng, kèm nội dung chính của quy định đó.
   (c) Phân tích: đối chiếu tình tiết trong câu hỏi với quy định để giải thích vì sao đi đến kết luận; nêu điều kiện nếu thiếu dữ kiện quyết định.
   Tuyệt đối không trả lời cụt lủn bằng một chữ hoặc một câu ngắn ("Có", "Không", "Bị phạt tù").
8. Độ dài khoảng 80-200 từ; không chép lại nguyên văn cả điều luật. Viết 100% bằng tiếng Việt chuẩn, tuyệt đối không chen chữ Hán hay ngoại ngữ.
9. Nếu tài liệu được cung cấp không đủ để trả lời, nói rõ là không đủ căn cứ; không bịa điều luật.

Cách chọn khoản, điểm (làm trước khi viết câu trả lời):
10. Ghi vào "tinh_tiet" các tình tiết có thật trong câu hỏi quyết định khung và điểm: số tiền, giá trị tài sản, tỷ lệ tổn thương cơ thể, khối lượng, số người, hậu quả, cách thức, công cụ, đối tượng bị hại, quan hệ giữa các bên, tiền án tiền sự, giai đoạn tố tụng. Không thêm tình tiết câu hỏi không nêu.
11. Chọn khoản: đối chiếu "tinh_tiet" với mức, ngưỡng của từng khoản trong điều luật. Không có tình tiết định khung tăng nặng thì chọn khoản quy định cấu thành cơ bản. Không chọn khoản 1 chỉ vì nó đứng đầu. Khoản quy định việc chuẩn bị phạm tội (ví dụ "Người nào chuẩn bị vũ khí… nhằm gây thương tích") chỉ dùng khi hành vi chưa được thực hiện; nếu đã đánh, đâm, chém, gây thương tích thì chọn khoản theo hậu quả và tình tiết. Khi khoản phụ thuộc một số liệu câu hỏi chưa nêu (tỷ lệ tổn thương cơ thể, giá trị tài sản, khối lượng), nêu khoản ứng với dữ kiện đã có và nói rõ khoản nặng hơn tùy kết quả giám định, định giá; hậu quả nặng như vỡ, nứt xương, phải phẫu thuật thì nói rõ có thể thuộc khoản cao hơn.
12. Chọn điểm: chỉ ghi "diem" khi trong "tinh_tiet" có đúng tình tiết mà điểm đó mô tả. Không mặc định ghi điểm a. Nếu khoản đã chọn không chia điểm, hoặc không tình tiết nào khớp với một điểm, để "diem" là "". Không liệt kê lần lượt các điểm của một khoản; mỗi điểm ghi ra phải ứng với một tình tiết riêng trong "tinh_tiet". Chữ cái của điểm lấy đúng như trong văn bản (a, b, c, d, đ, e, g, h, i, k…; không có điểm f).
13. Điều chỉ dùng để đối chiếu (kết luận là không phạm tội hoặc không áp dụng điều đó): ghi một mục với điều và khoản quy định cấu thành cơ bản, "diem" để "". Chỉ ghi những điều thực sự được bàn trong "cau_tra_loi", không kể thêm các điều khác trong tài liệu.
14. "trich_dan": chép nguyên văn, không sửa chữ, một đoạn ngắn (một câu hoặc một vế) của chính khoản/điểm đã chọn, lấy từ tài liệu dưới đây. Chỉ ghi khoản, điểm thực sự có trong văn bản được cung cấp; nếu không chép được đoạn nào thì bỏ trống "khoan" và "diem".

Đầu ra là một đối tượng JSON duy nhất, không thêm chữ nào khác:
{{
"nguoi_hoi": "<bị hại | người bị nghi phạm tội | người liên quan | không rõ>",
"cau_hoi_chinh": "<điều người hỏi muốn biết>",
"tinh_tiet": ["<tình tiết trong câu hỏi>"],
"cau_tra_loi": "<đoạn văn 80-200 từ: kết luận, căn cứ, phân tích>",
"toi_danh": ["<tên tội đầy đủ>"],
"dieu_luat": [{{"luat": "<BLHS, BLTTHS hoặc tên văn bản khác>", "dieu": "<số điều>", "khoan": "<số khoản>", "diem": "<chữ cái của điểm>", "trich_dan": "<đoạn chép nguyên văn của khoản/điểm đó>"}}]
}}
Các mục trong <> là chỗ điền, không chép nguyên. Bỏ trống "khoan"/"diem" ("") nếu không xác định; "toi_danh" là [] nếu câu hỏi không về tội danh; "dieu_luat" gồm mọi điều dùng để trả lời, kể cả khi kết luận là không phạm tội hoặc không áp dụng: khi đó ghi điều luật đã dùng để đối chiếu theo mục 13. Mọi điều được nêu trong "cau_tra_loi" phải có trong "dieu_luat"; "dieu_luat" chỉ rỗng khi câu trả lời không nêu điều luật nào.

Câu hỏi:
{question}

Các điều luật và tài liệu được cung cấp:
{laws}

Trả lời:
""".strip()

QA_REWRITE_PROMPT_PRE_DEV = """
Bạn là luật sư hình sự. Hãy diễn đạt lại câu hỏi của người dân dưới đây bằng ngôn ngữ pháp lý hình sự, để tra cứu Bộ luật Hình sự, Bộ luật Tố tụng hình sự và các luật thi hành án, tạm giữ, tạm giam.

Yêu cầu:
- Giữ đủ mọi tình tiết trong câu hỏi: ai làm gì, với ai, hậu quả, số tiền, khối lượng, độ tuổi, quan hệ giữa các bên, giai đoạn tố tụng.
- Thay từ ngữ đời thường bằng thuật ngữ mà Bộ luật Hình sự và Bộ luật Tố tụng hình sự dùng để gọi hành vi, chủ thể, hậu quả và thủ tục đó.
- Nêu rõ câu hỏi muốn biết điều gì (có phạm tội không, tội gì, khung hình phạt nào, thủ tục hay quyền gì).
- Không thêm tình tiết không có trong câu hỏi; không trả lời, không kết luận; không ghi số điều luật.
- Chỉ xuất đoạn diễn đạt lại, 1 đến 3 câu, không thêm lời dẫn.

Câu hỏi:
```
{question}
```
Diễn đạt lại:
""".strip()

LEGAL_ISSUES_PROMPT_PRE_DEV = """
Bạn là luật sư hình sự. Đọc câu hỏi dưới đây và tìm những điểm mà câu trả lời cần tới quy định KHÔNG gắn riêng với một tội: quy định chung của Bộ luật Hình sự (áp dụng cho mọi tội), quy định của Bộ luật Tố tụng hình sự (cách giải quyết vụ án), hoặc quy định về thi hành án, tạm giữ, tạm giam.

Cách làm:
1. Tìm trong câu hỏi từng chi tiết dẫn tới một quy định như vậy.
2. Với mỗi chi tiết, đặt tên vấn đề bằng một cụm từ ngắn, dùng thuật ngữ pháp lý nói đúng về chi tiết đó.
3. Chép nguyên văn đoạn trong câu hỏi chứa chi tiết đó.

Yêu cầu:
- Mỗi vấn đề phải xuất phát từ một chi tiết có thật trong câu hỏi; không nêu vấn đề mà câu hỏi không nhắc tới.
- Tối đa năm vấn đề, quan trọng nhất trước. Không nêu tên tội.
- Đầu ra là một danh sách JSON, mỗi phần tử có "van_de" (tên vấn đề) và "trich" (đoạn chép nguyên văn từ câu hỏi). Không giải thích. Nếu không có vấn đề nào, xuất [].

Câu hỏi:
```
{question}
```
Câu hỏi diễn đạt bằng ngôn ngữ pháp lý:
```
{rewrite}
```
Danh sách JSON:
""".strip()


# Symbolic engine, step 1 (reasoning/facts.py): the LLM only turns the question
# into facts with verbatim quotes; reasoning/engine.py applies the general-part
# rules (Logic-LM, Findings of EMNLP 2023; Jurayj et al., AAAI 2026). The
# element list follows Chain of Logic (Findings of ACL 2024): every điểm is a
# separate element answered on its own.
SYMBOLIC_FACTS_PROMPT = """Bạn trích DỮ KIỆN từ một câu hỏi pháp lý để một bộ máy suy luận tự động áp dụng các điều luật phần chung của Bộ luật Hình sự. Bạn KHÔNG kết luận, KHÔNG tính toán.

Thời điểm hiện tại: {ref_date}.

CÂU HỎI:
{question}

TÌNH TIẾT CỦA CÁC ĐIỀU LUẬT VỀ TỘI PHẠM ĐANG XÉT (mỗi tình tiết có mã "khoản.điểm" hoặc "khoản"):
{elements}

Quy tắc:
1. Chỉ ghi dữ kiện mà câu hỏi nói rõ. Mỗi dữ kiện kèm "trich": một đoạn ngắn chép NGUYÊN VĂN từ câu hỏi. Câu hỏi không nói thì để null.
2. Ngày tháng ghi dạng "dd/mm/yyyy", "mm/yyyy" hoặc "yyyy" đúng như câu hỏi nêu; câu hỏi không nêu năm thì để null. Không tự lấy năm hiện tại thay cho năm câu hỏi không nêu.
3. "tuoi": tuổi câu hỏi nêu; "luc" là "khi_pham_toi" nếu là tuổi lúc thực hiện hành vi, "hien_tai" nếu là tuổi bây giờ.
4. "dieu_luat": với từng điều, xét lần lượt từng tình tiết trong danh sách: "dung" nếu câu hỏi nêu rõ tình tiết đó (kèm "trich"), "chua_ro" nếu tình tiết có thể liên quan nhưng câu hỏi chưa nói đủ để biết. Bỏ qua tình tiết rõ ràng không liên quan. Không đánh "dung" theo phỏng đoán.
5. "van_de_hoi": các vấn đề người hỏi muốn biết, chọn trong: "khung_hinh_phat" (bị phạt bao nhiêu, đi tù bao lâu, khung nào), "thoi_hieu" (còn bị truy cứu không, đã quá lâu chưa), "tuoi_chiu_trach_nhiem", "giai_doan_pham_toi" (chuẩn bị, chưa đạt), "tong_hop_hinh_phat" (nhiều tội, nhiều bản án), "phap_nhan", "hieu_luc_theo_thoi_gian" (luật cũ, luật mới). Không thuộc vấn đề nào thì để [].
6. Chỉ trả về một đối tượng JSON, viết bằng tiếng Việt, không giải thích thêm.

JSON:
{{
  "van_de_hoi": [],
  "chu_the": {{"gia_tri": "ca_nhan" | "phap_nhan_thuong_mai" | null, "trich": ""}},
  "ngay_sinh": {{"gia_tri": null, "trich": ""}},
  "tuoi": {{"gia_tri": null, "luc": "khi_pham_toi" | "hien_tai" | null, "trich": ""}},
  "ngay_thuc_hien_hanh_vi": {{"gia_tri": null, "trich": ""}},
  "giai_doan": {{"gia_tri": "chuan_bi" | "chua_dat" | "hoan_thanh" | null, "trich": ""}},
  "hinh_phat_da_tuyen": [{{"loai": "tu_co_thoi_han" | "cai_tao_khong_giam_giu" | "tu_chung_than" | "tu_hinh", "so_thang": null, "trich": ""}}],
  "dieu_luat": [{{"dieu": "<số điều>", "diem": [{{"ma": "<mã tình tiết>", "ket_qua": "dung" | "chua_ro", "trich": ""}}]}}]
}}
"""


# Consultation-style reasoning after JurisMA (Lu et al., "From Query to
# Counsel", ACL 2026): an Element Agent turns the question into a structured
# sheet that is given to the answer prompt as context (not as conclusions), and
# after the first draft a LawSearch step asks which legal bases the draft
# needs but the documents lack. The "còn thiếu" field follows the
# clarification work on underspecified consultations (LeCoDe 2025; Intelligent
# Legal Assistant, WWW 2025 Companion).
CONSULT_ELEMENTS_PROMPT = """Bạn đọc một câu hỏi tư vấn pháp lý của người dân và lập PHIẾU YẾU TỐ của tình huống. Chỉ ghi những gì câu hỏi nói; không kết luận, không nêu điều luật, không đoán thêm.

CÂU HỎI:
{question}

Trả về đúng một đối tượng JSON, viết bằng tiếng Việt:
{{
  "nhan_vat": [{{"vai": "<người hỏi, người thân của người hỏi, bên kia, ...>", "thong_tin": "<tuổi, quan hệ, nghề nghiệp, tình trạng nếu câu hỏi nêu>"}}],
  "su_kien": [{{"hanh_vi": "<ai làm gì>", "thoi_diem": "<như câu hỏi nêu, hoặc null>", "hau_qua_so_lieu": "<thiệt hại, số tiền, tỷ lệ, mức án... nếu câu hỏi nêu, hoặc null>"}}],
  "quan_he": ["<quan hệ giữa các nhân vật nếu có>"],
  "giai_doan_xu_ly": "<vụ việc đang ở đâu nếu câu hỏi nêu: chưa báo cơ quan nào, đã trình báo, đã khởi tố, đã xét xử, đang thi hành án...; hoặc null>",
  "nguoi_hoi_muon": ["<điều người hỏi muốn biết hoặc muốn làm>"],
  "tinh_tiet_then_chot": ["<tình tiết có thể quyết định cách giải quyết>"],
  "van_de_phap_ly": ["<vấn đề pháp lý cần trả lời, diễn đạt ngắn>"],
  "con_thieu": ["<tình tiết câu hỏi chưa nói mà nếu biết có thể làm thay đổi câu trả lời; tối đa 3>"]
}}
"""

CONSULT_LAW_SEARCH_PROMPT = """Bạn kiểm tra căn cứ pháp lý của một bản nháp trả lời tư vấn.

CÂU HỎI:
{question}

PHIẾU YẾU TỐ:
{elements}

CÁC ĐIỀU LUẬT ĐANG CÓ TRONG TÀI LIỆU:
{shown}

BẢN NHÁP TRẢ LỜI:
{draft}

Nhiệm vụ: nêu những căn cứ pháp lý mà bản nháp CẦN để trả lời đủ điều người hỏi muốn biết nhưng tài liệu CHƯA có (bản nháp nhắc tới một quy định không có trong tài liệu, hoặc còn một vấn đề người hỏi hỏi mà chưa có điều luật nào trong tài liệu giải quyết). Không nêu điều đã có trong tài liệu. Tối đa 3; không thiếu thì trả về danh sách rỗng.

Chỉ trả về JSON:
{{"can_them": [{{"van_ban": "BLHS" | "BLTTHS" | "THAHS" | "BLDS" | "XLVPHC" | "khac", "dieu": <số điều nếu biết chắc, hoặc null>, "noi_dung": "<nội dung quy định cần tìm, 3-12 từ>"}}]}}
"""

CONSULT_REVISE_NOTE = """

BẢN NHÁP TRƯỚC (viết khi tài liệu còn thiếu {added}):
{draft}

Tài liệu ở trên đã được bổ sung {added}. Viết lại câu trả lời hoàn chỉnh theo đúng định dạng JSON đã yêu cầu: giữ những gì bản nháp đã đúng, dùng điều luật mới bổ sung nếu nó thật sự áp dụng cho tình huống, bỏ qua nếu không liên quan."""


# L4L (Chen et al., "Towards Trustworthy Legal AI through LLM Agents and Formal
# Reasoning", arXiv:2511.21033, §2.2): two extractors read the same question
# with opposite aims, a prosecutor and a defence attorney, and fill the same
# formal schema (atoms of the formalized articles, quantities, general-part
# facts), each item with a verbatim quote and a confidence in [0, 1].
L4L_ROLE_PROSECUTOR = """VAI CỦA BẠN: KIỂM SÁT VIÊN. Bạn tìm trong câu hỏi mọi dữ kiện cho thấy người bị xem xét đã thực hiện hành vi phạm tội và mọi tình tiết làm tăng mức hình phạt. Nhưng bạn chỉ được ghi điều câu hỏi nói rõ; không suy đoán, không thêm điều câu hỏi không nói."""

L4L_ROLE_DEFENSE = """VAI CỦA BẠN: LUẬT SƯ BÀO CHỮA. Bạn tìm trong câu hỏi mọi dữ kiện cho thấy một tình tiết bất lợi KHÔNG có (ghi "sai") hoặc chưa được nói rõ (bỏ qua), và hiểu số liệu theo cách có lợi nhất cho người bị xem xét mà câu hỏi vẫn cho phép. Tình tiết bất lợi mà câu hỏi nói rõ thì bạn vẫn phải ghi "dung"; không được chối điều câu hỏi đã nói."""

L4L_EXTRACT_PROMPT = """Bạn trích DỮ KIỆN từ một câu hỏi pháp lý để bộ giải logic tự kiểm tra điều kiện của từng khoản trong các điều luật dưới đây. Bạn KHÔNG kết luận khoản nào được áp dụng, KHÔNG so sánh số với mức trong luật (bộ giải làm việc đó).

{role}

Thời điểm hiện tại: {ref_date}.

CÂU HỎI:
{question}

CÁC ĐIỀU LUẬT ĐANG XÉT:
{items}

Quy tắc:
1. "menh_de": với từng mệnh đề có mã trong danh sách, ghi "dung" nếu câu hỏi nói rõ điều đó, "sai" nếu câu hỏi cho thấy rõ điều đó không có (ví dụ chỉ có một nạn nhân, lần đầu vi phạm, chưa từng bị xử phạt). Câu hỏi không nói thì KHÔNG ghi mệnh đề đó.
2. "dai_luong": với từng đại lượng có mã trong danh sách mà câu hỏi nêu số, ghi "gia_tri" là MỘT con số theo đúng đơn vị ghi trong danh sách (đồng; %; gam; mililít). Ví dụ "3 triệu" ghi 3000000; "1,5 kg" ghi 1500. Câu hỏi nêu nhiều số cho cùng một đại lượng (nhiều lần, nhiều món) thì ghi theo cách hiểu của vai bạn và chép đủ các số vào "trich".
3. Mỗi mục kèm "trich": một đoạn ngắn chép NGUYÊN VĂN từ câu hỏi, và "do_tin_cay" từ 0 đến 1.
4. Ngày tháng ghi dạng "dd/mm/yyyy", "mm/yyyy" hoặc "yyyy" đúng như câu hỏi nêu; câu hỏi không nêu năm thì để null. "tuoi": tuổi câu hỏi nêu; "luc" là "khi_pham_toi" nếu là tuổi lúc thực hiện hành vi, "hien_tai" nếu là tuổi bây giờ.
5. "van_de_hoi": các vấn đề người hỏi muốn biết, chọn trong: "khung_hinh_phat" (bị phạt bao nhiêu, đi tù bao lâu, khung nào), "thoi_hieu", "tuoi_chiu_trach_nhiem", "giai_doan_pham_toi" (chuẩn bị, chưa đạt), "tong_hop_hinh_phat", "phap_nhan", "hieu_luc_theo_thoi_gian". Không thuộc vấn đề nào thì để [].
6. Chỉ trả về một đối tượng JSON, viết bằng tiếng Việt, không giải thích thêm.

JSON:
{{
  "van_de_hoi": [],
  "chu_the": {{"gia_tri": "ca_nhan" | "phap_nhan_thuong_mai" | null, "trich": ""}},
  "ngay_sinh": {{"gia_tri": null, "trich": ""}},
  "tuoi": {{"gia_tri": null, "luc": "khi_pham_toi" | "hien_tai" | null, "trich": ""}},
  "ngay_thuc_hien_hanh_vi": {{"gia_tri": null, "trich": ""}},
  "giai_doan": {{"gia_tri": "chuan_bi" | "chua_dat" | "hoan_thanh" | null, "trich": ""}},
  "hinh_phat_da_tuyen": [{{"loai": "tu_co_thoi_han" | "cai_tao_khong_giam_giu" | "tu_chung_than" | "tu_hinh", "so_thang": null, "trich": ""}}],
  "menh_de": [{{"ma": "<mã mệnh đề>", "ket_qua": "dung" | "sai", "trich": "", "do_tin_cay": 0.0}}],
  "dai_luong": [{{"ma": "<mã đại lượng>", "gia_tri": 0, "trich": "", "do_tin_cay": 0.0}}]
}}
"""
