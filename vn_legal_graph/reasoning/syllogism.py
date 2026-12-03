"""Structured IRAC + 4-element + Counter-Hypothesis Legal Reasoner.

Inspired by:
- Syllogistic Reasoning for Legal Judgment Analysis (Deng et al., EMNLP 2023)
- LegalBench IRAC taxonomy (Guha et al., NeurIPS 2023)
- Legal Syllogism Prompting / LoT (Jiang & Yang, ICAIL 2023)
- AgentsCourt counter-hypothesis debate (He et al., EMNLP 2024 Findings)

Extends the battle-tested ``QA_ANSWER_PROMPT`` (preserving its exact ``luat`` /
``dieu`` / ``khoan`` / ``diem`` / ``trich_dan`` schema and all citation rules)
with:
1. A deterministic ``KIỂM CHỨNG SỐ LIỆU & QUY TẮC PHÁP LÝ BẮT BUỘC`` block
   from ``symbolic.py``.
2. A bounded Vietnamese ``suy_luan_irac`` JSON object (Issue, 4 crime elements,
   Counter-Hypothesis check) placed before ``cau_tra_loi`` so models reason
   step-by-step without unbounded thinking-token overflow.
"""
from __future__ import annotations

from ..prompts.vi import QA_ANSWER_PROMPT

_IRAC_EXTRA_RULES = """
16. Suy luận pháp lý có cấu trúc (IRAC + 4 yếu tố + Giả thuyết đối lập — điền vào "suy_luan_irac" TRƯỚC khi viết "cau_tra_loi"):
   - TUÂN THỦ TUYỆT ĐỐI mục "KIỂM CHỨNG SỐ LIỆU & QUY TẮC PHÁP LÝ BẮT BUỘC" (nếu có); không tự đảo ngược phép tính biên (ví dụ 5/15 tháng = đúng 1/3 là ĐÃ ĐẠT), không gán sai thẩm quyền truy tố cho Công an (Viện kiểm sát mới truy tố), không sai phạm vi Điều 155 BLTTHS.
   - "yeu_to_cau_thanh": tách rõ 4 yếu tố (chủ thể/độ tuổi; hành vi khách quan; lỗi cố ý hay vô ý; hậu quả/ngưỡng định lượng) đối chiếu đúng với nguyên văn điều luật trong tài liệu.
   - "gia_thuyet_doi_lap": xét ngắn gọn 1 hướng đối lập dễ nhầm (ví dụ: dân sự vs hình sự; cố ý Đ134 vs vô ý Đ138; đánh bạc Đ321 vs tổ chức đánh bạc Đ322; cướp giật Đ171 không dùng vũ lực vs cướp Đ168; giấy tờ giả Đ341 vs giấy tờ thật Đ342; hoặc khoản 1 thuộc Đ155 BLTTHS vs khoản 2 không thuộc) và nêu rõ lý do chọn/loại trước khi kết luận.
"""

_IRAC_JSON_INJECT = (
    '"kiem_tra_so_lieu": "<1-2 câu ngắn tự kiểm tra trước khi kết luận: tính tuổi theo thời điểm hiện tại, cộng/nhân giá trị thực tế bị chiếm đoạt, đối chiếu chính xác ngưỡng %/tiền/khối lượng và độ tuổi chủ thể ghi trong văn bản luật>",\n'
    '"suy_luan_irac": {\n'
    '  "van_de": "<1 câu: vấn đề pháp lý cốt lõi và vai trò của người hỏi>",\n'
    '  "yeu_to_cau_thanh": "<chủ thể/độ tuổi; hành vi khách quan; lỗi cố ý hay vô ý; hậu quả/ngưỡng định lượng>",\n'
    '  "gia_thuyet_doi_lap": "<xét ngắn 1 hướng thay thế dễ nhầm và nêu rõ lý do chọn/loại>"\n'
    '},'
)

_OLD_JSON_ANCHOR = '"kiem_tra_so_lieu": "<1-2 câu ngắn tự kiểm tra trước khi kết luận: tính tuổi theo thời điểm hiện tại, cộng/nhân giá trị thực tế bị chiếm đoạt, đối chiếu chính xác ngưỡng %/tiền/khối lượng và độ tuổi chủ thể ghi trong văn bản luật>",'


def build_irac_prompt(
    question: str,
    laws_text: str,
    date_note: str = "",
    symbolic_text: str = "",
) -> str:
    """Build the structured IRAC Legal Syllogism prompt on top of QA_ANSWER_PROMPT."""
    base = QA_ANSWER_PROMPT.format(question=question, laws=laws_text)
    if _OLD_JSON_ANCHOR in base:
        base = base.replace(_OLD_JSON_ANCHOR, _IRAC_JSON_INJECT, 1)
    anchor_rules = "\nĐầu ra là một đối tượng JSON duy nhất"
    if anchor_rules in base:
        base = base.replace(anchor_rules, "\n" + _IRAC_EXTRA_RULES.strip() + "\n" + anchor_rules, 1)

    header_parts = []
    if date_note:
        header_parts.append(date_note)
    if symbolic_text and symbolic_text.strip():
        header_parts.append(symbolic_text.strip())
    if header_parts:
        return "\n\n".join(header_parts) + "\n\n" + base
    return base
