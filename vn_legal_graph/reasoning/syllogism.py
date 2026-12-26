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

import re

from ..prompts.vi import QA_ANSWER_PROMPT

# Without the 106-question development hints (qa.pipeline DEFAULTS["dev_rules"]
# False): the same IRAC + 4-element + counter-hypothesis method, but no example
# pairs (Đ321/322, Đ171/168, Đ341/342, Đ134/138, Điều 155 BLTTHS, the 1/3 rule),
# which were taken from errors on those questions. The 4 elements are the
# textbook ones (khách thể, mặt khách quan, chủ thể, mặt chủ quan).
_IRAC_EXTRA_RULES_GENERIC = """
{n}. Suy luận pháp lý có cấu trúc (IRAC + 4 yếu tố + Giả thuyết đối lập — điền vào "suy_luan_irac" TRƯỚC khi viết "cau_tra_loi"):
   - "yeu_to_cau_thanh": tách rõ 4 yếu tố cấu thành (khách thể; mặt khách quan: hành vi, hậu quả, mức định lượng; chủ thể: năng lực và độ tuổi chịu trách nhiệm hình sự; mặt chủ quan: lỗi) và đối chiếu đúng với nguyên văn điều luật trong tài liệu.
   - "gia_thuyet_doi_lap": xét ngắn gọn một hướng giải quyết khác có thể áp dụng cho tình huống và nêu rõ lý do chọn hoặc loại trước khi kết luận.
"""

_IRAC_JSON_GENERIC = (
    '"suy_luan_irac": {\n'
    '  "van_de": "<1 câu: vấn đề pháp lý cốt lõi và vai trò của người hỏi>",\n'
    '  "yeu_to_cau_thanh": "<khách thể; mặt khách quan; chủ thể; mặt chủ quan>",\n'
    '  "gia_thuyet_doi_lap": "<xét ngắn 1 hướng thay thế và lý do chọn/loại>"\n'
    '},\n'
)
_CAU_TRA_LOI_ANCHOR = '"cau_tra_loi": "<đoạn văn 80-200 từ: kết luận, căn cứ, phân tích>"'

_IRAC_EXTRA_RULES = """
16. Suy luận pháp lý có cấu trúc (IRAC + 4 yếu tố + Giả thuyết đối lập — điền vào "suy_luan_irac" TRƯỚC khi viết "cau_tra_loi"):
   - TUÂN THỦ TUYỆT ĐỐI mục "KIỂM CHỨNG SỐ LIỆU & QUY TẮC PHÁP LÝ BẮT BUỘC" (nếu có); không tự đảo ngược phép tính biên (ví dụ khi thời gian đã chấp hành đạt từ 1/3 mức án trở lên là ĐÃ ĐẠT), không gán sai thẩm quyền truy tố cho Công an (Viện kiểm sát mới truy tố), không sai phạm vi Điều 155 BLTTHS.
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

# One note per provided article before the answer, after Chain-of-Note (Yu et al.,
# EMNLP 2024): without it the answers cited about two articles whether 5 or 12
# were provided. The roles are general; no crime or article is named.
NOTE_ROLES = ("áp dụng", "liên quan", "không")
_NOTES_RULE = """
{n}. Xét từng điều (điền vào "xet_tung_dieu" TRƯỚC khi suy luận): ghi một mục cho MỖI điều trong tài liệu, đúng thứ tự, không bỏ điều nào. "vai_tro" là:
   - "áp dụng": điều là căn cứ của câu trả lời (tội danh, khung hình phạt, điều kiện, thủ tục, quy định chung quyết định kết luận);
   - "liên quan": điều giúp trả lời đầy đủ hơn (tội khác có thể đặt ra tùy tình tiết chưa rõ, tình tiết ảnh hưởng mức hình phạt, trách nhiệm của người khác trong vụ việc);
   - "không": điều không giúp trả lời câu hỏi này.
   Mọi điều ghi "áp dụng" phải được nêu trong "cau_tra_loi" và có trong "dieu_luat". Điều ghi "liên quan" thì nêu ngắn gọn khi người hỏi cần biết, và nếu đã nêu cũng phải có trong "dieu_luat". Không ghi "áp dụng" chỉ vì điều đó có trong tài liệu.
"""
_NOTES_JSON = (
    '"xet_tung_dieu": [{"dieu": "<tên điều trong ngoặc vuông của tài liệu>", "vai_tro": "<áp dụng | liên quan | không>", '
    '"ly_do": "<tối đa 15 từ>"}],\n'
)

_OLD_JSON_ANCHOR = '"kiem_tra_so_lieu": "<1-2 câu ngắn tự kiểm tra trước khi kết luận: tính tuổi theo thời điểm hiện tại, cộng/nhân giá trị thực tế bị chiếm đoạt, đối chiếu chính xác ngưỡng %/tiền/khối lượng và độ tuổi chủ thể ghi trong văn bản luật>",'


_MULTI_ACTOR_IRAC_RULES = """
17. QUY TẮC BẮT BUỘC CHO TÌNH HUỐNG ĐA CHỦ THỂ (nhiều bị can/người liên quan như A, B, C, D...):
   - TÁCH RIÊNG hoàn toàn trách nhiệm hình sự của TỪNG CHỦ THỂ (ví dụ trình bày rõ từng mục cho A, B, C, D); TUYỆT ĐỐI KHÔNG mặc nhiên gộp tất cả vào cùng một tội danh khi ý chí chủ quan hoặc hành vi thực tế khác nhau.
   - ĐỐI CHIẾU CHÍNH XÁC hành vi của đúng người (không nhầm hành vi người này sang người khác, ví dụ phân biệt rõ ai là người đánh, ai là người trực tiếp thực hiện hành vi gây chết người, ai chỉ đạo khi tin nạn nhân đã chết, ai thực hiện hành vi tống tiền/đòi tiền độc lập).
   - XÉT RÕ 4 TRỤ CỘT ĐỊNH TỘI CHO TỪNG CHỦ THỂ:
     (i) Ý thức chủ quan / lỗi tại thời điểm hành động (cố ý trực tiếp, cố ý gián tiếp, vô ý, hay sai lầm sự kiện — ví dụ tưởng nạn nhân đã chết);
     (ii) Quan hệ nhân quả giữa hành vi của RIÊNG chủ thể đó với hậu quả xảy ra;
     (iii) Ranh giới đồng phạm và HÀNH VI VƯỢT QUÁ CỦA NGƯỜI THỰC HÀNH (khoản 4 Điều 17 BLHS — người đồng phạm không phải chịu trách nhiệm về hành vi vượt quá của người thực hành nếu không có ý chí chung);
     (iv) Giai đoạn phạm tội (phạm tội chưa đạt theo Điều 15 BLHS) và các phương án dự phòng khi đề bài CHƯA nêu rõ ý thức chủ quan (ví dụ phân nhánh rõ giữa Giết người/Giết người chưa đạt với Cố ý gây thương tích, hoặc giữa Giết người lỗi cố ý gián tiếp với Không cứu giúp người đang ở trong tình trạng nguy hiểm đến tính mạng).
   - CHỐNG GÁN SAI CƯỠNG ÉP: Tuyệt đối KHÔNG gán một hành vi sang tội danh sai bản chất chỉ vì trùng một từ đơn lẻ (ví dụ đe dọa báo công an để đòi tiền là xâm phạm quyền sở hữu — Cưỡng đoạt tài sản, TUYỆT ĐỐI KHÔNG phải Đe dọa giết người). Nếu một điều luật phù hợp chưa có trong tài liệu cung cấp, nêu rõ bản chất pháp lý chính xác thay vì gán cưỡng ép vào điều sai.
   - TRẢ LỜI ĐẦY ĐỦ CÁC CÂU HỎI PHỤ: Nếu đề bài có danh sách câu hỏi đánh số (1., 2., 3., ...), BẮT BUỘC trả lời ĐỦ và ĐÁNH SỐ TƯƠNG ỨNG từng mục (1., 2., 3., ...) trong "cau_tra_loi", không bỏ sót câu nào (mỗi mục súc tích 2–4 câu chặt chẽ).
   - ĐỘ DÀI LINH HOẠT: Với tình huống đa chủ thể này, "cau_tra_loi" khoảng **350–650 từ** — vừa đủ tách rạch ròi từng chủ thể và trả lời đủ mọi câu hỏi phụ, vừa gọn gàng để JSON kết thúc hoàn chỉnh không bị cắt cụt.
"""


def build_irac_prompt(
    question: str,
    laws_text: str,
    date_note: str = "",
    symbolic_text: str = "",
    actor_summary: str = "",
    *,
    base_template: str = QA_ANSWER_PROMPT,
    dev_rules: bool = True,
    article_notes: bool = False,
) -> str:
    """Build the structured IRAC Legal Syllogism prompt on top of base_template
    (QA_ANSWER_PROMPT, or QA_ANSWER_PROMPT_PRE_DEV when dev_rules is False).
    article_notes: one note per provided article first, and a longer answer
    (not with dev_rules)."""
    base = base_template.format(question=question, laws=laws_text)
    if dev_rules and _OLD_JSON_ANCHOR in base:
        base = base.replace(_OLD_JSON_ANCHOR, _IRAC_JSON_INJECT, 1)
    elif not dev_rules and _CAU_TRA_LOI_ANCHOR in base:
        base = base.replace(_CAU_TRA_LOI_ANCHOR, _IRAC_JSON_GENERIC + _CAU_TRA_LOI_ANCHOR, 1)
    anchor_rules = "\nĐầu ra là một đối tượng JSON duy nhất"
    if dev_rules:
        extra = _IRAC_EXTRA_RULES.strip()
    else:
        # Number after the template's last rule (14 in QA_ANSWER_PROMPT_PRE_DEV).
        last = max((int(x) for x in re.findall(r"^(\d{1,2})\. ", base, re.M)), default=14)
        extra = _IRAC_EXTRA_RULES_GENERIC.format(n=last + 1).strip()
        if article_notes and _IRAC_JSON_GENERIC in base:
            base = base.replace(_IRAC_JSON_GENERIC, _NOTES_JSON + _IRAC_JSON_GENERIC, 1)
            extra += "\n" + _NOTES_RULE.format(n=last + 2).strip()
            base = base.replace("80-200 từ", "120-300 từ")
    if actor_summary and actor_summary.strip():
        extra = extra + "\n" + _MULTI_ACTOR_IRAC_RULES.strip()
        # Replace the short single-actor length constraint so rule 8 and rule 17 do not conflict.
        base = base.replace(
            "8. Độ dài khoảng 80-200 từ; không chép lại nguyên văn cả điều luật.",
            "8. Độ dài khoảng 350-650 từ (súc tích, trình bày tách rõ từng chủ thể A, B, C, D... và đánh số đủ các câu hỏi phụ nếu có, kèm giả thiết về lỗi/quan hệ nhân quả); không chép lại nguyên văn cả điều luật.",
            1,
        )
        base = base.replace(
            '"cau_tra_loi": "<đoạn văn 80-200 từ: kết luận, căn cứ, phân tích>"',
            '"cau_tra_loi": "<phân tích súc tích 350-650 từ, tách rõ từng chủ thể và đánh số trả lời đủ mọi câu hỏi phụ>"',
            1,
        )
    if anchor_rules in base:
        base = base.replace(anchor_rules, "\n" + extra + "\n" + anchor_rules, 1)

    header_parts = []
    if date_note:
        header_parts.append(date_note)
    if symbolic_text and symbolic_text.strip():
        header_parts.append(symbolic_text.strip())
    if actor_summary and actor_summary.strip():
        header_parts.append(actor_summary.strip())
    if header_parts:
        return "\n\n".join(header_parts) + "\n\n" + base
    return base
