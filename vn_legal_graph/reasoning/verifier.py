"""Two-Tier Legal Verifier:
- Tier 1: Deterministic Legal Rule & Citation Guard ($0 cost, runs on 100% of answers).
- Tier 2: Conditional Factored Chain-of-Verification (CoVe, Dhuliawala et al., ACL 2024 Findings),
  answering verification questions *independently* against raw statutes without seeing the draft
  answer to eliminate confirmation bias.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Callable, Dict, List, Optional, Tuple

from ..graph.legal_links import CONFUSABLE_PAIRS
from ..qa.citations import answer_issues as citation_answer_issues
from ..qa.citations import citation_label, label_key
from .symbolic import BLTTHS_155_K1_CRIMES

Generate = Callable[..., str]

_DEATH_RE = re.compile(r"chết|tử\s+vong|tử\s+thi|mất\s+mạng|thiệt\s+mạng|qua\s+đời|tử\s+nạn", re.I)
_AUTOPSY_RE = re.compile(r"khám\s+nghiệm\s+tử\s+thi", re.I)
_CA_PROSECUTE_RE = re.compile(
    r"(?:công\s+an|cơ\s+quan\s+điều\s+tra)[^\.!\n]{0,55}(?:ra\s+quyết\s+định\s+truy\s+tố|quyết\s+định\s+truy\s+tố|lập\s+cáo\s+trạng)",
    re.I,
)
_DISMISS_BY_WITHDRAW_RE = re.compile(
    r"(?:rút\s+đơn|xin\s+không\s+khởi\s+tố|bãi\s+nại)[^\.!\n]{0,75}(?:có\s+thể\s+quyết\s+định\s+không\s+khởi\s+tố|đình\s+chỉ\s+vụ\s+án|miễn\s+trách\s+nhiệm)",
    re.I,
)
_REQ_PROSECUTE_NON155_RE = re.compile(
    r"(?:chỉ\s+(?:được\s+)?khởi\s+tố\s+(?:khi|theo)\s+(?:có\s+)?yêu\s+cầu\s+(?:của\s+)?bị\s+hại"
    r"|thuộc\s+(?:diện|nhóm|loại)\s+tội\s+khởi\s+tố\s+theo\s+yêu\s+cầu\s+(?:của\s+)?bị\s+hại)",
    re.I,
)
_NEGATED_REQ_155_RE = re.compile(
    r"không\s+(?:thuộc\s+(?:diện|nhóm|loại|trường\s+hợp)\s+[^\.!\n]{0,30}yêu\s+cầu\s+(?:của\s+)?bị\s+hại|phải\s+tội\s+khởi\s+tố\s+theo\s+yêu\s+cầu)",
    re.I,
)
_NEGATED_DISMISS_RE = re.compile(
    r"không\s+(?:tự\s+động\s+)?(?:làm\s+)?(?:chấm\s+dứt|đình\s+chỉ|miễn)|vẫn\s+(?:bị\s+)?(?:xử\s+lý|truy\s+cứu|tiếp\s+tục)",
    re.I,
)
_CITE_BLHS_NUM_RE = re.compile(r"(?:BLHS|Bộ luật Hình sự)[^\d]{0,12}Điều\s+(\d{1,3})", re.I)
_ROBBERY_FORCE_RE = re.compile(
    r"cướp\s+giật[^\.!\n]{0,70}dùng\s+vũ\s+lực|dùng\s+vũ\s+lực[^\.!\n]{0,45}cướp\s+giật",
    re.I,
)
_RAPE_K1_NO_WITHDRAW_RE = re.compile(
    r"hiếp\s+dâm[^\.!\n]{0,60}(?:không\s+thể\s+đình\s+chỉ|tội\s+công\s+kích)",
    re.I,
)
_NOT_REACHED_THIRD_RE = re.compile(
    r"chưa\s+(?:đủ|đạt)\s+(?:điều\s+kiện|ngưỡng|1/3|một\s+phần\s+ba)",
    re.I,
)
_PRISON_PENALTY_RE = re.compile(r"phạt\s+tù|chung\s+thân|tử\s+hình|\d+\s*(?:-|đến)\s*\d+\s*năm\s*tù", re.I)


COVE_PLAN_PROMPT = """Bạn là luật sư phản biện (Verification Planner). Hãy kiểm tra câu trả lời nháp dưới đây đối chiếu với câu hỏi và danh sách điều luật đã truy xuất để lập 2–4 câu hỏi kiểm chứng ĐỘC LẬP nhằm phát hiện lỗi sai pháp lý (nhầm tội danh, nhầm cấu thành, nhầm vai trò/hành vi giữa các chủ thể, quy chụp đồng phạm bỏ qua hành vi vượt quá khoản 4 Điều 17 BLHS hoặc lỗi/sai lầm sự kiện, nhầm thẩm quyền, sai ngưỡng số liệu, sai Điều 155 BLTTHS, sai độ tuổi).
Tuyệt đối không tự bịa số điều luật không tồn tại trong BLHS Việt Nam; ưu tiên đối chiếu theo các điều luật đã truy xuất dưới đây.
{actor_section}
Các điều luật đã truy xuất:
{law_labels}

Câu hỏi người dùng:
{question}

Câu trả lời nháp:
{draft}

Các cảnh báo sơ bộ (nếu có):
{hints}

Chỉ trả lời đúng 1 JSON:
{{"cau_hoi_kiem_chung": ["câu hỏi 1 (ngắn, cụ thể)", "câu hỏi 2"]}}"""


COVE_ANSWER_INDEPENDENT_PROMPT = """Bạn là chuyên gia đối chiếu văn bản luật ĐỘC LẬP. Chỉ căn cứ vào NGUYÊN VĂN điều luật và mục KIỂM CHỨNG SỐ LIỆU bên dưới để trả lời ngắn gọn, chính xác từng câu hỏi kiểm chứng (KHÔNG đoán ngoài văn bản). Nếu nguyên văn điều luật trong tài liệu không khớp bản chất hành vi của một chủ thể, hãy nêu rõ không thỏa mãn điều đó và chỉ rõ điều luật cần tra cứu thêm nếu biết.

{symbolic_block}

Nguyên văn điều luật:
{laws}

Các câu hỏi kiểm chứng:
{questions}

Chỉ trả lời đúng 1 JSON:
{{"ket_qua": [{{"cau_hoi": "...", "tra_loi_doc_lap": "..."}}]}}"""


COVE_JUDGE_PROMPT = """So sánh CÂU TRẢ LỜI NHÁP với KẾT QUẢ KIỂM CHỨNG ĐỘC LẬP bên dưới.
Chỉ đánh dấu có mâu thuẫn ("co_mau_thuan": true) khi câu trả lời nháp thực sự SAI luật, SAI số liệu, NHẦM tội danh, NHẦM hành vi/vai trò giữa các chủ thể, quy chụp đồng phạm trái khoản 4 Điều 17 BLHS, hoặc NHẦM thẩm quyền so với kết quả độc lập.

Câu trả lời nháp:
{draft}

Kết quả kiểm chứng độc lập:
{verified}

Chỉ trả lời đúng 1 JSON:
{{"co_mau_thuan": true/false, "loi_can_sua": ["<mô tả ngắn lỗi cụ thể cần sửa>", ...], "dieu_con_thieu": ["<ví dụ BLHS:170 nếu phát hiện thiếu điều luật trong tài liệu, hoặc []>"]}}"""


# Without the 106-question development hints (qa.pipeline DEFAULTS["dev_rules"]
# False). The error types listed in COVE_PLAN_PROMPT / COVE_JUDGE_PROMPT
# (thẩm quyền truy tố, Điều 155 BLTTHS, độ tuổi, khoản 4 Điều 17...) were the
# errors seen on those questions; these versions name only generic ones.
COVE_PLAN_PROMPT_GENERIC = """Bạn là luật sư phản biện (Verification Planner). Hãy kiểm tra câu trả lời nháp dưới đây đối chiếu với câu hỏi và danh sách điều luật đã truy xuất để lập 2–4 câu hỏi kiểm chứng ĐỘC LẬP nhằm phát hiện lỗi sai pháp lý (nhầm tội danh, nhầm yếu tố cấu thành, sai số liệu, nhầm thủ tục).
Tuyệt đối không tự bịa số điều luật; chỉ đối chiếu theo các điều luật đã truy xuất dưới đây.
{actor_section}
Các điều luật đã truy xuất:
{law_labels}

Câu hỏi người dùng:
{question}

Câu trả lời nháp:
{draft}

Các cảnh báo sơ bộ (nếu có):
{hints}

Chỉ trả lời đúng 1 JSON:
{{"cau_hoi_kiem_chung": ["câu hỏi 1 (ngắn, cụ thể)", "câu hỏi 2"]}}"""

COVE_ANSWER_INDEPENDENT_PROMPT_GENERIC = """Bạn là chuyên gia đối chiếu văn bản luật ĐỘC LẬP. Chỉ căn cứ vào NGUYÊN VĂN điều luật bên dưới để trả lời ngắn gọn, chính xác từng câu hỏi kiểm chứng (KHÔNG đoán ngoài văn bản). Nếu nguyên văn điều luật trong tài liệu không khớp bản chất hành vi của một chủ thể, hãy nêu rõ không thỏa mãn điều đó và chỉ rõ điều luật cần tra cứu thêm nếu biết.

Nguyên văn điều luật:
{laws}

Các câu hỏi kiểm chứng:
{questions}

Chỉ trả lời đúng 1 JSON:
{{"ket_qua": [{{"cau_hoi": "...", "tra_loi_doc_lap": "..."}}]}}"""

COVE_JUDGE_PROMPT_GENERIC = """So sánh CÂU TRẢ LỜI NHÁP với KẾT QUẢ KIỂM CHỨNG ĐỘC LẬP bên dưới.
Chỉ đánh dấu có mâu thuẫn ("co_mau_thuan": true) khi câu trả lời nháp thực sự SAI luật, SAI số liệu, NHẦM tội danh hoặc NHẦM thủ tục so với kết quả độc lập, và kết quả độc lập dựa trên nguyên văn điều luật được cung cấp.

Câu trả lời nháp:
{draft}

Kết quả kiểm chứng độc lập:
{verified}

Chỉ trả lời đúng 1 JSON:
{{"co_mau_thuan": true/false, "loi_can_sua": ["<mô tả ngắn lỗi cụ thể cần sửa>", ...], "dieu_con_thieu": ["<ví dụ BLHS:170 nếu phát hiện thiếu điều luật trong tài liệu, hoặc []>"]}}"""


def _cited_blhs_articles(answer: Dict) -> List[int]:
    arts: List[int] = []
    for item in answer.get("dieu_luat") or []:
        if not isinstance(item, dict):
            continue
        vb = str(item.get("luat") or item.get("van_ban") or "").upper()
        if "BLHS" in vb or ("HÌNH SỰ" in vb and "TỐ TỤNG" not in vb and "THI HÀNH" not in vb):
            try:
                num = int(re.sub(r"[^0-9]", "", str(item.get("dieu", ""))))
                if num not in arts:
                    arts.append(num)
            except ValueError:
                pass
    return arts


_ARTICLE_TITLE_RE = re.compile(r"^Điều\s+(\d+[a-zđ]?)\.\s*(.+)$")


def _norm_words(text: str) -> str:
    return " ".join(re.findall(r"[0-9a-zà-ỹđ]+", unicodedata.normalize("NFC", str(text or "").lower())))


def crime_name_issues(question: str, answer: Optional[Dict], shown_laws: Dict[str, str]) -> List[str]:
    """General check, no article encoded: the question names a crime by the
    exact title of a BLHS article that was shown ("tội đánh bạc" = Điều 321),
    the answer does not cite that article but cites another crime article
    sharing words with that title (Điều 322 "Tội tổ chức đánh bạc hoặc gá
    bạc"). Then the answer must say why, or cite the named one. On the 353
    stored answers it flagged 4, all real (audit §13), and no false alarm."""
    if not answer:
        return []
    titles: Dict[str, str] = {}
    for label, text in shown_laws.items():
        if not re.match(r"^(?:BLHS|Bộ luật Hình sự)\s+Điều", label):
            continue
        m = _ARTICLE_TITLE_RE.match(str(text or "").strip().split("\n", 1)[0])
        if m and _norm_words(m.group(2)).startswith("tội "):
            titles[m.group(1).lower()] = m.group(2).strip().rstrip(".")
    if not titles:
        return []
    q = _norm_words(question)
    cited = {str(a) for a in _cited_blhs_articles(answer)}
    issues = []
    for art, title in titles.items():
        t = _norm_words(title)
        if art in cited or not re.search(rf"\b{re.escape(t)}\b", q):
            continue
        words = set(t.split()[1:])
        others = sorted(a for a in cited if a in titles and _norm_words(titles[a]) != t
                        and words & set(_norm_words(titles[a]).split()[1:]))
        if others:
            issues.append(
                f"Câu hỏi nêu đúng tên '{title}' (Điều {art} BLHS, có trong tài liệu) nhưng câu trả lời trích "
                f"Điều {', '.join(others)} thay vì Điều {art}: nếu áp dụng điều khác thì phải nói rõ vì sao không phải "
                f"Điều {art}; nếu không thì sửa căn cứ."
            )
    return issues


def note_issues(answer: Dict, shown_laws: Dict[str, str]) -> List[str]:
    """The answer's own notes against its citations: an article noted as
    "áp dụng" must be cited. Empty when the answer has no notes (the
    article_notes flag is off) or the note names an article not shown."""
    notes = answer.get("xet_tung_dieu")
    if not isinstance(notes, list):
        return []
    shown = {label_key(k): k for k in shown_laws}
    cited = {label_key(citation_label(c)) for c in answer.get("dieu_luat") or [] if isinstance(c, dict)}
    missing = []
    for n in notes:
        if not isinstance(n, dict) or str(n.get("vai_tro") or "").strip().lower() != "áp dụng":
            continue
        k = label_key(str(n.get("dieu") or "").strip(" []"))
        if k in shown and k not in cited and shown[k] not in missing:
            missing.append(shown[k])
    if not missing:
        return []
    return [f'"xet_tung_dieu" ghi "áp dụng" cho {", ".join(missing)} nhưng "dieu_luat" không có; '
            'nêu các điều này trong "cau_tra_loi" và thêm vào "dieu_luat", hoặc sửa lại vai trò nếu chúng không phải căn cứ.']


def deterministic_legal_issues(
    question: str,
    answer: Optional[Dict],
    shown_laws: Dict[str, str],
    symbolic_brief: Optional[Dict] = None,
    *,
    dev_rules: bool = True,
    crime_name_check: bool = False,
) -> List[str]:
    """Tier-1 deterministic verifier ($0): citations + Vietnamese criminal-law invariants.

    crime_name_check: add crime_name_issues (general, runs with or without dev_rules).

    dev_rules=False: citation checks only (cited article not shown, quote not
    in the article, khoản/điểm mismatch, Chinese characters). Checks 1-7 below
    were each written for one error on the 106 development questions (the
    committed version named them: STT 51, 5, 17, 87, 19/49/55, 61, 81)."""
    if not answer:
        return ["Đầu ra không đúng định dạng JSON hợp lệ."]

    issues = list(citation_answer_issues(answer, shown_laws)) + note_issues(answer, shown_laws)
    if crime_name_check:
        issues += crime_name_issues(question, answer, shown_laws)
    if not dev_rules:
        return issues
    text = str(answer.get("cau_tra_loi") or "")
    q_low = question.lower()
    cited_blhs = _cited_blhs_articles(answer)
    structured = (symbolic_brief or {}).get("structured") or {}

    # 1. Forensic terminology guard: autopsy requires a fatality in the case
    if _AUTOPSY_RE.search(text) and not _DEATH_RE.search(question):
        issues.append("Nhắc sai 'khám nghiệm tử thi' dù câu hỏi không có người chết; sửa thành giám định thương tích.")

    # 2. Procedural authority guard: VKS prosecutes, CQĐT investigates (BLTTHS)
    if _CA_PROSECUTE_RE.search(text):
        issues.append("Sai thẩm quyền tố tụng: Công an/CQĐT chỉ điều tra và đề nghị truy tố; Viện kiểm sát mới ra quyết định truy tố.")

    # 3. Victim-request prosecution scope: non-155 crimes cannot be dismissed on withdrawal or require victim request (BLTTHS Điều 155 k1)
    non_155_cited = [a for a in cited_blhs if a >= 108 and a not in BLTTHS_155_K1_CRIMES]
    has_155_cited = any(a in BLTTHS_155_K1_CRIMES for a in cited_blhs)
    if non_155_cited and _DISMISS_BY_WITHDRAW_RE.search(text) and not _NEGATED_DISMISS_RE.search(text):
        arts_s = ", ".join(f"Điều {a}" for a in non_155_cited)
        issues.append(
            f"Sai Điều 155 BLTTHS: {arts_s} BLHS KHÔNG thuộc diện khởi tố theo yêu cầu bị hại; "
            f"bị hại rút đơn/xin không khởi tố không làm CQĐT đình chỉ hoặc không khởi tố vụ án."
        )
    if non_155_cited and not has_155_cited and _REQ_PROSECUTE_NON155_RE.search(text) and not _NEGATED_REQ_155_RE.search(text):
        arts_s = ", ".join(f"Điều {a}" for a in non_155_cited)
        issues.append(
            f"Sai Điều 155 khoản 1 BLTTHS: {arts_s} BLHS KHÔNG phải tội chỉ khởi tố theo yêu cầu bị hại; "
            f"cơ quan tiến hành tố tụng chủ động khởi tố khi có dấu hiệu tội phạm."
        )

    # 4. Victim-request prosecution scope: BLHS Điều 141 khoản 1 IS eligible under BLTTHS Điều 155 k1
    if 141 in cited_blhs and _RAPE_K1_NO_WITHDRAW_RE.search(text):
        issues.append(
            "Sai Điều 155 khoản 1 BLTTHS: Tội hiếp dâm khoản 1 Điều 141 CÓ thuộc diện khởi tố theo yêu cầu bị hại "
            "(chỉ từ khoản 2 trở lên mới không đình chỉ khi rút đơn)."
        )

    # 5. Statutory crime-boundary guards (321 vs 322, 341 vs 342, 171 vs 168)
    if "đánh bạc" in q_low and "tổ chức đánh bạc" not in q_low and "gá bạc" not in q_low and 322 in cited_blhs and 321 not in cited_blhs:
        issues.append("Nhầm tội danh: câu hỏi hỏi Tội đánh bạc (Điều 321 BLHS, k2 là 3–7 năm), không phải Tội tổ chức đánh bạc (Điều 322, 5–10 năm).")

    if any(w in q_low for w in ("bằng giả", "giấy tờ giả", "tài liệu giả", "con dấu giả")) and 342 in cited_blhs and 341 not in cited_blhs:
        issues.append("Sai điều luật: hành vi liên quan bằng cấp/giấy tờ GIẢ xét theo Điều 341 BLHS, không áp Điều 342 (tài liệu thật).")

    if _ROBBERY_FORCE_RE.search(text):
        issues.append(
            "Sai cấu thành Điều 171 BLHS: Tội cướp giật tài sản là công khai, nhanh chóng chiếm đoạt rồi tẩu thoát "
            "(KHÔNG có yếu tố dùng vũ lực — dùng vũ lực là Tội cướp tài sản Điều 168); không dùng vũ lực không biến thành tranh chấp dân sự."
        )

    # 6. Statutory arithmetic guard: BLHS Điều 63 khoản 1 (1/3 served-time boundary)
    ratio = structured.get("sentence_ratio")
    if ratio and ratio.get("reached_one_third") and _NOT_REACHED_THIRD_RE.search(text):
        issues.append(
            f"Mâu thuẫn toán học Điều 63 BLHS: đã chấp hành {ratio['served_months']:g}/{ratio['total_months']:g} tháng "
            f"(>= 1/3 = {ratio['one_third_months']:.2f} tháng), ĐÃ ĐỦ điều kiện về thời gian chấp hành lần đầu."
        )

    # 7. Statutory clause-role guard: accessory-penalty clause cannot be cited as main prison bracket
    for cr in structured.get("clause_roles") or ():
        if cr.get("role") != "hinh_phat_bo_sung":
            continue
        k = cr["clause"]
        m_art = _CITE_BLHS_NUM_RE.search(cr["label"])
        if not m_art:
            continue
        art_num = int(m_art.group(1))
        cited_clauses_for_art = set()
        for item in answer.get("dieu_luat") or []:
            if not isinstance(item, dict):
                continue
            try:
                d_num = int(re.sub(r"[^0-9]", "", str(item.get("dieu", ""))))
                k_num = int(re.sub(r"[^0-9]", "", str(item.get("khoan", ""))))
            except ValueError:
                continue
            if d_num == art_num:
                cited_clauses_for_art.add(k_num)
        if k not in cited_clauses_for_art:
            continue
        # Trigger only when accessory clause k is cited without any main clause of the same article,
        # OR when a prison/life/death penalty is directly tied to "khoản {k}" in the answer text.
        local_k_prison = re.search(
            rf"(?:phạt\s+tù|chung\s+thân|tử\s+hình|\d+\s*(?:-|đến)\s*\d+\s*năm\s*tù)[^\.!\n]{{0,50}}khoản\s+{k}\b"
            rf"|khoản\s+{k}\b[^\.!\n]{{0,50}}(?:phạt\s+tù|chung\s+thân|tử\s+hình|\d+\s*(?:-|đến)\s*\d+\s*năm\s*tù)",
            text,
            re.I,
        )
        only_accessory = cited_clauses_for_art == {k} and bool(_PRISON_PENALTY_RE.search(text))
        if only_accessory or local_k_prison:
            issues.append(
                f"Sai cấu trúc {cr['label']}: Khoản {k} là HÌNH PHẠT BỔ SUNG, không phải khung hình phạt tù/chung thân/tử hình."
            )

    return issues


def should_trigger_cove(
    question: str,
    answer: Optional[Dict],
    shown_laws: Dict[str, str],
    tier1_issues: List[str],
    symbolic_brief: Optional[Dict] = None,
    *,
    is_multi_actor: bool = False,
    dev_rules: bool = True,
) -> Tuple[bool, str]:
    """Self-RAG-style cost-aware gate for Tier-2 Factored CoVe.

    dev_rules=False: only Tier-1 flags or a multi-actor case trigger it; the
    other triggers (symbolic boundaries, curated confusable pairs, the topic
    keyword list) came from the 106 development questions."""
    if tier1_issues:
        return True, f"tier1_flags({len(tier1_issues)})"
    if not answer:
        return False, "no_answer"
    if is_multi_actor:
        return True, "multi_actor_case"
    if not dev_rules:
        return False, "clean_skip"

    # Trigger if symbolic boundary calculator fired (ages, 1/3 ratio, 15d appeal, multiplied USD)
    sym_struct = (symbolic_brief or {}).get("structured") or {}
    if any(k in sym_struct for k in ("sentence_ratio", "appeal_window", "ages", "amounts")):
        return True, "symbolic_boundary"

    # Trigger if shown_laws or cited laws involve a commonly confused crime pair
    cited = _cited_blhs_articles(answer)
    shown_blhs = set()
    for lbl in shown_laws:
        m = _CITE_BLHS_NUM_RE.search(lbl)
        if m:
            shown_blhs.add(m.group(1))
    for a in cited:
        for partner_code, partner_art in CONFUSABLE_PAIRS.get(("BLHS", str(a)), []):
            if partner_code == "BLHS" and partner_art in shown_blhs:
                return True, f"confusable_pair(BLHS:{a}<->{partner_art})"

    # Trigger on high-stakes boundary topics (age/pregnancy, expungement, appeal, withdrawal)
    q = question.lower()
    if any(w in q for w in ("xóa án tích", "xoá án tích", "sinh tháng", "sinh năm", "có thai", "mang thai", "kháng cáo", "án treo", "giảm án", "xét giảm", "rút đơn", "bãi nại")):
        return True, "high_stakes_boundary"

    return False, "clean_skip"


def _parse_json_obj(text: str) -> Optional[Dict]:
    first, last = text.find("{"), text.rfind("}")
    if first == -1 or last < first:
        return None
    try:
        obj = json.loads(text[first : last + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def run_factored_cove(
    question: str,
    answer: Optional[Dict],
    shown_laws: Dict[str, str],
    generate: Generate,
    symbolic_brief: Optional[Dict] = None,
    tier1_issues: Optional[List[str]] = None,
    *,
    force: bool = False,
    actor_summary: str = "",
    dev_rules: bool = True,
) -> Dict:
    """Run Tier-2 Factored Chain-of-Verification (ACL 2024).

    Returns ``{"triggered": bool, "trigger_reason": str, "questions": [...],
    "verified": [...], "extra_issues": [...], "missing_articles": [...]}``.
    """
    t1 = list(tier1_issues or [])
    is_multi = bool(actor_summary and actor_summary.strip())
    trigger, reason = (
        (True, "forced")
        if force
        else should_trigger_cove(question, answer, shown_laws, t1, symbolic_brief, is_multi_actor=is_multi,
                                 dev_rules=dev_rules)
    )
    if not trigger or not answer:
        return {
            "triggered": False,
            "trigger_reason": reason,
            "questions": [],
            "verified": [],
            "extra_issues": [],
            "missing_articles": [],
        }

    draft = str(answer.get("cau_tra_loi") or "")
    actor_section = f"\n{actor_summary.strip()}\n" if is_multi else ""
    law_labels = ", ".join(shown_laws.keys()) if shown_laws else "(không có)"
    # Step 1: Plan 2-4 independent verification questions
    plan_raw = generate(
        (COVE_PLAN_PROMPT if dev_rules else COVE_PLAN_PROMPT_GENERIC).format(
            actor_section=actor_section,
            law_labels=law_labels,
            question=question,
            draft=draft,
            hints="\n".join(f"- {x}" for x in t1) if t1 else "(không có)",
        ),
        max_tokens=640 if is_multi else 512,
    )
    plan_obj = _parse_json_obj(plan_raw) or {}
    v_questions = [str(q).strip() for q in (plan_obj.get("cau_hoi_kiem_chung") or []) if str(q).strip()][: (4 if is_multi else 3)]
    if not v_questions:
        return {
            "triggered": True,
            "trigger_reason": reason,
            "questions": [],
            "verified": [],
            "extra_issues": [],
            "missing_articles": [],
        }

    # Step 2: Factored independent answering (NO draft shown -> prevents confirmation bias!)
    compact_laws = "\n\n".join(f"[{lbl}]\n{txt[:2200]}" for lbl, txt in shown_laws.items())
    sym_text = (symbolic_brief or {}).get("text") or "(Không có)"
    q_lines = "\n".join(f"{i}. {q}" for i, q in enumerate(v_questions, 1))
    ans_prompt = (
        COVE_ANSWER_INDEPENDENT_PROMPT.format(symbolic_block=sym_text, laws=compact_laws, questions=q_lines)
        if dev_rules
        else COVE_ANSWER_INDEPENDENT_PROMPT_GENERIC.format(laws=compact_laws, questions=q_lines)
    )
    ans_raw = generate(
        ans_prompt,
        max_tokens=1280 if is_multi else 1024,
    )
    ans_obj = _parse_json_obj(ans_raw) or {}
    verified = ans_obj.get("ket_qua") or []
    if not verified:
        return {
            "triggered": True,
            "trigger_reason": reason,
            "questions": v_questions,
            "verified": [],
            "extra_issues": [],
            "missing_articles": [],
        }

    # Step 3: Cross-check draft against independent answers
    ver_lines = "\n".join(
        f"- Q: {it.get('cau_hoi', '')} => Độc lập: {it.get('tra_loi_doc_lap', '')}"
        for it in verified if isinstance(it, dict)
    )
    judge_raw = generate(
        (COVE_JUDGE_PROMPT if dev_rules else COVE_JUDGE_PROMPT_GENERIC).format(draft=draft, verified=ver_lines),
        max_tokens=512,
    )
    judge_obj = _parse_json_obj(judge_raw) or {}
    extra_issues: List[str] = []
    if judge_obj.get("co_mau_thuan"):
        extra_issues = [str(x).strip() for x in (judge_obj.get("loi_can_sua") or []) if str(x).strip()]
    missing_articles = [
        str(x).strip() for x in (judge_obj.get("dieu_con_thieu") or []) if str(x).strip()
    ][:4]

    return {
        "triggered": True,
        "trigger_reason": reason,
        "questions": v_questions,
        "verified": verified,
        "extra_issues": extra_issues,
        "missing_articles": missing_articles,
    }
