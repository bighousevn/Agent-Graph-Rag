"""Keep special-subject chapters to questions about their subject.

Legal codes put the rules for a special subject in their own chapters; the
other chapters are the default for natural persons and the ordinary
procedure. Without the chapter, retrieval matched titles such as "Xóa án
tích" (BLHS Điều 89, Chương XI: pháp nhân thương mại) or "Điều tra" (BLTTHS
Điều 460, Chương XXXI: thủ tục rút gọn) to questions about a person.
On the 187 luatvietnam questions this removed all 57 such articles from the
candidates without losing a cited one (docs/AUDIT_2026-12-21_paper_readiness.md §13).

Chapters for people under 18 are NOT scoped: questions about minors usually
give an age or a birth date rather than say "dưới 18".
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

# (pattern on the chapter title, pattern on the question that puts it in scope)
SPECIAL_SUBJECTS: Tuple[Tuple[str, str], ...] = (
    (r"PHÁP NHÂN", r"pháp nhân"),
    (r"RÚT GỌN", r"rút gọn"),
    (r"BẮT BUỘC CHỮA BỆNH", r"bắt buộc chữa bệnh|chữa bệnh bắt buộc|tâm thần"),
    (r"QUÂN NHÂN", r"quân nhân|quân đội|bộ đội|nghĩa vụ quân sự|quân ngũ|đào ngũ"),
)


# Questions about how a crime is punished (level, term, suspended sentence).
SENTENCING = re.compile(
    r"mức (?:án|phạt|hình phạt|xử phạt)|hình phạt|xử phạt|bao nhiêu năm|mấy năm|bao lâu|đi tù|phạt tù|ngồi tù|tù (?:bao|mấy)"
    r"|án treo|giảm nhẹ|tăng nặng|giảm án|xử lý (?:như thế nào|thế nào|ra sao)",
    re.IGNORECASE,
)
# BLHS Điều 50: the court weighs the mitigating (51) and aggravating (52) circumstances.
SENTENCING_ARTICLES: Tuple[str, ...] = ("51", "52")


def asks_sentence(question: str) -> bool:
    return bool(SENTENCING.search(question or ""))


def out_of_scope(law: Dict, text: str) -> bool:
    """True if law (a Law node dict with chuong_title) is in a special-subject
    chapter and text (question + restatement) does not mention that subject."""
    title = str(law.get("chuong_title") or "").upper()
    if not title:
        return False
    low = (text or "").lower()
    return any(re.search(chapter, title) and not re.search(subject, low) for chapter, subject in SPECIAL_SUBJECTS)


def chapter_note(law: Dict) -> str:
    """"Chương XI: Những quy định đối với pháp nhân thương mại phạm tội", or ""."""
    num, title = str(law.get("chuong") or ""), str(law.get("chuong_title") or "")
    if not num or not title:
        return ""
    return f"Chương {num}: {title[:1]}{title[1:].lower()}"
