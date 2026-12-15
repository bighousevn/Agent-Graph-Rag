"""Adaptive Actor-Act Case Decomposer for multi-defendant criminal law reasoning.

Eliminates Cross-Actor Semantic Bleed in complex multi-party cases (e.g., A, B,
C, D performing distinct acts with diverging mens rea) without adding any extra
LLM call on simple single-actor questions.

Design:
- ``needs_actor_decomposition(question)``: purely structural gate (no crime
  keywords) detecting multi-actor narratives (distinct case labels like A/B/C/D
  or long multi-actor criminal scenarios).
- ``decompose_case_actors(question, generate)``: 1 compact structured JSON call
  separating each actor's concrete acts, subjective state / mens rea (lỗi / ý
  thức chủ quan), candidate crimes, and General Part criminal-doctrine issues
  (đồng phạm & vượt quá Đ17, phạm tội chưa đạt Đ15, lỗi Đ10-11).
- ``format_actor_matrix(decomp)``: renders a compact structured brief injected
  into Hop-2 Coverage Critic, Per-Actor IRAC, and CoVe verification.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional

Generate = Callable[..., str]

# Standalone single-letter actor labels commonly used in Vietnamese law exams
# and multi-party case studies (e.g. "A rủ B", "C mang E đi chôn", "D đe dọa B").
# Excludes common Vietnamese particles/initials only when not followed by a dot
# or standalone verb context; requires >= 2 distinct letters to trigger.
_ACTOR_LABEL_RE = re.compile(
    r"(?:^|[\s,;:\(\[\n])([A-HJ-NP-Z])(?=(?:[\s,;:\)\]\.\n]|$))"
)
# Exclude false positives like "Điều A", "điểm a", "Khoản B", "NĐ-CP", "QH13", "HĐTP"
_NON_ACTOR_PREFIX_RE = re.compile(
    r"(?:điểm|khoản|mục|phần|phụ\s+lục|loại|nhóm|hạng|bằng|tầng|khu|lô)\s+$",
    re.I,
)
_MULTI_ACTOR_STRUCT_RE = re.compile(
    r"\b(?:đồng\s+phạm|từng\s+người|mỗi\s+người|trách\s+nhiệm\s+hình\s+sự\s+của|"
    r"vai\s+trò\s+của\s+từng|người\s+thực\s+hành|người\s+tổ\s+chức|người\s+giúp\s+sức|"
    r"người\s+xúi\s+giục|vượt\s+quá\s+của\s+người\s+thực\s+hành)\b",
    re.I,
)
# Multiple distinct Vietnamese capitalized full names (e.g. "Nguyễn Văn Nam", "Trần Minh")
_VN_PROPER_NAME_RE = re.compile(
    r"\b[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸ]"
    r"[a-zđáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹ]+"
    r"(?:\s+[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸ]"
    r"[a-zđáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹ]+){1,2}\b"
)
_LEGAL_TITLE_PREFIXES = (
    "Bộ Luật", "Bộ luật", "Tòa Án", "Tòa án", "Viện Kiểm", "Viện kiểm",
    "Cơ Quan", "Cơ quan", "Công An", "Công an", "Hội Đồng", "Hội đồng",
    "Nghị Quyết", "Nghị quyết", "Nghị Định", "Nghị định", "Thông Tư", "Thông tư",
    "Ủy Ban", "Ủy ban", "Chính Phủ", "Chính phủ", "Quốc Hội", "Quốc hội",
    "Việt Nam", "Hình Sự", "Dân Sự", "Tố Tụng", "Thi Hành", "Nhân Dân",
)


def detect_actor_labels(question: str) -> List[str]:
    """Return distinct standalone single-letter actor labels (e.g. ['A', 'B', 'C', 'D'])."""
    found: List[str] = []
    for m in _ACTOR_LABEL_RE.finditer(question):
        letter = m.group(1)
        prefix = question[max(0, m.start() - 16) : m.start(1)]
        if _NON_ACTOR_PREFIX_RE.search(prefix):
            continue
        # Skip single "I" / "V" / "X" Roman numerals when preceded by Chương/Mục/Phần/Phụ lục
        if letter in ("I", "V", "X") and re.search(r"(?:chương|mục|phần|phụ\s+lục)\s*$", prefix, re.I):
            continue
        if letter not in found:
            found.append(letter)
    return found


def needs_actor_decomposition(question: str) -> bool:
    """Structural gate: True when the question describes a multi-actor / multi-stage
    criminal fact pattern that risks Cross-Actor Semantic Bleed if retrieved as
    one single query vector. Zero crime keywords; simple citizen questions return False."""
    q = (question or "").strip()
    if len(q) < 90:
        return False
    labels = detect_actor_labels(q)
    if len(labels) >= 2:
        return True
    if _MULTI_ACTOR_STRUCT_RE.search(q) and len(q) >= 160:
        return True
    # Long multi-sentence scenario mentioning >= 3 distinct proper names
    if len(q) >= 280:
        names = []
        for m in _VN_PROPER_NAME_RE.finditer(q):
            nm = m.group(0)
            if any(nm.startswith(p) for p in _LEGAL_TITLE_PREFIXES):
                continue
            if nm not in names:
                names.append(nm)
        if len(names) >= 3:
            return True
    return False


ACTOR_DECOMPOSE_PROMPT = """Bạn là chuyên gia phân tích cấu trúc vụ án hình sự Việt Nam.
Nhiệm vụ: đọc tình huống dưới đây và PHÂN RÃ TÁCH RIÊNG từng chủ thể (A, B, C, D... hoặc từng cá nhân có hành vi pháp lý) để tránh trộn lẫn hành vi và ý thức chủ quan giữa các người với nhau.

Quy tắc bắt buộc:
1. Chỉ liệt kê các chủ thể thực sự có hành vi cần đánh giá trách nhiệm pháp lý (không gộp người bị hại vào danh sách bị can/người thực hiện hành vi, trừ khi bị hại cũng có hành vi vi phạm).
2. Với MỖI chủ thể, ghi chính xác:
   - "chu_the": tên/ký hiệu (ví dụ "A", "B", "C", "D").
   - "hanh_vi": danh sách ngắn các hành vi khách quan CHÍNH NGƯỜI ĐÓ trực tiếp thực hiện hoặc chỉ đạo (tuyệt đối không gán hành vi của người khác sang người này).
   - "y_thuc_loi": ý thức chủ quan/nhận thức của chính người đó tại thời điểm hành động (ví dụ: "chỉ bàn bắt cóc, tin nạn nhân đã chết khi bảo chôn", "đánh nạn nhân ngất rồi tưởng đã chết", "biết nạn nhân còn thở nhưng vẫn chôn sống", "cố ý đe dọa tố cáo để đòi tiền"); nêu rõ nếu đề bài CHƯA nói rõ ý chí chủ quan.
   - "truy_van_hanh_vi": 1 cụm câu pháp lý độc lập mô tả riêng hành vi của chủ thể này để tra cứu điều luật (không nhắc hành vi của chủ thể khác để tránh nhiễu).
   - "toi_danh_nghi_van": 1 đến 3 tên tội danh theo Bộ luật Hình sự Việt Nam có thể cần xem xét hoặc loại trừ cho RIÊNG chủ thể này (bắt đầu bằng "Tội ..."; bao gồm cả tội danh dự phòng nếu chưa rõ lỗi).
3. "van_de_phan_chung": danh sách ngắn (tối đa 5 cụm từ pháp lý) các quy định Phần chung BLHS cần đối chiếu (ví dụ: "đồng phạm và hành vi vượt quá của người thực hành", "phạm tội chưa đạt", "cố ý phạm tội", "vô ý phạm tội", "chuẩn bị phạm tội"). Chỉ nêu vấn đề thực sự phát sinh từ tình huống.
4. Nếu tình huống thực chất chỉ có 1 chủ thể đơn giản, đặt "da_chu_the": false và "cac_chu_the": [].

Tình huống:
```
{question}
```

Chỉ trả lời đúng 1 JSON hợp lệ (không giải thích ngoài JSON):
{{
  "da_chu_the": true,
  "cac_chu_the": [
    {{
      "chu_the": "<tên/ký hiệu>",
      "hanh_vi": ["<hành vi 1>", "..."],
      "y_thuc_loi": "<ý thức chủ quan / nhận thức / điểm chưa rõ>",
      "truy_van_hanh_vi": "<1 câu pháp lý độc lập cho riêng chủ thể này>",
      "toi_danh_nghi_van": ["Tội ..."]
    }}
  ],
  "van_de_phan_chung": ["<vấn đề Phần chung 1>", "..."]
}}"""


def parse_decomposition_json(text: str) -> Optional[Dict]:
    first, last = text.find("{"), text.rfind("}")
    if first == -1 or last < first:
        return None
    try:
        obj = json.loads(text[first : last + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    raw_actors = obj.get("cac_chu_the") or []
    actors: List[Dict] = []
    for item in raw_actors if isinstance(raw_actors, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("chu_the") or "").strip()
        if not name:
            continue
        acts = [str(x).strip() for x in (item.get("hanh_vi") or []) if str(x).strip()]
        crimes = [str(x).strip() for x in (item.get("toi_danh_nghi_van") or []) if str(x).strip()]
        actors.append({
            "chu_the": name,
            "hanh_vi": acts[:5],
            "y_thuc_loi": str(item.get("y_thuc_loi") or "").strip(),
            "truy_van_hanh_vi": str(item.get("truy_van_hanh_vi") or "").strip(),
            "toi_danh_nghi_van": crimes[:3],
        })
    general = [str(x).strip() for x in (obj.get("van_de_phan_chung") or []) if str(x).strip()][:5]
    is_multi = bool(obj.get("da_chu_the", False)) and len(actors) >= 2
    return {
        "da_chu_the": is_multi,
        "cac_chu_the": actors[:8],
        "van_de_phan_chung": general,
    }


def decompose_case_actors(question: str, generate: Generate) -> Dict:
    """Run Actor-Act decomposition only when structural gate triggers."""
    if not needs_actor_decomposition(question):
        return {"da_chu_the": False, "cac_chu_the": [], "van_de_phan_chung": []}
    raw = generate(ACTOR_DECOMPOSE_PROMPT.format(question=question), max_tokens=1024)
    parsed = parse_decomposition_json(raw)
    if not parsed:
        return {"da_chu_the": False, "cac_chu_the": [], "van_de_phan_chung": []}
    return parsed


def format_actor_matrix(decomp: Optional[Dict]) -> str:
    """Format a compact, factual Actor-Act-MensRea matrix for downstream prompts."""
    if not decomp or not decomp.get("da_chu_the"):
        return ""
    lines = [
        "PHÂN RÃ TÁCH RIÊNG TỪNG CHỦ THỂ – HÀNH VI – Ý THỨC CHỦ QUAN (BẮT BUỘC PHÂN TÍCH ĐỘC LẬP TỪNG NGƯỜI):"
    ]
    for a in decomp.get("cac_chu_the") or []:
        acts = "; ".join(a.get("hanh_vi") or [])
        mens = a.get("y_thuc_loi") or "chưa nêu rõ"
        lines.append(f"- Chủ thể {a['chu_the']}: Hành vi = [{acts}] | Ý thức/Lỗi = [{mens}]")
    gen = decomp.get("van_de_phan_chung") or []
    if gen:
        lines.append(f"- Vấn đề Phần chung cần đối chiếu: {'; '.join(gen)}")
    return "\n".join(lines)
