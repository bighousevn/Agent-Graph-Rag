"""Adaptive 2nd-hop Graph Explorer & Coverage Critic (PoG / ToG 2.0 / Self-RAG).

After Hop-1 retrieval + Auditor (`judge_law`), checks whether every sub-issue
in the user's question is covered by the selected statutes. If a coverage gap
is found, executes bounded Graph Tools (`lookup_article`, `search_in_code`,
`expand_law_deps`) to pull up to ``max_added`` missing Law nodes before the
final reasoning stage.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..graph.graph_db import HierarGraph
from ..graph.legal_links import (
    expand_law_deps,
    law_node_index,
    lookup_article,
    ppr_expand,
    search_in_code,
)

Generate = Callable[..., str]
Embed = Callable[[str], object]

VALID_CODES = frozenset({"BLHS", "BLTTHS", "XLVPHC", "ND282", "TGTG", "THAHS"})

COVERAGE_CRITIC_PROMPT = """Bạn là bộ kiểm tra độ phủ căn cứ pháp lý (Coverage Critic) cho hệ thống LegalGraphRAG Việt Nam.
Nhiệm vụ: xem câu hỏi và danh sách điều luật hiện có; xác định có vấn đề pháp lý quan trọng nào trong câu hỏi CHƯA có điều luật tương ứng không.

Các bộ luật có trong kho dữ liệu:
- BLHS (Bộ luật Hình sự: Phần chung Điều 1–107 về án treo Đ65, dưới khung Đ54, giảm nhẹ Đ51, giảm án Đ63, xóa án tích Đ69–73, bồi thường Đ48, phòng vệ Đ22; Phần tội phạm Điều 108–425)
- BLTTHS (Bộ luật Tố tụng hình sự: khởi tố theo yêu cầu bị hại Đ155, thời hạn tố giác Đ147, tạm đình chỉ Đ229, thời hạn giám định Đ208, kháng cáo Đ333/335, vật chứng Đ106)
- TGTG (Luật Thi hành tạm giữ, tạm giam: thăm gặp Đ22, nhận quà/tiền lưu ký Đ24)
- THAHS (Luật Thi hành án hình sự: án treo đi làm/rời nơi cư trú Đ92, đổi nơi cư trú Đ68)
- XLVPHC (Luật Xử lý vi phạm hành chính)
- ND282 (Nghị định 282/2025/NĐ-CP về xử phạt hành chính ANTT, bạo lực gia đình, pháo)

Câu hỏi:
{question}

Các điều luật hiện đã chọn:
{current_laws}

Chỉ trả lời đúng 1 JSON (không giải thích ngoài JSON):
- Nếu đã đủ điều luật để trả lời chính xác mọi ý trong câu hỏi:
  {{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}}
- Nếu CÒN THIẾU điều luật then chốt, đề xuất tối đa 2 lệnh gọi công cụ trong các loại:
  1. {{"tool": "lookup_article", "bo_luat": "BLHS|BLTTHS|TGTG|THAHS|XLVPHC|ND282", "dieu": "<số điều>"}}
  2. {{"tool": "search_in_code", "bo_luat": "BLHS|BLTTHS|TGTG|THAHS|XLVPHC|ND282", "query": "<cụm từ pháp lý ngắn>"}}
  3. {{"tool": "expand_law_deps"}}
  Mẫu: {{"du_can_cu": false, "van_de_thieu": ["..."], "tool_calls": [...]}}"""


# High-precision deterministic legal topic -> required statute checks ($0 cost).
# Each entry: (reason_label, trigger_fn(q_low), [(bo_luat, article_str), ...])
def _deterministic_gap_lookups(question: str, current_ids: Sequence[str], idx: Dict[Tuple[str, str], str]) -> List[Tuple[str, str]]:
    """Return list of (node_id, reason) for well-known multi-hop legal gaps."""
    q = question.lower()
    present = set(current_ids)
    hits: List[Tuple[str, str]] = []

    def _want(code: str, art: str, reason: str) -> None:
        nid = idx.get((code.upper(), art.lower()))
        if nid and nid not in present and all(nid != x[0] for x in hits):
            hits.append((nid, reason))

    # 1. Expungement (xóa án tích) must always inspect BLHS 70 (automatic) alongside 71/369
    if "xóa án tích" in q or "xoá án tích" in q:
        _want("BLHS", "70", "xóa án tích: cần kiểm tra đương nhiên xóa án tích (BLHS Đ70)")

    # 2. Detention deposit / parcel (tiền lưu ký / nhận quà khi tạm giam) -> TGTG Đ24
    if ("lưu ký" in q or "gửi tiền" in q or "gửi quà" in q) and ("tạm giam" in q or "trại giam" in q):
        _want("TGTG", "24", "tạm giam gửi tiền lưu ký/quà: cần Luật TGTG Đ24")

    # 3. Suspended sentence from higher bracket / lowering bracket -> BLHS Đ54 + Đ65
    if ("xuống khung" in q or "dưới khung" in q) or (
        "án treo" in q and any(w in q for w in ("khoản 2", "k2", "khung 2", "tình tiết giảm nhẹ"))
    ):
        _want("BLHS", "54", "xét xử dưới mức thấp nhất khung hình phạt: cần BLHS Đ54")
        _want("BLHS", "65", "điều kiện hưởng án treo: cần BLHS Đ65")

    # 4. Forensic expertise deadline during suspension -> BLTTHS Đ208
    if "giám định" in q and ("thời hạn" in q or "tạm đình chỉ" in q or "bao lâu" in q):
        _want("BLTTHS", "208", "thời hạn giám định: cần BLTTHS Đ208")

    # 5. Crime report handling duration -> BLTTHS Đ147
    if any(w in q for w in ("thời gian giải quyết", "bao lâu", "chưa thấy kết quả", "ngâm đơn", "ỉm hồ sơ")) and any(
        w in q for w in ("công an", "tố giác", "hồ sơ", "trình báo")
    ):
        _want("BLTTHS", "147", "thời hạn giải quyết tố giác/tin báo: cần BLTTHS Đ147")

    # 6. Victim withdrawal / settlement -> BLTTHS Đ155
    if any(w in q for w in ("rút đơn", "bãi nại", "xin không khởi tố", "không kiện cáo")):
        _want("BLTTHS", "155", "rút yêu cầu khởi tố / bãi nại: cần đối chiếu BLTTHS Đ155")

    # 7. Buying undocumented motorbike -> BLHS Đ323 (tiêu thụ tài sản phạm tội)
    if ("không giấy" in q or "ko giấy" in q) and ("mua xe" in q or "xe máy" in q):
        _want("BLHS", "323", "mua xe không giấy tờ: cần xét thêm BLHS Đ323")

    # 8. Gambling (đánh bạc) -> ensure BLHS Đ321 is present (prevent Đ322 hijack!)
    if "đánh bạc" in q and "tổ chức đánh bạc" not in q and "gá bạc" not in q:
        _want("BLHS", "321", "hỏi tội đánh bạc: đảm bảo có BLHS Đ321")

    # 9. Fake diploma/documents -> ensure BLHS Đ341 is present (prevent Đ342 hijack!)
    if any(w in q for w in ("bằng giả", "bằng thpt giả", "giấy tờ giả", "tài liệu giả")):
        _want("BLHS", "341", "mua/sử dụng giấy tờ giả: đảm bảo có BLHS Đ341")

    # 10. Intentional physical assault / kicking bike / stabbing -> ensure BLHS Đ134 (+ Đ123 for lethal attacks)
    if any(w in q for w in ("đá ngã xe", "đánh", "quýnh", "súc phạm danh dự sĩ nhục đánh", "đâm vào lưng", "siết cổ")):
        _want("BLHS", "134", "hành vi tác động vật lý cố ý: cần xét BLHS Đ134")
    if any(w in q for w in ("siết cổ", "đâm vào", "chém vào đầu", "kéo đâm", "dao đâm")):
        _want("BLHS", "123", "tấn công vùng hiểm yếu/hung khí nguy hiểm: cần xét thêm BLHS Đ123")

    # 11. Appeal on short prison sentence (<=3 years) -> ensure BLHS Đ65 (án treo) + BLTTHS Đ333
    if "kháng cáo" in q and any(w in q for w in ("1 năm", "2 năm", "3 năm", "án treo", "giảm án")):
        _want("BLHS", "65", "án tù <= 3 năm kháng cáo: cần xét BLHS Đ65 (án treo)")

    # 12. Money laundering / return of seized funds -> BLTTHS Đ106 (vật chứng)
    if ("rửa tiền" in q or "thu hồi tiền" in q or "phong tỏa" in q) and "công an" in q:
        _want("BLTTHS", "106", "xử lý vật chứng/tiền bị thu giữ: cần BLTTHS Đ106")

    return hits


def parse_critic_json(text: str) -> Optional[Dict]:
    first, last = text.find("{"), text.rfind("}")
    if first == -1 or last < first:
        return None
    try:
        obj = json.loads(text[first : last + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def execute_graph_tool(
    g: HierarGraph,
    call: Dict,
    seed_laws: Sequence[str],
    embed: Embed,
    query_vec: Optional[np.ndarray],
) -> List[str]:
    """Execute one bounded Graph Tool call from the Coverage Critic."""
    tool = str(call.get("tool", "")).strip().lower()
    if tool == "lookup_article":
        code = str(call.get("bo_luat", "")).strip().upper()
        dieu = re.sub(r"[^0-9a-z]", "", str(call.get("dieu", "")).strip().lower())
        if code in VALID_CODES and dieu:
            nid = lookup_article(g, code, dieu)
            return [nid] if nid else []
        return []
    if tool == "search_in_code":
        code = str(call.get("bo_luat", "")).strip().upper()
        q = str(call.get("query", "")).strip()
        if code in VALID_CODES and q:
            vec = embed(q)
            return search_in_code(g, code, vec, top_k=2)
        return []
    if tool == "expand_law_deps":
        return expand_law_deps(g, seed_laws, max_out=3, query_vec=query_vec)
    return []


def run_adaptive_hop2(
    g: HierarGraph,
    question: str,
    current_laws: Sequence[str],
    all_candidates: Sequence[str],
    generate: Optional[Generate],
    embed: Embed,
    query_vec: Optional[np.ndarray],
    *,
    use_ppr: bool = True,
    use_llm_critic: bool = True,
    max_added: int = 4,
    law_label_fn: Optional[Callable[[HierarGraph, str], str]] = None,
) -> Dict:
    """Perform bounded 2nd-hop graph exploration (max 1 round).

    Combines:
    1. Deterministic high-precision statutory gap checks ($0),
    2. HippoRAG-inspired PPR over ``REFERS_TO`` + ``LEGAL_DEP`` edges ($0),
    3. Optional 1-call PoG/Self-RAG LLM Coverage Critic emitting Graph Tool calls.

    Returns ``{"added": [node_ids], "reasons": [...], "tool_calls": [...], "critic_raw": ...}``.
    """
    idx = law_node_index(g)
    already_seen = set(all_candidates)
    added: List[str] = []
    reasons: List[str] = []
    executed_tools: List[Dict] = []

    def _add(nid: str, reason: str) -> None:
        if nid and nid not in already_seen and nid not in added and len(added) < max_added:
            added.append(nid)
            reasons.append(reason)

    # 1. Deterministic structural gap lookups (highest precision)
    for nid, reason in _deterministic_gap_lookups(question, current_laws, idx):
        # Even if nid was retrieved in all_candidates but dropped before Step 4, allow re-surfacing
        if nid not in current_laws and nid not in added and len(added) < max_added:
            added.append(nid)
            reasons.append(reason)

    # 2. HippoRAG-style PPR expansion on Law->Law edges
    if use_ppr and current_laws and len(added) < max_added:
        ppr_hits = ppr_expand(g, list(current_laws), top_k=2, query_vec=query_vec)
        for nid, score in ppr_hits:
            _add(nid, f"PPR liên kết luật (score={score:.3f})")

    # 3. PoG / Self-RAG LLM Coverage Critic (1 compact call)
    critic_out = None
    if use_llm_critic and generate is not None and len(added) < max_added:
        label_fn = law_label_fn or (lambda graph, n: f"{graph.node(n).get('bo_luat','BLHS')} Điều {graph.node(n).get('entry','')}")
        cur_lines = []
        for n in list(current_laws) + [x for x in added if x not in current_laws]:
            d = g.node(n)
            title = str(d.get("title") or d.get("description", "").split("\n", 1)[0])[:100]
            cur_lines.append(f"- {label_fn(g, n)}: {title}")
        prompt = COVERAGE_CRITIC_PROMPT.format(
            question=question,
            current_laws="\n".join(cur_lines) or "(chưa có điều nào)",
        )
        raw = generate(prompt, max_tokens=512)
        parsed = parse_critic_json(raw)
        critic_out = parsed
        if parsed and not parsed.get("du_can_cu", True):
            for call in (parsed.get("tool_calls") or [])[:2]:
                if not isinstance(call, dict):
                    continue
                found = execute_graph_tool(g, call, current_laws, embed, query_vec)
                executed_tools.append({"call": call, "found": found})
                for nid in found:
                    if nid not in current_laws and nid not in added and len(added) < max_added:
                        added.append(nid)
                        reasons.append(f"Coverage Critic ({call.get('tool')})")

    return {
        "added": added,
        "reasons": reasons,
        "tool_calls": executed_tools,
        "critic": critic_out,
    }
