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
    LEGAL_DEP,
    REFERS_TO,
    expand_law_deps,
    lookup_article,
    ppr_expand,
    search_in_code,
)

Generate = Callable[..., str]
Embed = Callable[[str], object]

VALID_CODES = frozenset({"BLHS", "BLTTHS", "BLDS", "XLVPHC", "ND282", "ND250", "TTLT01", "TGTG", "THAHS"})

COVERAGE_CRITIC_PROMPT = """Bạn là bộ kiểm tra độ phủ căn cứ pháp lý (Coverage Critic) cho hệ thống LegalGraphRAG Việt Nam.
Nhiệm vụ: xem câu hỏi và danh sách điều luật hiện có; xác định có vấn đề pháp lý quan trọng nào trong câu hỏi — hoặc có CHỦ THỂ / HÀNH VI ĐỘC LẬP nào — CHƯA có điều luật tương ứng không.

Các bộ luật có trong kho dữ liệu:
- BLHS (Bộ luật Hình sự: Phần chung Điều 1–107 về lỗi cố ý/vô ý Đ10–11, chuẩn bị/phạm tội chưa đạt Đ14–15, đồng phạm & vượt quá của người thực hành Đ17, phòng vệ Đ22, bồi thường Đ48, giảm nhẹ Đ51, dưới khung Đ54, giảm án Đ63, án treo Đ65, xóa án tích Đ69–73; Phần tội phạm Điều 108–425)
- BLTTHS (Bộ luật Tố tụng hình sự: khởi tố theo yêu cầu bị hại Đ155, thời hạn tố giác Đ147, tạm đình chỉ Đ229, thời hạn giám định Đ208, định giá tài sản Đ215, kháng cáo Đ333/335, vật chứng Đ106)
- BLDS (Bộ luật Dân sự 2015: giao dịch dân sự, sở hữu, hợp đồng vay tài sản, và Chương XX Điều 584–608 về bồi thường thiệt hại ngoài hợp đồng kèm NQ 02/2022/NQ-HĐTP)
- TGTG (Luật Thi hành tạm giữ, tạm giam: thăm gặp Đ22, nhận quà/tiền lưu ký Đ24)
- THAHS (Luật Thi hành án hình sự: án treo đi làm/rời nơi cư trú Đ92, đổi nơi cư trú Đ68)
- XLVPHC (Luật Xử lý vi phạm hành chính)
- ND282 (Nghị định 282/2025/NĐ-CP về xử phạt hành chính ANTT, bạo lực gia đình, pháo)
- ND250 (Nghị định 250/2025/NĐ-CP về Hội đồng định giá tài sản và trình tự, thủ tục định giá tài sản trong tố tụng hình sự)
- TTLT01 (Thông tư liên tịch 01/2017/TTLT-BCA-BQP-BTC-BNN&PTNT-VKSNDTC về tiếp nhận, giải quyết tố giác, tin báo về tội phạm, kiến nghị khởi tố)
{actor_section}
Câu hỏi:
{question}

Các điều luật hiện đã chọn:
{current_laws}

Chỉ trả lời đúng 1 JSON (không giải thích ngoài JSON):
- Nếu đã đủ điều luật để trả lời chính xác mọi ý và mọi chủ thể trong câu hỏi:
  {{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}}
- Nếu CÒN THIẾU điều luật then chốt (ví dụ còn chủ thể/hành vi độc lập chưa có đúng tội danh, hoặc thiếu điều Phần chung về đồng phạm/vượt quá/chưa đạt/lỗi/tổng hợp hình phạt), đề xuất tối đa {max_tool_calls} lệnh gọi công cụ trong các loại (LƯU Ý: nếu không chắc chắn 100% số điều luật theo BLHS 2015, LUÔN dùng `search_in_code` với tên tội/chế định tiếng Việt thay vì đoán số điều bằng `lookup_article`):
  1. {{"tool": "lookup_article", "bo_luat": "BLHS|BLTTHS|BLDS|TGTG|THAHS|XLVPHC|ND282|ND250|TTLT01", "dieu": "<số điều>"}}
  2. {{"tool": "search_in_code", "bo_luat": "BLHS|BLTTHS|BLDS|TGTG|THAHS|XLVPHC|ND282|ND250|TTLT01", "query": "<cụm từ pháp lý ngắn>"}}
  3. {{"tool": "expand_law_deps"}}
  Mẫu: {{"du_can_cu": false, "van_de_thieu": ["..."], "tool_calls": [...]}}"""


# Without the 106-question development hints (qa.pipeline DEFAULTS["dev_rules"]
# False): the codes in the corpus by name only. The article hints in
# COVERAGE_CRITIC_PROMPT (Đ155 khởi tố theo yêu cầu, Đ147 thời hạn tố giác,
# Đ333/335 kháng cáo, TGTG Đ22/24, Đ63 giảm án, Đ69-73 xóa án tích ...) point at
# the articles those questions needed.
COVERAGE_CRITIC_PROMPT_GENERIC = """Bạn là bộ kiểm tra độ phủ căn cứ pháp lý (Coverage Critic) cho hệ thống LegalGraphRAG Việt Nam.
Nhiệm vụ: xem câu hỏi và danh sách điều luật hiện có; xác định có vấn đề pháp lý quan trọng nào trong câu hỏi CHƯA có điều luật tương ứng không.

Các văn bản có trong kho dữ liệu:
- BLHS (Bộ luật Hình sự)
- BLTTHS (Bộ luật Tố tụng hình sự)
- BLDS (Bộ luật Dân sự)
- TGTG (Luật Thi hành tạm giữ, tạm giam)
- THAHS (Luật Thi hành án hình sự)
- XLVPHC (Luật Xử lý vi phạm hành chính)
- ND282 (Nghị định 282/2025/NĐ-CP quy định xử phạt vi phạm hành chính)
- ND250 (Nghị định 250/2025/NĐ-CP về định giá tài sản trong tố tụng hình sự)
- TTLT01 (Thông tư liên tịch 01/2017/TTLT về tiếp nhận, giải quyết nguồn tin về tội phạm)
{actor_section}
Câu hỏi:
{question}

Các điều luật hiện đã chọn:
{current_laws}

Chỉ trả lời đúng 1 JSON (không giải thích ngoài JSON):
- Nếu đã đủ điều luật để trả lời chính xác mọi ý trong câu hỏi:
  {{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}}
- Nếu CÒN THIẾU điều luật then chốt, đề xuất tối đa {max_tool_calls} lệnh gọi công cụ trong các loại (nếu không chắc số điều, dùng `search_in_code` với cụm từ pháp lý tiếng Việt thay vì đoán số điều):
  1. {{"tool": "lookup_article", "bo_luat": "BLHS|BLTTHS|BLDS|TGTG|THAHS|XLVPHC|ND282|ND250|TTLT01", "dieu": "<số điều>"}}
  2. {{"tool": "search_in_code", "bo_luat": "BLHS|BLTTHS|BLDS|TGTG|THAHS|XLVPHC|ND282|ND250|TTLT01", "query": "<cụm từ pháp lý ngắn>"}}
  3. {{"tool": "expand_law_deps"}}
  Mẫu: {{"du_can_cu": false, "van_de_thieu": ["..."], "tool_calls": [...]}}"""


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
    relations: Sequence[str] = (LEGAL_DEP, REFERS_TO),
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
        return expand_law_deps(g, seed_laws, max_out=3, query_vec=query_vec, relations=tuple(relations))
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
    actor_summary: str = "",
    max_tool_calls: int = 2,
    dev_rules: bool = True,
) -> Dict:
    """Perform bounded 2nd-hop graph exploration (max 1 round).

    Pure graph + agentic design (no hardcoded keyword rules):
    1. HippoRAG-inspired PPR over ``REFERS_TO`` + ``LEGAL_DEP`` edges ($0),
    2. Optional 1-call PoG/Self-RAG LLM Coverage Critic emitting Graph Tool calls.

    Returns ``{"added": [node_ids], "reasons": [...], "tool_calls": [...], "critic": ...}``.

    dev_rules=False: PPR and expand_law_deps walk only REFERS_TO (cross-references
    parsed from the statute text); the curated LEGAL_DEP edges, written after
    the errors on the 106 development questions, are not used, and the critic
    gets COVERAGE_CRITIC_PROMPT_GENERIC.
    """
    relations = (REFERS_TO, LEGAL_DEP) if dev_rules else (REFERS_TO,)
    del all_candidates  # kept in signature for backwards compatibility
    current_set = set(current_laws)
    added: List[str] = []
    reasons: List[str] = []
    executed_tools: List[Dict] = []

    def _add(nid: str, reason: str) -> None:
        if nid and nid not in current_set and nid not in added and len(added) < max_added:
            added.append(nid)
            reasons.append(reason)

    # 1. HippoRAG-style PPR expansion on Law->Law edges
    if use_ppr and current_laws and len(added) < max_added:
        ppr_hits = ppr_expand(g, list(current_laws), top_k=2, query_vec=query_vec, relations=relations)
        for nid, score in ppr_hits:
            _add(nid, f"PPR liên kết luật (score={score:.3f})")

    # 2. PoG / Self-RAG LLM Coverage Critic (1 compact call)
    critic_out = None
    if use_llm_critic and generate is not None and len(added) < max_added:
        label_fn = law_label_fn or (lambda graph, n: f"{graph.node(n).get('bo_luat','BLHS')} Điều {graph.node(n).get('entry','')}")
        cur_lines = []
        for n in list(current_laws) + [x for x in added if x not in current_laws]:
            d = g.node(n)
            title = str(d.get("title") or d.get("description", "").split("\n", 1)[0])[:100]
            cur_lines.append(f"- {label_fn(g, n)}: {title}")
        actor_section = f"\n{actor_summary.strip()}\n" if actor_summary and actor_summary.strip() else ""
        prompt = (COVERAGE_CRITIC_PROMPT if dev_rules else COVERAGE_CRITIC_PROMPT_GENERIC).format(
            question=question,
            current_laws="\n".join(cur_lines) or "(chưa có điều nào)",
            actor_section=actor_section,
            max_tool_calls=max(1, int(max_tool_calls)),
        )
        raw = generate(prompt, max_tokens=768)
        parsed = parse_critic_json(raw)
        critic_out = parsed
        if parsed and not parsed.get("du_can_cu", True):
            per_tool_cap = 1 if max_tool_calls >= 3 else 2
            for call in (parsed.get("tool_calls") or [])[: max(1, int(max_tool_calls))]:
                if not isinstance(call, dict):
                    continue
                found = execute_graph_tool(g, call, current_laws, embed, query_vec, relations=relations)
                executed_tools.append({"call": call, "found": found})
                kept_for_call = 0
                for nid in found:
                    if nid not in current_laws and nid not in added and len(added) < max_added:
                        added.append(nid)
                        reasons.append(f"Coverage Critic ({call.get('tool')})")
                        kept_for_call += 1
                        if kept_for_call >= per_tool_cap:
                            break

    return {
        "added": added,
        "reasons": reasons,
        "tool_calls": executed_tools,
        "critic": critic_out,
    }
