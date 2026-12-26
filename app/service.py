"""Backend of the web UI (app/ui.py): loads the graph and the embedder,
talks to Ollama / Modal, and turns answer_question's trace into what the page shows.

No .env is read: the UI has its own LLM settings (UISettings, overridable
with UI_LLM_BASE_URL / UI_LLM_MODEL), so the key in .env is never loaded.
For Qwen on Modal (modal_app.py), UI_LLM_BASE_URL is its URL and
MODAL_PROXY_KEY / MODAL_PROXY_SECRET its proxy auth token.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.qa.pipeline import (
    LAW_NAMES,
    REASONING_PRESETS,
    answer_question,
    guidance_items,
    law_label,
)
from vn_legal_graph.qa.scoring import load_questions, norm_law, question_text

GRAPH_PATH = "outputs/hierargraph.pkl"
QUESTIONS_PATH = "data/raw/questions.xlsx"
V3_RESULTS_JSON = "outputs/answers_qwen3.6_35b-a3b_reasoning_106_v3.json"
V3_RESULTS_XLSX = "outputs/answers_qwen3.6_35b-a3b_reasoning_106_v3.xlsx"

# The four progress steps of baseline answer_question, in order.
STEPS = [
    ("dien_dat_lai", "Diễn đạt lại câu hỏi"),
    ("tim_dieu", "Tìm điều luật ứng viên"),
    ("tham_dinh", "Thẩm định từng điều"),
    ("tra_loi", "Viết câu trả lời"),
]

# Full 7-step progress list when v3 Legal Reasoning is active (high-level Vietnamese).
STEPS_REASONING = [
    ("dien_dat_lai", "Bước 1 · Chuẩn hóa câu hỏi sang ngôn ngữ pháp lý"),
    ("tim_dieu", "Bước 2 · Tìm điều luật từ 4 hướng (Vòng 1)"),
    ("tham_dinh", "Bước 3 · Sàng lọc điều kiện từng điều"),
    ("hop2", "Bước 4 · Rà soát lỗ hổng & mở rộng trên đồ thị (Vòng 2)"),
    ("symbolic", "Bước 5 · Suy luận ký hiệu theo luật phần chung & lộ trình chứng minh"),
    ("tra_loi", "Bước 6 · Suy luận theo chuẩn luật sư (IRAC) & viết câu trả lời"),
    ("cove", "Bước 7 · Hậu kiểm 2 tầng & kiểm chứng độc lập (CoVe)"),
]

REASONING_MODE_LABELS = {
    "full": "Đầy đủ v3 (Đồ thị vòng 2 + Quy tắc cứng + Suy luận IRAC + Kiểm chứng CoVe)",
    "full_ky_hieu": "Đầy đủ + bộ máy suy luận ký hiệu (luật phần chung, lộ trình chứng minh)",
    "full_tu_van": "Đầy đủ + phiếu yếu tố & tìm luật theo bản nháp (kiểu JurisMA)",
    "full_l4l": "Đầy đủ + kiểm tra hình thức kiểu L4L (hai bên trích dữ kiện, bộ giải Z3, lộ trình chứng minh)",
    "full_l4l_tu_van": "Đầy đủ + L4L + phiếu yếu tố & tìm luật theo bản nháp (hệ chính của khóa luận)",
    "m1_m2_m3": "Suy luận nhanh (Đồ thị vòng 2 + Quy tắc cứng + IRAC, bỏ CoVe)",
    "m1_m2": "Chỉ mở rộng đồ thị (PPR + rà soát vòng 2)",
    "v2": "Cơ bản v2 (truy xuất 1 vòng, không tầng suy luận mới)",
}

# Featured demo questions (real 106-question FB cases that showcase full reasoning).
DEMO_QUESTIONS: List[Dict[str, str]] = [
    {
        "title": "⭐ Demo Đánh bạc 55tr xuống khung 1 hưởng án treo (STT 59)",
        "text": "Cho e hỏi bị khởi tố k2 tội đánh bạc tien tang 55tr có các tình tiết giảm nhẹ thì có đc xử xuống khung 1 hưởng án treo ko ạ",
        "answer": "",
        "url": "",
    },
    {
        "title": "⭐ Demo Tuyên án 15 tháng giam 5 tháng có được xét giảm không (STT 61)",
        "text": "Mn cho e xin hỏi tòa tuyên án 15thang tù mà chồng e giam đc 5 tháng rồi.còn 10tháng nữa cho e hỏi chuẩn bị chuyển chồng e vào trại giam tỉnh thì có đc xét giảm thêm ko ah.án trộm cắp",
        "answer": "",
        "url": "",
    },
    {
        "title": "⭐ Demo Tù 6 tháng bao lâu được xóa án tích (STT 53)",
        "text": "Các cao nhân cho e hỏi tội môi giới mại dâm đi tù 6 tháng ở khoản 1 thì bao lâu được xoá án tích ạ",
        "answer": "",
        "url": "",
    },
    {
        "title": "⭐ Demo Án mới xử 10 ngày bên kia chưa trả bồi thường (STT 38)",
        "text": "Các anh chị luật sư cho e hỏi vụ án hình sự của e mới sử song 10 ngày mà nhà bên kia cố tình ko trả tiền bồi thường thì e lên làm thế nào để đòi đc tiền ạ ,e cảm ơn",
        "answer": "",
        "url": "",
    },
]

# 5-version benchmark summary on the 106 real Facebook questions (for Tab 3).
BENCHMARK_SUMMARY = [
    {"Phiên bản": "Qwen3-8B (gốc)", "Đạt (ok)": 39, "Cần hỏi": 37, "Sai (not)": 30, "% Đạt / 106": "36.8%", "Chính xác câu rõ": "56.5%"},
    {"Phiên bản": "Qwen3.5-9B (gốc)", "Đạt (ok)": 47, "Cần hỏi": 32, "Sai (not)": 27, "% Đạt / 106": "44.3%", "Chính xác câu rõ": "63.5%"},
    {"Phiên bản": "Qwen3.6-35B-A3B (gốc)", "Đạt (ok)": 59, "Cần hỏi": 32, "Sai (not)": 15, "% Đạt / 106": "55.7%", "Chính xác câu rõ": "79.7%"},
    {"Phiên bản": "Qwen3.6-35B-A3B (v2 — fix truy xuất & prompt)", "Đạt (ok)": 73, "Cần hỏi": 22, "Sai (not)": 11, "% Đạt / 106": "68.9%", "Chính xác câu rõ": "86.9%"},
    {"Phiên bản": "Qwen3.6-35B-A3B (v3 — Đầy đủ Tầng Suy luận)", "Đạt (ok)": 85, "Cần hỏi": 19, "Sai (not)": 2, "% Đạt / 106": "80.2%", "Chính xác câu rõ": "97.7%"},
]

ROUTE_NAMES = {
    "llm_doan_toi": "đoán tội danh",
    "huong_dan": "văn bản hướng dẫn",
    "van_ban_luat": "toàn văn điều luật",
    "van_de_phap_ly": "vấn đề pháp lý",
    "truc_tiep": "án tương tự",
    "qua_cum": "cụm án",
    "an_tuong_tu": "án tương tự",
}


def steps_for_mode(reasoning_mode: str) -> List[Tuple[str, str]]:
    """Return the active progress steps for a given reasoning_mode preset."""
    preset = REASONING_PRESETS.get(reasoning_mode, {})
    if not preset:
        return list(STEPS)
    active = [("dien_dat_lai", STEPS_REASONING[0][1]),
              ("tim_dieu", STEPS_REASONING[1][1]),
              ("tham_dinh", STEPS_REASONING[2][1])]
    if preset.get("use_adaptive_hop2") or preset.get("use_ppr_links"):
        active.append(STEPS_REASONING[3])
    # The symbolic step runs only with the development rules (pipeline DEFAULTS["dev_rules"]).
    from vn_legal_graph.qa.pipeline import DEFAULTS as _QA_DEFAULTS

    if preset.get("symbolic_engine") or preset.get("l4l_engine") or (preset.get("use_symbolic") and preset.get("dev_rules", _QA_DEFAULTS["dev_rules"])):
        active.append(STEPS_REASONING[4])
    active.append(STEPS_REASONING[5])
    if preset.get("use_cove_verifier"):
        active.append(STEPS_REASONING[6])
    return active


@dataclass
class UISettings:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3:8b-q8_0"  # the model of the Kaggle runs, so their cache is reused
    timeout: int = 600
    cache_dir: str = ".cache/llm"
    proxy_key: str = ""
    proxy_secret: str = ""

    @classmethod
    def from_env(cls) -> "UISettings":
        return cls(
            base_url=os.getenv("UI_LLM_BASE_URL", cls.base_url),
            model=os.getenv("UI_LLM_MODEL", cls.model),
            proxy_key=os.getenv("MODAL_PROXY_KEY", ""),
            proxy_secret=os.getenv("MODAL_PROXY_SECRET", ""),
        )

    @property
    def headers(self) -> Dict[str, str]:
        from vn_legal_graph.config import proxy_headers

        return proxy_headers(self.proxy_key, self.proxy_secret)

    @property
    def is_local(self) -> bool:
        return bool(re.match(r"https?://(127\.0\.0\.1|localhost)(:|/|$)", self.base_url))


def make_client(s: UISettings):
    """An LLMClient for Ollama at temperature 0, like the Kaggle runs."""
    from vn_legal_graph.config import AppConfig, LLMConfig
    from vn_legal_graph.llm import LLMClient

    llm = LLMConfig(base_url=s.base_url, api_key="ollama", model=s.model, temperature=0.0,
                    timeout=s.timeout, provider="ollama", headers=s.headers)
    return LLMClient(AppConfig(llm=llm, cache_dir=s.cache_dir))


def check_ollama(s: UISettings, get: Optional[Callable] = None) -> Tuple[bool, str]:
    """(ready, message): the server answers and has the model. On Modal a
    stopped GPU takes a minute or two to start; this request also starts it."""
    import requests

    get = get or requests.get
    root = re.sub(r"/v1/?$", "", s.base_url.rstrip("/"))
    try:
        resp = get(f"{root}/api/tags", timeout=5, headers=s.headers)
        if getattr(resp, "status_code", 200) in (401, 403):
            return False, "Modal từ chối: kiểm tra MODAL_PROXY_KEY / MODAL_PROXY_SECRET."
        tags = resp.json()
    except Exception:  # noqa: BLE001 - any failure means "not reachable"
        if s.is_local:
            return False, f"Không kết nối được Ollama ở {root}. Hãy chạy `ollama serve`."
        return False, f"{root} chưa trả lời: GPU trên Modal có thể đang khởi động (1–2 phút). Bấm Kiểm tra lại."
    names = {m.get("name") for m in tags.get("models", [])}
    if s.model not in names:
        return False, f"Ollama chưa có model {s.model}. Hãy chạy `ollama pull {s.model}`."
    return True, f"{'Ollama' if s.is_local else 'Modal'} sẵn sàng · {s.model}"


def load_graph(path: str = GRAPH_PATH) -> HierarGraph:
    return HierarGraph.load(path)


def load_embedder():
    """The embedding function the experiments use (bkai, disk cache)."""
    from vn_legal_graph.config import EmbeddingConfig
    from vn_legal_graph.embedding import CachedEmbedder, embedder_from_config

    cfg = EmbeddingConfig()
    return CachedEmbedder(embedder_from_config(cfg), cfg.model_name).encode_long_text


def sample_questions(path: str = QUESTIONS_PATH, n: int = 12) -> List[Dict]:
    """Featured v3 demo questions followed by the first n test questions
    (lawyer's answer kept apart for comparison only)."""
    items = list(DEMO_QUESTIONS)
    if os.path.exists(path):
        items.extend(
            {"title": q["title"], "text": question_text(q), "answer": q.get("answer") or "", "url": q.get("url") or ""}
            for q in load_questions(path)[:n]
        )
    return items


def citation_label(c: Dict) -> str:
    """The graph's label of a cited article, e.g. "BLHS Điều 321"."""
    code = norm_law(c.get("luat", ""))
    return f"{LAW_NAMES.get(code, code)} Điều {str(c.get('dieu', '')).strip()}"


def citation_text(c: Dict) -> str:
    parts = [f"Điều {c.get('dieu', '')}"]
    if c.get("khoan"):
        parts.append(f"khoản {c['khoan']}")
    if c.get("diem"):
        parts.append(f"điểm {c['diem']}")
    return " ".join(parts) + f" {c.get('luat', '')}".rstrip()


def law_cards(g: HierarGraph, trace: Dict) -> List[Dict]:
    """One card per article shown to the model, in the order it saw them."""
    index = {law_label(g, n): n for n in g.nodes_of("Law")}
    cited = {citation_label(c) for c in trace["tra_loi"].get("dieu_luat", []) if isinstance(c, dict)}
    routes = trace["truy_xuat"]["tuyen"]
    hop2_added = set((trace.get("hop2") or {}).get("added") or [])
    cards = []
    for label in trace["dieu_dung_de_tra_loi"]:
        node = index.get(label)
        if node is None:
            continue
        d = g.node(node)
        judge = trace["judge"].get(label, {})
        found_routes = [ROUTE_NAMES.get(r, r) for r, found in routes.items() if label in found]
        if label in hop2_added and "mở rộng vòng 2" not in found_routes:
            found_routes.append("mở rộng vòng 2")
        cards.append({
            "label": label,
            "title": d.get("title") or "",
            "ap_dung": bool(judge.get("ap_dung")),
            "cach_tham_dinh": judge.get("cach", ""),
            "routes": found_routes,
            "from_hop2": label in hop2_added,
            "duoc_trich": label in cited,
            "text": d.get("description") or "",
            "yeu_to": list(d.get("judge_dep") or []),
            "dung": list(judge.get("dung") or []),
            "sai": list(judge.get("sai") or []),
            "huong_dan": [{"id": it.get("id", ""), "text": it.get("text", "")} for it in guidance_items(g, node)],
        })
    return cards


def shape_trace(g: HierarGraph, trace: Dict, seconds: float = 0.0, reasoning_mode: str = "v2") -> Dict:
    """Shape a raw answer_question trace (live or pre-recorded v3) for UI rendering."""
    answer = trace.get("tra_loi") or {}
    irac_raw = answer.get("suy_luan_irac")
    irac = dict(irac_raw) if isinstance(irac_raw, dict) else {}
    if answer.get("kiem_tra_so_lieu"):
        irac.setdefault("kiem_tra_so_lieu", answer["kiem_tra_so_lieu"])
    return {
        "answer": answer.get("cau_tra_loi", ""),
        "crimes": [x for x in (answer.get("toi_danh") or []) if str(x).strip()],
        "citations": [citation_text(c) for c in (answer.get("dieu_luat") or []) if isinstance(c, dict)],
        "citation_checks": trace.get("kiem_tra_trich_dan") or [],
        "cards": law_cards(g, trace),
        "irac": irac,
        "hop2": trace.get("hop2"),
        "symbolic": trace.get("kiem_chung_so_lieu") or [],
        "proof": trace.get("suy_luan_ky_hieu"),
        "cove": trace.get("cove_verifier"),
        "reasoning_mode": reasoning_mode,
        "parse_error": bool(trace.get("tra_loi_loi")),
        "seconds": seconds,
        "trace": trace,
    }


def ask(
    g: HierarGraph,
    question: str,
    generate: Callable,
    embed: Callable,
    progress: Optional[Callable[[str, Dict], None]] = None,
    reasoning_mode: str = "v2",
    cfg: Optional[Dict] = None,
) -> Dict:
    """Answer one question with the chosen reasoning preset and shape the
    result for the page."""
    merged_cfg = {**REASONING_PRESETS.get(reasoning_mode, {}), **(cfg or {})}
    start = time.time()
    trace = answer_question(g, question, generate, embed, cfg=merged_cfg or None, progress=progress)
    return shape_trace(g, trace, seconds=time.time() - start, reasoning_mode=reasoning_mode)


def load_v3_benchmark_results(
    json_path: str = V3_RESULTS_JSON, xlsx_path: str = V3_RESULTS_XLSX
) -> List[Dict]:
    """Load the pre-run 106-question v3 results (plus estimated grades/notes if
    available) for offline inspection in Tab 3."""
    if not os.path.exists(json_path):
        return []
    items = json.load(open(json_path, encoding="utf-8"))
    grades_by_id: Dict[str, Dict] = {}
    if os.path.exists(xlsx_path):
        try:
            import openpyxl

            wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
            ws = wb.active
            for row in ws.iter_rows(min_row=2, values_only=True):
                if not row or row[0] is None or len(row) < 14:
                    continue
                code = str(row[1]).strip()
                stt_orig = row[21] if len(row) >= 22 and row[21] is not None else row[0]
                grades_by_id[code] = {
                    "stt": int(stt_orig),
                    "grade": str(row[11] or "").strip().lower(),
                    "note": str(row[13] or "").strip(),
                }
            wb.close()
        except Exception:  # noqa: BLE001 - optional metadata
            pass

    out: List[Dict] = []
    for idx, item in enumerate(items, 1):
        code = str(item.get("id", idx))
        meta = grades_by_id.get(code, {"stt": idx, "grade": "", "note": ""})
        out.append({
            "stt": meta["stt"],
            "id": code,
            "question": item.get("cau_hoi", ""),
            "grade": meta["grade"],
            "note": meta["note"],
            "trace": item,
        })
    out.sort(key=lambda x: x["stt"])
    return out
