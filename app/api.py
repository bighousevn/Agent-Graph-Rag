"""FastAPI + SSE backend for the EmLaw-inspired Vietnamese Legal AI Web App.

Serves:
- Real-time 7-step LegalGraphRAG Q&A streaming over Server-Sent Events (/api/ask/stream)
- Instant search & 3-pane Law Document Viewer across all 23 legal documents (2,136 statutory articles + 337 TANDTC guidance nodes) (/api/codes, /api/laws)
- GPU readiness & automatic warmup against Modal legal-qwen (/api/gpu-status, /api/warmup)
- Built static SPA frontend (frontend/dist) with CORS enabled for standalone FE hosting too
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.service import (
    BENCHMARK_SUMMARY,
    DEMO_QUESTIONS,
    GRAPH_PATH,
    UISettings,
    check_ollama,
    load_embedder,
    load_graph,
    make_client,
    shape_trace,
    steps_for_mode,
)
from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import LEGAL_DEP, REFERS_TO
from vn_legal_graph.qa.pipeline import (
    LAW_NAMES,
    REASONING_PRESETS,
    answer_question,
    guidance_items,
    law_label,
)

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"

# Official metadata for the legal documents in our knowledge graph (including all 10 lawyer-recommended texts).
DOCUMENT_CATALOG: List[Dict[str, str]] = [
    {
        "code": "BLHS",
        "name": "Bộ luật Hình sự 2015 (hợp nhất 2025)",
        "so_hieu": "135/VBHN-VPQH",
        "ngay_ban_hanh": "05/09/2025",
        "loai": "Bộ luật",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "BLTTHS",
        "name": "Bộ luật Tố tụng hình sự 2015 (hợp nhất 2026)",
        "so_hieu": "172/2026/VBHN-LQ-VPQH",
        "ngay_ban_hanh": "01/10/2026",
        "loai": "Bộ luật",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "BLDS",
        "name": "Bộ luật Dân sự 2015",
        "so_hieu": "91/2015/QH13",
        "ngay_ban_hanh": "24/11/2015",
        "loai": "Bộ luật",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "XLVPHC",
        "name": "Luật Xử lý vi phạm hành chính (hợp nhất 2026)",
        "so_hieu": "171/2026/VBHN-LQ-VPQH",
        "ngay_ban_hanh": "30/09/2026",
        "loai": "Luật",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "ND250",
        "name": "Nghị định 250/2025/NĐ-CP về định giá tài sản trong TTHS",
        "so_hieu": "250/2025/NĐ-CP",
        "ngay_ban_hanh": "22/09/2025",
        "loai": "Nghị định",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "ND282",
        "name": "Nghị định 282/2025/NĐ-CP xử phạt VPHC ANTT & bạo lực gia đình",
        "so_hieu": "282/2025/NĐ-CP",
        "ngay_ban_hanh": "30/10/2025",
        "loai": "Nghị định",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "TTLT01",
        "name": "Thông tư liên tịch 01/2017 về tiếp nhận, giải quyết tố giác tội phạm",
        "so_hieu": "01/2017/TTLT-BCA-BQP-BTC-BNN&PTNT-VKSNDTC",
        "ngay_ban_hanh": "29/12/2017",
        "loai": "Thông tư",
        "status": "Còn hiệu lực",
        "core10": "true",
    },
    {
        "code": "THAHS",
        "name": "Luật Thi hành án hình sự 2019",
        "so_hieu": "41/2019/QH14",
        "ngay_ban_hanh": "14/06/2019",
        "loai": "Luật",
        "status": "Còn hiệu lực",
        "core10": "false",
    },
    {
        "code": "TGTG",
        "name": "Luật Thi hành tạm giữ, tạm giam 2015",
        "so_hieu": "94/2015/QH13",
        "ngay_ban_hanh": "25/11/2015",
        "loai": "Luật",
        "status": "Còn hiệu lực",
        "core10": "false",
    },
]

# All 14 official TANDTC guidance documents (8 Resolutions/VBHN + 6 Official Letters = 337 entries).
# The 3 resolutions marked core10="true" complete the 10 lawyer-recommended core texts alongside the 7 core10 statutes above.
GUIDANCE_HIGHLIGHTS: List[Dict[str, Any]] = [
    {
        "code": "NQ04_2025",
        "name": "Nghị quyết 04/2025/NQ-HĐTP về tình tiết giảm nhẹ, tăng nặng TNHS",
        "so_hieu": "04/2025/NQ-HĐTP",
        "ngay_ban_hanh": "30/09/2025",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 51,
        "core10": "true",
    },
    {
        "code": "VBHN02_2022",
        "name": "Văn bản hợp nhất 02/VBHN-TANDTC về án treo (hợp nhất NQ 02/2018 & 01/2022)",
        "so_hieu": "02/VBHN-TANDTC",
        "ngay_ban_hanh": "07/09/2022",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 42,
        "core10": "false",
    },
    {
        "code": "NQ03_2024",
        "name": "Nghị quyết 03/2024/NQ-HĐTP về thời hiệu, miễn/giảm hình phạt, hoãn, tạm đình chỉ",
        "so_hieu": "03/2024/NQ-HĐTP",
        "ngay_ban_hanh": "10/06/2024",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 40,
        "core10": "false",
    },
    {
        "code": "NQ02_2022",
        "name": "Nghị quyết 02/2022/NQ-HĐTP về bồi thường thiệt hại ngoài hợp đồng",
        "so_hieu": "02/2022/NQ-HĐTP",
        "ngay_ban_hanh": "06/09/2022",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLDS",
        "entry_count": 35,
        "core10": "true",
    },
    {
        "code": "NQ03_2020",
        "name": "Nghị quyết 03/2020/NQ-HĐTP về tội phạm tham nhũng và chức vụ",
        "so_hieu": "03/2020/NQ-HĐTP",
        "ngay_ban_hanh": "30/12/2020",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 31,
        "core10": "true",
    },
    {
        "code": "NQ06_2019",
        "name": "Nghị quyết 06/2019/NQ-HĐTP về xâm hại tình dục người dưới 18 tuổi",
        "so_hieu": "06/2019/NQ-HĐTP",
        "ngay_ban_hanh": "01/10/2019",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 31,
        "core10": "false",
    },
    {
        "code": "NQ02_2019",
        "name": "Nghị quyết 02/2019/NQ-HĐTP về tội mua bán người (Điều 150, 151 BLHS)",
        "so_hieu": "02/2019/NQ-HĐTP",
        "ngay_ban_hanh": "11/01/2019",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 24,
        "core10": "false",
    },
    {
        "code": "NQ03_2025",
        "name": "Nghị quyết 03/2025/NQ-HĐTP về chuyển tử hình thành tù chung thân (Luật 86/2025)",
        "so_hieu": "03/2025/NQ-HĐTP",
        "ngay_ban_hanh": "30/09/2025",
        "loai": "Nghị quyết",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 22,
        "core10": "false",
    },
    {
        "code": "CV250_2026",
        "name": "Công văn 250/TANDTC-PC giải đáp vướng mắc nghiệp vụ hình sự & TTHS",
        "so_hieu": "250/TANDTC-PC",
        "ngay_ban_hanh": "28/04/2026",
        "loai": "Công văn",
        "status": "Còn hiệu lực",
        "target": "BLHS · BLTTHS",
        "entry_count": 20,
        "core10": "false",
    },
    {
        "code": "CV89_2020",
        "name": "Công văn 89/TANDTC-PC giải đáp vướng mắc hình sự và tố tụng hình sự",
        "so_hieu": "89/TANDTC-PC",
        "ngay_ban_hanh": "30/06/2020",
        "loai": "Công văn",
        "status": "Còn hiệu lực",
        "target": "BLHS · BLTTHS",
        "entry_count": 14,
        "core10": "false",
    },
    {
        "code": "CV163_2024",
        "name": "Công văn 163/TANDTC-PC giải đáp một số vướng mắc trong xét xử hình sự",
        "so_hieu": "163/TANDTC-PC",
        "ngay_ban_hanh": "10/09/2024",
        "loai": "Công văn",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 9,
        "core10": "false",
    },
    {
        "code": "CV196_2023",
        "name": "Công văn 196/TANDTC-PC giải đáp vướng mắc về hình sự và tố tụng hình sự",
        "so_hieu": "196/TANDTC-PC",
        "ngay_ban_hanh": "03/10/2023",
        "loai": "Công văn",
        "status": "Còn hiệu lực",
        "target": "BLHS · BLTTHS",
        "entry_count": 8,
        "core10": "false",
    },
    {
        "code": "CV64_2019",
        "name": "Công văn 64/TANDTC-PC giải đáp nghiệp vụ (phân biệt dân sự – hình sự...)",
        "so_hieu": "64/TANDTC-PC",
        "ngay_ban_hanh": "03/04/2019",
        "loai": "Công văn",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 8,
        "core10": "false",
    },
    {
        "code": "CV01_2026",
        "name": "Công văn 01/TANDTC-PC về dao có tính sát thương cao (Luật Vũ khí 2024)",
        "so_hieu": "01/TANDTC-PC",
        "ngay_ban_hanh": "05/01/2026",
        "loai": "Công văn",
        "status": "Còn hiệu lực",
        "target": "BLHS",
        "entry_count": 2,
        "core10": "false",
    },
]

UPDATED_BENCHMARK = list(BENCHMARK_SUMMARY) + [
    {
        "Phiên bản": "Qwen3.6-35B-A3B (v4 — 23 văn bản, 0 rule Hop-2)",
        "Đạt (ok)": 82,
        "Cần hỏi": 19,
        "Sai (not)": 5,
        "% Đạt / 106": "77.4%",
        "Chính xác câu rõ": "94.3%",
    }
]


class _AppState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embed_lock = threading.Lock()
        self._graph: Optional[HierarGraph] = None
        self._embed_fn = None
        self._embed_mem: Dict[str, Any] = {}
        self._law_index: List[Dict[str, Any]] = []
        self._law_by_key: Dict[str, str] = {}

    def get_graph(self) -> HierarGraph:
        if self._graph is None:
            with self._lock:
                if self._graph is None:
                    gpath = os.getenv("GRAPH_PATH", str(ROOT / GRAPH_PATH))
                    self._graph = load_graph(gpath)
                    from vn_legal_graph.graph.legal_links import enrich_legal_links

                    enrich_legal_links(self._graph)
                    self._build_law_index(self._graph)
        return self._graph

    def _build_law_index(self, g: HierarGraph) -> None:
        items: List[Dict[str, Any]] = []
        by_key: Dict[str, str] = {}
        for nid in g.nodes_of("Law"):
            d = g.node(nid)
            code = str(d.get("bo_luat", "BLHS")).upper()
            entry = f"{d.get('entry', '')}{d.get('suffix', '') or ''}".strip()
            title = str(d.get("title") or "").strip()
            desc = str(d.get("description") or "")
            g_cnt = len(guidance_items(g, nid))
            key = f"{code}:{entry.lower()}"
            by_key[key] = nid
            items.append({
                "node_id": nid,
                "code": code,
                "code_name": LAW_NAMES.get(code, code),
                "entry": entry,
                "entry_num": int(d.get("entry")) if str(d.get("entry", "")).isdigit() else 9999,
                "label": law_label(g, nid),
                "title": title,
                "snippet": desc[:260].replace("\n", " "),
                "guidance_count": g_cnt,
                "search_blob": _norm(f"{code} {LAW_NAMES.get(code, code)} điều {entry} {title} {desc[:500]}"),
            })
        items.sort(key=lambda x: (x["code"], x["entry_num"], x["entry"]))
        self._law_index = items
        self._law_by_key = by_key

    def get_embed(self):
        if self._embed_fn is None:
            with self._lock:
                if self._embed_fn is None:
                    raw_embed = load_embedder()

                    def safe_embed(text: str):
                        if text in self._embed_mem:
                            return self._embed_mem[text]
                        with self._embed_lock:
                            if text in self._embed_mem:
                                return self._embed_mem[text]
                            vec = raw_embed(text)
                            if len(self._embed_mem) < 4096:
                                self._embed_mem[text] = vec
                            return vec

                    self._embed_fn = safe_embed
        return self._embed_fn

    def preload(self) -> None:
        from vn_legal_graph.qa.pipeline import general_title_index

        g = self.get_graph()
        embed = self.get_embed()
        # Guidance vectors are pre-computed statically in hierargraph.pkl;
        # warm only the general-title index at startup.
        general_title_index(g, embed)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


state = _AppState()

app = FastAPI(title="LegalGraphRAG — Trợ lý Pháp luật Hình sự AI", version="4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=5000)
    mode: str = Field(default="full", description="full | web_fast | m1_m2_m3 | v2")
    allowed_codes: Optional[List[str]] = Field(default=None)


def _ui_settings() -> UISettings:
    s = UISettings.from_env()
    if s.model == "qwen3:8b-q8_0" and not s.is_local:
        s.model = "qwen3.6:35b-a3b"
    return s


# ---- Admin review queue for the ontology checks (scripts/build_ontology.py) ----
# Reading is open; recording a decision needs the ADMIN_TOKEN environment
# variable on the server and the same value in the X-Admin-Token header (no
# token set = decisions disabled). Decisions are only recorded; the graph is
# changed by rebuilding it, never by this endpoint.
ONTOLOGY_DIR = ROOT / "outputs" / "ontology"


class ReviewDecision(BaseModel):
    index: int = Field(..., ge=0)
    quyet_dinh: str = Field(..., pattern="^(duyet|tu_choi|can_sua)$")
    ghi_chu: str = Field(default="", max_length=1000)


def _review_queue() -> List[Dict[str, Any]]:
    path = ONTOLOGY_DIR / "validation_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _review_decisions() -> Dict[str, Any]:
    path = ONTOLOGY_DIR / "review_decisions.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@app.get("/api/admin/review")
def api_admin_review() -> Dict[str, Any]:
    queue, decided = _review_queue(), _review_decisions()
    return {"items": [{**it, "index": i, "quyet_dinh": decided.get(str(i))} for i, it in enumerate(queue)],
            "con_cho": sum(1 for i in range(len(queue)) if str(i) not in decided)}


@app.post("/api/admin/review")
def api_admin_decide(req: ReviewDecision, x_admin_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token or x_admin_token != token:
        raise HTTPException(status_code=403, detail="admin token required")
    queue = _review_queue()
    if req.index >= len(queue):
        raise HTTPException(status_code=404, detail="no such item")
    decided = _review_decisions()
    decided[str(req.index)] = {"quyet_dinh": req.quyet_dinh, "ghi_chu": req.ghi_chu,
                               "thoi_gian": time.strftime("%Y-%m-%dT%H:%M:%S")}
    ONTOLOGY_DIR.mkdir(parents=True, exist_ok=True)
    (ONTOLOGY_DIR / "review_decisions.json").write_text(json.dumps(decided, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"ok": True, "index": req.index}


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    g = state.get_graph()
    counts: Dict[str, int] = {}
    guid_total = 0
    for nid in g.nodes_of("Law"):
        c = str(g.node(nid).get("bo_luat", "BLHS")).upper()
        counts[c] = counts.get(c, 0) + 1
        guid_total += len(guidance_items(g, nid))
    s = _ui_settings()
    st_info = g.stats()
    return {
        "ok": True,
        "model": s.model,
        "nodes": {
            "law": len(g.nodes_of("Law")),
            "guidance": len(g.nodes_of("Guidance")),
            "crime": len(g.nodes_of("Crime")),
            "case": len(g.nodes_of("Case")),
            "cluster": len(g.nodes_of("Cluster")),
        },
        "edges": st_info.get("edges", {}),
        "law_counts": counts,
        "guidance_attachments": guid_total,
    }


@app.get("/api/gpu-status")
def api_gpu_status() -> Dict[str, Any]:
    s = _ui_settings()
    ready, msg = check_ollama(s)
    return {"ready": ready, "message": msg, "model": s.model}


@app.post("/api/warmup")
def api_warmup() -> Dict[str, Any]:
    """Trigger non-blocking GPU container warmup on Modal."""
    s = _ui_settings()

    def _ping():
        try:
            check_ollama(s)
        except Exception:
            pass

    threading.Thread(target=_ping, daemon=True).start()
    return {"warming": True, "model": s.model}


@app.get("/api/codes")
def api_codes() -> Dict[str, Any]:
    g = state.get_graph()
    counts: Dict[str, int] = {}
    for nid in g.nodes_of("Law"):
        c = str(g.node(nid).get("bo_luat", "BLHS")).upper()
        counts[c] = counts.get(c, 0) + 1
    docs = [{**d, "article_count": counts.get(d["code"], 0)} for d in DOCUMENT_CATALOG]
    return {
        "documents": docs,
        "guidance": GUIDANCE_HIGHLIGHTS,
        "summary": {
            "total_documents": len(docs) + len(GUIDANCE_HIGHLIGHTS),
            "statutory_count": len(docs),
            "guidance_count": len(GUIDANCE_HIGHLIGHTS),
            "guidance_entries": sum(int(g.get("entry_count", 0)) for g in GUIDANCE_HIGHLIGHTS),
        },
    }


@app.get("/api/laws")
def api_laws(
    q: str = Query(default="", max_length=200),
    code: str = Query(default=""),
    limit: int = Query(default=40, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    state.get_graph()
    items = state._law_index
    code_up = code.strip().upper()
    if code_up and code_up != "ALL":
        items = [x for x in items if x["code"] == code_up]
    qn = _norm(q)
    if qn:
        tokens = [t for t in re.split(r"\s+", qn) if t]
        exact_num = re.fullmatch(r"(?:điều\s+)?(\d+[a-z]?)", qn)
        scored = []
        for x in items:
            if exact_num and x["entry"].lower() == exact_num.group(1):
                scored.append((100, x))
            elif all(t in x["search_blob"] for t in tokens):
                score = 20 if qn in _norm(x["title"]) else 10
                if qn in _norm(x["label"]):
                    score += 30
                scored.append((score, x))
        scored.sort(key=lambda p: (-p[0], p[1]["code"], p[1]["entry_num"]))
        items = [x for _, x in scored]
    total = len(items)
    page = [
        {
            "code": x["code"],
            "code_name": x["code_name"],
            "entry": x["entry"],
            "label": x["label"],
            "title": x["title"],
            "snippet": x["snippet"],
            "guidance_count": x["guidance_count"],
        }
        for x in items[offset : offset + limit]
    ]
    return {"total": total, "items": page}


@app.get("/api/laws/{code}/{entry}")
def api_law_detail(code: str, entry: str) -> Dict[str, Any]:
    g = state.get_graph()
    key = f"{code.strip().upper()}:{entry.strip().lower()}"
    nid = state._law_by_key.get(key)
    if not nid:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy {code} Điều {entry}")
    d = g.node(nid)
    related: List[Dict[str, str]] = []
    seen = set()
    for rel_type in (LEGAL_DEP, REFERS_TO):
        for nbr in list(g.neighbors(nid, rel_type)) + list(g.predecessors(nid, rel_type)):
            if nbr in seen or nbr == nid:
                continue
            nd = g.node(nbr)
            if nd.get("node_type") != "Law":
                continue
            seen.add(nbr)
            related.append({
                "code": str(nd.get("bo_luat", "BLHS")).upper(),
                "entry": f"{nd.get('entry', '')}{nd.get('suffix', '') or ''}",
                "label": law_label(g, nbr),
                "title": str(nd.get("title") or ""),
                "relation": "Liên kết nghiệp vụ" if rel_type == LEGAL_DEP else "Dẫn chiếu trực tiếp",
            })
            if len(related) >= 16:
                break
    return {
        "code": str(d.get("bo_luat", "BLHS")).upper(),
        "code_name": LAW_NAMES.get(str(d.get("bo_luat", "BLHS")).upper(), str(d.get("bo_luat", "BLHS"))),
        "entry": f"{d.get('entry', '')}{d.get('suffix', '') or ''}",
        "label": law_label(g, nid),
        "title": str(d.get("title") or ""),
        "text": str(d.get("description") or ""),
        "crimes": list(d.get("crimes") or []),
        "guidance": [
            {"id": it.get("id", ""), "text": it.get("text", "")}
            for it in guidance_items(g, nid)
        ],
        "related": related,
    }


@app.get("/api/demo-questions")
def api_demo_questions() -> Dict[str, Any]:
    extra = [
        {
            "title": "Bồi thường thiệt hại ngoài hợp đồng & tai nạn giao thông (BLDS + NQ 02/2022)",
            "text": "Người gây tai nạn giao thông gây thương tích dưới 61% thì có phải bồi thường chi phí điều trị và tổn thất tinh thần theo Bộ luật Dân sự không?",
        },
        {
            "title": "Công an xã tiếp nhận đơn tố giác tội phạm bao lâu phải chuyển? (BLTTHS + TTLT 01/2017)",
            "text": "Tôi nộp đơn tố giác tội phạm tại Công an xã thì thời hạn chuyển hồ sơ và thời hạn giải quyết tố giác tối đa là bao lâu?",
        },
    ]
    demos = [{"title": d["title"], "text": d["text"]} for d in DEMO_QUESTIONS] + extra
    return {"demos": demos, "benchmark": UPDATED_BENCHMARK}


def _sse_line(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/ask/stream")
def api_ask_stream(req: AskRequest) -> StreamingResponse:
    mode = req.mode if req.mode in REASONING_PRESETS else "web_fast"
    g = state.get_graph()
    embed = state.get_embed()
    settings = _ui_settings()
    client = make_client(settings)

    ev_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    t0 = time.time()

    def progress(step: str, info: Dict[str, Any]) -> None:
        ev_q.put({
            "event": "step",
            "step": step,
            "info": info,
            "elapsed_ms": int((time.time() - t0) * 1000),
        })

    def on_token(delta: str) -> None:
        if delta:
            ev_q.put({"event": "token", "delta": delta})

    def on_token_reset() -> None:
        ev_q.put({"event": "token_reset"})

    def worker() -> None:
        try:
            preset = dict(REASONING_PRESETS.get(mode, {}))
            if mode == "full":
                preset["parallel_workers"] = 8
            if req.allowed_codes:
                preset["allowed_codes"] = req.allowed_codes
            trace = answer_question(
                g,
                req.question.strip(),
                client.generate,
                embed,
                cfg=preset or None,
                progress=progress,
                on_token=on_token,
                on_token_reset=on_token_reset,
            )
            shaped = shape_trace(g, trace, seconds=round(time.time() - t0, 2), reasoning_mode=mode)
            # Strip bulky raw prompt internals not needed by FE
            shaped.pop("trace", None)
            # Attach structured citation links for 1-click Law Viewer
            raw_cites = (trace.get("tra_loi") or {}).get("dieu_luat") or []
            cite_objs = []
            for c in raw_cites:
                if not isinstance(c, dict):
                    continue
                from vn_legal_graph.qa.scoring import norm_law
                code = norm_law(c.get("luat", ""))
                dieu = str(c.get("dieu", "")).strip()
                cite_objs.append({
                    "code": code,
                    "dieu": dieu,
                    "khoan": str(c.get("khoan") or "").strip(),
                    "diem": str(c.get("diem") or "").strip(),
                    "luat": str(c.get("luat") or "").strip(),
                    "trich_dan": str(c.get("trich_dan") or "").strip(),
                    "exists": f"{code}:{dieu.lower()}" in state._law_by_key,
                })
            shaped["citation_details"] = cite_objs
            ev_q.put({
                "event": "done",
                "elapsed_ms": int((time.time() - t0) * 1000),
                "result": shaped,
            })
        except Exception as exc:  # noqa: BLE001
            ev_q.put({"event": "error", "message": str(exc)})
        finally:
            ev_q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        steps = [{"id": sid, "label": lbl} for sid, lbl in steps_for_mode(mode)]
        yield _sse_line({"event": "start", "mode": mode, "steps": steps})
        while True:
            try:
                item = ev_q.get(timeout=10.0)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                break
            yield _sse_line(item)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# Mount built React SPA if present
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
