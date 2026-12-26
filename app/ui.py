"""Web UI: Vietnamese LegalGraphRAG Q&A with Neuro-Symbolic Legal Reasoning (v4).

    .venv/bin/streamlit run app/ui.py      (or ./run_ui.sh)

Tab "Hỏi–đáp" runs the live Q&A + Legal Reasoning pipeline (Hop-1, Auditor,
Hop-2 PPR + Coverage Critic, Symbolic Pre-Calculator, IRAC Syllogism, and
Two-Tier Citation + Factored CoVe Verification).
Tab "Kết quả thí nghiệm" explores the benchmark progression and
all 106 pre-run reasoning traces offline.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # graph, questions and caches are read from repo-relative paths

import streamlit as st  # noqa: E402

from app import service  # noqa: E402

st.set_page_config(page_title="Trợ lý pháp luật Việt Nam · LegalGraphRAG v4", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Đang nạp bản đồ tri thức pháp luật…")
def graph():
    return service.load_graph()


@st.cache_resource(show_spinner="Đang nạp model embedding tiếng Việt…")
def embedder():
    return service.load_embedder()


@st.cache_resource
def client(base_url: str, model: str):
    s = service.UISettings.from_env()
    return service.make_client(service.UISettings(base_url=base_url, model=model,
                                                  proxy_key=s.proxy_key, proxy_secret=s.proxy_secret))


@st.cache_data
def samples():
    return service.sample_questions()


@st.cache_data
def benchmark_rows():
    return service.load_v3_benchmark_results()


# ---- sidebar: settings, reasoning preset and status ----------------------
defaults = service.UISettings.from_env()
with st.sidebar:
    st.header("⚙️ Cấu hình")
    mode_keys = list(service.REASONING_MODE_LABELS.keys())
    reasoning_mode = st.selectbox(
        "Chế độ suy luận",
        mode_keys,
        index=0,  # default: "full" (v3 Legal Reasoning)
        format_func=lambda k: service.REASONING_MODE_LABELS[k],
    )
    st.divider()
    model = st.text_input("Model Ollama", defaults.model)
    base_url = st.text_input("Địa chỉ Ollama / Modal", defaults.base_url)
    settings = service.UISettings(base_url=base_url, model=model,
                                  proxy_key=defaults.proxy_key, proxy_secret=defaults.proxy_secret)
    if not settings.is_local:
        st.caption("Qwen chạy trên Modal" + (" (đã nạp token)" if settings.headers else " — chưa có MODAL_PROXY_KEY/SECRET"))
    ready, status_msg = service.check_ollama(settings)
    (st.success if ready else st.error)(status_msg)
    if st.button("Kiểm tra lại kết nối"):
        st.rerun()

    st.divider()
    g = graph()
    st_info = g.stats()
    nodes = st_info["nodes"]
    edges = st_info["edges"]
    st.markdown("**Bản đồ tri thức (HierarGraph · 23 văn bản tĩnh)**")
    st.caption(
        "Kho luật: 9 văn bản quy phạm (2.136 nút Law) · 14 Nghị quyết/Công văn TANDTC (337 nút Guidance)"
    )
    st.caption(
        f"Nút: Điều luật {nodes.get('Law', 0):,} · Hướng dẫn {nodes.get('Guidance', 0):,} · Tội danh {nodes.get('Crime', 0):,} · "
        f"Bản án {nodes.get('Case', 0):,} · Cụm án {nodes.get('Cluster', 0):,}".replace(",", ".")
    )
    qa_edges = (
        edges.get("RELATED_CRIME", 0)
        + edges.get("REFERS_TO", 0)
        + edges.get("LEGAL_DEP", 0)
        + edges.get("INTERPRETS", 0)
    )
    st.caption(
        f"Cạnh hỏi–đáp ({qa_edges:,}): Nối tội {edges.get('RELATED_CRIME', 0)} · "
        f"Dẫn chiếu {edges.get('REFERS_TO', 0)} · Nghiệp vụ {edges.get('LEGAL_DEP', 0)} · "
        f"Giải thích {edges.get('INTERPRETS', 0)}".replace(",", ".")
    )

st.title("⚖️ Trợ lý Pháp luật Hình sự — LegalGraphRAG v4")
st.caption(
    "Hệ thống Hỏi–Đáp trên Đồ thị Tri thức Pháp luật Việt Nam tích hợp Tầng Suy luận "
    "(Mở rộng đa chặng · Quy tắc cứng · Tam đoạn luận IRAC · Kiểm chứng độc lập CoVe)"
)

tab_qa, tab_results, tab_case = st.tabs(["💬 Hỏi–đáp trực tiếp", "📊 Kết quả thí nghiệm (106 câu)", "📁 Hỏi án"])


# ---- shared result renderer (used by both live Q&A and offline 106 viewer) -
def show_result(result: dict):
    st.subheader("📝 Câu trả lời")
    if result["parse_error"] or not result["answer"]:
        st.warning("Model không trả về câu trả lời đúng định dạng.")
        st.code(result["trace"].get("tra_loi_tho") or "", language=None)
    else:
        st.write(result["answer"])

    if result["citations"]:
        checks = result.get("citation_checks") or []
        cite_badges = []
        for idx, c_txt in enumerate(result["citations"]):
            chk = checks[idx] if idx < len(checks) else None
            if chk and chk.get("trong_tai_lieu") and chk.get("khop_vi_tri") is not False:
                cite_badges.append(f"`{c_txt}` ✅")
            elif chk and not chk.get("trong_tai_lieu"):
                cite_badges.append(f"`{c_txt}` ⚠️ *(ngoài tài liệu)*")
            else:
                cite_badges.append(f"`{c_txt}`")
        st.markdown("**Căn cứ pháp lý:** " + " · ".join(cite_badges))
    if result["crimes"]:
        st.markdown("**Tội danh nhận diện:** " + "; ".join(result["crimes"]))
    st.caption("⚠️ Kết quả do AI hỗ trợ suy luận trên văn bản luật, chỉ để tham khảo, không thay thế tư vấn của luật sư.")

    # ---- v3 Reasoning Layer Showcase ----
    irac = result.get("irac") or {}
    symbolic = result.get("symbolic") or []
    hop2 = result.get("hop2") or {}
    cove = result.get("cove") or {}

    if irac or symbolic or hop2 or cove:
        st.subheader("🧠 Tầng Suy luận & Kiểm chứng (v4)")
        col_l, col_r = st.columns(2)

        with col_l:
            if irac:
                with st.expander("📐 Suy luận theo chuẩn luật sư (IRAC & Phản biện)", expanded=True):
                    if irac.get("van_de"):
                        st.markdown(f"**Vấn đề cốt lõi:** {irac['van_de']}")
                    if irac.get("kiem_tra_so_lieu"):
                        st.markdown(f"**Đối chiếu số liệu:** {irac['kiem_tra_so_lieu']}")
                    if irac.get("yeu_to_cau_thanh"):
                        st.markdown(f"**4 yếu tố cấu thành:** {irac['yeu_to_cau_thanh']}")
                    if irac.get("gia_thuyet_doi_lap"):
                        st.markdown(f"**Giả thuyết đối lập (Phản biện):** {irac['gia_thuyet_doi_lap']}")

            if symbolic:
                with st.expander(f"🧮 Kiểm tra số liệu & Quy tắc cứng ({len(symbolic)})", expanded=True):
                    for fact in symbolic:
                        st.markdown(f"- {fact}")

        with col_r:
            hop2_added = hop2.get("added") or []
            if hop2:
                with st.expander(f"🕸️ Mở rộng bản đồ tri thức — Vòng 2 (+{len(hop2_added)} điều)", expanded=bool(hop2_added)):
                    if hop2_added:
                        reasons = hop2.get("reasons") or []
                        for i, lbl in enumerate(hop2_added):
                            rsn = reasons[i] if i < len(reasons) else ""
                            st.markdown(f"- **{lbl}**" + (f" — _{rsn}_" if rsn else ""))
                    else:
                        st.caption("Vòng 1 đã đủ căn cứ, không cần mở rộng thêm.")

            if cove:
                trig = cove.get("triggered")
                rev = cove.get("revised")
                status_lbl = (
                    "Đã kiểm chứng & chỉnh sửa bản nháp" if rev else
                    "Đã kiểm chứng độc lập · Không có mâu thuẫn" if trig else
                    "Bỏ qua (câu rõ ràng, rủi ro thấp)"
                )
                with st.expander(f"🛡️ Kiểm chứng độc lập (CoVe) — {status_lbl}", expanded=bool(trig)):
                    if trig:
                        verified = cove.get("verified") or []
                        for q_item in verified:
                            if isinstance(q_item, dict):
                                st.markdown(f"**Hỏi kiểm chứng:** {q_item.get('cau_hoi', '')}")
                                st.markdown(f"→ _Trả lời độc lập (không xem bản nháp):_ {q_item.get('tra_loi_doc_lap', '')}")
                        if cove.get("extra_issues"):
                            st.warning("Phát hiện điểm cần sửa:\n" + "\n".join(f"- {x}" for x in cove["extra_issues"]))
                    else:
                        st.caption("Câu hỏi không chứa cặp tội dễ nhầm hoặc mốc biên phức tạp nên không cần kích hoạt CoVe.")

    # ---- Law Cards ----
    cards = result["cards"]
    st.subheader(f"📚 Điều luật đã xem xét ({len(cards)})")
    for c in cards:
        icon = "✅" if c["ap_dung"] else "⚪"
        star = " · ⭐ được trích" if c["duoc_trich"] else ""
        h2_tag = " · 🕸️ kéo ở vòng 2" if c.get("from_hop2") else ""
        with st.expander(f"{icon} {c['label']} – {c['title']}   ·   nguồn: {', '.join(c['routes']) or '—'}{h2_tag}{star}"):
            st.caption(
                f"Thẩm định: {'thỏa mãn' if c['ap_dung'] else 'tham khảo thêm'}"
                f" ({'kiểm tra từng yếu tố cấu thành' if c['cach_tham_dinh'] == 'judge_law' else 'đánh giá áp dụng chung'})"
            )
            if c.get("dung"):
                st.markdown("**Dấu hiệu khớp với câu hỏi:** " + "; ".join(c["dung"]))
            if c.get("sai"):
                st.markdown("**Dấu hiệu ngược với câu hỏi:** " + "; ".join(c["sai"]))
            st.text(c["text"])
            if c["huong_dan"]:
                st.markdown(f"**Văn bản hướng dẫn gắn kèm ({len(c['huong_dan'])}):**")
                for h in c["huong_dan"]:
                    st.markdown(f"_{h['id']}_")
                    st.text(h["text"][:1500] + ("…" if len(h["text"]) > 1500 else ""))

    trace = result["trace"]
    with st.expander("🔍 Chi tiết quá trình truy xuất (Vòng 1)"):
        st.markdown(f"**Câu hỏi chuẩn hóa pháp lý:** {trace.get('dien_dat_lai') or '—'}")
        guesses = (trace.get("truy_xuat") or {}).get("llm_toi_danh") or []
        if guesses:
            st.markdown("**Tội danh dự đoán → Nút Tội gần nhất:**")
            st.markdown("\n".join(f"- {h['ten_llm']} → {h['crime_node']} (cosine {h['cosine']})" for h in guesses))
        issues = (trace.get("truy_xuat") or {}).get("llm_van_de") or []
        if issues:
            st.markdown("**Vấn đề pháp lý phụ (phần chung / tố tụng):**")
            st.markdown("\n".join(
                f"- {h['van_de']} → {', '.join(h['dieu'])}" if "dieu" in h else f"- ~~{h['van_de']}~~ (bỏ: {h['bo']})"
                for h in issues
            ))
        st.markdown("**Điều luật tìm thấy theo từng hướng:**")
        for route, found in (trace.get("truy_xuat") or {}).get("tuyen", {}).items():
            st.markdown(f"- {service.ROUTE_NAMES.get(route, route)}: {', '.join(found) or '—'}")


# ---- tab 1: Live Q&A -----------------------------------------------------
def pick_sample():
    choice = st.session_state.get("sample")
    for s in samples():
        if s["title"] == choice:
            st.session_state["question"] = s["text"]
            st.session_state["sample_answer"] = s
            return
    st.session_state.pop("sample_answer", None)


def run_question(question: str, mode: str):
    active_steps = service.steps_for_mode(mode)
    labels = dict(active_steps)
    with st.status("Đang suy luận và đối chiếu văn bản luật…", expanded=True) as box:
        lines = {key: st.empty() for key, _ in active_steps}
        for key, name in active_steps:
            lines[key].markdown(f"○ {name}")
        lines["dien_dat_lai"].markdown(f"◐ {labels['dien_dat_lai']}…")

        def progress(step, info):
            if step not in lines:
                return
            if step == "dien_dat_lai":
                lines[step].markdown(f"✔ {labels[step]}: _{info.get('text', '')}_")
                if "tim_dieu" in lines:
                    lines["tim_dieu"].markdown(f"◐ {labels['tim_dieu']}…")
            elif step == "tim_dieu":
                found = info["ung_vien"]
                lines[step].markdown(f"✔ {labels[step]}: {len(found)} điều — " + ", ".join(found))
                if "tham_dinh" in lines:
                    lines["tham_dinh"].markdown(f"◐ {labels['tham_dinh']} 0/{len(found)}")
            elif step == "tham_dinh":
                mark = "thỏa mãn" if info["ap_dung"] else "không thỏa mãn"
                done = info["xong"] == info["tong"]
                lines[step].markdown(
                    f"{'✔' if done else '◐'} {labels[step]} ({info['xong']}/{info['tong']}) — {info['dieu']}: {mark}"
                )
                if done and "hop2" in lines:
                    lines["hop2"].markdown(f"◐ {labels['hop2']}…")
            elif step == "hop2":
                added = info.get("added") or []
                summary = f"+{len(added)} điều ({', '.join(added)})" if added else "vòng 1 đã đủ căn cứ"
                lines[step].markdown(f"✔ {labels[step]}: {summary}")
                if "symbolic" in lines:
                    lines["symbolic"].markdown(f"◐ {labels['symbolic']}…")
            elif step == "symbolic":
                n_f = len(info.get("facts") or [])
                lines[step].markdown(f"✔ {labels[step]}: {n_f} quy tắc/số liệu được kiểm chứng")
                if "tra_loi" in lines:
                    lines["tra_loi"].markdown(f"◐ {labels['tra_loi']}…")
            elif step == "tra_loi":
                lines[step].markdown(f"◐ {labels[step]} (từ {info['so_dieu']} điều)…")
            elif step == "cove":
                if info.get("status") == "running":
                    lines["tra_loi"].markdown(f"✔ {labels['tra_loi']}")
                    lines[step].markdown(f"◐ {labels[step]}…")
                else:
                    msg = (
                        "đã kiểm chứng & sửa lại" if info.get("revised") else
                        f"đã kiểm chứng {info.get('n_questions', 0)} câu độc lập (0 mâu thuẫn)" if info.get("triggered") else
                        "bỏ qua (câu rõ ràng)"
                    )
                    lines[step].markdown(f"✔ {labels[step]}: {msg}")

        try:
            result = service.ask(
                graph(), question, client(base_url, model).generate, embedder(),
                progress=progress, reasoning_mode=mode,
            )
        except Exception as e:  # noqa: BLE001 - shown to the user, not swallowed
            box.update(label="Lỗi khi gọi model", state="error")
            st.error(f"Không trả lời được: {e}")
            return None

        lines["tra_loi"].markdown(f"✔ {labels['tra_loi']}")
        box.update(label=f"Hoàn tất trong {result['seconds']:.0f} giây", state="complete", expanded=False)
    return result


with tab_qa:
    titles = [""] + [s["title"] for s in samples()]
    st.selectbox(
        "Chọn câu hỏi mẫu (gồm các câu Demo nổi bật)",
        titles,
        key="sample",
        on_change=pick_sample,
        format_func=lambda t: t or "— tự nhập câu hỏi của bạn —",
    )
    question = st.text_area(
        "Câu hỏi pháp lý của bạn",
        key="question",
        height=130,
        placeholder="Ví dụ: Bị khởi tố khoản 2 tội đánh bạc 55 triệu, có tình tiết giảm nhẹ thì có được xử xuống khung 1 hưởng án treo không?",
    )
    if st.button("Gửi câu hỏi", type="primary", disabled=not ready or not question.strip()):
        st.session_state["result"] = run_question(question.strip(), reasoning_mode)
    if not ready:
        st.info("Chưa gửi được câu hỏi trực tiếp: " + status_msg + " *(Bạn vẫn có thể xem toàn bộ 106 câu đã chạy sẵn ở tab **Kết quả thí nghiệm**)*")
    if st.session_state.get("result"):
        show_result(st.session_state["result"])
        ref = st.session_state.get("sample_answer")
        if ref and ref["answer"] and ref["text"] == question:
            with st.expander("👩‍⚖️ Câu trả lời tham khảo của luật sư"):
                st.text(ref["answer"])
                if ref["url"]:
                    st.markdown(f"[Nguồn]({ref['url']})")


# ---- tab 2: Experiment Results & Offline 106-question v3 Explorer --------
with tab_results:
    st.subheader("📈 Tiến hóa kết quả trên bộ 106 câu hỏi thực tế")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Đạt chuẩn (v4)", "82 / 106", "0 rule Hop-2 · 23 văn bản")
    c2.metric("Tỉ lệ đạt / 106", "77.4%", "+21.7% so với 3.6 gốc")
    c3.metric("Độ chính xác câu rõ", "94.3%", "+14.6% so với 3.6 gốc")
    c4.metric("Số câu sai (not)", "5 / 106", "-10 câu so với 3.6 gốc", delta_color="inverse")

    st.table(
        list(service.BENCHMARK_SUMMARY)
        + [
            {
                "Phiên bản": "Qwen3.6-35B-A3B (v4 — 23 văn bản, 0 rule Hop-2)",
                "Đạt (ok)": 82,
                "Cần hỏi": 19,
                "Sai (not)": 5,
                "% Đạt / 106": "77.4%",
                "Chính xác câu rõ": "94.3%",
            }
        ]
    )

    st.divider()
    st.subheader("🔎 Tra cứu chi tiết 106 câu đã chạy bằng bản v3 (không cần bật GPU)")
    rows_v3 = benchmark_rows()
    if not rows_v3:
        st.info("Chưa tìm thấy file `outputs/answers_qwen3.6_35b-a3b_reasoning_106_v3.json`.")
    else:
        f1, f2 = st.columns([1, 2])
        with f1:
            grade_filter = st.selectbox("Lọc theo đánh giá", ["Tất cả (106)", "ok", "cần hỏi", "not"])
        with f2:
            kw = st.text_input("Tìm nhanh theo từ khóa hoặc STT", placeholder="Ví dụ: đánh bạc, 55tr, 15thang, xóa án tích, 59, 61...")

        filtered = []
        for r in rows_v3:
            if grade_filter != "Tất cả (106)" and r["grade"] != grade_filter:
                continue
            if kw.strip():
                k = kw.strip().lower()
                if k not in r["question"].lower() and k != str(r["stt"]):
                    continue
            filtered.append(r)

        if not filtered:
            st.warning("Không có câu nào khớp bộ lọc.")
        else:
            options = [f"STT {r['stt']} [{r['grade'] or '—'}] · {r['question'][:95]}" for r in filtered]
            default_idx = next((i for i, r in enumerate(filtered) if r["stt"] == 59), 0)
            chosen_lbl = st.selectbox(f"Chọn câu để xem trọn bộ suy luận ({len(filtered)} câu)", options, index=default_idx)
            chosen = filtered[options.index(chosen_lbl)]

            st.info(f"**Câu hỏi (STT {chosen['stt']}):** {chosen['question']}")
            if chosen["note"]:
                badge = {"ok": "🟢 Đạt (ok)", "cần hỏi": "🟡 Cần hỏi", "not": "🔴 Chưa đạt (not)"}.get(chosen["grade"], chosen["grade"])
                st.markdown(f"**Đánh giá ước tính:** {badge} — _{chosen['note']}_")

            shaped = service.shape_trace(graph(), chosen["trace"], reasoning_mode="full")
            show_result(shaped)


# ---- tab 3: Case judgment placeholder ------------------------------------
with tab_case:
    st.info("Nhánh Hỏi án (dự đoán tội danh từ bản án sơ thẩm) chạy qua `scripts/run_case_pipeline.py`; giao diện trực tiếp sẽ tích hợp ở bước tiếp theo.")
