#!/usr/bin/env python3
"""Answer every question of a CSV/XLSX file with the Q&A pipeline, without
reference answers (no scoring): same graph, settings and Qwen as
run_qa_pilot.py. The result file is written after every question, so a run
cut off (Kaggle 12 h) keeps what it did and a rerun is answered from cache.

    python scripts/answer_batch.py --input data/raw/fb/cau_hoi.csv --tag fb --dry-run
    python scripts/answer_batch.py --input data/raw/fb/cau_hoi.csv --tag fb --shard 1/2
    python scripts/answer_batch.py --merge outputs/answers_qwen3_8b-q8_0_fb_phan1-2.json \
        outputs/answers_qwen3_8b-q8_0_fb_phan2-2.json --merge-out outputs/answers_qwen3_8b-q8_0_fb.json

--merge also writes the Excel file (same name, .xlsx) with empty columns for
judging. Every run also writes <result>.manifest.json (commit, graph and prompt
hashes, settings, model, question ids).

For runs that will be compared or reported:
    --ref-date 12/2026          fixed "current date" in the prompts (default: today)
    --rewrites-from RUN.json    reuse that run's Step-1 restatements (no Step-1 call) Input columns: --id-col (default id), --text-col (default cau_hoi),
--title-col (optional, put before the question as in run_qa_pilot.py).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vn_legal_graph.qa.batch import parse_ids, pick_ids, question_of, read_table, write_excel
from vn_legal_graph.shard import shard_suffix, take_shard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DATE_RE = re.compile(r"^\s*(\d{1,2})\s*/\s*((?:19|20)\d{2})\s*$")


def ref_date_label(spec: str) -> str:
    """"12/2026" -> "tháng 12/2026", the wording the prompts use for today."""
    m = REF_DATE_RE.match(spec or "")
    if not m or not 1 <= int(m.group(1)) <= 12:
        raise SystemExit(f"--ref-date phải có dạng MM/YYYY, ví dụ 12/2026 (nhận: {spec!r})")
    return f"tháng {int(m.group(1))}/{m.group(2)}"


def load_rewrites(path: str) -> dict:
    """{question id: Step-1 restatement} from an earlier answer file."""
    data = json.load(open(path, encoding="utf-8"))
    return {str(r["id"]): r.get("dien_dat_lai") or "" for r in data if "id" in r}


def write_json(path, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def merge_files(paths, out) -> list:
    results, seen = [], set()
    for path in paths:
        for r in json.load(open(path, encoding="utf-8")):
            if r["id"] in seen:
                raise SystemExit(f"Câu {r['id']} có ở hai file")
            seen.add(r["id"])
            results.append(r)
    write_json(out, results)
    write_excel(os.path.splitext(out)[0] + ".xlsx", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--text-col", default="cau_hoi")
    parser.add_argument("--title-col", default="")
    parser.add_argument("--graph", default="outputs/hierargraph.pkl")
    parser.add_argument("--tag", default="")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N questions (a trial).")
    parser.add_argument("--ids", default="", help="Only these question ids (comma separated, or a file of ids).")
    parser.add_argument("--shard", default="", help="K/N: every N-th question from the K-th (one per GPU).")
    parser.add_argument("--merge", nargs="+", default=[], help="Join shard result files into --merge-out (+ .xlsx).")
    parser.add_argument("--merge-out", default="")
    parser.add_argument("--reasoning-mode", default="v2", choices=["v2", "m1_m2", "m1_m2_m3", "full"],
                        help="Legal reasoning ablation preset (default: v2 baseline).")
    parser.add_argument("--no-hop2-critic", action="store_true", help="Disable LLM Coverage Critic in hop-2 (keep deterministic + PPR).")
    parser.add_argument("--no-cove", action="store_true", help="Disable Tier-2 Factored CoVe Critic (keep Tier-1 guard).")
    parser.add_argument("--no-actor-decomposition", action="store_true", help="Disable multi-actor/act decomposition (match clean KLTN v4 scope).")
    parser.add_argument("--dev-rules", action="store_true",
                        help="Ablation only: bring back the rules and hints written from errors on the 106 "
                             "development questions (off by default; see DEFAULTS['dev_rules']).")
    parser.add_argument("--no-general-fixes", action="store_true",
                        help="Baseline: turn off title_search_all, chapter_scope, show_chapter and crime_name_check.")
    parser.add_argument("--consult", action="store_true",
                        help="JurisMA-style (ACL 2026): element sheet as answer context + draft-driven law search "
                             "and one rewrite (reasoning/consult.py).")
    parser.add_argument("--l4l", action="store_true",
                        help="L4L-style step (reasoning/l4l.py): formalized articles, prosecutor + defence fact "
                             "extractors, Z3 checks of each khoản; proof before the answer prompt.")
    parser.add_argument("--route-vote", action="store_true",
                        help="Article selection: keep the rejected articles most retrieval routes found "
                             "(DEFAULTS['rejected_by_routes']) instead of the soft filter.")
    parser.add_argument("--sentencing-articles", action="store_true",
                        help="Show BLHS Điều 51 and 52 when the question asks about the punishment.")
    parser.add_argument("--article-notes", action="store_true",
                        help="One note per provided article before the answer (Chain-of-Note), checked against the citations.")
    parser.add_argument("--symbolic-engine", action="store_true",
                        help="Turn on the symbolic inference engine (reasoning/engine.py): quoted fact extraction + "
                             "general-part rules (Điều 7, 9, 12, 14, 27, 28, 55, 57, 76) + Chain-of-Logic khoản.")
    parser.add_argument("--no-graph", action="store_true",
                        help="Baseline: the LLM answers from its own knowledge (pipeline.answer_without_graph), "
                             "no retrieval and no graph; same JSON answer, so the same scoring applies.")
    parser.add_argument("--bm25", action="store_true",
                        help="Baseline: plain RAG (qa/bm25_baseline.py), BM25 over the article texts, top 10 into the "
                             "answer prompt, one answer.")
    parser.add_argument("--ref-date", default="", help="MM/YYYY used as the current date in prompts (default: today).")
    parser.add_argument("--rewrites-from", default="", help="Answer file whose Step-1 restatements are reused.")
    parser.add_argument("--dotenv-path", default=".env")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.merge:
        if not args.merge_out:
            raise SystemExit("--merge cần --merge-out")
        results = merge_files(args.merge, args.merge_out)
        print(f"Gộp {len(args.merge)} file, {len(results)} câu -> {args.merge_out} và {os.path.splitext(args.merge_out)[0]}.xlsx")
        return
    if not args.input:
        raise SystemExit("Cần --input (file câu hỏi .csv hoặc .xlsx)")

    rows = read_table(args.input)
    if rows and (args.id_col not in rows[0] or args.text_col not in rows[0]):
        raise SystemExit(f"Thiếu cột {args.id_col!r} hoặc {args.text_col!r}; file có: {list(rows[0])}")
    if args.ids:
        try:
            rows = pick_ids(rows, args.id_col, parse_ids(args.ids))
        except KeyError as e:
            raise SystemExit(e.args[0])
    if args.limit:
        rows = rows[: args.limit]
    if args.shard:
        rows = take_shard(rows, args.shard)
    print(f"{len(rows)} câu từ {args.input}{' (phần ' + args.shard + ')' if args.shard else ''} | reasoning={args.reasoning_mode}")
    from vn_legal_graph.qa.pipeline import DEFAULTS, REASONING_PRESETS, ROUTE_VOTE_KEEP

    qa_cfg = dict(REASONING_PRESETS[args.reasoning_mode])
    if args.no_hop2_critic:
        qa_cfg["hop2_llm_critic"] = False
    if args.no_cove:
        qa_cfg["use_cove_verifier"] = False
    if args.no_actor_decomposition:
        qa_cfg["use_actor_decomposition"] = False
    if args.dev_rules:
        qa_cfg["dev_rules"] = True
    if args.no_general_fixes:
        qa_cfg.update({"title_search_all": 0, "chapter_scope": False, "show_chapter": False, "crime_name_check": False})
    if args.symbolic_engine:
        qa_cfg["symbolic_engine"] = True
    if args.l4l:
        qa_cfg["l4l_engine"] = True
    if args.consult:
        qa_cfg.update({"consult_elements": True, "draft_law_search": True})
    if args.route_vote:
        qa_cfg["rejected_by_routes"] = ROUTE_VOTE_KEEP
    if args.sentencing_articles:
        qa_cfg["sentencing_articles"] = True
    if args.article_notes:
        qa_cfg["article_notes"] = True
    if args.no_graph:
        qa_cfg["no_graph"] = True
    if args.bm25:
        if args.no_graph:
            raise SystemExit("--bm25 và --no-graph là hai baseline khác nhau, chọn một")
        qa_cfg["bm25_baseline"] = True
    if args.ref_date:
        qa_cfg["ngay_hien_tai"] = ref_date_label(args.ref_date)
    rewrites = load_rewrites(args.rewrites_from) if args.rewrites_from else None
    if rewrites is not None:
        missing = [str(r[args.id_col]) for r in rows if str(r[args.id_col]) not in rewrites]
        if missing:
            raise SystemExit(f"{len(missing)} câu không có câu diễn đạt lại trong {args.rewrites_from}: {missing[:5]}")
    print(f"Luật/gợi ý rút từ 106 câu phát triển: {'BẬT (chỉ để ablation)' if qa_cfg.get('dev_rules') else 'tắt'}")
    print(f"Baseline LLM không truy xuất (không đồ thị, không văn bản luật): {'BẬT' if args.no_graph else 'tắt'}")
    print(f"Baseline RAG thường (BM25, không đồ thị): {'BẬT' if args.bm25 else 'tắt'}")
    print(f"Bước L4L (hai bên trích dữ kiện + Z3): {'bật' if qa_cfg.get('l4l_engine') else 'tắt'}")
    print(f"Bộ máy suy luận ký hiệu: {'bật' if qa_cfg.get('symbolic_engine') else 'tắt'} | "
          f"tư vấn kiểu JurisMA: {'bật' if qa_cfg.get('consult_elements') or qa_cfg.get('draft_law_search') else 'tắt'}")
    print(f"Giữ điều bị loại theo số tuyến tìm ra: {qa_cfg.get('rejected_by_routes') or 'tắt'} | "
          f"Điều 51, 52 cho câu hỏi mức phạt: {'bật' if qa_cfg.get('sentencing_articles') else 'tắt'} | "
          f"xét từng điều trước khi trả lời: {'bật' if qa_cfg.get('article_notes') else 'tắt'}")
    print(f"Ngày tham chiếu: {qa_cfg.get('ngay_hien_tai') or 'hôm nay (không cố định — kết quả phụ thuộc ngày chạy)'}"
          f" | Bước 1: {'lấy từ ' + args.rewrites_from if rewrites is not None else 'gọi LLM'}")

    if args.dry_run:
        merged_cfg = {**DEFAULTS, **qa_cfg}
        extra_calls = (1 if merged_cfg["use_adaptive_hop2"] and merged_cfg["hop2_llm_critic"] else 0) + (
            4 if merged_cfg["use_cove_verifier"] else 0
        )
        per_q = (0 if rewrites is not None else 1) + 1 + 1 + 2 * (merged_cfg["max_candidates"] + merged_cfg["general_slots"]) + 2 + extra_calls
        per_q += 2 if merged_cfg.get("symbolic_engine") else 0  # fact extraction + one retry on bad JSON
        per_q += 4 if merged_cfg.get("l4l_engine") else 0  # prosecutor + defence extraction (+1 retry each on bad JSON)
        per_q += 4 if merged_cfg.get("consult_elements") or merged_cfg.get("draft_law_search") else 0  # sheet, search, rewrite (+retry)
        if args.no_graph or args.bm25:
            per_q = 2  # one answer + one retry on bad JSON or a too-short answer
        print(f"Tối đa {per_q} lời gọi LLM mỗi câu (chế độ {args.reasoning_mode}; cờ bật: "
              f"{[k for k, v in qa_cfg.items() if v]}) = tối đa {len(rows) * per_q} lời gọi; không chấm điểm")
        for r in rows[:5]:
            print(f"  {r[args.id_col]}: {question_of(r, args.text_col, args.title_col)[:100]}")
        return

    from vn_legal_graph.config import AppConfig, EmbeddingConfig
    from vn_legal_graph.embedding import CachedEmbedder, embedder_from_config
    from vn_legal_graph.graph.graph_db import HierarGraph
    from vn_legal_graph.llm import LLMClient
    from vn_legal_graph.qa.pipeline import answer_question, answer_without_graph

    client = LLMClient(AppConfig.from_env_file(args.dotenv_path))
    print(f"LLM: {client.llm_config.provider} / {client.llm_config.model}")
    g = embed = None
    if not args.no_graph:
        g = HierarGraph.load(args.graph)
    if args.bm25:
        from vn_legal_graph.qa.bm25_baseline import LawIndex, answer_with_bm25
        index = LawIndex(g)
    elif not args.no_graph:
        cfg = EmbeddingConfig()
        embed = CachedEmbedder(embedder_from_config(cfg), cfg.model_name).encode_long_text
    model_slug = re.sub(r"[^\w.-]", "_", client.llm_config.model)
    out = f"outputs/answers_{model_slug}{'_' + args.tag if args.tag else ''}{shard_suffix(args.shard)}.json"
    from vn_legal_graph.run_manifest import build_manifest, sha256_file, write_manifest

    llm_info = {"provider": client.llm_config.provider, "model": client.llm_config.model,
                "temperature": client.llm_config.temperature,
                "base_url_host": re.sub(r"^https?://([^/]+).*$", r"\1", client.llm_config.base_url),
                "cache_dir": client.config.cache_dir}
    write_manifest(os.path.splitext(out)[0] + ".manifest.json", build_manifest(
        ROOT, argv=sys.argv, qa_cfg={**DEFAULTS, **qa_cfg}, llm=llm_info, graph_path=args.graph,
        ids=[r[args.id_col] for r in rows],
        extra={"input": {"path": args.input, "sha256": sha256_file(args.input)},
               "rewrites_from": {"path": args.rewrites_from, "sha256": sha256_file(args.rewrites_from)}
               if args.rewrites_from else None}))
    results = []
    for i, r in enumerate(rows, 1):
        question = question_of(r, args.text_col, args.title_col)
        if args.no_graph:
            trace = answer_without_graph(question, client.generate)
        elif args.bm25:
            trace = answer_with_bm25(index, question, client.generate, qa_cfg)
        else:
            trace = answer_question(g, question, client.generate, embed, cfg=qa_cfg,
                                    rewrite=rewrites.get(str(r[args.id_col])) if rewrites is not None else None)
        results.append({"id": str(r[args.id_col]), "cau_hoi": question, **trace})
        write_json(out, results)  # after every question
        answer = trace["tra_loi"]
        hop2_n = len((trace.get("hop2") or {}).get("added") or [])
        cove_tag = " | CoVe-rev" if (trace.get("cove_verifier") or {}).get("revised") else ""
        print(f"[{i}/{len(rows)}] {r[args.id_col]} -> {[c.get('dieu') for c in answer.get('dieu_luat', []) if isinstance(c, dict)]}"
              f" | {len(answer.get('cau_tra_loi', '').split())} từ"
              f"{f' | +hop2:{hop2_n}' if hop2_n else ''}{cove_tag}"
              f"{' | LỖI ĐỊNH DẠNG' if trace['tra_loi_loi'] else ''}", flush=True)
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
