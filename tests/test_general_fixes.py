"""The general fixes of audit §13: chapter data, chapter scoping, title search
over all articles, the crime-name check (no answer of any question encoded)."""
import numpy as np

from tests.test_graph import fake_embed
from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.law.chapters import attach_chapters, chapter_titles
from vn_legal_graph.qa.pipeline import DEFAULTS, render_laws_for_answer, search_all_titles
from vn_legal_graph.qa.scope import chapter_note, out_of_scope
from vn_legal_graph.reasoning.verifier import crime_name_issues, deterministic_legal_issues


def test_chapter_titles_join_wrapped_title_and_skip_headings():
    paras = ["Chương X", "XÓA ÁN TÍCH", "Điều 69. Xóa án tích", "Chương XI", "NHỮNG QUY ĐỊNH ĐỐI VỚI",
             "PHÁP NHÂN THƯƠNG MẠI PHẠM TỘI", "Mục 1", "Chương XI", "LẶP LẠI"]
    assert chapter_titles(paras) == {"X": "XÓA ÁN TÍCH", "XI": "NHỮNG QUY ĐỊNH ĐỐI VỚI PHÁP NHÂN THƯƠNG MẠI PHẠM TỘI"}


def _graph():
    g = HierarGraph()
    for nid, code, entry, title, emb in [
        ("law:70", "BLHS", "70", "Đương nhiên được xóa án tích", [1.0, 0, 0]),
        ("law:89", "BLHS", "89", "Xóa án tích", [1.0, 0, 0]),
        ("law:bltths:208", "BLTTHS", "208", "Thời hạn giám định", [0, 1.0, 0]),
    ]:
        g.add_node(nid, "Law", embedding=np.array(emb, dtype=np.float32), entry=entry, suffix="", bo_luat=code,
                   title=title, description=f"Điều {entry}. {title}\n1. ...")
    attach_chapters(g, {("BLHS", "70"): {"chuong": "X", "chuong_title": "XÓA ÁN TÍCH", "phan": "Phần thứ nhất"},
                        ("BLHS", "89"): {"chuong": "XI", "chuong_title": "NHỮNG QUY ĐỊNH ĐỐI VỚI PHÁP NHÂN THƯƠNG MẠI PHẠM TỘI", "phan": "Phần thứ nhất"}})
    return g


def test_special_chapters_only_for_questions_about_their_subject():
    g = _graph()
    q = "tù 6 tháng thì bao lâu được xóa án tích"
    assert out_of_scope(g.node("law:89"), q) and not out_of_scope(g.node("law:70"), q)
    assert not out_of_scope(g.node("law:89"), "công ty là pháp nhân bị kết án thì bao lâu được xóa án tích")
    assert not out_of_scope(g.node("law:bltths:208"), q)  # no chapter data: never dropped
    assert chapter_note(g.node("law:89")) == "Chương XI: Những quy định đối với pháp nhân thương mại phạm tội"


def test_title_search_all_finds_procedure_titles_and_respects_scope():
    g = _graph()
    embed = lambda t: np.array([0, 1.0, 0]) if "giám định" in t else np.array([1.0, 0, 0])
    q = "thời hạn giám định là bao lâu"
    assert search_all_titles(g, q, embed(q), embed, 1)[0] == "law:bltths:208"
    q2 = "bao lâu được xóa án tích"
    keep = lambda n: not out_of_scope(g.node(n), q2)
    assert "law:89" in search_all_titles(g, q2, embed(q2), embed, 3)
    assert search_all_titles(g, q2, embed(q2), embed, 3, keep)[0] == "law:70"
    assert "law:89" not in search_all_titles(g, q2, embed(q2), embed, 3, keep)


def test_answer_prompt_names_the_chapter():
    g = _graph()
    text = render_laws_for_answer(g, ["law:89"], {**DEFAULTS, "show_chapter": True})
    assert text.startswith("[BLHS Điều 89] (Chương XI: Những quy định đối với pháp nhân")
    assert render_laws_for_answer(g, ["law:89"], {**DEFAULTS, "show_chapter": False}).startswith("[BLHS Điều 89]\n")


SHOWN = {"BLHS Điều 321": "Điều 321. Tội đánh bạc\n1. Người nào đánh bạc trái phép...",
         "BLHS Điều 322": "Điều 322. Tội tổ chức đánh bạc hoặc gá bạc\n1. Người nào tổ chức đánh bạc...",
         "BLHS Điều 65": "Điều 65. Án treo\n1. Khi xử phạt tù không quá 03 năm..."}


def _ans(*arts):
    return {"cau_tra_loi": "x", "toi_danh": [], "dieu_luat": [{"luat": "BLHS", "dieu": a, "khoan": "", "diem": "", "trich_dan": ""} for a in arts]}


def test_crime_name_check_flags_a_neighbouring_crime_only():
    q = "bị khởi tố khoản 2 tội đánh bạc thì có được hưởng án treo không"
    issues = crime_name_issues(q, _ans("322", "65"), SHOWN)
    assert len(issues) == 1 and "Tội đánh bạc" in issues[0] and "Điều 322" in issues[0]
    assert crime_name_issues(q, _ans("321", "65"), SHOWN) == []          # cites the named crime
    assert crime_name_issues(q, _ans("65"), SHOWN) == []                 # no other crime cited
    assert crime_name_issues("tổ chức đánh bạc thì sao", _ans("322"), SHOWN) == []  # names 322 itself
    assert deterministic_legal_issues(q, _ans("322", "65"), SHOWN, dev_rules=False, crime_name_check=True)
    assert deterministic_legal_issues(q, _ans("322", "65"), SHOWN, dev_rules=False) == []
