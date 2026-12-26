from vn_legal_graph.reasoning.symbolic import (
    build_symbolic_brief,
    check_appeal_window,
    check_birth_age_and_pregnancy,
    check_multiplied_amounts,
    check_sentence_reduction_ratio,
    check_victim_withdrawal_rule,
    parse_article_clause_roles,
)


def test_sentence_ratio_exact_one_third_15_months():
    q = "tòa tuyên án 15thang tù mà chồng e giam đc 5 tháng rồi.còn 10tháng nữa có đc xét giảm thêm ko"
    res = check_sentence_reduction_ratio(q)
    assert res is not None
    assert res["total_months"] == 15.0
    assert res["served_months"] == 5.0
    assert res["reached_one_third"] is True
    assert "ĐÃ ĐẠT" in res["fact"]


def test_sentence_ratio_below_one_third():
    q = "tòa tuyên án 15 tháng tù mà đã chấp hành 4 tháng có được giảm án không"
    res = check_sentence_reduction_ratio(q)
    assert res is not None
    assert res["reached_one_third"] is False
    assert "CHƯA ĐẠT" in res["fact"]


def test_appeal_window_within_15_days():
    q = "vụ án hình sự của e mới sử song 10 ngày mà nhà bên kia cố tình ko trả tiền bồi thường"
    res = check_appeal_window(q)
    assert res is not None
    assert res["within_15_days"] is True
    assert "CHƯA có hiệu lực" in res["fact"]


def test_appeal_window_over_15_days():
    q = "tòa tuyên án 25 ngày rồi giờ mới làm đơn kháng cáo có được không"
    res = check_appeal_window(q)
    assert res is not None
    assert res["within_15_days"] is False
    assert "Điều 335" in res["fact"]


def test_birth_age_with_pregnancy_subtraction():
    q = "bé gái sinh tháng 1/2010 hiện có thai 5 tháng"
    ages = check_birth_age_and_pregnancy(q, ref_year=2026, ref_month=4)
    assert len(ages) == 1
    # At 4/2026: 16.25 yrs; minus 5 months -> 11/2025: 15.83 yrs (< 16!)
    assert ages[0]["age_now"] > 16.0
    assert ages[0]["age_at_act"] < 16.0
    assert "dưới 16" in ages[0]["bracket_at_act"]


def test_birth_age_two_people_mixed_month_and_year_only():
    q = "bạn gái sinh vào tháng 1/2010 và bạn trai sinh vào năm 2008 cùng liên quan sự việc"
    ages = check_birth_age_and_pregnancy(q, ref_year=2026, ref_month=4)
    assert len(ages) == 2
    assert any("1/2010" in a["fact"] for a in ages)
    assert any(a.get("birth_year") == 2008 for a in ages)


def test_sentence_ratio_exact_one_third_general_24_months():
    q = "tòa tuyên án 24 tháng tù, đã chấp hành 8 tháng thì có được xét giảm án không"
    res = check_sentence_reduction_ratio(q)
    assert res is not None
    assert res["reached_one_third"] is True
    assert "8 >= 8" in res["fact"]
    assert "5 >= 5" not in res["fact"]


def test_multiplied_usd_amounts_over_500m():
    q = "có 10 người bị lừa, mỗi người 10.000 USD"
    res = check_multiplied_amounts(q)
    assert len(res) == 1
    assert res[0]["total_usd"] == 100_000
    assert "vượt mốc 500 triệu" in res[0]["fact"]
    assert "tỷ giá tham khảo 25.000đ/USD" in res[0]["fact"]


def test_multiplied_usd_amounts_small_does_not_claim_over_500m():
    q = "có 2 người bị lừa, mỗi người 100 USD"
    res = check_multiplied_amounts(q)
    assert len(res) == 1
    assert res[0]["total_usd"] == 200
    assert res[0]["est_vnd"] == 5_000_000
    assert "500 triệu" not in res[0]["fact"]


def test_victim_withdrawal_rule_separates_155_and_non_155():
    shown = {
        "BLHS Điều 173": "Điều 173. Tội trộm cắp tài sản...",
        "BLHS Điều 141": "Điều 141. Tội hiếp dâm...",
    }
    res = check_victim_withdrawal_rule("nếu em gái rút đơn không kiện cáo thì có đình chỉ không", shown)
    assert res is not None
    assert 141 in res["eligible_k1"]
    assert 173 in res["non_eligible"]


def test_clause_roles_flags_accessory_penalty_d251_k5():
    shown = {
        "BLHS Điều 251": (
            "Điều 251. Tội mua bán trái phép chất ma túy\n"
            "1. Phạt tù từ 02 năm đến 07 năm.\n"
            "4. Phạt tù 20 năm, tù chung thân.\n"
            "5. Người phạm tội còn có thể bị phạt tiền từ 5.000.000 đồng đến 500.000.000 đồng."
        )
    }
    notes = parse_article_clause_roles(shown)
    assert len(notes) == 1
    assert notes[0]["clause"] == 5
    assert "HÌNH PHẠT BỔ SUNG" in notes[0]["fact"]


def test_build_symbolic_brief_invariants():
    brief = build_symbolic_brief(
        "Cho e hỏi tội đánh bạc khoản 2, ông bà ngoại có công cách mạng, bố là bệnh binh có được giảm nhẹ không?",
        {"BLHS Điều 321": "Điều 321. Tội đánh bạc..."},
        ref_year=2026,
        ref_month=11,
    )
    assert "Điều 321" in brief["text"] and "Điều 322" in brief["text"]
    assert "KHOẢN 2 Điều 51" in brief["text"]


def test_property_criminal_vs_admin_threshold_invariant():
    brief = build_symbolic_brief(
        "Đá ngã xe làm hư tài sản trị giá 3 triệu đồng",
        {
            "BLHS Điều 178": "Điều 178. Tội hủy hoại hoặc cố ý làm hư hỏng tài sản...",
            "Nghị định 282/2025/NĐ-CP Điều 18": "Điều 18. Vi phạm quy định về gây thiệt hại đến tài sản...",
        },
        ref_year=2026,
        ref_month=12,
    )
    assert "2.000.000 đồng" in brief["text"] and "Nghị định 282/2025/NĐ-CP" in brief["text"]
    assert "lỗi cố ý" in brief["text"] and "tranh chấp dân sự" in brief["text"]

    # Negative test: BLHS Điều 282 must NOT trigger the NĐ 282 property threshold guard
    neg = build_symbolic_brief(
        "Chiếm đoạt tàu thủy và trộm cắp tài sản",
        {
            "BLHS Điều 173": "Điều 173. Tội trộm cắp tài sản...",
            "BLHS Điều 282": "Điều 282. Tội chiếm đoạt tàu bay, tàu thủy...",
        },
        ref_year=2026,
        ref_month=12,
    )
    assert "Nghị định 282/2025/NĐ-CP" not in neg["text"]


def test_victim_request_list_matches_bltths_155_text_in_graph():
    """BLTTHS_155_K1_CRIMES and the LEGAL_DEP star must list exactly the
    articles named in Điều 155 khoản 1 of the BLTTHS text in the graph
    (the old list also had Điều 226, which the current wording drops)."""
    import os
    import re

    import pytest

    from vn_legal_graph.graph import legal_links
    from vn_legal_graph.graph.graph_db import HierarGraph
    from vn_legal_graph.reasoning.symbolic import BLTTHS_155_K1_CRIMES

    path = "outputs/hierargraph.pkl"
    if not os.path.exists(path):
        pytest.skip("graph not built")
    g = HierarGraph.load(path)
    text = next(
        g.node(n)["description"] for n in g.nodes_of("Law")
        if g.node(n).get("bo_luat") == "BLTTHS" and str(g.node(n)["entry"]) == "155"
    )
    k1 = text.split("\n1.", 1)[1].split("\n2.", 1)[0]
    listed = {int(x) for x in re.findall(r"\b(\d{3})\b", k1.split("của Bộ luật Hình sự")[0])}
    assert listed == set(BLTTHS_155_K1_CRIMES)
    assert 226 not in BLTTHS_155_K1_CRIMES
    star = next(s for s in legal_links._STAR_DEPS if s[0] == "victim_request")
    assert {int(a) for _, a in star[2]} == listed


def test_age_bracket_separates_14_the_age_of_criminal_liability():
    q13 = "em trai sinh tháng 6/2013 đánh bạn"
    q14 = "em trai sinh tháng 6/2012 đánh bạn"
    a13 = check_birth_age_and_pregnancy(q13, ref_year=2026, ref_month=12)[0]
    a14 = check_birth_age_and_pregnancy(q14, ref_year=2026, ref_month=12)[0]
    assert a13["bracket_at_act"] == "từ đủ 13 đến dưới 14 tuổi"
    assert a14["bracket_at_act"] == "từ đủ 14 đến dưới 16 tuổi"


def test_appeal_window_notes_absent_defendant_start_date():
    over = check_appeal_window("tòa tuyên án 25 ngày rồi giờ mới làm đơn kháng cáo có được không")
    within = check_appeal_window("vụ án mới xử xong 10 ngày thì kháng cáo được không")
    for res in (over, within):
        assert "VẮNG MẶT" in res["fact"] and "niêm yết" in res["fact"]
    assert "nếu người kháng cáo có mặt" in over["fact"]
