from vn_legal_graph.reasoning.symbolic import (
    build_symbolic_brief,
    check_appeal_window,
    check_birth_age_and_pregnancy,
    check_multiplied_amounts,
    check_sentence_reduction_ratio,
    check_victim_withdrawal_rule,
    parse_article_clause_roles,
)


def test_sentence_ratio_exact_one_third_stt61():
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


def test_appeal_window_within_15_days_stt38():
    q = "vụ án hình sự của e mới sử song 10 ngày mà nhà bên kia cố tình ko trả tiền bồi thường"
    res = check_appeal_window(q)
    assert res is not None
    assert res["within_15_days"] is True
    assert "CHƯA có hiệu lực" in res["fact"]


def test_appeal_window_over_15_days_stt97():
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


def test_multiplied_usd_amounts_stt67():
    q = "có 10 người bị lừa, mỗi người 10.000 USD"
    res = check_multiplied_amounts(q)
    assert len(res) == 1
    assert res[0]["total_usd"] == 100_000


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
