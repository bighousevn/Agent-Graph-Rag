import json

from vn_legal_graph.reasoning.syllogism import build_irac_prompt
from vn_legal_graph.reasoning.symbolic import build_symbolic_brief
from vn_legal_graph.reasoning.verifier import (
    deterministic_legal_issues,
    run_factored_cove,
    should_trigger_cove,
)


def test_tier1_catches_autopsy_without_death():
    shown = {"BLHS Điều 134": "Điều 134. Tội cố ý gây thương tích..."}
    ans = {
        "cau_tra_loi": "Bạn cần yêu cầu cơ quan công an lập biên bản khám nghiệm tử thi, thương tích để làm bằng chứng.",
        "dieu_luat": [{"van_ban": "BLHS", "dieu": 134, "khoan": 1, "diem": "", "trich_dan": ""}],
    }
    issues = deterministic_legal_issues("Em bị 2 thằng chặn đánh sưng mặt", ans, shown)
    assert any("khám nghiệm tử thi" in x for x in issues)


def test_tier1_catches_police_prosecution():
    shown = {"BLTTHS Điều 147": "Điều 147. Thời hạn giải quyết tố giác..."}
    ans = {
        "cau_tra_loi": "Khi công an tỉnh tiếp nhận hồ sơ từ công an xã, họ sẽ tiến hành điều tra bổ sung hoặc ra quyết định truy tố.",
        "dieu_luat": [],
    }
    issues = deterministic_legal_issues("Hồ sơ công an xã gửi lên công an tỉnh giải quyết bao lâu", ans, shown)
    assert any("Viện kiểm sát" in x for x in issues)


def test_tier1_catches_non_155_withdraw_and_rape_k1():
    # Điều 173 trộm cắp is NOT under BLTTHS Điều 155
    shown_theft = {"BLHS Điều 173": "Điều 173. Tội trộm cắp tài sản..."}
    ans_theft = {
        "cau_tra_loi": "Nếu chị gái làm đơn xin không khởi tố, cơ quan điều tra có thể quyết định không khởi tố vụ án.",
        "dieu_luat": [{"van_ban": "BLHS", "dieu": 173, "khoan": 1, "diem": "", "trich_dan": ""}],
    }
    issues_theft = deterministic_legal_issues("Em trộm iphone của em gái, em gái không kiện cáo", ans_theft, shown_theft)
    assert any("Điều 155 BLTTHS" in x and "Điều 173" in x for x in issues_theft)

    # Điều 141 k1 IS under BLTTHS Điều 155
    shown_rape = {"BLHS Điều 141": "Điều 141. Tội hiếp dâm..."}
    ans_rape = {
        "cau_tra_loi": "Hiếp dâm là tội công kích nên không thể đình chỉ bằng việc rút đơn.",
        "dieu_luat": [{"van_ban": "BLHS", "dieu": 141, "khoan": 1, "diem": "", "trich_dan": ""}],
    }
    issues_rape = deterministic_legal_issues("Bị cáo buộc hiếp dâm, rút đơn được không", ans_rape, shown_rape)
    assert any("khoản 1 Điều 141 CÓ thuộc diện" in x for x in issues_rape)


def test_tier1_catches_crime_confusion_and_math_and_clause5():
    # Đánh bạc (Điều 321) confused with tổ chức đánh bạc (Điều 322)
    issues_gambling = deterministic_legal_issues(
        "Cho e hỏi tội đánh bạc khoản 2 có được án treo không",
        {"cau_tra_loi": "Tội tổ chức đánh bạc Điều 322...", "dieu_luat": [{"van_ban": "BLHS", "dieu": 322, "khoan": 2, "diem": "", "trich_dan": ""}]},
        {"BLHS Điều 322": "Điều 322. Tội tổ chức đánh bạc..."},
    )
    assert any("Điều 321" in x for x in issues_gambling)

    # Cướp giật (Điều 171) wrongly defined as dùng vũ lực
    issues_snatch = deterministic_legal_issues(
        "Giật dây chuyền rồi bỏ chạy không dùng vũ lực",
        {"cau_tra_loi": "Nếu hành vi đáp ứng cấu thành tội cướp giật (dùng vũ lực ngay tại chỗ)...", "dieu_luat": [{"van_ban": "BLHS", "dieu": 171, "khoan": 1, "diem": "", "trich_dan": ""}]},
        {"BLHS Điều 171": "Điều 171. Tội cướp giật tài sản..."},
    )
    assert any("Điều 171" in x for x in issues_snatch)

    # 5/15 months claimed chưa đủ 1/3
    q_ratio = "tòa tuyên án 15 tháng tù mà chồng giam đc 5 tháng có được xét giảm không"
    shown_ratio = {"BLHS Điều 63": "Điều 63. Giảm mức hình phạt đã tuyên..."}
    sym_ratio = build_symbolic_brief(q_ratio, shown_ratio)
    issues_ratio = deterministic_legal_issues(
        q_ratio,
        {"cau_tra_loi": "Chồng bạn mới chấp hành 5/15 tháng chưa đủ 1/3 để xét giảm án.", "dieu_luat": [{"van_ban": "BLHS", "dieu": 63, "khoan": 1, "diem": "", "trich_dan": ""}]},
        shown_ratio,
        sym_ratio,
    )
    assert any("Mâu thuẫn toán học Điều 63" in x for x in issues_ratio)

    # Điều 251 khoản 5 accessory penalty cited alone as main prison bracket
    shown_drug = {
        "BLHS Điều 251": (
            "Điều 251. Tội mua bán trái phép chất ma túy\n"
            "4. Phạt tù 20 năm, tù chung thân.\n"
            "5. Người phạm tội còn có thể bị phạt tiền từ 5.000.000 đồng đến 500.000.000 đồng."
        )
    }
    sym_drug = build_symbolic_brief("mua bán ma túy thể rắn khung nào", shown_drug)
    issues_drug = deterministic_legal_issues(
        "mua bán ma túy thể rắn khung nào",
        {"cau_tra_loi": "Mức phạt chung thân hoặc tử hình theo khoản 5.", "dieu_luat": [{"van_ban": "BLHS", "dieu": 251, "khoan": 5, "diem": "", "trich_dan": ""}]},
        shown_drug,
        sym_drug,
    )
    assert any("HÌNH PHẠT BỔ SUNG" in x for x in issues_drug)


def test_tier1_allows_accessory_clause_when_main_clause_also_cited():
    shown_drug = {
        "BLHS Điều 251": (
            "Điều 251. Tội mua bán trái phép chất ma túy\n"
            "4. Phạt tù 20 năm, tù chung thân.\n"
            "5. Người phạm tội còn có thể bị phạt tiền từ 5.000.000 đồng đến 500.000.000 đồng."
        )
    }
    sym_drug = build_symbolic_brief("mua bán ma túy thể rắn khung nào", shown_drug)
    ans = {
        "cau_tra_loi": "Hành vi thuộc khung phạt tù 20 năm hoặc tù chung thân theo khoản 4 Điều 251, và còn có thể bị phạt tiền bổ sung theo khoản 5.",
        "dieu_luat": [
            {"van_ban": "BLHS", "dieu": 251, "khoan": 4, "diem": "", "trich_dan": ""},
            {"van_ban": "BLHS", "dieu": 251, "khoan": 5, "diem": "", "trich_dan": ""},
        ],
    }
    issues = deterministic_legal_issues("mua bán ma túy thể rắn khung nào", ans, shown_drug, sym_drug)
    assert not any("HÌNH PHẠT BỔ SUNG" in x for x in issues)


def test_tier1_catches_non155_false_victim_request_requirement():
    shown = {"BLHS Điều 142": "Điều 142. Tội hiếp dâm người dưới 16 tuổi..."}
    ans = {
        "cau_tra_loi": "Tội hiếp dâm người dưới 16 tuổi chỉ được khởi tố khi có yêu cầu của bị hại theo Điều 155 BLTTHS.",
        "dieu_luat": [{"van_ban": "BLHS", "dieu": 142, "khoan": 2, "diem": "b", "trich_dan": ""}],
    }
    issues = deterministic_legal_issues("Con tôi 14 tuổi bị xâm hại có thai", ans, shown)
    assert any("KHÔNG phải tội chỉ khởi tố theo yêu cầu bị hại" in x for x in issues)


def test_factored_cove_runs_independent_verification_without_draft_leak():
    seen_prompts = []

    def fake_gen(prompt, **kw):
        seen_prompts.append(prompt)
        if len(seen_prompts) == 1:
            return json.dumps({"cau_hoi_kiem_chung": ["Điều 321 hay Điều 322 quy định về Tội đánh bạc?"]})
        if len(seen_prompts) == 2:
            return json.dumps({"ket_qua": [{"cau_hoi": "Điều 321 hay Điều 322 quy định về Tội đánh bạc?", "tra_loi_doc_lap": "Điều 321 là Tội đánh bạc; Điều 322 là Tội tổ chức đánh bạc."}]})
        return json.dumps({"co_mau_thuan": True, "loi_can_sua": ["Đổi từ Điều 322 sang Điều 321 BLHS."]})

    shown = {
        "BLHS Điều 321": "Điều 321. Tội đánh bạc\n2. Phạt tù từ 03 năm đến 07 năm.",
        "BLHS Điều 322": "Điều 322. Tội tổ chức đánh bạc\n2. Phạt tù từ 05 năm đến 10 năm.",
    }
    draft_ans = {
        "cau_tra_loi": "Tội tổ chức đánh bạc thuộc khoản 2 Điều 322 khung 5 đến 10 năm.",
        "dieu_luat": [{"van_ban": "BLHS", "dieu": 322, "khoan": 2, "diem": "", "trich_dan": ""}],
    }
    res = run_factored_cove("Tội đánh bạc khoản 2 có được án treo không", draft_ans, shown, fake_gen, force=True)
    assert res["triggered"] is True
    assert len(res["extra_issues"]) == 1
    # Crucial Factored CoVe invariant: Step 2 independent prompt MUST NOT contain the draft answer!
    assert "khung 5 đến 10 năm" not in seen_prompts[1]


def test_build_irac_prompt_includes_symbolic_and_schema():
    p = build_irac_prompt("Hỏi thử", "[BLHS Điều 63]\nNội dung", date_note="Hôm nay 11/2026", symbolic_text="5/15 >= 1/3")
    assert "suy_luan_irac" in p
    assert "gia_thuyet_doi_lap" in p
    assert "5/15 >= 1/3" in p
