"""scripts/score_luatvietnam.py on made-up answers (no LLM)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "score_luatvietnam", Path(__file__).resolve().parents[1] / "scripts" / "score_luatvietnam.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

GOLD = {"1": {"dieu_luat_bat_buoc": [{"luat": "BLHS", "dieu": "173"}],
              "trich_dan_luat_su": [{"luat": "BLHS", "dieu": "173", "khoan": "2", "diem": "c"}]},
        "2": {"dieu_luat_bat_buoc": [{"luat": "BLHS", "dieu": "134"}, {"luat": "BLTTHS", "dieu": "155"}],
              "trich_dan_luat_su": [{"luat": "BLHS", "dieu": "134", "khoan": "", "diem": ""}]}}


def _ans(qid, cites, text="trả lời"):
    return {"id": qid, "tra_loi": {"cau_tra_loi": text, "dieu_luat": cites}}


def test_scores_articles_and_khoan():
    a = S.score_answers([_ans("1", [{"luat": "BLHS", "dieu": "173", "khoan": "1"}]),
                         _ans("2", [{"luat": "BLHS", "dieu": "134", "khoan": "1"}])], GOLD)
    b = S.score_answers([_ans("1", [{"luat": "Bộ luật Hình sự", "dieu": "173", "khoan": "2", "diem": "c"}]),
                         _ans("2", [{"luat": "BLHS", "dieu": "134"}, {"luat": "BLTTHS", "dieu": "155"}])], GOLD)
    assert a["1"]["khoan_recall"] == 0.0 and b["1"]["khoan_recall"] == 1.0
    assert a["2"]["dieu_recall"] == 0.5 and b["2"]["dieu_recall"] == 1.0
    assert a["2"]["khoan_recall"] is None  # the lawyer cites no khoản there
    s = S.summary(b)
    assert s["dieu_recall"]["trung_binh"] == 1.0 and s["khoan_recall"]["so_cau"] == 1
    pr = S.paired(a, b)
    assert pr["dieu_recall"]["b_hon"] == 1 and pr["dieu_recall"]["a_hon"] == 0


def test_sign_test():
    assert S.sign_test(0, 0) == 1.0
    assert abs(S.sign_test(8, 5) - 0.581) < 0.001  # same as the exact McNemar numbers in the docs
    assert S.sign_test(10, 0) < 0.01
