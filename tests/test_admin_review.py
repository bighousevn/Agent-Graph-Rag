"""Admin review queue for ontology findings: open to read, token to decide."""
import json

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import app.api as api  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    (tmp_path / "validation_report.json").write_text(json.dumps(
        [{"muc_do": "loi", "rang_buoc": "C2", "nut": "law:1", "mo_ta": "x"}]), encoding="utf-8")
    monkeypatch.setattr(api, "ONTOLOGY_DIR", tmp_path)
    return TestClient(api.app), tmp_path


def test_read_queue_and_decide_with_token(client, monkeypatch):
    c, tmp = client
    assert c.get("/api/admin/review").json()["con_cho"] == 1
    body = {"index": 0, "quyet_dinh": "duyet", "ghi_chu": "đúng"}
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert c.post("/api/admin/review", json=body).status_code == 403
    monkeypatch.setenv("ADMIN_TOKEN", "t0k")
    assert c.post("/api/admin/review", json=body, headers={"X-Admin-Token": "bad"}).status_code == 403
    assert c.post("/api/admin/review", json=body, headers={"X-Admin-Token": "t0k"}).json()["ok"]
    assert c.get("/api/admin/review").json()["con_cho"] == 0
    assert c.post("/api/admin/review", json={**body, "index": 5}, headers={"X-Admin-Token": "t0k"}).status_code == 404
