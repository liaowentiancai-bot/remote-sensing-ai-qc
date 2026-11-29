import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import Settings, create_app
from workbench.review_store import ReviewStore
from workbench.store import WorkbenchStore
from workbench.vision import VisionInvalidResponse, VisionReviewer


def make_case(data_dir: Path, case_id: str = "controlled-1") -> dict:
    directory = data_dir / "cases" / case_id
    directory.mkdir(parents=True)
    width = height = 40
    rng = np.random.default_rng(10)
    lms = rng.uniform(100, 400, (8, height, width)).astype(np.float32)
    pan = lms[:1].copy()
    fused = lms.copy()
    fused[:, :, width // 2:] += 300
    np.savez_compressed(directory / "arrays.npz", pan=pan, lms=lms, fused=fused, scale=2047.0)
    for name in ("original.png", "fused.png"):
        Image.new("RGB", (width, height), "green").save(directory / name)
    manifest = {
        "id": case_id, "name": "受控样本", "source": "测试",
        "kind": "calibration", "width": width, "height": height, "scale": 2047.0,
        "candidate_bbox": [0, 0, width, height], "label": "truth_not_for_model",
    }
    (directory / "case.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class ReviewerFixture:
    def __init__(self) -> None:
        self.calls = []
        self.error = None
        self.ready = True

    def status(self):
        return {
            "configured": True, "available": self.ready, "provider": "ollama", "model": "fixture",
            "digest": "a" * 64, "reason": None if self.ready else "runtime_unavailable",
        }

    def classify(self, images, context):
        if self.error:
            raise self.error
        self.calls.append((len(images), context))
        return {"label": "clear", "evidence": "fixture model evidence"}


@pytest.fixture
def review_client(tmp_path, monkeypatch):
    model = ReviewerFixture()
    monkeypatch.setattr(VisionReviewer, "from_env", lambda: model)
    data_dir = tmp_path / "calibration"
    make_case(data_dir)
    app = create_app(Settings(state_dir=tmp_path / "state", checkpoint=tmp_path / "missing.pt", vision_data_dir=data_dir))
    with TestClient(app) as client:
        yield client, model


def wait_for_run(client, run_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = client.get(f"/api/vision/runs/{run_id}").json()
        if run["status"] in {"completed", "failed"}:
            return run
        time.sleep(0.05)
    pytest.fail("local review worker did not finish")


def test_review_preserves_rule_disagreement_and_human_verdict(review_client):
    client, model = review_client
    case = client.get("/api/vision/cases").json()["items"][0]
    assert "label" not in case
    assert client.get(case["original_url"]).content.startswith(b"\x89PNG")
    assert client.get("/api/vision/cases/controlled-1/images/arrays.npz").status_code == 404
    submitted = client.post("/api/vision/cases/controlled-1/runs", json={"mode": "evidence"})
    assert submitted.status_code == 202
    run = wait_for_run(client, submitted.json()["id"])
    assert run["status"] == "completed"
    assert run["processed"] == run["total"] == 1
    assert model.calls[0][0] == 3
    assert "归一化跳变" in model.calls[0][1]
    assert "truth_not_for_model" not in model.calls[0][1]
    finding = run["findings"][0]
    assert (finding["label"], finding["rule"]["label"]) == ("clear", "seam")
    assert finding["box"] == [0, 0, 40, 40]
    assert finding["review"] is None
    response = client.patch(
        f"/api/vision/runs/{run['id']}/findings/{finding['id']}", json={"review": "confirmed"},
    )
    assert response.status_code == 200
    persisted = client.get(f"/api/vision/runs/{run['id']}").json()["findings"][0]
    assert persisted["review"] == "confirmed" and persisted["reviewed_at"]
    assert persisted["label"] == "clear" and persisted["rule"]["label"] == "seam"


def test_invalid_response_never_publishes_fabricated_findings(review_client):
    client, model = review_client
    model.error = VisionInvalidResponse("fixture invalid JSON")
    response = client.post("/api/vision/cases/controlled-1/runs", json={"mode": "fused"})
    run = wait_for_run(client, response.json()["id"])
    assert run["status"] == "failed"
    assert run["findings"] == [] and "无效结构" in run["error"]
    model.ready = False
    assert client.get("/api/vision/health").json()["ready"] is False
    assert client.post("/api/vision/cases/controlled-1/runs", json={"mode": "pair"}).status_code == 503


def test_recovery_reuses_pending_run_and_discards_progress(tmp_path):
    store = ReviewStore(WorkbenchStore(tmp_path))
    run = store.submit("scene", "pair", "fixture", "version", 2)
    assert store.submit("scene", "pair", "fixture", "version", 2)["id"] == run["id"]
    assert store.claim()["id"] == run["id"]
    store.progress(run["id"], 1)
    store.recover()
    assert store.get(run["id"])["processed"] == 0
    assert store.claim()["id"] == run["id"]
