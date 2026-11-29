import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from app import Settings, create_app
from workbench.store import Conflict, WorkbenchStore


READY = "a" * 32
REVIEW = "b" * 32


def add_scene(store, scene_id, status):
    return store.add_scene(scene_id, scene_id, "test fixture", {"status": status, "findings": []})


def test_batch_submission_is_atomic_and_idempotent(tmp_path):
    store = WorkbenchStore(tmp_path)
    add_scene(store, READY, "ready")
    add_scene(store, REVIEW, "review")
    with pytest.raises(Conflict):
        store.submit("batch", [READY, REVIEW], "model", 2047, 256, 32)
    assert store.jobs() == []

    def submit(_):
        return store.submit("batch", [READY], "model", 2047, 256, 32)[0]["id"]

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(submit, range(8)))
    assert len(set(ids)) == 1
    assert store.submit("batch", [READY], None, 2047, 256, 32)[0]["id"] == ids[0]
    with pytest.raises(Conflict):
        store.submit("batch", [READY], "model", 2047, 128, 32)


def test_interrupted_job_is_recovered_without_publishing_old_artifacts(tmp_path):
    store = WorkbenchStore(tmp_path)
    add_scene(store, READY, "ready")
    submitted = store.submit("first", [READY], "model", 2047, 256, 32)[0]
    old = store.claim()
    old_directory = store.artifact_dir(old)
    old_directory.mkdir(parents=True)
    (old_directory / "fused.tif").write_bytes(b"incomplete")
    assert store.job(submitted["id"])["artifacts"] == {}
    assert store.recover() == 1
    resumed = store.claim()
    assert resumed["attempt"] == old["attempt"] + 1
    store.finish(old, "succeeded")
    assert store.job(resumed["id"])["status"] == "running"
    store.finish(resumed, "failed", "test failure")
    assert store.retry(resumed["id"], "model")["status"] == "queued"


@pytest.fixture
def workbench_client(tmp_path, monkeypatch):
    import geo
    from model import inference

    def sample_run(pan, ms, output_dir, model, *, progress, **kwargs):
        progress(1, 1)
        (output_dir / "fused.tif").write_bytes(b"fixture result")
        return {
            "status": "completed",
            "findings": [{"code": "coverage", "severity": "info", "message": "fixture evidence"}],
        }

    model = torch.nn.Conv2d(1, 1, 1)
    model.config = SimpleNamespace(guidance="raw_pan")
    monkeypatch.setattr(inference, "load_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(geo, "run_scene", sample_run)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture model")
    application = create_app(Settings(
        state_dir=tmp_path / "state", checkpoint=checkpoint,
        evaluation_dir=tmp_path / "eval", ollama_url="http://127.0.0.1:11434", ollama_model="fixture",
    ))
    with TestClient(application) as client:
        add_scene(application.state.store, READY, "ready")
        add_scene(application.state.store, REVIEW, "review")
        yield client


def test_job_report_and_artifacts(workbench_client):
    client = workbench_client
    assert client.get("/api/health").json()["model_guidance"] == "raw_pan"
    assert client.get("/api/evaluation").json() == {"available": False}
    rejected = client.post("/api/jobs", json={"scene_ids": [REVIEW]}, headers={"Idempotency-Key": "review"})
    assert rejected.status_code == 409
    submitted = client.post("/api/jobs", json={"scene_ids": [READY]}, headers={"Idempotency-Key": "one"})
    assert submitted.status_code == 202
    job = submitted.json()["items"][0]
    deadline = time.monotonic() + 5
    while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.1)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "succeeded", job
    assert job["progress"] == 1
    assert job["report"]["model_sha256"] == job["model_sha256"]
    assert client.get(job["artifacts"]["fused.tif"]).content == b"fixture result"
    assert client.get(f"/api/jobs/{job['id']}/artifacts/checkpoint.pt").status_code == 404
    explanation = client.post("/api/agent/explain", json={"job_id": job["id"]}).json()
    assert explanation["evidence"][0]["code"] == "coverage"


def test_upload_rejects_non_tiff_even_with_tiff_filename(workbench_client):
    response = workbench_client.post(
        "/api/scenes", data={"name": "fixture"},
        files={"pan": ("pan.tif", b"not tiff"), "ms": ("ms.tif", b"not tiff")},
    )
    assert response.status_code == 422
    assert len(workbench_client.get("/api/scenes").json()["items"]) == 2


def test_agent_cannot_queue_jobs_or_select_unapproved_scene(workbench_client, monkeypatch):
    def ollama_reply(*args, **kwargs):
        return httpx.Response(
            200, request=httpx.Request("POST", "http://127.0.0.1:11434/api/chat"),
            json={"message": {"content": json.dumps({"scene_ids": [REVIEW], "message": "draft"})}},
        )

    monkeypatch.setattr("workbench.agent.httpx.post", ollama_reply)
    response = workbench_client.post("/api/agent/plan", json={"message": "处理全部"})
    assert response.json()["scene_ids"] == []
    assert workbench_client.get("/api/jobs").json()["items"] == []


def test_offline_draft_selects_ready_scenes_without_submitting(tmp_path):
    application = create_app(Settings(state_dir=tmp_path, checkpoint=tmp_path / "missing.pt"))
    with TestClient(application) as client:
        add_scene(application.state.store, READY, "ready")
        add_scene(application.state.store, REVIEW, "review")
        assert client.get("/api/health").json()["agent_mode"] == "rules"
        response = client.post("/api/agent/plan", json={"message": "选择全部通过预检的影像"})
        assert response.json()["scene_ids"] == [READY]
        assert client.get("/api/jobs").json()["items"] == []
