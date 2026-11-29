import json

import numpy as np
from PIL import Image

from tools import eval_vision
from workbench.vision_cases import candidate_context, candidate_images, candidate_windows, load_case


def _pixels():
    y, x = np.mgrid[:64, :64]
    field = (600 + 95 * np.sin(x / 2) + 85 * np.cos(y / 3)).astype(np.float32)
    return field[np.newaxis], np.stack([field + index * 10 for index in range(8)])


def test_calibration_artifacts_preserve_aligned_inputs_and_separate_truth(tmp_path, monkeypatch):
    pan, lms = _pixels()
    source = tmp_path / "archived-scene"
    source.mkdir()
    fused_path = source / "fused.tif"
    fused_path.write_bytes(b"projection stub")
    source_report = {
        "output": {"width": 64, "height": 64},
        "pan": {"provenance": {"data_source": "archived pixels"}},
        "job_id": "verified-source-job",
        "coordinate_kind": "engineering",
    }
    monkeypatch.setattr(
        eval_vision, "_archive_jobs", lambda *_: iter([(source, fused_path, source_report)]),
    )
    monkeypatch.setattr(eval_vision, "read_geo_candidate", lambda *_: (pan, lms, lms.copy()))
    dataset = tmp_path / "calibration"
    manifest = eval_vision.build_dataset(dataset, tmp_path)
    assert manifest["case_count"] == 3
    labels = set()
    for case_id in manifest["case_ids"]:
        directory = dataset / "cases" / case_id
        metadata = json.loads((directory / "case.json").read_text(encoding="utf-8"))
        labels.add(metadata["label"])
        assert metadata["candidate_bbox"] == [0, 0, 64, 64]
        with Image.open(directory / "original.png") as original, Image.open(directory / "fused.png") as fused:
            assert original.size == fused.size == (64, 64)
        saved_pan, saved_lms, saved_fused, scale = load_case(directory)
        assert np.array_equal(saved_pan, pan)
        assert np.array_equal(saved_lms, lms)
        assert np.array_equal(saved_fused, lms) == (metadata["label"] == "clear")
        assert scale == 2047.0
        assert (metadata["defect_bbox"] is None) == (metadata["label"] == "clear")
    assert labels == {"clear", "seam", "ghost"}
    report = eval_vision.evaluate(dataset)
    assert report["evaluated_case_ids"] == manifest["case_ids"]
    assert [row["case_id"] for row in report["methods"]["rules"]["samples"]] == manifest["case_ids"]


def test_context_ablation_uses_same_fused_pixels_and_excludes_rule_label():
    pan, lms = _pixels()
    panels = candidate_images(pan, lms, lms)
    assert panels["fused"] is panels["pair"][2]
    assert "LMS" not in candidate_context("fused")
    assert "LMS" in candidate_context("pair")
    analysis = {"label": "PRIVATE_LABEL", "evidence": "PRIVATE_TEXT", "signals": {"valid_fraction": 0.75}}
    context = candidate_context("evidence", analysis)
    assert "0.750" in context
    assert "PRIVATE_LABEL" not in context and "PRIVATE_TEXT" not in context
    assert candidate_windows(12, 9) == [(0, 0, 12, 9)]


def test_class_metrics_count_abstentions_and_wrong_defect_type():
    pairs = (
        ("seam", "seam"), ("ghost", "seam"), ("seam", "uncertain"),
        ("clear", "uncertain"), ("clear", "ghost"), ("ghost", "ghost"),
    )
    metrics = eval_vision.summarize([{"truth": truth, "prediction": prediction} for truth, prediction in pairs])
    assert metrics["reviews"] == 2
    assert metrics["manual_candidates"] == 6
    assert metrics["coverage"] == 4 / 6
    assert metrics["defect_micro"] == {"tp": 2, "fp": 2, "fn": 2, "precision": 0.5, "recall": 0.5}


def test_assisted_workload_unions_flags_and_preserves_raw_results():
    truth = ["seam", "ghost", "clear", "clear", "clear"]
    rule_labels = ["seam", "clear", "uncertain", "seam", "clear"]
    evidence_labels = ["uncertain", "ghost", "clear", "ghost", "clear"]

    def rows(labels):
        return [
            {"case_id": str(index), "truth": expected, "prediction": prediction, "evidence": "raw"}
            for index, (expected, prediction) in enumerate(zip(truth, labels))
        ]

    rules = rows(rule_labels)
    evidence = rows(evidence_labels)
    report = eval_vision.derive_workload({"methods": {"rules": {"samples": rules}, "evidence": {"samples": evidence}}})
    assert report["methods"]["rules"]["samples"] == rules
    assert report["methods"]["evidence"]["samples"] == evidence
    assisted = report["methods"]["assisted"]
    assert [row["prediction"] for row in assisted["samples"]] == ["seam", "ghost", "uncertain", "uncertain", "clear"]
    assert assisted["metrics"]["reviews"] == 2
    assert assisted["metrics"]["manual_candidates"] == 4
