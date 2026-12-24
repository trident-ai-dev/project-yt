from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from ytv2 import pipeline, visual_assets, visual_verify, retrieval_learning


def _jpeg_bytes(width: int = 1280, height: int = 720) -> bytes:
    image = Image.new("RGB", (width, height), (30, 40, 55))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_remote_video_candidate_requires_five_frame_vlm_pass(monkeypatch):
    # Stale cache records without a query fingerprint must be rechecked.
    monkeypatch.setattr(visual_verify, "_candidate_qc_load",
                        lambda _key: {"decision": "pass", "confidence": 1.0})
    monkeypatch.setattr(visual_verify, "_candidate_qc_save", lambda *_args: None)
    monkeypatch.setattr(visual_verify, "_sample_remote_video",
                        lambda _candidate: ["frame"] * 5)
    monkeypatch.setattr(visual_verify, "_vlm_candidate_request", lambda *_args: {
        "decision": "pass", "confidence": 0.96, "visible_scene": "woman walking in hallway",
        "frame_summaries": ["hallway and subject"] * 5,
        "matching_frame_indices": [1, 2, 3, 4, 5],
        "core_subject_match": True, "setting_match": True, "action_match": True,
        "any_people_visible": True, "missing_requirements": [],
        "contradictions": [], "reason": "subject, setting and action visible",
    })
    candidate = {
        "id": "remote-video-1", "source": "pexels",
        "direct_url": "https://example.invalid/video.mp4",
        "duration": 12, "title": "Woman walking through hallway",
    }
    result = visual_verify.verify_video_candidate(
        candidate, "woman walking through a hallway"
    )
    assert result["decision"] == "pass"
    assert result["frames_sampled"] == 5
    assert result["matching_frame_count"] == 5


def test_remote_video_candidate_uses_normalized_hand_seat_core_target(monkeypatch):
    captured = {}
    monkeypatch.setattr(visual_verify, "_candidate_qc_load", lambda _key: {
        "decision": "pass", "confidence": 1.0,
    })
    monkeypatch.setattr(visual_verify, "_candidate_qc_save", lambda _key, result: captured.update(saved=result))
    monkeypatch.setattr(visual_verify, "_sample_remote_video", lambda _candidate: ["frame"] * 5)

    def fake_vlm(prompt, frames, schema, name):
        captured.update(prompt=prompt, frames=frames, schema=schema, name=name)
        return {
            "decision": "pass", "confidence": 0.93,
            "visible_scene": "Dirty hands press into a grey fabric train-seat cushion.",
            "frame_summaries": ["A hand presses against grey upholstered train-seat fabric."] * 5,
            "matching_frame_indices": [1, 2, 3, 4, 5],
            "any_people_visible": True,
            "core_subject_match": True, "setting_match": True, "action_match": True,
            "supported_requirements": ["hands pressing", "train-seat cushion"],
            "missing_requirements": [], "contradictions": [],
            "reason": "Hands press into the train-seat cushion in all sampled frames.",
        }

    monkeypatch.setattr(visual_verify, "_vlm_candidate_request", fake_vlm)
    candidate = {
        "id": "pexels:hand-seat-1", "source": "pexels",
        "title": "Close up shot of hands with soil",
        "direct_url": "https://example.invalid/hand-seat.mp4", "duration": 12,
    }
    result = visual_verify.verify_video_candidate(
        candidate, "second wet handprint appearing beside first train seat",
    )
    assert result["decision"] == "pass"
    assert result["query_key"] == "hand pressing into a train seat cushion"
    assert result["prompt_version"].endswith("remote-candidate-v2-core-visible")
    assert "ORIGINAL PLANNED SHOT" in captured["prompt"]
    assert "CORE VISIBLE SHOT TO VERIFY" in captured["prompt"]
    assert "Do NOT require those effects to exist" in captured["prompt"]
    assert "A generic train-seat shot without the required" in captured["prompt"]
    assert len(captured["frames"]) == 5


def test_still_candidate_requires_critical_details_and_pass(monkeypatch):
    # An older still prompt version cannot authorize a new candidate download.
    monkeypatch.setattr(visual_verify, "_candidate_qc_load", lambda _key: {
        "decision": "pass", "query_key": "woman at train doorway",
        "prompt_version": visual_verify.PROMPT_VERSION + "-still-image-v1",
    })
    monkeypatch.setattr(visual_verify, "_candidate_qc_save", lambda *_args: None)
    monkeypatch.setattr(visual_verify, "_sample_image_url",
                        lambda _url: (base64.b64encode(b"small-preview").decode(), "preview-sha"))
    good = {
        "decision": "pass", "classification": "close_visual_still",
        "confidence": 0.93, "visible_scene": "woman standing at train doorway",
        "essential_subject_match": True, "setting_match": True,
        "pose_or_state_match": True, "critical_requirements_match": True,
        "temporal_action_not_verifiable": True,
        "supported_requirements": ["woman", "train doorway"],
        "missing_requirements": ["train is moving"],
        "contradictions": [], "reason": "central scene is preserved",
    }
    monkeypatch.setattr(visual_verify, "_vlm_candidate_request", lambda *_args: dict(good))
    result = visual_verify.verify_image_candidate(
        {"id": "photo-1", "preview_url": "https://example.invalid/preview.jpg"},
        "woman at train doorway, train slowing",
    )
    assert result["decision"] == "pass"
    assert result["classification"] == "close_visual_still"
    assert result["temporal_action_not_verifiable"] is True

    bad = dict(good, critical_requirements_match=False)
    monkeypatch.setattr(visual_verify, "_vlm_candidate_request", lambda *_args: dict(bad))
    result = visual_verify.verify_image_candidate(
        {"id": "photo-2", "preview_url": "https://example.invalid/preview2.jpg"},
        "woman at train doorway with red emergency light",
        force=True,
    )
    assert result["decision"] == "reject"


def test_full_photo_download_is_blocked_without_vision_pass(tmp_path):
    candidate = {"id": "photo-1", "source": "pexels",
                 "direct_url": "https://example.invalid/photo.jpg"}
    with pytest.raises(RuntimeError, match="vision PASS"):
        visual_assets.download_approved_image(
            candidate, tmp_path / "photo.jpg", "woman at train doorway",
            {"decision": "unknown"},
        )


def test_full_photo_download_keeps_provenance_and_vision_result(tmp_path, monkeypatch):
    payload = _jpeg_bytes()

    class FakeResponse:
        headers = {"Content-Type": "image/jpeg", "Content-Length": str(len(payload))}
        def raise_for_status(self):
            return None
        def iter_content(self, chunk_size=65536):
            for offset in range(0, len(payload), chunk_size):
                yield payload[offset:offset + chunk_size]
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(visual_assets.requests, "get", lambda *_args, **_kwargs: FakeResponse())
    qc = {
        "decision": "pass", "classification": "exact_visual_still",
        "confidence": 0.98, "model": visual_verify.MODEL,
        "query_key": "scene: woman at train doorway",
        "prompt_version": visual_verify.PROMPT_VERSION + "-still-image-v3",
        "critical_requirements_match": True,
    }
    candidate = {
        "id": "pexels:123", "source": "pexels", "title": "Train doorway",
        "direct_url": "https://example.invalid/photo.jpg",
        "page_url": "https://www.pexels.com/photo/123/",
        "uploader": "Contributor", "license": "Pexels License",
        "license_url": "https://www.pexels.com/license/",
    }
    path, metadata = visual_assets.download_approved_image(
        candidate, tmp_path / "still.jpg", "woman at train doorway", qc
    )
    assert path.is_file()
    assert metadata["kind"] == "image"
    assert metadata["visual_verification"]["decision"] == "pass"
    assert metadata["page_url"] == candidate["page_url"]
    assert metadata["license_url"] == candidate["license_url"]
    saved = json.loads(Path(str(path) + ".source.json").read_text())
    assert saved["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_photo_fallback_completes_original_visual_slot_and_review_inventory(tmp_path):
    photo_path = tmp_path / "fallback.jpg"
    photo_path.write_bytes(_jpeg_bytes())
    spec = {"kind": "video", "query": "woman at train doorway", "duration": 12.0}
    row = {
        "kind": "image", "planned_kind": "video", "visual_fallback": True,
        "index": 0, "path": str(photo_path), "title": "Train doorway",
        "source": "pexels",
        "visual_qc": {"decision": "pass", "classification": "exact_visual_still"},
        "image_visual_qc": {"decision": "pass"},
        "image_metadata": {
            "provider": "pexels", "page_url": "https://www.pexels.com/photo/123/",
            "license_url": "https://www.pexels.com/license/",
        },
    }
    coverage = pipeline._download_asset_coverage([spec], [row])
    assert coverage["visuals"]["planned"] == 1
    assert coverage["visuals"]["found_and_verified"] == 1
    assert coverage["visuals"]["video_found"] == 0
    assert coverage["visuals"]["image_found"] == 1
    assert coverage["stock_footage"]["found_and_verified"] == 0
    assert coverage["stock_images"]["found_and_verified"] == 1

    review = pipeline._download_review_inventory([spec], [row])
    item = review["items"][0]
    assert item["kind"] == "image"
    assert item["planned_kind"] == "video"
    assert item["category"] == "stock_images"
    assert item["found"] is True
    assert item["visual_verification"]["decision"] == "pass"


def test_still_source_preflight_and_visual_slot_union_keep_exact_frames(tmp_path):
    from ytv2 import pipeline

    path = tmp_path / "still.png"
    Image.new("RGB", (1920, 1080), (12, 20, 30)).save(path)
    info = pipeline._preflight_render_sources(
        [{"kind": "image", "path": str(path)}], [288], 24
    )
    assert len(info) == 1
    assert info[0]["is_image"] is True
    assert info[0]["video_duration"] == pytest.approx(12.0)

    specs = [{"kind": "video", "query": "woman at train doorway", "duration": 12.0}]
    visual = {
        "kind": "image", "index": 0, "path": str(path),
        "visual_qc": {"decision": "pass"},
    }
    pipeline._validate_video_completeness(specs, [visual])
    with pytest.raises(RuntimeError, match="VLM PASS"):
        pipeline._validate_video_completeness(
            specs, [{**visual, "visual_qc": {"decision": "unknown"}}]
        )


def test_learning_store_is_aggregate_bounded_and_never_trains_a_model(tmp_path, monkeypatch):
    from ytv2 import config
    monkeypatch.setattr(config, "HOME", tmp_path)
    retrieval_learning._STATE = None
    retrieval_learning.record(
        "image", "pexels", "woman train doorway", "vision_pass",
        elapsed_s=3.0, ram_mb=240.0,
    )
    retrieval_learning.record(
        "image", "pexels", "woman train doorway", "download_ok",
        elapsed_s=1.2, bytes_count=512_000, ram_mb=260.0,
    )
    snap = retrieval_learning.snapshot()
    assert snap["model_training"] is False
    assert snap["strategy_count"] == 1
    row = snap["image"][0]
    assert row["vision_pass"] == 1
    assert row["downloads"] == 1
    assert row["bytes_ewma"] > 0
    assert row["ram_ewma_mb"] > 0
    assert (tmp_path / "cache" / "visual_retrieval_learning.json").is_file()
    retrieval_learning._STATE = None



def test_final_image_integrity_gate_checks_vlm_provenance_hash_and_workspace(tmp_path, monkeypatch):
    import time

    project_dir = tmp_path / "project"
    assets = project_dir / "assets"
    assets.mkdir(parents=True)
    image_path = assets / "approved.jpg"
    image_path.write_bytes(_jpeg_bytes())
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    qc = {
        "decision": "pass", "classification": "exact_visual_still",
        "confidence": 0.99, "model": visual_verify.MODEL,
        "query_key": "scene: train doorway",
        "prompt_version": visual_verify.PROMPT_VERSION + "-still-image-v3",
        "critical_requirements_match": True,
    }
    metadata = {
        "provider": "pexels", "page_url": "https://www.pexels.com/photo/123/",
        "license": "Pexels License", "license_url": "https://www.pexels.com/license/",
        "sha256": digest, "visual_verification": qc,
    }
    Path(str(image_path) + ".source.json").write_text(json.dumps(metadata))
    manifest = {"download_checkpoint": {"rows": []}}
    monkeypatch.setattr(pipeline.config, "work_dir", lambda _pid: project_dir)
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    monkeypatch.setattr(pipeline, "_save", lambda _pid, value: manifest.update(value))
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)

    row = {
        "kind": "image", "index": 0, "path": str(image_path),
        "visual_qc": qc, "image_metadata": metadata,
    }
    result = pipeline._strict_filter_image_assets(
        "image-qc-test", [{"kind": "video", "query": "train doorway"}], [row]
    )
    assert len(result) == 1
    assert result[0]["content_sha256"] == digest
    assert result[0]["checks"]["downloaded_bytes_match_provenance"] is True
    assert manifest["download_checkpoint"]["rows"][0]["kind"] == "image"



def test_pipeline_video_selection_filters_every_candidate_through_vision(monkeypatch):
    from ytv2 import visual_verify
    monkeypatch.setattr(pipeline, "_load", lambda _pid: {"inputs": {"style": "default"}})
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_video_candidate_matches_query", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        visual_verify, "verify_video_candidate",
        lambda candidate, _query: {
            "decision": "pass" if candidate["id"] == "approved" else "reject",
            "reason": "fixture",
            "elapsed_s": 0.1,
        },
    )
    spec = {"query": "woman in hallway", "duration": 8.0}
    candidates = [
        {"id": "approved", "source": "pexels", "title": "Woman hallway", "duration": 10},
        {"id": "rejected", "source": "pixabay", "title": "Hallway", "duration": 10,
         "visual_qc": {"decision": "pass", "query_key": "unrelated scene"}},
    ]
    selected_pool = pipeline._screen_video_candidates(
        "vision-stage-test", spec, candidates,
        phase="test-stage-2", max_candidates=2,
    )
    assert [row["id"] for row in selected_pool] == ["approved"]
    assert selected_pool[0]["visual_qc"]["decision"] == "pass"


def test_last_resort_video_picker_rejects_unchecked_global_candidates(monkeypatch):
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda _row: False)
    monkeypatch.setattr(pipeline.god_healer, "source_admit",
                        lambda *_args, **_kwargs: {"allowed": True})
    monkeypatch.setattr(pipeline.media, "choose_video",
                        lambda rows, *_args, **_kwargs: dict(rows[0]) if rows else None)
    candidate = {
        "id": "unchecked", "source": "pexels",
        "title": "Hallway", "duration": 20,
        "url": "https://example.invalid/hallway.mp4",
    }
    pick, _reason = pipeline._fallback_real_video_pick(
        [candidate], [], 8, set(), set(), "default", None,
        allow_reuse=False,
    )
    assert pick is None
    candidate["visual_qc"] = {"decision": "pass"}
    candidate["ytv2_visual_verified"] = True
    pick, _reason = pipeline._fallback_real_video_pick(
        [candidate], [], 8, set(), set(), "default", None,
        allow_reuse=False,
    )
    assert pick is not None
    assert pick["id"] == "unchecked"



def test_vlm_pass_overrides_sparse_provider_title_and_tags(monkeypatch, tmp_path):
    from ytv2 import media

    monkeypatch.setattr(media, "video_source_is_eligible", lambda _candidate: True)
    monkeypatch.setattr(media, "video_query_relevance", lambda *_args, **_kwargs: False)
    candidate = {
        "id": "visually-correct", "source": "pexels",
        "title": "", "description": "", "tags": [],
        "visual_qc": {"decision": "pass"},
        "ytv2_visual_verified": True,
    }
    assert media.video_candidate_matches_query(
        "woman in a train doorway", candidate
    ) is True

    captured = {}
    monkeypatch.setattr(media, "_healed_download",
                        lambda pick, out, *_args, **_kwargs: captured.update({"pick": pick}) or Path(out))
    path = media.download_video(
        candidate, tmp_path / "visual-pass.mp4", 8.0,
        requested_query="woman in a train doorway",
    )
    assert path == tmp_path / "visual-pass.mp4"
    assert captured["pick"]["id"] == "visually-correct"


def test_image_preview_retries_bounded_429_then_reads_valid_photo(monkeypatch):
    import requests

    payload = _jpeg_bytes()
    calls = []
    sleeps = []

    class FakeResponse:
        def __init__(self, status_code):
            self.status_code = status_code
            self.headers = (
                {"Retry-After": "0"} if status_code == 429 else
                {"Content-Type": "image/jpeg", "Content-Length": str(len(payload))}
            )
            self.closed = False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"{self.status_code} rate limited")

        def iter_content(self, chunk_size=65536):
            for offset in range(0, len(payload), chunk_size):
                yield payload[offset:offset + chunk_size]

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()
            return False

    responses = [FakeResponse(429), FakeResponse(200)]

    def fake_get(*_args, **_kwargs):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(visual_verify.requests, "get", fake_get)
    monkeypatch.setattr(visual_verify.time, "sleep", lambda seconds: sleeps.append(seconds))
    encoded, digest = visual_verify._sample_image_url("https://example.invalid/preview.jpg")
    assert len(calls) == 2
    assert responses == []
    assert len(base64.b64decode(encoded)) > 1024
    assert digest == hashlib.sha256(payload).hexdigest()
    assert sleeps == []  # Retry-After: 0 must not introduce a delay.


def test_image_fallback_logs_rate_limited_preview_as_unknown_not_reject(monkeypatch):
    from ytv2 import media_apis

    rows = [{
        "id": "pixabay:rate-limited-photo",
        "source": "pixabay",
        "title": "Girl on a playground swing",
        "preview_url": "https://example.invalid/preview.jpg",
        "direct_url": "https://example.invalid/photo.jpg",
    }]
    logs = []
    monkeypatch.setattr(media_apis, "search_images", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(pipeline, "_visual_subject_recovery_queries", lambda _q: [])
    monkeypatch.setattr(retrieval_learning, "rank_candidates", lambda items, *_args: items)
    monkeypatch.setattr(retrieval_learning, "strategy_score", lambda *_args: 0.0)
    monkeypatch.setattr(retrieval_learning, "record", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(visual_verify, "verify_image_candidate", lambda *_args, **_kwargs: {
        "decision": "unknown",
        "reason": "image preview/VLM check failed: HTTPError: 429 Too Many Requests",
    })
    monkeypatch.setattr(pipeline, "_log", lambda _pid, message: logs.append(message))

    chosen, qc = pipeline._find_verified_image_candidate(
        "yt-test-rate-limit", {"query": "girl sitting on train seat"},
        max_candidates=1,
    )
    assert chosen is None
    assert qc is None
    assert any("Image vision gate: UNKNOWN pixabay" in line for line in logs)
    assert not any("Image vision gate: REJECT pixabay" in line for line in logs)
    assert any("1 not evaluable" in line for line in logs)



def test_static_image_recovery_queries_keep_train_scene_subjects():
    seat = pipeline._visual_image_recovery_queries(
        "little girl feet dangling train seat stopping swing closeup"
    )
    doorway = pipeline._visual_image_recovery_queries(
        "girl mouthing words silent warning train doorway POV"
    )
    ear = pipeline._visual_image_recovery_queries(
        "POV ear closeup invisible presence whispering horror"
    )
    assert seat == [
        "girl sitting on train seat feet visible",
        "close up child feet dangling from train seat",
    ]
    assert doorway == [
        "girl standing in train carriage doorway passenger",
        "young girl inside train next to carriage doors",
    ]
    assert ear == [
        "close up ear person listening train carriage",
        "close up human ear person listening stock photo",
    ]


def test_image_fallback_uses_static_queries_and_checks_four_candidates(monkeypatch):
    from ytv2 import media_apis
    from app import resources

    queried = []
    candidates = [
        {"id": f"pexels:still-{i}", "source": "pexels", "title": f"Train passenger {i}",
         "preview_url": f"https://example.invalid/{i}.jpg", "direct_url": f"https://example.invalid/{i}.jpg"}
        for i in range(5)
    ]
    logs = []
    monkeypatch.setattr(media_apis, "search_images",
                        lambda query, **_kw: queried.append(query) or candidates)
    monkeypatch.setattr(resources, "mem_available_mb", lambda: 2400)
    monkeypatch.setattr(retrieval_learning, "rank_candidates", lambda items, *_args: items)
    monkeypatch.setattr(retrieval_learning, "strategy_score", lambda *_args: 0.0)
    monkeypatch.setattr(retrieval_learning, "record", lambda *_args, **_kwargs: None)
    checked = []
    def verify(candidate, *_args, **_kwargs):
        checked.append(candidate["id"])
        return {"decision": "pass" if len(checked) == 4 else "reject",
                "confidence": 0.91, "classification": "close_visual_still",
                "reason": "current scene visible", "query_key": "query"}
    monkeypatch.setattr(visual_verify, "verify_image_candidate", verify)
    monkeypatch.setattr(pipeline, "_log", lambda _pid, message: logs.append(message))

    chosen, qc = pipeline._find_verified_image_candidate(
        "yt-test-image-query",
        {"query": "little girl feet dangling train seat stopping swing closeup",
         "story_title": "Ghost Train Encounter"},
    )
    assert queried == [
        "little girl feet dangling train seat stopping swing closeup",
        "girl sitting on train seat feet visible",
        "close up child feet dangling from train seat",
    ]
    assert len(checked) == 4
    assert chosen is not None
    assert chosen["id"] == "pexels:still-3"
    assert qc["decision"] == "pass"



def test_preview_pixel_limit_does_not_mutate_process_wide_pillow_limit(monkeypatch):
    payload = _jpeg_bytes(width=640, height=480)
    original_limit = Image.MAX_IMAGE_PIXELS

    class FakeResponse:
        status_code = 200
        headers = {"Content-Type": "image/jpeg", "Content-Length": str(len(payload))}
        def raise_for_status(self):
            return None
        def iter_content(self, chunk_size=65536):
            yield payload
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(visual_verify.requests, "get", lambda *_args, **_kwargs: FakeResponse())
    visual_verify._sample_image_url("https://example.invalid/preview.jpg")
    assert Image.MAX_IMAGE_PIXELS == original_limit
    assert visual_assets.Image.MAX_IMAGE_PIXELS == original_limit


def test_full_resolution_24mp_photo_is_not_rejected_by_preview_limit(tmp_path, monkeypatch):
    # 4000x6000 is the size reported by the approved Pexels ear close-up.
    # It is within visual_assets' independent 30 MP full-resolution ceiling.
    image_path = tmp_path / "portrait-24mp.jpg"
    Image.new("RGB", (4000, 6000), (20, 30, 40)).save(image_path, format="JPEG", quality=80)
    assert image_path.stat().st_size > 2048

    class FakeResponse:
        status_code = 200
        headers = {"Content-Type": "image/jpeg", "Content-Length": str(image_path.stat().st_size)}
        def raise_for_status(self):
            return None
        def iter_content(self, chunk_size=65536):
            with image_path.open("rb") as stream:
                while True:
                    chunk = stream.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(visual_assets.requests, "get", lambda *_args, **_kwargs: FakeResponse())
    qc = {
        "decision": "pass", "classification": "exact_visual_still",
        "confidence": 0.96, "query_key": "pov ear closeup invisible presence whispering horror",
        "prompt_version": visual_verify.PROMPT_VERSION + "-still-image-v3",
        "critical_requirements_match": True,
    }
    candidate = {
        "id": "pexels:ear-24mp", "source": "pexels", "title": "Close up of an ear",
        "direct_url": "https://example.invalid/ear.jpg",
        "page_url": "https://www.pexels.com/photo/ear-closeup/",
        "license": "Pexels License", "license_url": "https://www.pexels.com/license/",
    }
    path, metadata = visual_assets.download_approved_image(
        candidate, tmp_path / "ear.jpg", "POV ear closeup invisible presence whispering horror", qc
    )
    assert path.is_file()
    assert metadata["width"] == 4000
    assert metadata["height"] == 6000
    assert metadata["bytes"] == image_path.stat().st_size



def test_strict_image_qc_deduplicates_same_slot_same_bytes_without_deleting_file(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    assets = project_dir / "assets"
    assets.mkdir(parents=True)
    image_path = assets / "approved.jpg"
    image_path.write_bytes(_jpeg_bytes())
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    qc = {
        "decision": "pass", "classification": "exact_visual_still",
        "confidence": 0.99, "model": visual_verify.MODEL,
        "query_key": "scene: train doorway",
        "prompt_version": visual_verify.PROMPT_VERSION + "-still-image-v3",
        "critical_requirements_match": True,
    }
    metadata = {
        "provider": "pexels", "page_url": "https://www.pexels.com/photo/123/",
        "license": "Pexels License", "license_url": "https://www.pexels.com/license/",
        "sha256": digest, "visual_verification": qc,
    }
    Path(str(image_path) + ".source.json").write_text(json.dumps(metadata))
    manifest = {"download_checkpoint": {"rows": []}}
    logs = []
    monkeypatch.setattr(pipeline.config, "work_dir", lambda _pid: project_dir)
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    monkeypatch.setattr(pipeline, "_save", lambda _pid, value: manifest.update(value))
    monkeypatch.setattr(pipeline, "_log", lambda _pid, message: logs.append(message))

    row = {
        "kind": "image", "index": 0, "path": str(image_path),
        "visual_qc": qc, "image_metadata": metadata,
    }
    result = pipeline._strict_filter_image_assets(
        "image-qc-duplicate-test",
        [{"kind": "video", "query": "train doorway"}],
        [dict(row), dict(row)],
    )
    assert len(result) == 1
    assert result[0]["content_sha256"] == digest
    assert image_path.is_file()
    assert Path(str(image_path) + ".source.json").is_file()
    assert not manifest.get("image_qc_rejected_slots")
    assert any("Deduplicated repeated still-image row for slot #0" in line for line in logs)
    assert len(manifest["download_checkpoint"]["rows"]) == 1



def test_still_checkpoint_path_is_checked_against_actual_assets_root(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    valid = assets / "image-010-exact-feet.jpg"
    valid.write_bytes(_jpeg_bytes())
    outside = tmp_path / "image-010.jpg"
    outside.write_bytes(_jpeg_bytes())
    nested = assets / "assets"
    nested.mkdir()
    wrong_nested = nested / "image-010.jpg"
    wrong_nested.write_bytes(_jpeg_bytes())

    assert pipeline._asset_path_within_dir(assets, valid)
    assert not pipeline._asset_path_within_dir(assets, outside)
    assert not pipeline._asset_path_within_dir(nested, valid)
