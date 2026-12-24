import asyncio
import copy
import json
import threading
from pathlib import Path



def test_state_save_preserves_commit_order(monkeypatch, tmp_path):
    import app.state as st

    monkeypatch.setattr(st, "manifest_path", lambda pid: tmp_path / f"{pid}.json")
    original_replace = st.os.replace
    gate = threading.Event()
    release = threading.Event()

    def delayed_replace(src, dst):
        marker = json.loads(Path(src).read_text()).get("marker")
        if marker == "OLD":
            gate.set()
            release.wait(2)
        return original_replace(src, dst)

    monkeypatch.setattr(st.os, "replace", delayed_replace)
    base = st.new_project("cycle2-state", {"x": 0})
    old = copy.deepcopy(base)
    new = copy.deepcopy(base)
    old["marker"], new["marker"] = "OLD", "NEW"
    first = threading.Thread(target=st.save, args=(old,))
    second = threading.Thread(target=st.save, args=(new,))
    first.start()
    assert gate.wait(1)
    second.start()
    assert second.is_alive()
    release.set()
    first.join(2)
    second.join(2)
    assert json.loads((tmp_path / "cycle2-state.json").read_text())["marker"] == "NEW"


def test_event_compaction_does_not_drop_concurrent_append(monkeypatch, tmp_path):
    import app.events as ev

    journal = tmp_path / "events.jsonl"
    journal.write_text(
        "\n".join(json.dumps({"seq": i}) for i in range(6005)) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ev, "events_path", lambda _pid: journal)
    original_compact = ev._compact_journal
    started = threading.Event()
    release = threading.Event()

    def paused_compact(path):
        started.set()
        release.wait(2)
        original_compact(path)

    monkeypatch.setattr(ev, "_compact_journal", paused_compact)
    bus = ev.EventBus()
    bus._seq = 199
    first = threading.Thread(target=lambda: bus.emit("A", {}, "p"))
    second = threading.Thread(target=lambda: bus.emit("B", {}, "p"))
    first.start()
    assert started.wait(1)
    second.start()
    assert second.is_alive()
    release.set()
    first.join(2)
    second.join(2)
    rows = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines()]
    assert any(row.get("type") == "B" for row in rows)


def test_sfx_placement_volume_reaches_ffmpeg_filter(monkeypatch, tmp_path):
    import app.pipeline.audio as audio
    calls = []
    monkeypatch.setattr(audio.ffmpeg, "audio_decoder_args", lambda _p: [])
    monkeypatch.setattr(audio.ffmpeg, "probe",
                        lambda _p: {"duration": 1.0, "audio": {"codec": "pcm_s16le"}})
    monkeypatch.setattr(audio.ffmpeg, "run_ffmpeg",
                        lambda args, **_kw: calls.append(args))
    audio.build_chunk_audio(
        {"_audio_duration": 1.0},
        {"music": {"use": False}, "ambience": {"use": False}, "sfx": []},
        "/tmp/narr.wav", 0.0,
        {"music": None, "ambience": None,
         "sfx": [{"file": str(tmp_path / "x.wav"), "t_start": 0.0, "volume": 0.9}]},
        str(tmp_path / "out.wav"),
    )
    assert any("volume=0.900[sfx0]" in value for value in calls[-1])


def test_hardware_backend_reports_software_when_no_hw_encoder(monkeypatch):
    import app.media.hardware as hw
    monkeypatch.setattr(hw, "media_codecs",
                        lambda: {"encoders": [], "decoders": []})
    monkeypatch.setattr(hw, "opencl", lambda: {"usable": False})
    monkeypatch.setattr(hw, "nnapi_devices", lambda: [])
    assert hw.production_backend()["video_encode"] == "libx264"
    assert hw.production_backend()["video_decode"] == "software"


def test_hardware_report_uses_single_vulkan_runtime_probe(monkeypatch):
    import app.media.hardware as hw

    monkeypatch.setattr(hw, "vulkan", lambda: {"ok": True})
    monkeypatch.setattr(hw, "opencl", lambda: {"usable": False})
    monkeypatch.setattr(hw, "nnapi_report", lambda run_selftest=False: [])
    monkeypatch.setattr(hw, "media_codecs",
                        lambda: {"encoders": [], "decoders": []})
    monkeypatch.setattr(hw.config, "load",
                        lambda: {"quality": {"vulkan_video_filters": True}})
    monkeypatch.setattr(hw, "system", lambda: {})
    calls = []
    from app.media import ffmpeg
    monkeypatch.setattr(ffmpeg, "vulkan_status",
                        lambda: calls.append(1) or {"available": True})
    out = hw.report()
    assert out["vulkan_filter_runtime"] == {"available": True}
    assert calls == [1]


def test_weibull_report_is_idempotent(monkeypatch):
    import app.mcp.healer as healer

    healer._hazard.samples = {"transient": [10.0, 20.0, 30.0]}
    healer._weibull.samples.clear()
    healer._weibull._fit_cache.clear()
    healer._weibull_report()
    first = len(healer._weibull.samples["transient"])
    healer._weibull_report()
    second = len(healer._weibull.samples["transient"])
    assert (first, second) == (3, 3)


def test_registry_honors_real_site_politeness(monkeypatch):
    import app.mcp.registry as registry
    from app.mcp.base import BaseScraper

    class GateScraper(BaseScraper):
        id = "cycle2-gate"
        name = "Cycle 2 Gate"
        category = "stock"
        BASE = "https://example.com"
        def search(self, query, opts=None):
            raise AssertionError("site should have been skipped")

    scraper = GateScraper()
    monkeypatch.setattr(registry, "list_scrapers", lambda category=None: [scraper])
    monkeypatch.setattr(registry, "_scraper_eligible", lambda s, a: True)
    monkeypatch.setattr(registry, "is_enabled", lambda _sid: True)
    monkeypatch.setattr(registry, "_health_slot",
                        lambda _s: {"status": "ok", "cooldown_until": 0})
    monkeypatch.setattr(registry.healer, "politeness_wait", lambda _s: 7.0)
    monkeypatch.setattr(registry.app_config, "load",
                        lambda: {"limits": {"workers": 1, "scrape_per_worker": 1,
                                            "scrape_global_max": 1,
                                            "scrape_timeout_s": 1}})
    result = registry.parallel_search("stock", ["forest"], workers=1, timeout_s=1)
    assert result["searched"] == []
    assert result["skipped"][0]["id"] == scraper.id


def test_delete_path_reports_only_actual_deletion(monkeypatch, tmp_path):
    import app.storage as storage

    root = tmp_path / "keep"
    root.mkdir()
    (root / "x.bin").write_bytes(b"1234")
    monkeypatch.setattr(storage.shutil, "rmtree", lambda *a, **k: None)
    assert storage.delete_path(root) == (0, 0)
    assert root.exists()


def test_all_healer_reset_route_exists_and_resets(monkeypatch):
    import server.main as main

    called = []
    monkeypatch.setattr(main.healer, "reset", lambda: called.append(True))
    result = asyncio.run(main.healer_reset_all())
    assert result == {"ok": True}
    assert called == [True]
def test_select_module_has_real_os_binding():
    import app.mcp.select as select
    assert hasattr(select, "os")


def test_vulkan_json_artifact_is_valid():
    data = Path("tools/vulkan_mali.json").read_text(encoding="utf-8")
    assert json.loads(data) == {}
