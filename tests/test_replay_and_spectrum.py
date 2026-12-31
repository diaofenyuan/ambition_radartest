# -*- coding: utf-8 -*-
"""无线电实录回放与实时频谱/瀑布图测试。"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import uvicorn

from radar_tx.config import load_devices_config, load_season_config
from radar_tx.replay.iq_player import IqRecordingPlayer, parse_companion_metadata
from radar_tx.scheduler.tx_service import TxService
from radar_tx.waveform.spectrum import SpectrumTracker, compute_spectrum
from web.api import create_app


def _make_tone(freq_offset_hz: float, sample_rate: int, count: int, amp: float = 1.0) -> np.ndarray:
    t = np.arange(count, dtype=np.float64) / sample_rate
    return (amp * np.exp(1j * 2.0 * np.pi * freq_offset_hz * t)).astype(np.complex64)


# ==================== 频谱与瀑布图 ====================


def test_compute_spectrum_locates_tone_frequency():
    sr = 1_000_000
    center = 433_200_000
    offset = 125_000.0
    iq = _make_tone(offset, sr, 8192, amp=0.5)
    sp = compute_spectrum(iq, freq_hz=center, sample_rate_hz=sr, n_fft=256)
    assert sp["reference"] == "absolute"
    assert len(sp["spectrum_bins"]) == 256
    assert abs(sp["peak_freq_hz"] - (center + offset)) <= sp["spectrum_step_hz"]
    assert -7.0 <= sp["signal_db"] <= -5.0  # 0.5 幅度约 -6.02 dBFS


def test_spectrum_tracker_clears_waterfall_on_frequency_change():
    tracker = SpectrumTracker(n_fft=256, max_rows=10)
    iq = _make_tone(0.0, 1_000_000, 2048)
    tracker.update("info", iq, freq_hz=433_200_000, sample_rate_hz=1_000_000)
    tracker.update("info", iq, freq_hz=433_200_000, sample_rate_hz=1_000_000)
    assert len(tracker.snapshot("info", include_waterfall=True)["waterfall_rows"]) == 2

    # 切换中心频点后旧行必须清空，不能与新频率轴上下混排
    tracker.update("info", iq, freq_hz=433_920_000, sample_rate_hz=1_000_000)
    snap = tracker.snapshot("info", include_waterfall=True)
    assert len(snap["waterfall_rows"]) == 1
    assert snap["freq_hz"] == 433_920_000


# ==================== 配套 JSON 解析 ====================


def test_parse_companion_full_match_segments():
    meta = {
        "recordingKind": "full-match",
        "status": "completed",
        "sizeBytes": 1600,
        "segments": [
            {
                "offsetSamples": 0,
                "sampleCount": 100,
                "actualConfig": {
                    "side": "red", "wave": "info", "level": 1,
                    "frequency_hz": 433_200_000, "sample_rate_hz": 1_000_000, "bandwidth_hz": 540_000,
                },
            },
            {
                "offsetSamples": 100,
                "sampleCount": 100,
                "actualConfig": {
                    "side": "red", "wave": "jam", "level": 2,
                    "frequency_hz": 432_500_000, "sample_rate_hz": 1_000_000, "bandwidth_hz": 860_000,
                },
            },
        ],
    }
    parsed = parse_companion_metadata(meta, "整场无线电.fc32", 1600)
    assert parsed["kind"] == "full-match"
    assert len(parsed["segments"]) == 2
    assert parsed["segments"][0].freq_hz == 433_200_000
    assert parsed["segments"][1].freq_hz == 432_500_000
    assert parsed["side"] == "red"

    with pytest.raises(ValueError):
        parse_companion_metadata(meta, "整场无线电.fc32", 800)  # 大小不匹配必须拒绝


def test_parse_companion_test_pack_and_legacy():
    manifest = {
        "source": {"team": "red", "sample_rate_hz": 1_000_000},
        "samples": [
            {
                "file": "info_wave_2s.c64", "wave": "info", "level": 3,
                "center_frequency_hz": 433_200_000, "rf_bandwidth_hz": 540_000, "size_bytes": 16_000_000,
            }
        ],
    }
    parsed = parse_companion_metadata(manifest, "info_wave_2s.c64", 16_000_000)
    assert parsed["kind"] == "test-pack"
    assert parsed["freq_hz"] == 433_200_000
    assert parsed["bandwidth_hz"] == 540_000

    legacy = {"sample_rate": 1000000.0, "dtype": "complex64_le_interleaved", "duration_seconds": 10.0}
    parsed_legacy = parse_companion_metadata(legacy, "blue_info_1M.fc32", 80_000_000)
    assert parsed_legacy["sample_rate_hz"] == 1_000_000


# ==================== IQ 实录播放器 ====================


def test_iq_player_normalizes_large_and_small_recordings(tmp_path):
    player = IqRecordingPlayer(temp_root=tmp_path)
    try:
        # 模拟 Pluto 原始 12-bit 码值（峰值 ~2000）+ 单个尖峰，验证自动归一化后绝不超过单位圆
        raw = _make_tone(50_000.0, 1_000_000, 40_000, amp=2000.0)
        raw[100] = np.complex64(9000.0 + 0.0j)
        f = tmp_path / "pluto_raw.c64"
        raw.tofile(f)

        st = player.load_file(f, "pluto_raw.c64")
        assert st["loaded"] is True
        assert st["raw_peak"] > 8000.0
        iq, meta = player.read_block(10_000, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert len(iq) == 10_000
        assert float(np.max(np.abs(iq))) <= 1.0001
        assert 0.75 <= float(np.percentile(np.abs(iq), 95)) <= 0.95
        assert meta["freq_hz"] == 433_200_000

        # 模拟微弱实录（峰值 ~0.05），同样自动抬升到健康幅值
        weak = _make_tone(-80_000.0, 1_000_000, 20_000, amp=0.05)
        f2 = tmp_path / "weak.fc32"
        weak.tofile(f2)
        player.load_file(f2, "weak.fc32")
        iq2, _ = player.read_block(10_000, fallback_freq_hz=433_920_000, fallback_bw_hz=540_000)
        assert 0.75 <= float(np.mean(np.abs(iq2))) <= 0.95
    finally:
        player.close()


def test_iq_player_loop_and_oneshot_and_seek(tmp_path):
    player = IqRecordingPlayer(temp_root=tmp_path)
    try:
        samples = np.arange(1000, dtype=np.float32).astype(np.complex64)
        f = tmp_path / "seq.fc32"
        samples.tofile(f)
        player.load_file(f, "seq.fc32", sample_rate_hz=1_000)
        player.configure(auto_normalize=False, dc_remove=False, loop=True)

        # 循环读取跨尾无缝拼接
        b1, _ = player.read_block(700, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        b2, _ = player.read_block(700, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert len(b1) == 700 and len(b2) == 700
        assert b2[299].real == pytest.approx(999.0)
        assert b2[300].real == pytest.approx(0.0)

        # 关循环 + seek 到 0.6s（第 600 点）后播完返回 None
        player.configure(loop=False)
        player.seek(0.6)
        b3, _ = player.read_block(700, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert len(b3) == 400
        assert b3[0].real == pytest.approx(600.0)
        assert player.read_block(700, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000) is None
    finally:
        player.close()


def test_iq_player_never_unlinks_external_files(tmp_path):
    staging = tmp_path / "staging"
    external = tmp_path / "external"
    external.mkdir()
    ext_file = external / "keep_me.fc32"
    _make_tone(10_000.0, 1_000_000, 1024).tofile(ext_file)

    player = IqRecordingPlayer(temp_root=staging)
    try:
        player.load_file(ext_file, ext_file.name)
        player.unload()
        assert ext_file.exists(), "不得删除播放器临时目录之外的外部文件"
    finally:
        player.close()
    assert ext_file.exists()


def test_iq_player_dc_removal_suppresses_zero_hz_offset(tmp_path):
    player = IqRecordingPlayer(temp_root=tmp_path)
    try:
        tone = _make_tone(100_000.0, 1_000_000, 10_000, amp=0.5)
        with_dc = (tone + np.complex64(2.5 - 1.5j)).astype(np.complex64)
        f = tmp_path / "dc_biased.fc32"
        with_dc.tofile(f)
        player.load_file(f, f.name)
        player.configure(auto_normalize=False, dc_remove=True)
        iq, _ = player.read_block(10_000, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert abs(complex(np.mean(iq))) < 1e-4

        player.configure(dc_remove=False)
        player.seek(0.0)
        iq_raw, _ = player.read_block(10_000, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert abs(complex(np.mean(iq_raw)) - (2.5 - 1.5j)) < 0.05
    finally:
        player.close()


def test_iq_player_multi_segment_exact_boundary_and_lock(tmp_path):
    player = IqRecordingPlayer(temp_root=tmp_path)
    try:
        # 两段共 1500 样点：段 0（0..600，433.20MHz），段 1（600..1500，432.50MHz）
        seg0 = np.full(600, 1.0 + 0.0j, dtype=np.complex64)
        seg1 = np.full(900, 2.0 + 0.0j, dtype=np.complex64)
        f = tmp_path / "full.fc32"
        np.concatenate([seg0, seg1]).tofile(f)
        meta = {
            "recordingKind": "full-match",
            "status": "completed",
            "sizeBytes": 1500 * 8,
            "segments": [
                {
                    "offsetSamples": 0, "sampleCount": 600,
                    "actualConfig": {
                        "side": "red", "wave": "info", "level": 1,
                        "frequency_hz": 433_200_000, "sample_rate_hz": 1_000_000, "bandwidth_hz": 540_000,
                    },
                },
                {
                    "offsetSamples": 600, "sampleCount": 900,
                    "actualConfig": {
                        "side": "red", "wave": "jam", "level": 2,
                        "frequency_hz": 432_500_000, "sample_rate_hz": 1_000_000, "bandwidth_hz": 860_000,
                    },
                },
            ],
        }
        st = player.load_file(f, f.name, companion_meta=meta, companion_name="full.json")
        player.configure(auto_normalize=False, dc_remove=False, loop=True)
        assert len(st["segments"]) == 2

        # 请求 500 样点：第 1 块读 0..500（段 0），第 2 块在 600 精确截断只读 100 样点，第 3 块立刻切段 1
        b1, m1 = player.read_block(500, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        b2, m2 = player.read_block(500, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        b3, m3 = player.read_block(500, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert len(b1) == 500 and m1["freq_hz"] == 433_200_000
        assert len(b2) == 100 and m2["freq_hz"] == 433_200_000
        assert len(b3) == 500 and m3["freq_hz"] == 432_500_000 and float(b3[0].real) == pytest.approx(2.0)

        # 锁定第 2 段循环：反复读取始终停留在 432.50 MHz 且样点值恒为 2.0
        player.seek_segment(1, lock=True)
        for _ in range(4):
            bl, ml = player.read_block(500, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
            assert len(bl) == 500
            assert ml["freq_hz"] == 432_500_000
            assert np.allclose(bl.real, 2.0)
    finally:
        player.close()


def test_iq_player_uses_segment_rates_for_timeline_and_restores_auto(tmp_path):
    f = tmp_path / "mixed.fc32"
    np.arange(3_000, dtype=np.float32).astype(np.complex64).tofile(f)
    meta = {
        "recordingKind": "full-match",
        "segments": [
            {"offsetSamples": 0, "sampleCount": 1_000, "actualConfig": {"sample_rate_hz": 1_000_000}},
            {"offsetSamples": 1_000, "sampleCount": 2_000, "actualConfig": {"sample_rate_hz": 2_000_000}},
        ],
    }
    player = IqRecordingPlayer(temp_root=tmp_path / "staging")
    try:
        status = player.load_file(f, f.name, companion_meta=meta)
        assert status["duration_s"] == pytest.approx(0.002)
        assert status["segments"][1]["start_s"] == pytest.approx(0.001)
        assert status["segments"][1]["duration_s"] == pytest.approx(0.001)

        player.configure(auto_normalize=False, dc_remove=False)
        status = player.seek(0.0015)
        assert status["position_s"] == pytest.approx(0.0015)
        assert status["progress"] == pytest.approx(0.75)
        block, rf = player.read_block(1, fallback_freq_hz=433_200_000, fallback_bw_hz=540_000)
        assert block[0] == 2_000
        assert rf["sample_rate_hz"] == 2_000_000

        status = player.configure(sample_rate_hz=3_000_000, freq_hz=433_920_000, bandwidth_hz=600_000)
        assert status["sample_rate_hz"] == 3_000_000
        assert status["duration_s"] == pytest.approx(0.001)
        status = player.configure(clear_rf_override=True)
        assert status["sample_rate_hz"] == 2_000_000
        assert status["duration_s"] == pytest.approx(0.002)
        assert status["override_freq_hz"] is None
        assert status["override_bandwidth_hz"] is None
    finally:
        player.close()


# ==================== TxService + Web API 端到端 ====================


@pytest.fixture
def service():
    svc = TxService(load_season_config(), load_devices_config(), device_scanner=lambda: [])
    yield svc
    svc.shutdown()


def test_service_replay_does_not_use_sim_data_and_updates_spectrum(service, tmp_path):
    # 未加载实录前切到实录模式并尝试发射必须被拒绝
    service.set_info_source("replay")
    service.set_safety(True)
    with pytest.raises(ValueError, match="上传"):
        service.start("info")

    # 加载一段 0.25s 单音实录（+100 kHz 频偏），单次播完后自动停止
    iq = _make_tone(100_000.0, 1_000_000, 250_000, amp=1.0)
    f = tmp_path / "info_rec.fc32"
    iq.tofile(f)
    service.load_replay_file(f, "info_rec.fc32", freq_hz=433_920_000, bandwidth_hz=540_000)
    service.configure_replay(loop=False)

    # 验证实录回放期间不会调用模拟随机帧构建
    called_sim = []
    orig_build = service._build_info_stream
    service._build_info_stream = lambda builder: (called_sim.append(1), orig_build(builder))[1]

    service.start("info")
    # 发射中禁止切换信号源
    with pytest.raises(ValueError):
        service.set_info_source("sim")

    deadline = time.monotonic() + 3.0
    while service.snapshot()["info"]["running"] and time.monotonic() < deadline:
        time.sleep(0.05)

    snap = service.snapshot(include_waterfall=True)
    assert called_sim == [], "实录回放期间不应调用模拟随机数据生成"
    assert snap["info"]["running"] is False
    assert snap["info_replay"]["eof"] is True
    assert snap["info"]["loopback"].get("skipped") is True
    sp_info = snap["spectrum"]["info"]
    assert sp_info["seq"] >= 2
    assert sp_info["freq_hz"] == 433_920_000
    assert abs(sp_info["peak_freq_hz"] - 434_020_000) <= sp_info["spectrum_step_hz"] * 1.5
    assert len(sp_info["waterfall_rows"]) >= 2


def test_service_resumes_from_last_sent_block_after_stop(service, tmp_path, monkeypatch):
    block_samples = service._tx_block_samples("info")
    f = tmp_path / "resume.fc32"
    np.repeat(np.array([0.125, 0.25, 0.5], dtype=np.complex64), block_samples).tofile(f)
    service.load_replay_file(f, f.name)
    service.configure_replay(auto_normalize=False, dc_remove=False, loop=False)
    service.set_safety(True)

    prefetched = threading.Event()
    release_first_push = threading.Event()
    second_push = threading.Event()
    sent = []
    original_prepare = service._replay.prepare_block

    def prepare(*args, **kwargs):
        block = original_prepare(*args, **kwargs)
        if kwargs.get("after") is not None:
            prefetched.set()
        return block

    def transmit(iq):
        sent.append(iq[0].real)
        if len(sent) == 1:
            assert release_first_push.wait(3)
        else:
            second_push.set()

    monkeypatch.setattr(service._replay, "prepare_block", prepare)
    monkeypatch.setattr(service.backends["info"], "transmit", transmit)
    service.start("info")
    try:
        assert prefetched.wait(3)
        assert service.snapshot()["info_replay"]["position_s"] == 0.0
        service.stop("info")
    finally:
        release_first_push.set()
    thread = service._threads["info"]
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert service.snapshot()["info_replay"]["position_s"] == pytest.approx(block_samples / 1_000_000)

    service.start("info")
    assert second_push.wait(3)
    assert sent[:2] == [0.125, 0.25]


def test_service_unified_spectrum_for_sim_info_and_jammer(service):
    service.set_safety(True)
    service.start("info")
    service.start("jammer")
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = service.snapshot(include_waterfall=True)
            if snap["spectrum"]["info"]["seq"] >= 1 and snap["spectrum"]["jammer"]["seq"] >= 1:
                break
            time.sleep(0.05)
        snap = service.snapshot(include_waterfall=True)
        assert snap["spectrum"]["info"]["freq_hz"] == 433_200_000
        assert snap["spectrum"]["jammer"]["freq_hz"] == 432_700_000
        assert len(snap["spectrum"]["info"]["spectrum_bins"]) == 256
        assert len(snap["spectrum"]["jammer"]["spectrum_bins"]) == 256
    finally:
        service.mute_all()


def _http_req(base: str, method: str, path: str, *, data: bytes | None = None,
              json_body: dict | None = None, content_type: str | None = None) -> tuple[int, bytes]:
    headers = {}
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_web_api_upload_companion_config_seek_and_delete(service):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    app = create_app(service)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started

        # 1. 静态页面可正常访问
        status, html = _http_req(base, "GET", "/")
        assert status == 200
        text = html.decode("utf-8")
        assert "双路频谱对比" in text
        assert "RMUC 2027" in text and "rf_profiles_2026" not in text
        assert "无线电实录" in text

        # 2. 流式上传二进制 IQ（无需 python-multipart）
        iq = _make_tone(60_000.0, 1_000_000, 100_000, amp=50.0)
        q = urllib.parse.urlencode({"filename": "field_sample.fc32"})
        status, raw = _http_req(
            base, "POST", f"/api/info/replay/upload?{q}",
            data=iq.tobytes(), content_type="application/octet-stream",
        )
        assert status == 200, raw.decode("utf-8", errors="replace")
        body = json.loads(raw)
        assert body["ok"] is True
        assert body["replay"]["loaded"] is True
        assert body["replay"]["sample_count"] == 100_000
        recording_id = body["replay"]["recording_id"]

        # 3. 补充配套 JSON
        status, raw = _http_req(
            base, "POST", "/api/info/replay/companion",
            json_body={
                "filename": "field_sample.json",
                "recording_id": recording_id,
                "metadata": {
                    "sample_rate_hz": 1_000_000,
                    "center_frequency_hz": 433_920_000,
                    "season": 2026,
                    "bandwidth_hz": 540_000,
                    "team": "blue",
                },
            },
        )
        assert status == 200, raw.decode("utf-8", errors="replace")
        assert json.loads(raw)["replay"]["effective_freq_hz"] == 433_920_000
        assert json.loads(raw)["replay"]["recording_season"] == 2026
        status, _ = _http_req(
            base, "POST", "/api/info/replay/companion",
            json_body={"metadata": {"sample_rate_hz": 2_000_000}, "recording_id": recording_id + 1},
        )
        assert status == 400
        _, raw = _http_req(base, "GET", "/api/state")
        assert json.loads(raw)["info_replay"]["companion_name"] == "field_sample.json"

        # 4. 配置（含去直流）、seek 与分段跳转
        status, raw = _http_req(
            base, "POST", "/api/info/replay/config",
            json_body={"loop": False, "auto_normalize": True, "dc_remove": False},
        )
        assert status == 200
        cfg_rp = json.loads(raw)["replay"]
        assert cfg_rp["loop"] is False
        assert cfg_rp["dc_remove"] is False

        status, raw = _http_req(
            base, "POST", "/api/info/replay/seek",
            json_body={"position_s": 0.05},
        )
        assert status == 200
        assert json.loads(raw)["replay"]["position_s"] == pytest.approx(0.05, abs=0.002)

        status, raw = _http_req(
            base, "POST", "/api/info/replay/segment",
            json_body={"segment_index": 0, "lock": True},
        )
        assert status == 200
        seg_rp = json.loads(raw)["replay"]
        assert seg_rp["locked_segment"] == 0
        assert seg_rp["position_s"] == pytest.approx(0.0, abs=0.001)

        # 5. 状态快照包含实录与频谱字段
        status, raw = _http_req(base, "GET", "/api/state?include_waterfall=true")
        assert status == 200
        snap = json.loads(raw)
        assert snap["info_source"] == "replay"
        assert "info" in snap["spectrum"] and "jammer" in snap["spectrum"]

        # 6. 卸载实录
        status, _ = _http_req(base, "DELETE", "/api/info/replay")
        assert status == 200
        _, raw = _http_req(base, "GET", "/api/state")
        assert json.loads(raw)["info_replay"]["loaded"] is False
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
