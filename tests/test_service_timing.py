# -*- coding: utf-8 -*-
"""2027 跨周期切片、定长推流、空闲符号及连续回环。"""

from types import SimpleNamespace

import numpy as np
import pytest

from radar_tx.config import load_devices_config, load_season_config
from radar_tx.protocol.air_frame import bytes_to_bits
from radar_tx.protocol.serial_frame import SerialFrameBuilder
from radar_tx.scheduler.tx_service import TxService
from radar_tx.sim.loopback import LoopbackDecoder
from radar_tx.waveform.stream import AirWaveStream


@pytest.mark.parametrize("wave, counts, frames", [
    ("info", [7, 7, 7, 7, 7, 7, 8], 35),
    ("jammer", [6, 6, 7, 6, 7, 6, 7], 7),
])
def test_pluto_buffer_stays_bounded(wave, counts, frames):
    season = load_season_config()
    devices = load_devices_config()
    devices.mode = "pluto"
    builder = SerialFrameBuilder()
    is_info = wave == "info"
    signal = AirWaveStream(season, "info" if is_info else "jammer_1")
    svc = TxService(season, devices, device_scanner=lambda: [])
    backend = svc.backends[wave]
    blocks = []
    backend._sdr = SimpleNamespace(tx=blocks.append)
    decoder = LoopbackDecoder(season)
    sent, received = bytearray(), bytearray()
    try:
        # 跨越 47 个周期，覆盖所有可能的设备分块符号余量。
        for i in range(49):
            stream = (svc._build_info_stream(builder) if is_info
                      else svc._build_jammer_stream(builder, i))
            assert len(stream) == (150 if is_info else 135)
            sent.extend(stream)
            iq = signal.build(stream)
            assert signal._pending.size == (-(i + 1) * 100000) % 47
            backend.transmit(iq)
            assert backend._pending.size == 0
            block = blocks.pop()
            assert len(block) == 100000
            assert np.min(np.abs(block)) > 16000
            # 打散设备边界，覆盖同步码、长度、载荷以及单个符号被截开的情况。
            split = (i * 2909 + 5) % block.size
            first = decoder.decode(block[:split], is_info)
            result = decoder.decode(block[split:], is_info)
            payloads = first.air_payloads + result.air_payloads
            received.extend(b"".join(payloads))
            assert len(payloads) == counts[i % 7]
            if not is_info:
                assert [f.payload for f in first.frames + result.frames] == [svc.key.encode("ascii")]
            if i % 7 == 6:
                assert received == sent
                assert result.total_frames == frames * ((i + 1) // 7)
                assert result.total_packets == sum(counts) * ((i + 1) // 7)
                assert set(result.cmd_rates_hz.values()) == {10.0}
    finally:
        svc.shutdown()


def test_idle_rejects_unaligned_sync_and_cross_boundary(monkeypatch):
    season = load_season_config()
    signal = AirWaveStream(season, "info")
    info = bytes(bytes_to_bits(season.access_code_info))
    jam = bytes(bytes_to_bits(season.access_code_interfere))
    # 前两个候选分别跨上一个包的尾部和非字节对齐位置构成同步码。
    candidates = iter([info[18:] + bytes(50), bytes(5) + jam + bytes(27), bytes(64)])
    monkeypatch.setattr("radar_tx.waveform.stream.os.urandom",
                        lambda n: np.packbits(np.frombuffer(next(candidates), dtype=np.uint8)).tobytes())
    assert not signal._idle_bits(64, info[:18]).any()


def test_info_capacity_fits_2027_airtime():
    svc = TxService(load_season_config(), load_devices_config(), device_scanner=lambda: [])
    try:
        cap = svc.snapshot()["rules"]["capacity"]
        assert cap["ok"] is True
        assert cap["payload_bytes"] == 150
        assert cap["required_bps"] == 15_429
        assert cap["air_ms"] == 72.51
        assert not cap["note"]
    finally:
        svc.shutdown()
