# -*- coding: utf-8 -*-
"""2026 波形的空口容量与定长推流测试。"""

from types import SimpleNamespace

import pytest

from radar_tx.config import load_devices_config, load_season_config
from radar_tx.protocol.air_frame import AirStreamChunker
from radar_tx.protocol.serial_frame import SerialFrameBuilder
from radar_tx.scheduler.tx_service import TxService
from radar_tx.waveform.gfsk import GfskModulator
from radar_tx.waveform.stream import modulate_air_packets


@pytest.mark.parametrize(
    ("wave", "packet_counts", "carry_samples"),
    [
        ("info", [9, 9, 10], [0, 0, 1_520]),
        ("jammer", [9, 9, 9], [0, 0, 0]),
    ],
)
def test_pluto_buffer_stays_bounded(wave, packet_counts, carry_samples):
    season = load_season_config()
    devices = load_devices_config()
    devices.mode = "pluto"
    builder = SerialFrameBuilder()
    is_info = wave == "info"
    chunker = AirStreamChunker(season.access_code_info if is_info else season.access_code_interfere)
    mod = GfskModulator(season.modulation, season.profile("red", "info" if is_info else "jammer_1"))
    svc = TxService(season, devices, device_scanner=lambda: [])
    backend = svc.backends[wave]
    blocks = []
    backend._sdr = SimpleNamespace(tx=lambda iq: blocks.append(len(iq)))
    try:
        for i in range(12):
            stream = (svc._build_info_stream(builder) if is_info
                      else svc._build_jammer_stream(builder, i))
            packets = chunker.feed(stream)
            assert len(packets) == packet_counts[i % 3]
            backend.transmit(modulate_air_packets(packets, mod))
            assert backend._pending.size == carry_samples[i % 3]
        assert blocks == [100_000] * 12
    finally:
        svc.shutdown()


def test_info_capacity_fits_2026_airtime():
    """2026 的 140B/10Hz 在三个周期内能完整发送。"""
    svc = TxService(load_season_config(), load_devices_config(), device_scanner=lambda: [])
    try:
        cap = svc.snapshot()["rules"]["capacity"]
        assert cap["ok"] is True
        assert cap["payload_bytes"] == 140
        assert cap["required_bps"] == 20_160
        assert cap["air_ms"] == 94.75
        assert not cap["note"]
    finally:
        svc.shutdown()
