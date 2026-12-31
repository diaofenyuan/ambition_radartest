# -*- coding: utf-8 -*-
"""连续发射波形测试：包边界与周期边界不得出现相位跳变。

规则附录 1 明确"无固定包间隔，数据到达即发射"，空口包之间没有保护间隔，
整条数据流应当是一段连续波形。早先实现逐包调制再首尾相接，每个包边界都把
相位归零，实测瞬时频偏会跳出设计值（红方广播源 -446 kHz，是 Δf 的 1.8 倍），
且每包首尾各有一个符号的频偏被削掉一半。
"""

import numpy as np
import pytest

from radar_tx.config import load_season_config
from radar_tx.protocol.air_frame import AIR_FRAME_LEN, ACCESS_CODE_INFO, AirStreamChunker
from radar_tx.waveform.gfsk import GfskModulator
from radar_tx.waveform.stream import modulate_air_packets

SEASON = load_season_config()


def _packets(n_bytes: int = 150):
    return AirStreamChunker(ACCESS_CODE_INFO).feed(bytes(range(n_bytes)))


def _freq(iq: np.ndarray) -> np.ndarray:
    """瞬时频偏（Hz）：相邻样点相位差。"""
    return np.angle(iq[1:] * np.conj(iq[:-1])) * SEASON.modulation.SAMPLE_RATE_HZ / (2 * np.pi)


@pytest.mark.parametrize("team,wave", [
    ("red", "info"), ("red", "jammer_1"), ("red", "jammer_2"), ("red", "jammer_3"),
    ("blue", "info"), ("blue", "jammer_1"), ("blue", "jammer_2"), ("blue", "jammer_3"),
])
def test_instantaneous_deviation_never_exceeds_design(team, wave):
    """瞬时频偏必须恒在 ±Δf 内，越界即意味包边界存在相位跳变。

    高斯滤波是对 ±1 的凸组合（抽头非负、和为 1），成形后的频偏不可能超出设计
    频偏；只要跨包相位连续，这个界就自然成立。逐包调制会在这里被抓住。
    """
    profile = SEASON.profile(team, wave)
    packets = _packets()
    iq = modulate_air_packets(packets, GfskModulator(SEASON.modulation, profile))
    assert len(iq) == len(packets) * AIR_FRAME_LEN * 8 * 47 == 7 * 10152
    peak = float(np.abs(_freq(iq)).max())
    assert peak <= profile.freq_deviation_hz * 1.0001, f"{team}/{wave} 瞬时频偏越界 {peak:.0f} Hz"


def test_cross_cycle_keeps_filter_state_and_phase():
    """整段与分块调制逐样本一致，包含滤波器跨边界的完整窗口。"""
    profile = SEASON.profile("red", "info")
    data = b"".join(_packets())
    whole = GfskModulator(SEASON.modulation, profile).modulate_stream(data * 2)
    modulator = GfskModulator(SEASON.modulation, profile)
    split = np.concatenate([modulator.modulate_stream(data) for _ in range(2)])
    np.testing.assert_allclose(split, whole, atol=2e-6)
    assert np.abs(_freq(whole) - _freq(split)).max() < 1.0


def test_reset_makes_next_block_start_cold():
    """reset 之后必须与全新调制器输出一致：发射中断期间射频是静的，
    接着上一轮的相位发会在开头凭空多出一个相位跳变。"""
    packets = _packets()
    profile = SEASON.profile("red", "info")
    data = b"".join(packets)

    used = GfskModulator(SEASON.modulation, profile)
    used.modulate_stream(data)
    used.reset()
    after_reset = used.modulate_stream(data)

    fresh = GfskModulator(SEASON.modulation, profile).modulate_stream(data)
    assert np.array_equal(after_reset, fresh)
