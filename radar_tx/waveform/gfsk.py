# -*- coding: utf-8 -*-
"""2-GFSK 调制与解调（波形层）。

调制链路：比特 → NRZ(±1) → 矩形脉冲成形 → 高斯低通(BT=0.35) → 频率积分 → IQ。
频偏由射频带宽推导（f_dev = BW/2 - 码率），与规则附录 1 的 sensitivity 公式一致，
换赛季改带宽后波形自动跟随。
解调器仅用于仿真回环自检：按虚拟采样时钟相差鉴频，
真实接收链路由雷达系统/开源 RX 完成，不在本项目范围。
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from ..config import ModulationParams, RfProfile


def gaussian_taps(mod: ModulationParams) -> np.ndarray:
    """生成高斯滤波器抽头（单位直流增益）。

    σ（符号周期域）= sqrt(ln2) / (2π·BT)，对齐 GNU Radio firdes.gaussian 定义；
    单位直流增益保证稳态频偏恰好等于设计值。
    """
    sigma_sym = math.sqrt(math.log(2.0)) / (2 * math.pi * mod.GFSK_BT)
    sigma = sigma_sym * mod.SAMPLES_PER_SYMBOL
    half = mod.GAUSSIAN_SPAN_SYMBOLS * mod.SAMPLES_PER_SYMBOL // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    taps = np.exp(-x * x / (2 * sigma * sigma))
    return taps / taps.sum()


class GfskModulator:
    """字节流 → 复数基带 IQ。

    规则附录 1 规定空口包之间没有保护间隔（"数据到达即发射"），所以发射线程
    必须按**连续流**调制：滤波器尾样本与相位跨数据块保留。若逐包独立调制再首尾
    相接，每个包边界相位归零，瞬时频偏会出现越过 ±Δf 的跳变，且每包首尾各一个
    符号的频偏只有设定值的一半。
    """

    def __init__(self, mod: ModulationParams, profile: RfProfile, amplitude: float = 0.5) -> None:
        self.mod = mod
        self.profile = profile
        self.amplitude = amplitude
        self._taps = gaussian_taps(mod)
        # 群延迟补偿：滤波器线性相位延迟为 (ntaps-1)/2 个采样
        self._delay = (len(self._taps) - 1) // 2
        self._phase_inc = 2 * math.pi * profile.freq_deviation_hz / mod.SAMPLE_RATE_HZ
        self.reset()

    def reset(self) -> None:
        """丢弃跨块状态。

        发射中断期间射频是静的，把上一轮残留的相位与滤波器历史接到新一轮开头，
        会凭空造出一个本不存在的相位跳变，因此每次重新开始发射都要清一次。
        """
        self._history = np.zeros(len(self._taps) - 1, dtype=np.float64)
        self._phase = 0.0

    def modulate_bytes(self, data: bytes) -> np.ndarray:
        """离线整段调制，补偿群延迟以保留首尾符号。"""
        return self.modulate_bits(np.unpackbits(np.frombuffer(data, dtype=np.uint8)))

    def modulate_bits(self, bits: np.ndarray) -> np.ndarray:
        return self._emit(np.asarray(bits, dtype=np.uint8), advance=False)

    def modulate_stream(self, data: bytes) -> np.ndarray:
        """连续字节流使用因果滤波，群延迟只在流开始时引入一次。"""
        return self.modulate_stream_bits(np.unpackbits(np.frombuffer(data, dtype=np.uint8)))

    def modulate_stream_bits(self, bits: np.ndarray) -> np.ndarray:
        return self._emit(np.asarray(bits, dtype=np.uint8), advance=True)

    def _emit(self, bits: np.ndarray, advance: bool) -> np.ndarray:
        if not len(bits):
            return np.empty(0, dtype=np.complex64)
        nrz = np.repeat(bits.astype(np.float64) * 2 - 1, self.mod.SAMPLES_PER_SYMBOL)
        if advance:
            # 使用完整 FIR 历史。每块尾部补零再补偿群延迟会使边界频偏衰减。
            samples = np.concatenate((self._history, nrz))
            self._history = samples[len(nrz):].copy()
        else:
            samples = np.pad(nrz, self._delay)
        shaped = np.convolve(samples, self._taps, mode="valid")
        phase = np.cumsum(shaped * self._phase_inc)
        if advance:
            phase += self._phase
            self._phase = float(phase[-1]) % (2 * math.pi)
        return (self.amplitude * np.exp(1j * phase)).astype(np.complex64)


class GfskDemodulator:
    """虚拟 SDR 与发射端共享时钟，保留跨块的不完整符号。"""

    def __init__(self, mod: ModulationParams) -> None:
        self.mod = mod
        self._tail = np.empty(0, dtype=np.complex64)

    def demodulate_to_bits(self, iq: np.ndarray, access_code_bits: List[int]) -> np.ndarray:
        sps = self.mod.SAMPLES_PER_SYMBOL
        samples = np.concatenate((self._tail, iq)) if self._tail.size else iq
        count = len(samples) // sps * sps
        self._tail = samples[count:].copy()
        symbols = samples[:count].reshape(-1, sps)
        # 在符号内鉴频，包起点由后续滑窗搜索，不要求按 216 bit 对齐。
        phase = np.angle(symbols[:, 1:] * np.conj(symbols[:, :-1]))
        return (phase.mean(axis=1) > 0).astype(np.uint8)
