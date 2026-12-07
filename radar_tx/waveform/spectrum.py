# -*- coding: utf-8 -*-
"""实时频谱与瀑布图分析器（信息波 / 干扰波统一口径）。

设计要点：
- 与 rm_radarmaster 的频谱/瀑布图口径对齐：256 点 fftshift 频谱（dB）+ 绝对/基带频率元数据；
- 采用多段 Hann 窗平均（Welch 周期图），避免单段 0.256 ms 快照抖动剧烈，
  同时控制在 ~0.2 ms 内完成，不拖慢发射节拍；
- 后端保存最近若干行历史用于页面首次打开/重连补齐，平时 WebSocket 仅需增量推最新一行。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

DEFAULT_FFT_SIZE = 256
DEFAULT_MAX_SEGMENTS = 16
DEFAULT_WATERFALL_ROWS = 48


def compute_spectrum(
    iq: np.ndarray,
    *,
    freq_hz: Optional[int],
    sample_rate_hz: int,
    n_fft: int = DEFAULT_FFT_SIZE,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
    reference: str = "absolute",
) -> dict:
    """从一段基带复数 IQ 计算单帧频谱（dB）与数字功率（dBFS）。"""
    arr = np.asarray(iq, dtype=np.complex64).ravel()
    if arr.size == 0 or sample_rate_hz <= 0:
        raise ValueError("IQ 样本为空或采样率无效")

    # 清洗非有限值，避免实录坏样把整帧 FFT 染成 NaN
    if not np.isfinite(arr).all():
        arr = np.where(np.isfinite(arr), arr, 0.0 + 0.0j).astype(np.complex64, copy=False)

    tail_power = arr[-4096:] if arr.size > 4096 else arr
    mean_power = float(np.mean(tail_power.real * tail_power.real + tail_power.imag * tail_power.imag))
    signal_db = round(float(10.0 * np.log10(mean_power + 1e-12)), 2)

    if arr.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.complex64)
        padded[:arr.size] = arr
        frames = padded.reshape(1, n_fft)
    else:
        seg_count = min(max_segments, arr.size // n_fft)
        used = arr[arr.size - seg_count * n_fft:]
        frames = used.reshape(seg_count, n_fft)

    window = np.hanning(n_fft).astype(np.float32)
    win_norm = float(np.sum(window)) ** 2
    fft_vals = np.fft.fftshift(np.fft.fft(frames * window, axis=-1), axes=-1)
    psd = np.mean(fft_vals.real * fft_vals.real + fft_vals.imag * fft_vals.imag, axis=0) / max(win_norm, 1e-12)
    bins_db = 10.0 * np.log10(psd + 1e-12)
    bins_list = [round(float(v), 2) for v in bins_db]

    use_abs = reference == "absolute" and freq_hz is not None and freq_hz > 0
    ref = "absolute" if use_abs else "baseband"
    start_hz = (float(freq_hz) - sample_rate_hz / 2.0) if use_abs else (-sample_rate_hz / 2.0)
    step_hz = float(sample_rate_hz) / float(n_fft)

    peak_idx = int(np.argmax(bins_db))
    peak_freq_hz = start_hz + peak_idx * step_hz
    peak_db = bins_list[peak_idx]

    return {
        "freq_hz": int(freq_hz) if use_abs else None,
        "sample_rate_hz": int(sample_rate_hz),
        "reference": ref,
        "spectrum_start_hz": start_hz,
        "spectrum_step_hz": step_hz,
        "spectrum_bins": bins_list,
        "peak_freq_hz": peak_freq_hz,
        "peak_db": peak_db,
        "signal_db": signal_db,
    }


@dataclass
class _ChannelSpectrum:
    seq: int = 0
    freq_hz: Optional[int] = None
    sample_rate_hz: int = 0
    reference: str = "absolute"
    spectrum_start_hz: Optional[float] = None
    spectrum_step_hz: Optional[float] = None
    spectrum_bins: List[float] = field(default_factory=list)
    peak_freq_hz: Optional[float] = None
    peak_db: Optional[float] = None
    signal_db: Optional[float] = None
    updated_at: Optional[str] = None
    updated_ts: float = 0.0
    waterfall_rows: Deque[List[float]] = field(
        default_factory=lambda: deque(maxlen=DEFAULT_WATERFALL_ROWS)
    )


class SpectrumTracker:
    """维护 info / jammer 双路实时频谱与瀑布图环形缓冲。"""

    def __init__(self, n_fft: int = DEFAULT_FFT_SIZE, max_rows: int = DEFAULT_WATERFALL_ROWS) -> None:
        self._n_fft = int(n_fft)
        self._max_rows = int(max_rows)
        self._lock = threading.Lock()
        self._channels: Dict[str, _ChannelSpectrum] = {
            "info": _ChannelSpectrum(waterfall_rows=deque(maxlen=self._max_rows)),
            "jammer": _ChannelSpectrum(waterfall_rows=deque(maxlen=self._max_rows)),
        }

    def update(
        self,
        wave: str,
        iq: np.ndarray,
        *,
        freq_hz: Optional[int],
        sample_rate_hz: int,
        reference: str = "absolute",
    ) -> dict:
        frame = compute_spectrum(
            iq,
            freq_hz=freq_hz,
            sample_rate_hz=sample_rate_hz,
            n_fft=self._n_fft,
            reference=reference,
        )
        now_str = time.strftime("%H:%M:%S")
        now_ts = time.time()
        with self._lock:
            ch = self._channels[wave]
            # 频点或采样率变化时清空旧瀑布图行，避免不同频率轴的行上下错位
            if (
                ch.waterfall_rows
                and (
                    ch.freq_hz != frame["freq_hz"]
                    or ch.sample_rate_hz != frame["sample_rate_hz"]
                    or ch.reference != frame["reference"]
                )
            ):
                ch.waterfall_rows.clear()
            ch.seq += 1
            ch.freq_hz = frame["freq_hz"]
            ch.sample_rate_hz = frame["sample_rate_hz"]
            ch.reference = frame["reference"]
            ch.spectrum_start_hz = frame["spectrum_start_hz"]
            ch.spectrum_step_hz = frame["spectrum_step_hz"]
            ch.spectrum_bins = frame["spectrum_bins"]
            ch.peak_freq_hz = frame["peak_freq_hz"]
            ch.peak_db = frame["peak_db"]
            ch.signal_db = frame["signal_db"]
            ch.updated_at = now_str
            ch.updated_ts = now_ts
            ch.waterfall_rows.append(frame["spectrum_bins"])
            return self._serialize_locked(ch, include_waterfall=False)

    def clear(self, wave: str) -> None:
        with self._lock:
            self._channels[wave] = _ChannelSpectrum(waterfall_rows=deque(maxlen=self._max_rows))

    def snapshot(self, wave: str, *, include_waterfall: bool = False) -> dict:
        with self._lock:
            return self._serialize_locked(self._channels[wave], include_waterfall=include_waterfall)

    def snapshot_all(self, *, include_waterfall: bool = False) -> Dict[str, dict]:
        with self._lock:
            return {
                wave: self._serialize_locked(ch, include_waterfall=include_waterfall)
                for wave, ch in self._channels.items()
            }

    @staticmethod
    def _serialize_locked(ch: _ChannelSpectrum, *, include_waterfall: bool) -> dict:
        data = {
            "seq": ch.seq,
            "freq_hz": ch.freq_hz,
            "sample_rate_hz": ch.sample_rate_hz,
            "reference": ch.reference,
            "spectrum_start_hz": ch.spectrum_start_hz,
            "spectrum_step_hz": ch.spectrum_step_hz,
            "spectrum_bins": ch.spectrum_bins,
            "peak_freq_hz": ch.peak_freq_hz,
            "peak_db": ch.peak_db,
            "signal_db": ch.signal_db,
            "updated_at": ch.updated_at,
            "updated_ts": ch.updated_ts,
            "row_count": len(ch.waterfall_rows),
        }
        if include_waterfall:
            data["waterfall_rows"] = list(ch.waterfall_rows)
        return data
