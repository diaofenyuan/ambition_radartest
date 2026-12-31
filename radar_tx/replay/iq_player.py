# -*- coding: utf-8 -*-
"""无线电实录（IQ 文件）流式加载与回放器。

设计要点：
- 支持浏览器上传的 .fc32 / .c64 / .iq（小端 complex64）及配套 JSON 元数据；
- 通过 np.memmap 顺序读取，几百 MB ~ GB 级实录不占内存，并支持循环与 seek；
- 不同设备录制的 IQ 幅度跨度可达四个数量级（如 0.1 到 2770），
  而 PlutoTx 会直接乘 32767 转 int16 DAC 码值，因此默认按 99.5% 分位幅度
  归一化到 ±0.85 并做复数保相限幅，防止真机 DAC 溢出失真或功率过低。
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BYTES_PER_SAMPLE = 8  # little-endian complex64 (<c8)
DEFAULT_SAMPLE_RATE_HZ = 1_000_000
TARGET_NORM_LEVEL = 0.85


@dataclass(frozen=True)
class IqSegment:
    """实录中的一段射频采集区间（兼容整场切频录制）。"""
    offset_samples: int
    sample_count: int
    sample_rate_hz: int
    freq_hz: Optional[int] = None
    bandwidth_hz: Optional[int] = None
    side: Optional[str] = None
    wave: Optional[str] = None
    level: int = 0


@dataclass(frozen=True)
class ReplayBlock:
    """待发送的 IQ 块及其发送完成后应提交的播放位置。"""

    iq: np.ndarray
    rf: dict
    next_cursor: int
    eof: bool


def _opt_int(value: Any, *, min_val: int = 1) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return v if v >= min_val else None


def _opt_side(value: Any) -> Optional[str]:
    if value in ("red", "blue"):
        return str(value)
    return None


def _recording_season(meta: Optional[dict], filename: str) -> Optional[int]:
    # 优先采用实录标注，频点在赛季间可能相同，不能用来判断协议版本。
    meta = meta or {}
    source = meta.get("source")
    if not isinstance(source, dict):
        source = {}
    year = _opt_int(meta.get("season") or source.get("season"))
    if year:
        return year
    name = f"{filename} {source.get('name', '')}".lower()
    return next((y for y in (2026, 2027) if f"rm{y}" in name or f"rmuc{y}" in name), None)


def parse_companion_metadata(
    meta: Any,
    iq_filename: str,
    iq_size_bytes: int,
    default_sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
) -> dict:
    """解析配套 JSON，兼容 rm_radarmaster 整场/单段/历史格式及 tcr_rm2026 清单。"""
    if not isinstance(meta, dict):
        raise ValueError("配套参数必须是 JSON 对象")

    total_samples = iq_size_bytes // BYTES_PER_SAMPLE

    # 1. rm_radarmaster 整场录制（整场无线电.json）
    if meta.get("recordingKind") == "full-match":
        if meta.get("status") == "recording":
            raise ValueError("该整场录制仍处于录制中，请先停止录制再导入")
        expected_size = _opt_int(meta.get("sizeBytes"), min_val=0)
        if expected_size is not None and expected_size != iq_size_bytes:
            raise ValueError(
                f"整场 JSON 记录的文件大小（{expected_size} B）与所选 IQ 文件（{iq_size_bytes} B）不匹配"
            )
        raw_segments = meta.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            raise ValueError("整场 JSON 缺少有效的 segments 配置")
        segments: List[IqSegment] = []
        for idx, item in enumerate(raw_segments):
            if not isinstance(item, dict) or not isinstance(item.get("actualConfig"), dict):
                raise ValueError(f"整场 JSON 第 {idx + 1} 段缺少 actualConfig")
            cfg = item["actualConfig"]
            offset = _opt_int(item.get("offsetSamples"), min_val=0) or 0
            if segments and offset < segments[-1].offset_samples:
                raise ValueError(f"整场 JSON 第 {idx + 1} 段起点早于上一段")
            count = _opt_int(item.get("sampleCount"), min_val=0)
            if count is None:
                next_offset = (
                    _opt_int(raw_segments[idx + 1].get("offsetSamples"), min_val=0)
                    if idx + 1 < len(raw_segments) and isinstance(raw_segments[idx + 1], dict)
                    else total_samples
                )
                count = max(0, (next_offset or total_samples) - offset)
            sr = _opt_int(cfg.get("sample_rate_hz")) or default_sample_rate
            segments.append(
                IqSegment(
                    offset_samples=offset,
                    sample_count=count,
                    sample_rate_hz=sr,
                    freq_hz=_opt_int(cfg.get("frequency_hz")),
                    bandwidth_hz=_opt_int(cfg.get("bandwidth_hz")),
                    side=_opt_side(cfg.get("side")),
                    wave=str(cfg["wave"]) if cfg.get("wave") else None,
                    level=int(cfg.get("level") or 0),
                )
            )
        first = segments[0]
        sides = {s.side for s in segments if s.side}
        return {
            "kind": "full-match",
            "sample_rate_hz": first.sample_rate_hz,
            "freq_hz": first.freq_hz,
            "bandwidth_hz": first.bandwidth_hz,
            "side": next(iter(sides)) if len(sides) == 1 else None,
            "wave": first.wave,
            "segments": segments,
        }

    # 2. 单段 actualConfig 清单
    if isinstance(meta.get("actualConfig"), dict):
        expected_size = _opt_int(meta.get("sizeBytes"), min_val=0)
        if expected_size is not None and expected_size != iq_size_bytes:
            raise ValueError("IQ 分段清单文件大小与所选 IQ 文件不匹配")
        cfg = meta["actualConfig"]
        sr = _opt_int(cfg.get("sample_rate_hz")) or default_sample_rate
        freq = _opt_int(cfg.get("frequency_hz"))
        bw = _opt_int(cfg.get("bandwidth_hz"))
        side = _opt_side(cfg.get("side"))
        wave = str(cfg["wave"]) if cfg.get("wave") else None
        seg = IqSegment(
            offset_samples=0,
            sample_count=total_samples,
            sample_rate_hz=sr,
            freq_hz=freq,
            bandwidth_hz=bw,
            side=side,
            wave=wave,
            level=int(cfg.get("level") or 0),
        )
        return {
            "kind": "segment",
            "sample_rate_hz": sr,
            "freq_hz": freq,
            "bandwidth_hz": bw,
            "side": side,
            "wave": wave,
            "segments": [seg],
        }

    # 3. tcr_rm2026 公开测试包 manifest.json
    if isinstance(meta.get("samples"), list) and isinstance(meta.get("source"), dict):
        source = meta["source"]
        matched = None
        for entry in meta["samples"]:
            if isinstance(entry, dict) and entry.get("file") == iq_filename:
                matched = entry
                break
        if matched is None:
            by_size = [
                entry for entry in meta["samples"]
                if isinstance(entry, dict) and _opt_int(entry.get("size_bytes"), min_val=0) == iq_size_bytes
            ]
            if len(by_size) == 1:
                matched = by_size[0]
        if matched is None:
            raise ValueError(f"manifest.json 中未找到与 {iq_filename} 匹配的样本条目")
        sr = _opt_int(source.get("sample_rate_hz")) or default_sample_rate
        freq = _opt_int(matched.get("center_frequency_hz"))
        bw = _opt_int(matched.get("rf_bandwidth_hz"))
        side = _opt_side(source.get("team"))
        wave = str(matched["wave"]) if matched.get("wave") else None
        seg = IqSegment(
            offset_samples=0,
            sample_count=total_samples,
            sample_rate_hz=sr,
            freq_hz=freq,
            bandwidth_hz=bw,
            side=side,
            wave=wave,
            level=int(matched.get("level") or 0),
        )
        return {
            "kind": "test-pack",
            "sample_rate_hz": sr,
            "freq_hz": freq,
            "bandwidth_hz": bw,
            "side": side,
            "wave": wave,
            "segments": [seg],
        }

    # 4. 通用 / 历史捕获 JSON（如 blue_info_1M.json）
    rec_bytes = _opt_int(meta.get("record_bytes"), min_val=0)
    if rec_bytes is not None and rec_bytes != iq_size_bytes:
        raise ValueError("配套 JSON 记录的文件大小与所选 IQ 文件不匹配")
    sr = (
        _opt_int(meta.get("sample_rate_hz"))
        or _opt_int(meta.get("sample_rate"))
        or default_sample_rate
    )
    freq = (
        _opt_int(meta.get("center_frequency_hz"))
        or _opt_int(meta.get("frequency_hz"))
        or _opt_int(meta.get("center_freq"))
        or _opt_int(meta.get("freq_hz"))
    )
    bw = _opt_int(meta.get("bandwidth_hz")) or _opt_int(meta.get("rf_bandwidth_hz"))
    side = _opt_side(meta.get("team")) or _opt_side(meta.get("side"))
    wave = None
    if meta.get("parse_policy") == "info_only":
        wave = "info"
    elif meta.get("wave"):
        wave = str(meta["wave"])
    seg = IqSegment(
        offset_samples=0,
        sample_count=total_samples,
        sample_rate_hz=sr,
        freq_hz=freq,
        bandwidth_hz=bw,
        side=side,
        wave=wave,
    )
    return {
        "kind": "companion",
        "sample_rate_hz": sr,
        "freq_hz": freq,
        "bandwidth_hz": bw,
        "side": side,
        "wave": wave,
        "segments": [seg],
    }


def _estimate_amplitude(mm: np.memmap, sample_count: int) -> Tuple[float, float, float, float]:
    """跨文件均匀抽样估算幅度统计，避免对 GB 级实录整文件扫描。"""
    if sample_count <= 0:
        return 0.0, 0.0, 0.0, 1.0
    win = min(16_384, sample_count)
    n_probes = min(16, max(1, sample_count // win))
    if n_probes == 1:
        starts = [0]
    else:
        max_start = max(0, sample_count - win)
        starts = [int(round(max_start * i / (n_probes - 1))) for i in range(n_probes)]

    mags = []
    for st in starts:
        chunk = np.asarray(mm[st:st + win], dtype=np.complex64)
        finite = chunk[np.isfinite(chunk)]
        if finite.size:
            mags.append(np.abs(finite))
    if not mags:
        return 0.0, 0.0, 0.0, 1.0
    all_mag = np.concatenate(mags)
    peak = float(np.max(all_mag))
    p995 = float(np.percentile(all_mag, 99.5))
    rms = float(np.sqrt(np.mean(all_mag * all_mag)))
    ref = p995 if p995 > 1e-12 else peak
    norm_gain = (TARGET_NORM_LEVEL / ref) if ref > 1e-12 else 1.0
    return peak, p995, rms, float(norm_gain)


class IqRecordingPlayer:
    """信息波无线电实录播放器（管理临时文件、memmap、分段与归一化）。"""

    def __init__(self, temp_root: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._owns_root = temp_root is None
        self._root = (
            Path(tempfile.mkdtemp(prefix="rm_radartest_iq_"))
            if temp_root is None
            else Path(temp_root)
        )
        self._root.mkdir(parents=True, exist_ok=True)
        self._file_path: Optional[Path] = None
        self._mm: Optional[np.memmap] = None

        self._filename: str = ""
        self._recording_season: Optional[int] = None
        self._companion_name: str = ""
        self._meta_kind: str = ""
        self._size_bytes: int = 0
        self._sample_count: int = 0
        self._sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
        self._segments: List[IqSegment] = []
        self._detected_side: Optional[str] = None
        self._detected_wave: Optional[str] = None

        self._raw_peak: float = 0.0
        self._raw_p995: float = 0.0
        self._raw_rms: float = 0.0
        self._norm_gain: float = 1.0

        self._cursor: int = 0
        self._eof: bool = False
        self._loop: bool = True
        self._auto_normalize: bool = True
        self._dc_remove: bool = True
        self._use_recording_rf: bool = True
        self._locked_segment: Optional[int] = None
        self._override_sample_rate_hz: Optional[int] = None
        self._override_freq_hz: Optional[int] = None
        self._override_bandwidth_hz: Optional[int] = None
        self._file_seq: int = 0
        self._recording_id: int = 0

    @property
    def loaded(self) -> bool:
        with self._lock:
            return self._mm is not None and self._sample_count > 0

    def allocate_staging_path(self, filename: str) -> Path:
        """为流式上传分配临时落地路径。"""
        with self._lock:
            self._file_seq += 1
            suffix = Path(filename).suffix.lower()
            if suffix not in (".fc32", ".c64", ".iq", ".bin"):
                suffix = ".fc32"
            return self._root / f"upload_{self._file_seq}{suffix}"

    def load_file(
        self,
        path: Path,
        filename: str,
        *,
        companion_meta: Optional[dict] = None,
        companion_name: str = "",
        sample_rate_hz: Optional[int] = None,
        freq_hz: Optional[int] = None,
        bandwidth_hz: Optional[int] = None,
    ) -> dict:
        """挂载已落盘的 IQ 文件并解析可选元数据。"""
        file_path = Path(path)
        if not file_path.is_file():
            raise ValueError("实录文件不存在")
        size_bytes = file_path.stat().st_size
        if size_bytes < BYTES_PER_SAMPLE:
            raise ValueError("实录文件过小，至少需要包含 1 个 complex64 采样点（8 字节）")
        sample_count = size_bytes // BYTES_PER_SAMPLE

        parsed = None
        if companion_meta is not None:
            parsed = parse_companion_metadata(companion_meta, filename, size_bytes)

        mm = np.memmap(file_path, dtype="<c8", mode="r", shape=(sample_count,))
        peak, p995, rms, norm_gain = _estimate_amplitude(mm, sample_count)

        with self._lock:
            old_path = self._file_path
            self._close_memmap_locked()
            self._file_path = file_path
            self._mm = mm
            self._filename = filename
            self._recording_season = _recording_season(companion_meta, filename)
            self._recording_id += 1
            self._size_bytes = size_bytes
            self._sample_count = sample_count
            self._raw_peak = peak
            self._raw_p995 = p995
            self._raw_rms = rms
            self._norm_gain = norm_gain
            self._cursor = 0
            self._eof = False
            self._locked_segment = None

            if parsed is not None:
                self._companion_name = companion_name or "companion.json"
                self._meta_kind = parsed["kind"]
                self._sample_rate_hz = int(parsed["sample_rate_hz"])
                self._segments = list(parsed["segments"])
                self._detected_side = parsed["side"]
                self._detected_wave = parsed["wave"]
            else:
                self._companion_name = ""
                self._meta_kind = "raw"
                self._sample_rate_hz = DEFAULT_SAMPLE_RATE_HZ
                self._segments = [
                    IqSegment(
                        offset_samples=0,
                        sample_count=sample_count,
                        sample_rate_hz=self._sample_rate_hz,
                    )
                ]
                self._detected_side = None
                self._detected_wave = None

            self._override_sample_rate_hz = _opt_int(sample_rate_hz)
            self._override_freq_hz = _opt_int(freq_hz)
            self._override_bandwidth_hz = _opt_int(bandwidth_hz)

            if old_path is not None and old_path != file_path:
                self._safe_unlink(old_path)

            return self.status()

    def apply_companion(
        self, meta: dict, companion_name: str = "", *, recording_id: Optional[int] = None,
    ) -> dict:
        """为当前已加载的 IQ 文件补充或替换配套 JSON 元数据。"""
        with self._lock:
            if self._mm is None:
                raise ValueError("请先上传 IQ 实录文件，再导入配套 JSON")
            if recording_id is not None and recording_id != self._recording_id:
                raise ValueError("当前 IQ 实录已更换，请重新选择配套 JSON")
            parsed = parse_companion_metadata(meta, self._filename, self._size_bytes)
            self._recording_season = _recording_season(meta, self._filename)
            self._companion_name = companion_name or "companion.json"
            self._meta_kind = parsed["kind"]
            self._sample_rate_hz = int(parsed["sample_rate_hz"])
            self._segments = list(parsed["segments"])
            self._detected_side = parsed["side"]
            self._detected_wave = parsed["wave"]
            self._override_sample_rate_hz = None
            self._override_freq_hz = None
            self._override_bandwidth_hz = None
            self._locked_segment = None
            return self.status()

    def configure(
        self,
        *,
        loop: Optional[bool] = None,
        auto_normalize: Optional[bool] = None,
        dc_remove: Optional[bool] = None,
        use_recording_rf: Optional[bool] = None,
        locked_segment: Optional[int] = None,
        clear_segment_lock: bool = False,
        sample_rate_hz: Optional[int] = None,
        freq_hz: Optional[int] = None,
        bandwidth_hz: Optional[int] = None,
        clear_rf_override: bool = False,
    ) -> dict:
        with self._lock:
            if locked_segment is not None and not (0 <= locked_segment < len(self._segments)):
                raise ValueError("分段编号越界")
            if sample_rate_hz is not None and not (520_833 <= sample_rate_hz <= 61_440_000):
                raise ValueError("采样率必须在 520,833 Hz ~ 61,440,000 Hz 之间")
            if freq_hz is not None and not (70_000_000 <= freq_hz <= 6_000_000_000):
                raise ValueError("中心频率必须在 70 MHz ~ 6 GHz 之间")
            if bandwidth_hz is not None and not (50_000 <= bandwidth_hz <= 56_000_000):
                raise ValueError("带宽必须在 50 kHz ~ 56 MHz 之间")

            if loop is not None:
                self._loop = bool(loop)
            if auto_normalize is not None:
                self._auto_normalize = bool(auto_normalize)
            if dc_remove is not None:
                self._dc_remove = bool(dc_remove)
            if use_recording_rf is not None:
                self._use_recording_rf = bool(use_recording_rf)
            if clear_segment_lock:
                self._locked_segment = None
            if locked_segment is not None:
                self._locked_segment = locked_segment
                seg_start, seg_end = self._segment_bounds_locked(self._locked_segment)
                if not (seg_start <= self._cursor < seg_end):
                    self._cursor = seg_start
                self._eof = False
            if clear_rf_override:
                self._override_sample_rate_hz = None
                self._override_freq_hz = None
                self._override_bandwidth_hz = None
            if sample_rate_hz is not None:
                self._override_sample_rate_hz = sample_rate_hz
            if freq_hz is not None:
                self._override_freq_hz = freq_hz
            if bandwidth_hz is not None:
                self._override_bandwidth_hz = bandwidth_hz
            return self.status()

    def seek(self, position_s: float) -> dict:
        with self._lock:
            if self._mm is None or self._sample_count <= 0:
                raise ValueError("尚未加载无线电实录文件")
            timeline, duration = self._timeline_locked()
            position = min(duration, max(0.0, float(position_s)))
            target = self._sample_count - 1
            for start, start_s, rate in reversed(timeline):
                if position >= start_s:
                    target = min(self._sample_count - 1, start + round((position - start_s) * rate))
                    break
            if self._locked_segment is not None:
                seg_start, seg_end = self._segment_bounds_locked(self._locked_segment)
                if not (seg_start <= target < seg_end):
                    # 手动拖出锁定段时自动解除单段锁定，避免进度条跳回
                    self._locked_segment = None
            self._cursor = target
            self._eof = False
            return self.status()

    def seek_segment(self, segment_index: int, *, lock: Optional[bool] = None) -> dict:
        with self._lock:
            if self._mm is None or not self._segments:
                raise ValueError("尚未加载包含分段的无线电实录文件")
            idx = int(segment_index)
            if not (0 <= idx < len(self._segments)):
                raise ValueError("分段编号越界")
            seg_start, _ = self._segment_bounds_locked(idx)
            self._cursor = seg_start
            self._eof = False
            if lock is True:
                self._locked_segment = idx
            elif lock is False:
                self._locked_segment = None
            return self.status()

    def reset_cursor(self) -> None:
        with self._lock:
            if self._locked_segment is not None and 0 <= self._locked_segment < len(self._segments):
                seg_start, _ = self._segment_bounds_locked(self._locked_segment)
                self._cursor = seg_start
            else:
                self._cursor = 0
            self._eof = False

    def unload(self) -> None:
        with self._lock:
            old_path = self._file_path
            self._close_memmap_locked()
            self._file_path = None
            self._filename = ""
            self._recording_season = None
            self._companion_name = ""
            self._meta_kind = ""
            self._size_bytes = 0
            self._sample_count = 0
            self._segments = []
            self._detected_side = None
            self._detected_wave = None
            self._raw_peak = 0.0
            self._raw_p995 = 0.0
            self._raw_rms = 0.0
            self._norm_gain = 1.0
            self._cursor = 0
            self._eof = False
            self._locked_segment = None
            self._override_sample_rate_hz = None
            self._override_freq_hz = None
            self._override_bandwidth_hz = None
            if old_path is not None:
                self._safe_unlink(old_path)

    def read_block(
        self,
        block_samples: int,
        *,
        fallback_freq_hz: int,
        fallback_bw_hz: int,
    ) -> Optional[Tuple[np.ndarray, dict]]:
        """同步读取并消费一块 IQ，供无需预读的调用方使用。"""
        with self._lock:
            block = self.prepare_block(
                block_samples,
                fallback_freq_hz=fallback_freq_hz,
                fallback_bw_hz=fallback_bw_hz,
            )
            if block is None:
                self._eof = True
                return None
            self.commit_block(block)
            return block.iq, block.rf

    def prepare_block(
        self,
        block_samples: int,
        *,
        fallback_freq_hz: int,
        fallback_bw_hz: int,
        after: Optional[ReplayBlock] = None,
    ) -> Optional[ReplayBlock]:
        """从已提交位置或指定前块的末尾预读，不改变播放进度。"""
        with self._lock:
            if self._mm is None or self._sample_count <= 0:
                raise RuntimeError("未加载无线电实录文件")
            eof = self._eof if after is None else after.eof
            if eof and not self._loop:
                return None
            if block_samples <= 0:
                raise ValueError("回放块采样点数必须大于 0")

            cursor = self._cursor if after is None else after.next_cursor
            locked = self._locked_segment
            if locked is not None:
                seg_idx = locked
                seg = self._segments[seg_idx]
                start, end = self._segment_bounds_locked(seg_idx)
                if end <= start or (cursor >= end and not self._loop):
                    return None
                if not start <= cursor < end:
                    cursor = start
            else:
                if cursor >= self._sample_count:
                    if not self._loop:
                        return None
                    cursor = 0
                seg_idx, seg = self._segment_for_cursor_locked(cursor)
                start = 0
                # 未锁段时按下一采集段的真实起点切块，避免块内混入不同射频参数。
                end = self._segment_offset_locked(seg_idx + 1)

            stop = end if locked is not None else self._sample_count
            take = min(block_samples, end - cursor)
            iq = np.array(self._mm[cursor:cursor + take], dtype=np.complex64, copy=True)
            cursor += take
            if self._loop and cursor == stop:
                cursor = start
                if (locked is not None or len(self._segments) == 1) and take < block_samples:
                    remaining = block_samples - take
                    span = self._mm[start:start + min(remaining, end - start)]
                    iq = np.concatenate((iq, np.resize(span, remaining)))
                    cursor += remaining % (end - start)

            if not np.isfinite(iq).all():
                iq = np.where(np.isfinite(iq), iq, 0.0 + 0.0j).astype(np.complex64, copy=False)

            if self._dc_remove and iq.size > 1:
                dc = np.complex64(np.mean(iq, dtype=np.complex128))
                iq = (iq - dc).astype(np.complex64, copy=False)

            if self._auto_normalize:
                iq = (iq * np.float32(self._norm_gain)).astype(np.complex64, copy=False)
                # 保相软硬限幅：复数模值超过 1.0 时沿半径拉回单位圆内，避免 DAC 溢出
                mag = np.abs(iq)
                over = mag > 1.0
                if np.any(over):
                    iq[over] /= mag[over]

            meta = self._rf_for_segment_locked(seg, seg_idx, fallback_freq_hz, fallback_bw_hz)
            return ReplayBlock(iq, meta, cursor, not self._loop and cursor >= stop)

    def commit_block(self, block: ReplayBlock) -> None:
        with self._lock:
            self._cursor = block.next_cursor
            self._eof = block.eof

    def status(
        self,
        *,
        fallback_freq_hz: Optional[int] = None,
        fallback_bw_hz: Optional[int] = None,
    ) -> dict:
        with self._lock:
            loaded = self._mm is not None and self._sample_count > 0
            sr = self._effective_sample_rate_locked()
            timeline, duration_s = self._timeline_locked() if loaded else ([], 0.0)
            seg_idx, seg = self._segment_for_cursor_locked(self._cursor) if loaded else (0, None)
            position_s = 0.0
            if timeline:
                start, start_s, rate = timeline[seg_idx]
                position_s = start_s + (self._cursor - start) / rate
            progress = position_s / duration_s if duration_s else 0.0
            rf = (
                self._rf_for_segment_locked(
                    seg,
                    seg_idx,
                    fallback_freq_hz or 0,
                    fallback_bw_hz or 0,
                )
                if loaded
                else {
                    "freq_hz": fallback_freq_hz,
                    "bandwidth_hz": fallback_bw_hz,
                    "sample_rate_hz": sr,
                    "has_recording_freq": False,
                }
            )
            segments_info = []
            if loaded and self._segments:
                for idx, item in enumerate(self._segments):
                    seg_start, seg_end = self._segment_bounds_locked(idx)
                    start, start_s, seg_sr = timeline[idx]
                    seg_cnt = max(0, seg_end - seg_start)
                    segments_info.append({
                        "index": idx,
                        "offset_samples": seg_start,
                        "sample_count": seg_cnt,
                        "start_s": start_s + (seg_start - start) / seg_sr,
                        "duration_s": seg_cnt / seg_sr,
                        "freq_hz": item.freq_hz,
                        "bandwidth_hz": item.bandwidth_hz,
                        "sample_rate_hz": seg_sr,
                        "side": item.side,
                        "wave": item.wave,
                        "level": item.level,
                    })
            return {
                "loaded": loaded,
                "filename": self._filename,
                "recording_season": self._recording_season,
                "recording_id": self._recording_id if loaded else None,
                "companion_name": self._companion_name,
                "meta_kind": self._meta_kind,
                "size_bytes": self._size_bytes,
                "sample_count": self._sample_count,
                "sample_rate_hz": rf["sample_rate_hz"],
                "duration_s": duration_s,
                "position_s": position_s,
                "progress": round(progress, 4),
                "eof": self._eof,
                "loop": self._loop,
                "auto_normalize": self._auto_normalize,
                "dc_remove": self._dc_remove,
                "use_recording_rf": self._use_recording_rf,
                "locked_segment": self._locked_segment,
                "norm_gain": round(self._norm_gain, 6),
                "raw_peak": round(self._raw_peak, 4),
                "raw_p995": round(self._raw_p995, 4),
                "raw_rms": round(self._raw_rms, 4),
                "segment_count": len(self._segments),
                "current_segment": seg_idx + 1 if loaded and self._segments else 0,
                "segments": segments_info,
                "effective_freq_hz": rf["freq_hz"],
                "effective_bandwidth_hz": rf["bandwidth_hz"],
                "has_recording_freq": rf["has_recording_freq"],
                "override_freq_hz": self._override_freq_hz,
                "override_bandwidth_hz": self._override_bandwidth_hz,
                "detected_side": self._detected_side,
                "detected_wave": self._detected_wave,
            }

    def close(self) -> None:
        with self._lock:
            self._close_memmap_locked()
            self._file_path = None
            if self._owns_root and self._root.exists():
                shutil.rmtree(self._root, ignore_errors=True)

    # ---- 内部辅助 ----

    def _effective_sample_rate_locked(self) -> int:
        if self._override_sample_rate_hz:
            return self._override_sample_rate_hz
        return self._sample_rate_hz or DEFAULT_SAMPLE_RATE_HZ

    def _segment_offset_locked(self, index: int) -> int:
        if index >= len(self._segments):
            return self._sample_count
        return min(self._sample_count, self._segments[index].offset_samples)

    def _timeline_locked(self) -> Tuple[List[Tuple[int, float, int]], float]:
        """每段记录起始样点、累计播放时间与生效采样率。"""
        timeline = []
        start = 0
        elapsed = 0.0
        for idx, segment in enumerate(self._segments):
            rate = self._override_sample_rate_hz or segment.sample_rate_hz
            timeline.append((start, elapsed, rate))
            end = self._segment_offset_locked(idx + 1)
            elapsed += (end - start) / rate
            start = end
        return timeline, elapsed

    def _segment_for_cursor_locked(self, cursor: int) -> Tuple[int, Optional[IqSegment]]:
        if not self._segments:
            return 0, None
        chosen_idx = 0
        for idx, seg in enumerate(self._segments):
            if cursor >= seg.offset_samples:
                chosen_idx = idx
            else:
                break
        return chosen_idx, self._segments[chosen_idx]

    def _segment_bounds_locked(self, seg_idx: int) -> Tuple[int, int]:
        if not self._segments or not (0 <= seg_idx < len(self._segments)):
            return 0, self._sample_count
        seg = self._segments[seg_idx]
        start = max(0, min(self._sample_count, seg.offset_samples))
        next_start = (
            self._segments[seg_idx + 1].offset_samples
            if seg_idx + 1 < len(self._segments)
            else self._sample_count
        )
        if seg.sample_count > 0:
            end = min(self._sample_count, next_start, start + seg.sample_count)
        else:
            end = min(self._sample_count, next_start)
        return start, max(start, end)

    def _rf_for_segment_locked(
        self,
        seg: Optional[IqSegment],
        seg_idx: int,
        fallback_freq_hz: int,
        fallback_bw_hz: int,
    ) -> dict:
        sr = self._override_sample_rate_hz or (seg.sample_rate_hz if seg else self._sample_rate_hz)
        rec_freq = seg.freq_hz if seg else None
        rec_bw = seg.bandwidth_hz if seg else None
        if self._override_freq_hz is not None:
            freq_hz = self._override_freq_hz
            has_rec_freq = True
        elif self._use_recording_rf and rec_freq is not None:
            freq_hz = rec_freq
            has_rec_freq = True
        else:
            freq_hz = fallback_freq_hz
            has_rec_freq = False

        if self._override_bandwidth_hz is not None:
            bw_hz = self._override_bandwidth_hz
        elif self._use_recording_rf and rec_bw is not None:
            bw_hz = rec_bw
        else:
            bw_hz = fallback_bw_hz

        return {
            "freq_hz": freq_hz,
            "bandwidth_hz": bw_hz,
            "sample_rate_hz": sr,
            "segment_index": seg_idx,
            "has_recording_freq": has_rec_freq,
        }

    def _close_memmap_locked(self) -> None:
        if self._mm is not None:
            try:
                mmap_obj = getattr(self._mm, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()
            except Exception:
                pass
            self._mm = None

    def _safe_unlink(self, path: Path) -> None:
        # 严格只清理本播放器临时目录内由上传产生的文件，绝不删除外部路径
        try:
            resolved = path.resolve()
            root_resolved = self._root.resolve()
            if root_resolved not in resolved.parents:
                return
            if resolved.exists():
                os.unlink(resolved)
        except OSError:
            pass
