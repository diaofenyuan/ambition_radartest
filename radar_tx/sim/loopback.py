# -*- coding: utf-8 -*-
"""虚拟 SDR 回环，跨采样块恢复空口包及业务帧。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import List

import numpy as np

from ..config import SeasonConfig
from ..protocol.air_frame import AirStreamDecoder, bytes_to_bits
from ..protocol.serial_frame import CMD_INTERFERENCE_KEY, CMD_PAYLOAD_LEN, SerialFrame, SerialFrameDecoder
from ..waveform.gfsk import GfskDemodulator


@dataclass
class LoopbackResult:
    air_payloads: List[bytes] = field(default_factory=list)
    frames: List[SerialFrame] = field(default_factory=list)
    total_packets: int = 0
    total_frames: int = 0
    cmd_rates_hz: dict = field(default_factory=dict)

    @property
    def cmd_ids(self) -> List[int]:
        return [f.cmd_id for f in self.frames]


class _Channel:
    def __init__(self, season: SeasonConfig, is_info: bool) -> None:
        self.sample_rate = season.modulation.SAMPLE_RATE_HZ
        self.demod = GfskDemodulator(season.modulation)
        self.code = bytes_to_bits(season.access_code_info if is_info else season.access_code_interfere)
        self.air = AirStreamDecoder(self.code)
        self.lengths = {cmd: n for cmd, n in CMD_PAYLOAD_LEN.items()
                        if (cmd != CMD_INTERFERENCE_KEY) == is_info}
        self.serial = SerialFrameDecoder(expected_lengths=self.lengths)
        self.samples = self.packets = 0
        self.counts = Counter()

    def decode(self, iq: np.ndarray) -> LoopbackResult:
        bits = self.demod.demodulate_to_bits(iq, self.code)
        payloads = self.air.feed(bits.tolist())
        frames = self.serial.feed(b"".join(payloads))
        self.packets += len(payloads)
        self.samples += len(iq)
        self.counts.update(f.cmd_id for f in frames)
        # 按实际解码的采样时长统计，不受异步任务排队时间影响。
        rates = {f"0x{cmd:04X}": round(self.counts[cmd] * self.sample_rate / self.samples, 2)
                 for cmd in self.lengths} if self.samples else {}
        return LoopbackResult(payloads, frames, self.packets, sum(self.counts.values()), rates)


class LoopbackDecoder:
    def __init__(self, season: SeasonConfig) -> None:
        self._channels = {info: _Channel(season, info) for info in (True, False)}

    def decode(self, iq: np.ndarray, is_info: bool) -> LoopbackResult:
        return self._channels[is_info].decode(iq)
