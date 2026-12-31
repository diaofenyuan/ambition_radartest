# -*- coding: utf-8 -*-
"""RMUC 2027 连续空口流与定长 IQ 分块。"""

from __future__ import annotations

import os
from typing import List

import numpy as np

from ..config import SeasonConfig
from ..protocol.air_frame import AirStreamChunker, bytes_to_bits
from .gfsk import GfskModulator


def modulate_air_packets(packets: List[bytes], modulator: GfskModulator) -> np.ndarray:
    """离线整段调制，首尾补偿群延迟；实时推流使用 AirWaveStream。"""
    return modulator.modulate_bytes(b"".join(packets))


class AirWaveStream:
    """每路独立持有业务余量、调制历史及尚未送出的符号尾部。"""

    def __init__(self, season: SeasonConfig, wave: str) -> None:
        self._sps = season.modulation.SAMPLES_PER_SYMBOL
        self._block_samples = season.modulation.SAMPLE_RATE_HZ // season.cycles_per_sec
        self._codes = tuple(bytes(bytes_to_bits(code)) for code in
                            (season.access_code_info, season.access_code_interfere))
        is_info = wave == "info"
        self._chunker = AirStreamChunker(
            season.access_code_info if is_info else season.access_code_interfere)
        self._next_sync = self._codes[0 if is_info else 1]
        # 两队及各级波源的调制参数相同，切换频点无需重置相位或滤波器。
        self._modulator = GfskModulator(season.modulation, season.profile("red", wave))
        self._pending = np.empty(0, dtype=np.complex64)
        self._tail_bits = b""

    def _idle_bits(self, count: int, previous: bytes) -> np.ndarray:
        # 两种同步码均需排除。额外检查两端的 31 位，覆盖跨边界伪同步。
        edge = len(self._next_sync) - 1
        while True:
            raw = os.urandom((count + 7) // 8)
            idle = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:count]
            window = previous[-edge:] + idle.tobytes() + self._next_sync[:edge]
            if all(code not in window for code in self._codes):
                return idle

    def build(self, stream: bytes) -> np.ndarray:
        packets = self._chunker.feed(stream)
        bits = np.unpackbits(np.frombuffer(b"".join(packets), dtype=np.uint8))
        # 100000 不是 47 的整数倍，向上取整后保留至多 46 个样点，禁止截断符号。
        needed = self._block_samples - len(self._pending)
        symbols = (needed + self._sps - 1) // self._sps
        if len(bits) > symbols:
            raise ValueError("业务数据超出单周期空口容量")
        previous = bits.tobytes() if bits.size else self._tail_bits
        idle = self._idle_bits(symbols - len(bits), previous)
        symbols_in = np.concatenate((bits, idle))
        self._tail_bits = symbols_in[-31:].tobytes()
        iq = self._modulator.modulate_stream_bits(symbols_in)
        if self._pending.size:
            iq = np.concatenate((self._pending, iq))
        self._pending = iq[self._block_samples:].copy()
        return iq[:self._block_samples]
