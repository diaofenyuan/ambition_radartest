# -*- coding: utf-8 -*-
"""RMUC 2027 规则手册附录 1：空口封装和连续分片。"""

from __future__ import annotations

from typing import List

ACCESS_CODE_INFO = bytes.fromhex("2F6F4C74")
ACCESS_CODE_INTERFERE = bytes.fromhex("16E8D377")
AIR_PAYLOAD_LEN = 21
AIR_HEADER = AIR_PAYLOAD_LEN.to_bytes(2, "big")
AIR_FRAME_LEN = len(ACCESS_CODE_INFO) + len(AIR_HEADER) + AIR_PAYLOAD_LEN
AIR_CYCLES_PER_SEC = 10


def build_air_packet(access_code: bytes, payload: bytes) -> bytes:
    if len(access_code) != len(ACCESS_CODE_INFO):
        raise ValueError("同步码必须为 4 字节")
    if len(payload) != AIR_PAYLOAD_LEN:
        raise ValueError(f"空口载荷必须为 {AIR_PAYLOAD_LEN} 字节")
    return access_code + AIR_HEADER + payload


class AirStreamChunker:
    """跨业务周期保留尾部，避免对每个周期分别补齐而破坏业务字节流。"""

    def __init__(self, access_code: bytes) -> None:
        self._access_code = access_code
        self._carry = bytearray()

    def feed(self, data: bytes) -> List[bytes]:
        self._carry.extend(data)
        packets = []
        while len(self._carry) >= AIR_PAYLOAD_LEN:
            chunk = bytes(self._carry[:AIR_PAYLOAD_LEN])
            del self._carry[:AIR_PAYLOAD_LEN]
            packets.append(build_air_packet(self._access_code, chunk))
        return packets


def bytes_to_bits(data: bytes) -> List[int]:
    """空口字节内最高位先发。"""
    return [(byte >> shift) & 1 for byte in data for shift in range(7, -1, -1)]


class AirStreamDecoder:
    """按位搜索同步码，保留跨采样块的同步码前缀及未收齐的包。"""

    def __init__(self, access_code: List[int], max_bit_errors: int = 0) -> None:
        if len(access_code) != len(ACCESS_CODE_INFO) * 8:
            raise ValueError("同步码必须为 32 bit")
        self._code = bytes(access_code)
        self._header = bytes(bytes_to_bits(AIR_HEADER))
        self._errors = max_bit_errors
        self._pending = b""

    def feed(self, bits: List[int]) -> List[bytes]:
        # 每个字节表示一个判决位，允许同步码出现在任意位偏移。
        data = self._pending + bytes(bits)
        frame_bits = AIR_FRAME_LEN * 8
        payloads = []
        i = 0
        while i + frame_bits <= len(data):
            header_at = i + len(self._code)
            payload_at = header_at + len(self._header)
            if data[header_at:payload_at] == self._header:
                code = data[i:header_at]
                if code == self._code or (
                    self._errors and sum(a != b for a, b in zip(code, self._code)) <= self._errors
                ):
                    payload = data[payload_at:i + frame_bits]
                    payloads.append(bytes(
                        sum(bit << (7 - k) for k, bit in enumerate(payload[j:j + 8]))
                        for j in range(0, len(payload), 8)
                    ))
                    i += frame_bits
                    continue
            i += 1
        self._pending = data[i:]
        return payloads


def extract_air_payloads(bits: List[int], access_code: List[int], max_bit_errors: int = 0) -> List[bytes]:
    """单段离线解包，连续输入应复用 AirStreamDecoder。"""
    return AirStreamDecoder(access_code, max_bit_errors).feed(bits)
