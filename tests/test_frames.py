# -*- coding: utf-8 -*-
"""帧构造关键链路测试：业务帧回环、连续切片、跨包滑窗恢复、空口包结构。"""

import os

import pytest

from radar_tx.protocol.air_frame import (
    AIR_FRAME_LEN, AIR_HEADER, AIR_PAYLOAD_LEN, ACCESS_CODE_INFO,
    ACCESS_CODE_INTERFERE, AirStreamChunker, AirStreamDecoder, build_air_packet,
    bytes_to_bits, extract_air_payloads,
)
from radar_tx.protocol.serial_frame import (
    CMD_INTERFERENCE_KEY, CMD_ROBOT_BUFF, CMD_ROBOT_POSITION,
    SerialFrameBuilder, SerialFrameDecoder,
)


def test_serial_frame_roundtrip():
    builder = SerialFrameBuilder()
    frames = [
        builder.pack_position(range(12)),
        builder.pack_key("AB12"),
    ]
    decoder = SerialFrameDecoder()
    decoded = decoder.feed(b"".join(frames))
    assert [f.cmd_id for f in decoded] == [CMD_ROBOT_POSITION, CMD_INTERFERENCE_KEY]
    assert decoded[1].payload == b"AB1200"  # 密钥不足 6 位右侧补 '0'


def test_buff_and_field_layout():
    builder = SerialFrameBuilder()
    payload = bytes(range(47))
    stream = builder.pack_field_status(1, 2, 0x123456, 0x12345678) + builder.pack_buff(payload)
    field, buff = SerialFrameDecoder().feed(stream)
    assert field.payload == bytes.fromhex("010002005634120078563412")
    assert len(buff.payload) == 47
    assert buff.payload[7:14] == bytes(7) and buff.payload[37] == 0
    assert buff.payload[41:] == payload[41:]
    with pytest.raises(ValueError):
        builder.pack_buff(bytes(41))


def test_key_frame_is_shorter_than_air_payload():
    assert len(SerialFrameBuilder().pack_key("ABCDEF")) == 15 < AIR_PAYLOAD_LEN


def test_stream_chunker_continuity():
    chunker = AirStreamChunker(ACCESS_CODE_INFO)
    data = os.urandom(1050)
    packets = []
    for i in range(7):
        packets.extend(chunker.feed(data[i * 150:(i + 1) * 150]))
    assert len(packets) == 50
    assert b"".join(p[6:] for p in packets) == data


def test_cross_packet_sliding_decode():
    # 业务帧流跨空口包且混入随机填充（干扰波规则形态），滑窗仍能恢复
    builder = SerialFrameBuilder()
    key_frame = builder.pack_key("KEY001")
    stream = os.urandom(7) + key_frame + os.urandom(135 - 7 - len(key_frame))
    chunker = AirStreamChunker(ACCESS_CODE_INTERFERE)
    packets = chunker.feed(stream)
    payload_stream = b"".join(p[AIR_FRAME_LEN - AIR_PAYLOAD_LEN :] for p in packets)
    decoder = SerialFrameDecoder()
    decoded = decoder.feed(payload_stream)
    assert [f.cmd_id for f in decoded] == [CMD_INTERFERENCE_KEY]
    assert decoded[0].payload == b"KEY001"


@pytest.mark.parametrize("code, prefix", [
    (ACCESS_CODE_INFO, "2f6f4c740015"),
    (ACCESS_CODE_INTERFERE, "16e8d3770015"),
])
def test_air_packet_structure_and_extraction(code, prefix):
    payload = bytes(range(21))
    packet = build_air_packet(code, payload)
    assert len(packet) == AIR_FRAME_LEN == 27
    assert packet == bytes.fromhex(prefix) + payload
    assert AIR_HEADER == b"\x00\x15"
    bits = bytes_to_bits(packet)
    sync = bytes_to_bits(code)
    assert extract_air_payloads(bits, sync) == [payload]
    assert not extract_air_payloads(bytes_to_bits(code + b"\x15\x00" + payload), sync)
    for cut in range(1, 216):
        decoder = AirStreamDecoder(sync)
        assert not decoder.feed([1, 0, 0] + bits[:cut])
        assert decoder.feed(bits[cut:]) == [payload]
