# -*- coding: utf-8 -*-
"""发射调度服务：双波形状态机 + 帧生成 + 设备推送 + 仿真回环自检。

设计要点：
- 状态与执行分离：Web 控制只改内存状态（加锁），发射线程每周期取快照生成帧，
  因此阵营/等级/密钥/载荷均可热切换而不停发（对齐江南 LabTX 行为）；
- 射频安全门：未勾选安全确认不得启动任何发射，MUTE 同时停发、拉衰减并撤销确认；
- sim / pluto 后端可互换，仿真模式走同一套帧与波形代码，仅设备层不同。
"""

from __future__ import annotations

import math
import os
import random
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from ..config import DevicesConfig, SeasonConfig
from ..device.base import TxBackend
from ..device.discovery import DiscoveredDevice, last_scan_note, scan_pluto_devices
from ..device.libiio_runtime import unavailable_reason as libiio_unavailable_reason
from ..device.pluto_tx import PlutoTx
from ..device.virtual_sdr import VirtualSdr
from ..protocol.air_frame import AIR_FRAME_LEN, AIR_PAYLOAD_LEN
from ..protocol.serial_frame import (
    CMD_PAYLOAD_LEN, CMD_FIELD_STATUS, CMD_INTERFERENCE_KEY, CMD_ROBOT_AMMO,
    CMD_ROBOT_BUFF, CMD_ROBOT_HP, CMD_ROBOT_POSITION, SerialFrameBuilder,
    SERIAL_OVERHEAD, normalize_key,
)
from ..replay.iq_player import IqRecordingPlayer, ReplayBlock
from ..sim.loopback import LoopbackDecoder
from ..waveform.spectrum import SpectrumTracker
from ..waveform.stream import AirWaveStream

CMD_NAMES = {
    CMD_ROBOT_POSITION: "机器人位置",
    CMD_ROBOT_HP: "机器人血量",
    CMD_ROBOT_AMMO: "机器人弹量",
    CMD_FIELD_STATUS: "金币、增益点与阵地",
    CMD_ROBOT_BUFF: "增益、姿态与装甲加固",
    CMD_INTERFERENCE_KEY: "干扰密钥",
}
INFO_CMDS = (CMD_ROBOT_POSITION, CMD_ROBOT_HP, CMD_ROBOT_AMMO, CMD_FIELD_STATUS, CMD_ROBOT_BUFF)

# 密钥字符集：规则为"6 位数字字母组合"
_KEY_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

WAVE_LABELS = {
    "info": "信息波", "jammer_1": "一级干扰波",
    "jammer_2": "二级干扰波", "jammer_3": "三级干扰波",
}

# 敌方场地坐标范围（cm），用于自动变化载荷的随机游走
_FIELD_X_CM, _FIELD_Y_CM = 2800, 1500


@dataclass
class CommandState:
    """单条业务命令的发射状态。"""
    cmd_id: int
    enabled: bool = True
    payload_hex: str = ""
    auto_vary: bool = True


class TxService:
    """模拟发射系统总控。"""

    def __init__(self, season: SeasonConfig, devices: DevicesConfig,
                 device_scanner: Callable[[], List[DiscoveredDevice]] | None = None) -> None:
        self.season = season
        self.devices = devices
        self._device_scanner = device_scanner or scan_pluto_devices
        self._discovered_devices: List[DiscoveredDevice] = []
        # 波源到物理设备的动态绑定：为空时使用虚拟 SDR。
        # 这样同一块板可以在界面上被指定为信息波或干扰波，而不必改配置文件。
        self._assignments: Dict[str, Optional[str]] = {"info": None, "jammer": None}
        self._lock = threading.RLock()
        self._logs: Deque[str] = deque(maxlen=200)
        self._stop = threading.Event()
        self._threads: Dict[str, threading.Thread] = {}
        # 每次 start/stop 递增一次；发射线程持有自己的 run_id，
        # 与当前值不一致即退出。否则"停发后立刻再开"会让上一轮线程
        # 因 running 又被置位而继续发射，形成双线程并发推流。
        self._run_ids: Dict[str, int] = {"info": 0, "jammer": 0}

        # ---- 可被 Web 修改的运行状态 ----
        self.team = "red"
        self.safety_confirmed = False
        self.auto_vary = True
        self.info_source = "sim"  # sim（模拟数据） / replay（无线电实录）
        self.jammer_level = 1
        # 规则：开局双方干扰波默认一级难度，密钥重置为随机值
        self.key = self._random_key().decode("ascii")
        self._manual_key = False
        self.info_running = False
        self.jammer_running = False
        self.attenuation = {
            "info": float(devices.info_tx.attenuation_db),
            "jammer": float(devices.jammer_tx.attenuation_db),
        }
        self.cmds: Dict[int, CommandState] = {
            cmd: CommandState(cmd_id=cmd) for cmd in INFO_CMDS
        }
        self._coords = [random.randint(0, _FIELD_X_CM) if i % 2 == 0 else random.randint(0, _FIELD_Y_CM)
                        for i in range(12)]
        self._coords[2:4] = self._coords[8:10] = [0, 0]

        # ---- 发射链路 ----
        self._replay = IqRecordingPlayer()
        self._replay_seek_gen = 0
        self._replay_config_gen = 0
        self._spectrum = SpectrumTracker()
        self._loopback: Dict[str, LoopbackDecoder] = {}
        self._last_loopback: Dict[str, dict] = {"info": {}, "jammer": {}}
        # 每路有序消费 IQ，避免多线程调度颠倒前后两个分片。
        self._decode_pools = {
            wave: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"loopback-{wave}")
            for wave in ("info", "jammer")
        }
        self._discovered_devices = self._read_devices()
        if self.devices.mode == "pluto":
            # 兼容原有配置文件模式：启动即按配置 URI 绑定，仍可在界面上改绑扫描到的设备
            self._assignments = {
                "info": self.devices.info_tx.uri,
                "jammer": self.devices.jammer_tx.uri,
            }
        self.backends: Dict[str, TxBackend] = {
            "info": self._make_backend("info"),
            "jammer": self._make_backend("jammer"),
        }
        self._log(
            f"初始化完成：模式={self._current_mode_locked()}，赛季={season.season}，"
            f"发现 Pluto 设备 {len(self._discovered_devices)} 台"
        )
        capacity = self._capacity_snapshot()
        if not capacity["ok"]:
            # 业务帧变长后可能塞不进 100 ms 空口周期，必须显式暴露
            self._log(f"空口容量告警：{capacity['note']}")

    # ==================== 内部工具 ====================

    def _log(self, msg: str) -> None:
        self._logs.appendleft(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _read_devices(self) -> List[DiscoveredDevice]:
        """执行设备扫描；扫描异常按无设备处理，不能阻断仿真启动。"""
        try:
            return list(self._device_scanner())
        except Exception:
            return []

    def _current_mode_locked(self) -> str:
        """只要任一波源绑定了真机就按真机模式展示，未绑定的波源单独标注虚拟。"""
        return "pluto" if any(self._assignments.values()) else "sim"

    def _model_for_uri_locked(self, uri: str) -> str:
        for dev in self._discovered_devices:
            if dev.uri == uri:
                return dev.model
        return "PlutoSDR"

    def _devices_snapshot_locked(self) -> List[dict]:
        role_by_uri = {uri: wave for wave, uri in self._assignments.items() if uri}
        rows: List[dict] = []
        seen = set()
        for dev in self._discovered_devices:
            rows.append({
                "uri": dev.uri,
                "model": dev.model,
                "serial": dev.serial,
                "description": dev.description,
                "role": role_by_uri.get(dev.uri),
                "source": "scan",
            })
            seen.add(dev.uri)
        # 配置文件绑定但本次扫描未出现的设备仍然展示，避免"已绑定却看不到"
        for wave, uri in self._assignments.items():
            if uri and uri not in seen:
                rows.append({
                    "uri": uri,
                    "model": "PlutoSDR",
                    "serial": "",
                    "description": "config/devices.yaml",
                    "role": wave,
                    "source": "config",
                })
        return rows

    def _role_snapshot_locked(self, wave: str) -> dict:
        # 用 get：这是每 0.5 秒推一次的快照路径，一旦因缺 key 抛异常，
        # WebSocket 会直接断开、页面失去所有状态更新，代价远大于这里少一层校验。
        uri = self._assignments.get(wave)
        if not uri:
            return {"uri": None, "model": "虚拟 SDR", "virtual": True}
        return {"uri": uri, "model": self._model_for_uri_locked(uri), "virtual": False}

    def _tx_block_samples(self, wave: str) -> int:
        return self.season.modulation.SAMPLE_RATE_HZ // self.season.cycles_per_sec

    def _make_backend(self, wave: str) -> TxBackend:
        uri = self._assignments.get(wave)
        if uri:
            return PlutoTx(
                uri,
                underflow_gap_ms=self.devices.underflow_gap_ms,
                block_samples=self._tx_block_samples(wave),
            )

        def on_iq(iq: np.ndarray, wave: str = wave) -> None:
            # 实录波形含真实信道噪声与频偏，仿真简易解调器（0 容错、无频偏估计）会恒报 0 帧，
            # 容易误导用户以为实录损坏；实录模式仅做波形透传与频谱展示，不跑仿真回环。
            if wave == "info" and self.info_source == "replay":
                self._last_loopback["info"] = {
                    "skipped": True,
                    "note": "实录透传（跳过仿真解调）",
                }
                return
            self._decode_pools[wave].submit(self._decode_loopback, wave, iq, self._loopback[wave])

        return VirtualSdr(
            sample_rate=self.season.modulation.SAMPLE_RATE_HZ,
            on_iq=on_iq,
            underflow_gap_ms=self.devices.underflow_gap_ms,
            # 调度线程已按绝对截止时间限速，避免再叠加虚拟推流的等待开销。
            realtime=False,
        )

    def _decode_loopback(self, wave: str, iq: np.ndarray, decoder: LoopbackDecoder) -> None:
        try:
            result = decoder.decode(iq, is_info=(wave == "info"))
            status = {
                "ok": bool(result.air_payloads),
                "error": "" if result.air_payloads else "未检出完整空口包",
                "air_payloads": len(result.air_payloads),
                "frames": len(result.frames),
                "cmd_ids": [hex(f.cmd_id) for f in result.frames],
                "total_packets": result.total_packets,
                "total_frames": result.total_frames,
                "cmd_rates_hz": result.cmd_rates_hz,
            }
        except Exception as exc:
            status = {"ok": False, "error": str(exc)}
        with self._lock:
            if self._loopback.get(wave) is decoder:
                self._last_loopback[wave] = status

    def _rf_params(self, wave: str) -> Tuple[int, int, int]:
        """当前 (freq, bandwidth, rule_power) 三元组。"""
        name = "info" if wave == "info" else f"jammer_{self.jammer_level}"
        p = self.season.profile(self.team, name)
        return p.freq_hz, p.bandwidth_hz, p.power_dbm

    def _effective_rf_locked(self, wave: str) -> Tuple[int, int, int, int]:
        """当前生效 (freq_hz, bandwidth_hz, rule_power_dbm, sample_rate_hz)。"""
        rule_freq, rule_bw, rule_power = self._rf_params(wave)
        default_sr = self.season.modulation.SAMPLE_RATE_HZ
        if wave == "info" and self.info_source == "replay" and self._replay.loaded:
            st = self._replay.status(fallback_freq_hz=rule_freq, fallback_bw_hz=rule_bw)
            return (
                int(st["effective_freq_hz"] or rule_freq),
                int(st["effective_bandwidth_hz"] or rule_bw),
                rule_power,
                int(st["sample_rate_hz"] or default_sr),
            )
        return rule_freq, rule_bw, rule_power, default_sr

    def _require_info_stopped_locked(self, action: str) -> None:
        thread = self._threads.get("info")
        if self.info_running or (thread is not None and thread.is_alive()):
            raise ValueError(f"信息波正在发射或收尾，请先停止后再{action}")

    def _replay_snapshot_locked(self) -> dict:
        rule_freq, rule_bw, _ = self._rf_params("info")
        return self._replay.status(fallback_freq_hz=rule_freq, fallback_bw_hz=rule_bw)

    def _gen_payload(self, cmd_id: int) -> bytes:
        """生成语义合法的业务载荷（自动变化/随机按钮共用）。"""
        if cmd_id == CMD_ROBOT_POSITION:
            # 随机游走，模拟场地内移动
            for i in (0, 4, 6, 10):
                self._coords[i] = max(0, min(_FIELD_X_CM, self._coords[i] + random.randint(-300, 300)))
                self._coords[i + 1] = max(0, min(_FIELD_Y_CM, self._coords[i + 1] + random.randint(-200, 200)))
            return struct.pack("<12h", *self._coords)
        if cmd_id == CMD_ROBOT_HP:
            hps = [random.randint(0, 600) if i not in (1, 4) else 0 for i in range(6)]
            return struct.pack("<6H", *hps)
        if cmd_id == CMD_ROBOT_AMMO:
            return struct.pack("<5H", *(random.randint(0, 500) if i != 3 else 0 for i in range(5)))
        if cmd_id == CMD_FIELD_STATUS:
            # 表 1-44：前哨、基地的激活值与第二个状态字中的阵地控制状态关联。
            flags = random.getrandbits(1) | (random.getrandbits(1) << 13)
            terrain = random.getrandbits(22)
            # 表 5-21：中央高地归前哨阵地，基地仅初始拥有方可完全控制。
            for i, side in enumerate(("red", "blue")):
                outpost = random.randint(0, 2)
                base = random.randint(1 if side == self.team else 0, 2)
                terrain |= outpost << (22 + 2 * i)
                terrain |= base << (26 + 2 * i)
                flags |= (3 if outpost == 2 else random.randint(0, 2)) << (14 + 2 * i)
                flags |= (4 if outpost == 2 else random.randint(0, 3)) << (18 + 3 * i)
                flags |= (4 if base == 2 else random.randint(0, 3)) << (7 + 3 * i)
                # 堡垒在原属方失去前哨阵地后生效。只模拟可判定的控制情形。
                if outpost == 2:
                    fortress = 4
                elif side == self.team:
                    fortress = random.randint(0, 3)
                else:
                    fortress = 0
                flags |= fortress << (1 + 3 * i)
            return struct.pack("<HHII", random.randint(0, 2000), 2000, flags, terrain)
        if cmd_id == CMD_ROBOT_BUFF:
            # 表 1-45：保留槽 7..13、37 清零，末尾三项装甲情报使用毫米。
            buf = bytearray(CMD_PAYLOAD_LEN[cmd_id])
            for offset, status in ((0, 36), (14, 38), (21, 39), (28, 40)):
                struct.pack_into("<BHBBH", buf, offset, random.randint(0, 100), random.randint(0, 50),
                                 random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
                buf[status] = random.randint(0, 3)
            buf[35] = random.randint(1, 6)
            if random.getrandbits(1):
                struct.pack_into("<HHH", buf, 41, random.randint(30, 90), random.randint(20, 40),
                                 random.randint(5, 20))
            return bytes(buf)
        if cmd_id == CMD_INTERFERENCE_KEY:
            return self._random_key()
        raise ValueError(f"未知命令 {hex(cmd_id)}")

    def _random_key(self) -> bytes:
        """规则：6 位数字字母组合密钥。"""
        return "".join(random.choice(_KEY_ALPHABET)
                       for _ in range(self.season.key_len)).encode("ascii")

    # ==================== 发射线程 ====================

    def _replay_engine_loop(self, run_id: int) -> None:
        """信息波无线电实录回放线程：单线程预取下一块 IQ 与推流重叠，防止大文件缺页欠采。"""
        block_samples = self._tx_block_samples("info")
        next_tick = time.monotonic()
        finished_naturally = False

        def fetch_next(after: Optional[ReplayBlock] = None, expected: Optional[Tuple[int, int]] = None):
            with self._lock:
                generation = (self._replay_seek_gen, self._replay_config_gen)
                if expected is not None and generation != expected:
                    return None, expected
                rule_freq, rule_bw, _ = self._rf_params("info")
            block = self._replay.prepare_block(
                block_samples,
                fallback_freq_hz=rule_freq,
                fallback_bw_hz=rule_bw,
                after=after,
            )
            return block, generation

        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-io")
        pending = None
        try:
            while not self._stop.is_set():
                with self._lock:
                    if self._run_ids["info"] != run_id or not self.info_running:
                        break
                try:
                    block, generation = fetch_next() if pending is None else pending.result()
                    pending = None
                    with self._lock:
                        if self._run_ids["info"] != run_id or not self.info_running:
                            break
                        if generation != (self._replay_seek_gen, self._replay_config_gen):
                            # 拖拽或改参可能在等待预读时发生，丢弃旧块及其 EOF。
                            next_tick = time.monotonic()
                            continue
                        if block is None:
                            finished_naturally = True
                            self._run_ids["info"] += 1
                            self.info_running = False
                            break
                        iq = block.iq
                        sample_rate = block.rf["sample_rate_hz"]
                        freq = block.rf["freq_hz"]
                        bw = block.rf["bandwidth_hz"]
                        backend = self.backends["info"]
                        backend.configure(freq, bw, self.attenuation["info"], sample_rate)

                    # 预读与推流重叠，只有已交给后端的样本才能推进播放位置。
                    pending = pool.submit(fetch_next, block, generation)
                    backend.transmit(iq)
                    with self._lock:
                        if generation[0] == self._replay_seek_gen:
                            self._replay.commit_block(block)
                    next_tick += len(iq) / sample_rate
                    self._spectrum.update(
                        "info", iq,
                        freq_hz=freq,
                        sample_rate_hz=sample_rate,
                        reference="absolute",
                    )
                except Exception as exc:
                    self._log(f"info 实录回放异常：{exc}")
                    with self._lock:
                        if self._run_ids["info"] == run_id:
                            self._run_ids["info"] += 1
                            self.info_running = False
                    break
                time.sleep(max(0.0, next_tick - time.monotonic()))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        self._log("信息波实录播放完毕" if finished_naturally else "info 发射已停止")

    def _engine_loop(self, wave: str, run_id: int) -> None:
        period = 1.0 / self.season.cycles_per_sec
        builder = SerialFrameBuilder()
        signal = AirWaveStream(self.season, "info" if wave == "info" else f"jammer_{self.jammer_level}")
        cycle_index = 0
        next_tick = time.monotonic()

        def build(idx: int) -> Tuple[np.ndarray, int, int]:
            # 频点与密钥使用同一份快照，防止预调制的旧密钥被送到新等级频点。
            with self._lock:
                freq, bw, _ = self._rf_params(wave)
                stream = (self._build_info_stream(builder) if wave == "info"
                          else self._build_jammer_stream(builder, idx))
            return signal.build(stream), freq, bw

        # 首块同步构造，后续单线程预调制，避免分片、相位和帧序号乱序。
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"mod-{wave}")
        pending = None
        try:
            while not self._stop.is_set():
                with self._lock:
                    # run_id 失效说明已被 stop/MUTE 或新一轮 start 取代，本线程必须退出，
                    # 不能只看 running：新一轮 start 会把 running 重新置位，导致双线程并发推流
                    if self._run_ids[wave] != run_id:
                        break
                    running = self.info_running if wave == "info" else self.jammer_running
                if not running:
                    break
                next_tick += period  # 绝对截止时间调度，避免节拍漂移累积
                try:
                    iq, freq, bw = build(cycle_index) if pending is None else pending.result()
                    pending = pool.submit(build, cycle_index + 1)
                    backend = self.backends[wave]
                    # 衰减下发必须与 MUTE 的"衰减拉满"在同一把锁内，且下发前重新校验 run_id：
                    # 否则 MUTE 递增 run_id 后，已在周期体中的这次发射仍会用它持有的配置衰减
                    # （self.attenuation，如 40dB）覆盖掉刚拉满的 89dB，MUTE 硬静音偶发失效。
                    # 推流（transmit）可能阻塞（真机或仿真占位），故放在锁外，仅锁住参数下发。
                    with self._lock:
                        if self._run_ids[wave] != run_id:
                            break
                        if not (self.info_running if wave == "info" else self.jammer_running):
                            break
                        sample_rate = self.season.modulation.SAMPLE_RATE_HZ
                        backend.configure(freq, bw, self.attenuation[wave], sample_rate)
                    self._spectrum.update(
                        wave, iq,
                        freq_hz=freq,
                        sample_rate_hz=sample_rate,
                        reference="absolute",
                    )
                    backend.transmit(iq)
                    cycle_index += 1
                except Exception as exc:
                    self._log(f"{wave} 发射异常：{exc}")
                    with self._lock:
                        self._run_ids[wave] += 1  # 让本线程彻底退出，避免异常后残留
                        if wave == "info":
                            self.info_running = False
                        else:
                            self.jammer_running = False
                    break
                time.sleep(max(0.0, next_tick - time.monotonic()))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        self._log(f"{wave} 发射已停止")

    def _build_info_stream(self, builder: SerialFrameBuilder) -> bytes:
        """信息波周期流：150B，默认全部为 0x0A01~0x0A05 有效帧（各命令 10Hz）。

        关闭的命令位用等长随机字节占位：保持字节速率与官方一致，
        同时保留"关闭包位填随机字节"的接收压测能力。
        """
        with self._lock:
            stream = b""
            for cmd in INFO_CMDS:
                st = self.cmds[cmd]
                if not st.enabled:
                    # 帧长 = 载荷 + 帧头5 + cmd2 + CRC16 2
                    stream += os.urandom(CMD_PAYLOAD_LEN[cmd] + SERIAL_OVERHEAD)
                    continue
                if self.auto_vary and st.auto_vary:
                    st.payload_hex = self._gen_payload(cmd).hex()
                elif len(st.payload_hex) != CMD_PAYLOAD_LEN[cmd] * 2:
                    # 从未生成过载荷时补齐（例如开启发射前就关掉了自动变化），
                    # 否则会发出 data_length=0 的畸形帧，字节速率也不符规则
                    st.payload_hex = self._gen_payload(cmd).hex()
                stream += builder.pack(cmd, bytes.fromhex(st.payload_hex))
        return stream

    def _build_jammer_stream(self, builder: SerialFrameBuilder, cycle_index: int) -> bytes:
        """每周期 15B 密钥业务帧及 120B 随机数据，连续切片后可跨空口包。"""
        with self._lock:
            key = self.key
        key_frame = builder.pack_key(key, self.season.key_pad_char)
        total = self.season.jammer_bytes_per_cycle
        offset = (cycle_index * 5) % AIR_PAYLOAD_LEN
        return os.urandom(offset) + key_frame + os.urandom(total - offset - len(key_frame))

    # ==================== 控制接口 ====================

    def start(self, wave: str) -> None:
        if wave not in ("info", "jammer"):
            raise ValueError("wave 必须为 info / jammer")
        with self._lock:
            if not self.safety_confirmed:
                raise ValueError("未勾选射频安全确认，禁止发射")
            if self.info_running if wave == "info" else self.jammer_running:
                return
            use_replay = (wave == "info" and self.info_source == "replay")
            if use_replay and not self._replay.loaded:
                raise ValueError("请先上传信息波无线电实录文件")
        # 上一轮线程可能还在收尾（最多一个周期）：先等它退出再起新线程。
        # 否则"停发后立刻再开"会有新旧两个线程同时向同一台设备推流。
        old = self._threads.get(wave)
        if old is not None and old.is_alive():
            old.join(timeout=1.0)
        with self._lock:
            if not self.safety_confirmed:
                raise ValueError("未勾选射频安全确认，禁止发射")
            if self.info_running if wave == "info" else self.jammer_running:
                return
            old = self._threads.get(wave)
            if old is not None and old.is_alive():
                raise ValueError("上一轮发射正在收尾，请稍后重试")
            use_replay = (wave == "info" and self.info_source == "replay")
            if use_replay and not self._replay.loaded:
                raise ValueError("请先上传信息波无线电实录文件")
            if use_replay and self._replay.status()["eof"]:
                self._replay.reset_cursor()
            if wave == "info":
                self.info_running = True
            else:
                self.jammer_running = True
            # 换发新的 run_id，令任何仍在收尾的旧线程失效
            self._run_ids[wave] += 1
            run_id = self._run_ids[wave]
            self.backends[wave].reset_stream()
            self._loopback[wave] = LoopbackDecoder(self.season)
            self._last_loopback[wave] = {}

        # 预热设备：首次 configure 要打开 USB 上下文并重算采样时钟，实测 3~4 秒。
        # 留在发射线程里做会一直占着服务锁，WebSocket 推送和所有 API 一起卡住，
        # 用户点完"开始发射"看到的是一片无响应。放在这里只阻塞这一次请求，
        # 之后线程里的 configure 因为参数已生效会直接跳过，不重复下发。
        if self._assignments.get(wave):
            with self._lock:
                if self._run_ids[wave] != run_id:
                    return
                freq, bw, _, sample_rate = self._effective_rf_locked(wave)
                atten = self.attenuation[wave]
            try:
                self.backends[wave].configure(freq, bw, atten, sample_rate)
            except Exception as exc:
                with self._lock:
                    if self._run_ids[wave] == run_id:
                        self._run_ids[wave] += 1
                        if wave == "info":
                            self.info_running = False
                        else:
                            self.jammer_running = False
                self._log(f"{wave} 设备初始化失败：{exc}")
                raise ValueError(f"设备初始化失败：{exc}") from exc

        if use_replay:
            thread = threading.Thread(target=self._replay_engine_loop, args=(run_id,),
                                      daemon=True, name="tx-info-replay")
        else:
            thread = threading.Thread(target=self._engine_loop, args=(wave, run_id),
                                      daemon=True, name=f"tx-{wave}")
        with self._lock:
            if self._run_ids[wave] != run_id:
                return
            self._threads[wave] = thread
            thread.start()
        self._log("info 开始播放无线电实录" if use_replay else f"{wave} 开始发射")

    def stop(self, wave: str) -> None:
        with self._lock:
            # 递增 run_id 即让当前发射线程失效：即使紧接着又点了"开始发射"，
            # 旧线程也会退出，不会与新线程同时推流
            self._run_ids[wave] += 1
            if wave == "info":
                self.info_running = False
            else:
                self.jammer_running = False
        # 立即记日志：发射线程需完成当前周期（约 100 ms）才退出，
        # 界面在等到下一次状态推送前先给出"指令已下发"的反馈
        self._log(f"{wave} 停止指令已下发")

    def mute_all(self) -> None:
        """硬静音：停发 + 衰减拉满 + 撤销安全确认。"""
        with self._lock:
            self.info_running = False
            self.jammer_running = False
            self.safety_confirmed = False
            for wave in ("info", "jammer"):
                self._run_ids[wave] += 1  # 与 stop 同理，彻底作废在跑的发射线程
            # 衰减拉满与发射周期的参数下发互斥：否则在途周期的 configure 会用配置衰减
            # 覆盖这里拉满的 89dB（MUTE 硬静音偶发失效）。backend.mute() 内部锁为
            # 服务锁→后端锁，与 configure 一致，无锁序反转。
            for backend in self.backends.values():
                backend.mute()
        self._log("全局静音（MUTE）已执行，安全确认已撤销")

    def set_safety(self, confirmed: bool) -> None:
        with self._lock:
            self.safety_confirmed = bool(confirmed)
        self._log(f"射频安全确认：{'已勾选' if confirmed else '已取消'}")

    def set_team(self, team: str) -> None:
        if team not in self.season.profiles:
            raise ValueError("阵营必须为 red / blue")
        with self._lock:
            self.team = team
        self._log(f"阵营切换为 {team}")

    def set_auto_vary(self, enabled: bool) -> None:
        with self._lock:
            self.auto_vary = bool(enabled)
            if enabled:
                # 重新开启自动变化即"解锁"全部命令：否则之前手动编辑过的命令
                # 会一直停留在锁定态，看起来像自动变化开关失效
                for st in self.cmds.values():
                    st.auto_vary = True

    # ---- 信息波无线电实录控制 ----

    def set_info_source(self, source: str) -> None:
        if source not in ("sim", "replay"):
            raise ValueError("信息波信号源必须为 sim / replay")
        with self._lock:
            if self.info_source == source:
                return
            self._require_info_stopped_locked("切换信号源")
            self.info_source = source
            self._last_loopback["info"] = {}
            self._spectrum.clear("info")
        self._log(f"信息波信号源切换为：{'无线电实录' if source == 'replay' else '模拟数据'}")

    def allocate_replay_upload_path(self, filename: str) -> Path:
        with self._lock:
            self._require_info_stopped_locked("上传实录文件")
        return self._replay.allocate_staging_path(filename)

    def load_replay_file(
        self,
        path: Path,
        filename: str,
        *,
        companion_meta: Optional[dict] = None,
        companion_name: str = "",
        sample_rate_hz: Optional[int] = None,
        freq_hz: Optional[int] = None,
        bandwidth_hz: Optional[int] = None,
        switch_to_replay: bool = True,
    ) -> dict:
        with self._lock:
            self._require_info_stopped_locked("加载实录文件")
            self._replay.load_file(
                path,
                filename,
                companion_meta=companion_meta,
                companion_name=companion_name,
                sample_rate_hz=sample_rate_hz,
                freq_hz=freq_hz,
                bandwidth_hz=bandwidth_hz,
            )
            if switch_to_replay:
                self.info_source = "replay"
            self._spectrum.clear("info")
            snap = self._replay_snapshot_locked()
        self._log(
            f"已加载信息波实录 {filename}（{snap['duration_s']:.2f} s，"
            f"{snap['sample_rate_hz'] / 1e6:.3f} MS/s，峰值 {snap['raw_peak']:.3g}）"
        )
        return snap

    def apply_replay_companion(
        self, meta: dict, companion_name: str = "", *, recording_id: Optional[int] = None,
    ) -> dict:
        with self._lock:
            self._require_info_stopped_locked("导入配套参数 JSON")
            self._replay.apply_companion(meta, companion_name=companion_name, recording_id=recording_id)
            snap = self._replay_snapshot_locked()
        self._log(
            f"已应用实录配套参数 {companion_name or 'JSON'}（{snap['segment_count']} 段，"
            f"采样率 {snap['sample_rate_hz'] / 1e6:.3f} MS/s）"
        )
        return snap

    def configure_replay(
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
            self._replay.configure(
                loop=loop,
                auto_normalize=auto_normalize,
                dc_remove=dc_remove,
                use_recording_rf=use_recording_rf,
                locked_segment=locked_segment,
                clear_segment_lock=clear_segment_lock,
                sample_rate_hz=sample_rate_hz,
                freq_hz=freq_hz,
                bandwidth_hz=bandwidth_hz,
                clear_rf_override=clear_rf_override,
            )
            if locked_segment is not None or clear_segment_lock:
                self._replay_seek_gen += 1
            self._replay_config_gen += 1
            return self._replay_snapshot_locked()

    def seek_replay(self, position_s: float) -> dict:
        with self._lock:
            self._replay.seek(position_s)
            self._replay_seek_gen += 1
            return self._replay_snapshot_locked()

    def seek_replay_segment(self, segment_index: int, *, lock: Optional[bool] = None) -> dict:
        with self._lock:
            self._replay.seek_segment(segment_index, lock=lock)
            self._replay_seek_gen += 1
            snap = self._replay_snapshot_locked()
        mode_str = "并锁定单段循环" if lock is True else ("并解除段锁定" if lock is False else "")
        self._log(f"信息波实录跳转到第 {segment_index + 1} 段{mode_str}")
        return snap

    def unload_replay(self) -> None:
        with self._lock:
            self._require_info_stopped_locked("卸载实录文件")
            self._replay.unload()
            self._spectrum.clear("info")
        self._log("已卸载信息波无线电实录")

    def set_command(self, cmd_id: int, enabled: Optional[bool] = None,
                    payload_hex: Optional[str] = None) -> None:
        self._require_info_cmd(cmd_id)
        with self._lock:
            st = self.cmds[cmd_id]
            if payload_hex is not None:
                raw = bytes.fromhex(payload_hex)  # 非法 hex 抛 ValueError，由 API 层转 400
                expected = CMD_PAYLOAD_LEN[cmd_id]
                if len(raw) != expected:
                    raise ValueError(f"{hex(cmd_id)} 载荷必须为 {expected} 字节")
                st.payload_hex = raw.hex()
                st.auto_vary = False  # 手动编辑后锁定该命令，否则会被自动变化覆盖
            if enabled is not None:
                st.enabled = bool(enabled)

    def randomize_command(self, cmd_id: int) -> None:
        self._require_info_cmd(cmd_id)
        with self._lock:
            self.cmds[cmd_id].payload_hex = self._gen_payload(cmd_id).hex()

    @staticmethod
    def _require_info_cmd(cmd_id: int) -> None:
        """仅 0x0A01~0x0A05 为信息波业务命令；越界必须报错，
        否则 self.cmds[cmd_id] 会抛 KeyError 变成 HTTP 500。"""
        if cmd_id not in INFO_CMDS:
            raise ValueError(f"不支持的命令号 {hex(cmd_id)}，仅支持 0x0A01~0x0A05")

    def set_jammer(self, level: Optional[int] = None, key: Optional[str] = None) -> None:
        if level is not None and level not in (1, 2, 3):
            raise ValueError("干扰等级必须为 1 / 2 / 3")
        manual = normalize_key(key, self.season.key_pad_char) if key and key.strip() else None
        with self._lock:
            if level is not None and level != self.jammer_level:
                self.jammer_level = level
                self.key = self._random_key().decode("ascii")
                self._manual_key = False
            if manual is not None:
                self.key = manual
                self._manual_key = True
            self._log(f"干扰参数：等级 {self.jammer_level}，密钥 {self.key}")

    def set_attenuation(self, wave: str, attenuation_db: float) -> None:
        limits = self.season.tx_limits
        if not (limits["attenuation_db_min"] <= attenuation_db <= limits["attenuation_db_max"]):
            raise ValueError("衰减超出允许范围")
        with self._lock:
            self.attenuation[wave] = float(attenuation_db)

    def device_note(self) -> str:
        """扫描为空时给出可读原因。

        "扫描不到设备"有两种完全不同的成因：缺 libiio 原生库（软件问题）
        与板子没枚举上来（连接问题）。界面必须能区分，否则只会显示
        "未发现 Pluto 设备"，让人误以为板子坏了。
        """
        if self._discovered_devices:
            return ""
        # "扫不到设备"有两种成因：缺原生库（软件）与地址不可达（网络/mDNS）。
        # 界面必须能区分，否则只会显示一句"未发现设备"，让人以为是板子坏了。
        return last_scan_note() or libiio_unavailable_reason()

    def scan_devices(self) -> List[dict]:
        """重新扫描 PlutoSDR，返回设备列表（含当前角色绑定）。"""
        devices = self._read_devices()
        with self._lock:
            self._discovered_devices = devices
            rows = self._devices_snapshot_locked()
        self._log(f"设备扫描完成：发现 {len(devices)} 台 PlutoSDR")
        return rows

    def set_device_role(self, uri: str, role: Optional[str]) -> None:
        """把扫描到的设备分配给信息波/干扰波，或取消分配。

        同一波源只允许绑定一台设备；切换会重建对应后端。发射线程仍在运行时
        禁止换绑，否则会关闭正在推流的设备，导致线程访问已释放的 SDR。
        """
        role = role or None
        if role not in (None, "info", "jammer"):
            raise ValueError("设备角色必须为 info / jammer / 空")
        with self._lock:
            assigned_by_uri = {u: w for w, u in self._assignments.items() if u}
            known = {dev.uri for dev in self._discovered_devices}
            # 允许操作配置文件绑定但本次扫描未出现的设备（例如临时离线）
            if uri not in known and uri not in assigned_by_uri:
                raise ValueError("设备不在扫描列表中，请重新扫描")
            current = assigned_by_uri.get(uri)
            if current == role:
                return
            affected = {wave for wave in (current, role) if wave}
            for wave in affected:
                running = self.info_running if wave == "info" else self.jammer_running
                thread = self._threads.get(wave)
                if running or (thread is not None and thread.is_alive()):
                    name = "信息波" if wave == "info" else "干扰波"
                    raise ValueError(f"{name}正在发射或收尾，请先停止后再切换设备")

            if role:
                old_uri = self._assignments[role]
                if old_uri and old_uri != uri:
                    self._assignments[role] = None
            if current:
                self._assignments[current] = None
            if role:
                self._assignments[role] = uri

            # 受影响波源统一重建后端：解除绑定的回到虚拟 SDR，绑定真机的切到 Pluto
            for wave in affected:
                self.backends[wave].close()
                self._loopback.pop(wave, None)
                self._last_loopback[wave] = {}
                self.backends[wave] = self._make_backend(wave)

            model = self._model_for_uri_locked(uri)
            if role is None:
                self._log(f"设备 {model}（{uri}）已取消分配")
            else:
                name = "信息波" if role == "info" else "干扰波"
                self._log(f"设备 {model}（{uri}）已分配为{name}发射")

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            self.info_running = False
            self.jammer_running = False
        for t in self._threads.values():
            t.join(timeout=2.0)
        for pool in self._decode_pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        for backend in self.backends.values():
            backend.close()
        self._replay.close()
        self._log("服务已关闭")

    # ==================== 状态快照（Web） ====================

    def snapshot(self, *, include_waterfall: bool = False) -> dict:
        with self._lock:
            commands = [
                {
                    "cmd_id": hex(cmd),
                    "name": CMD_NAMES[cmd],
                    "payload_len": CMD_PAYLOAD_LEN[cmd],
                    "enabled": self.cmds[cmd].enabled,
                    "payload_hex": self.cmds[cmd].payload_hex,
                    # 全局开关与命令自身状态取"与"：全局关闭即全部冻结在该命令当前载荷，
                    # 命令被手动编辑后也应锁定（取"或"会让全局开关失效并覆盖手动载荷）
                    "auto_vary": self.auto_vary and self.cmds[cmd].auto_vary,
                }
                for cmd in INFO_CMDS
            ]
            info_freq, info_bw, info_power, info_sr = self._effective_rf_locked("info")
            jam_freq, jam_bw, jam_power, jam_sr = self._effective_rf_locked("jammer")
            return {
                "season": self.season.season,
                "mode": self._current_mode_locked(),
                "devices": self._devices_snapshot_locked(),
                "device_note": self.device_note(),
                "device_roles": {wave: self._role_snapshot_locked(wave) for wave in ("info", "jammer")},
                "rules": self._rules_snapshot(),
                "team": self.team,
                "custom_test": self._manual_key or not self.auto_vary or any(
                    not st.enabled or not st.auto_vary for st in self.cmds.values()),
                "safety_confirmed": self.safety_confirmed,
                "auto_vary": self.auto_vary,
                "info_source": self.info_source,
                "info_replay": self._replay_snapshot_locked(),
                "key": self.key,
                "commands": commands,
                "info": {
                    "running": self.info_running,
                    "source": self.info_source,
                    "freq_hz": info_freq, "bandwidth_hz": info_bw, "power_dbm": info_power,
                    "sample_rate_hz": info_sr,
                    "attenuation_db": self.attenuation["info"],
                    "stats": self.backends["info"].stats.__dict__.copy(),
                    "loopback": self._last_loopback.get("info", {}),
                },
                "jammer": {
                    "running": self.jammer_running,
                    "level": self.jammer_level,
                    "freq_hz": jam_freq, "bandwidth_hz": jam_bw, "power_dbm": jam_power,
                    "sample_rate_hz": jam_sr,
                    "attenuation_db": self.attenuation["jammer"],
                    "stats": self.backends["jammer"].stats.__dict__.copy(),
                    "loopback": self._last_loopback.get("jammer", {}),
                },
                "spectrum": self._spectrum.snapshot_all(include_waterfall=include_waterfall),
                "logs": list(self._logs),
            }

    def _capacity_snapshot(self) -> dict:
        """核算信息波业务字节能否塞进一个空口周期。

        空口包 27B 装 21B 载荷。按连续切片后的平均耗时核算，单周期余量可跨周期发送。
        """
        mod = self.season.modulation
        payload_bytes = self.season.info_bytes_per_cycle
        air_bytes = payload_bytes * AIR_FRAME_LEN / AIR_PAYLOAD_LEN
        air_bits = air_bytes * 8
        air_seconds = air_bits / mod.bit_rate_hz
        budget_s = 1.0 / self.season.cycles_per_sec
        required_bps = air_bits / budget_s
        ok = air_seconds <= budget_s + 1e-9
        note = ""
        if not ok:
            note = (f"信息波 {payload_bytes}B/{budget_s * 1000:.0f}ms 需 {required_bps:.0f} bps，"
                    f"当前码率 {mod.bit_rate_hz:.1f} bps（{air_seconds * 1000:.2f}ms/周期），"
                    "请核对采样率及空口配置")
        return {
            "payload_bytes": payload_bytes,
            "air_bytes": round(air_bytes, 1),
            "air_ms": round(air_seconds * 1000, 2),
            "budget_ms": round(budget_s * 1000, 1),
            "required_bps": round(required_bps),
            "bit_rate_bps": round(mod.bit_rate_hz, 1),
            "ok": ok,
            "note": note,
        }

    def _rules_snapshot(self) -> dict:
        """频谱、波源卡片和当前等级均从同一份规则配置取值。"""
        mod = self.season.modulation
        profiles = []
        info = self.season.profile(self.team, "info")
        for wave, label in WAVE_LABELS.items():
            p = self.season.profile(self.team, wave)
            delta = abs(info.freq_hz - p.freq_hz)
            profiles.append({
                "label": label,
                "wave": wave,
                "freq_hz": p.freq_hz,
                "bandwidth_hz": p.bandwidth_hz,
                "power_dbm": p.power_dbm,
                "spacing_hz": delta,
                "overlap_hz": max(0, (info.bandwidth_hz + p.bandwidth_hz) // 2 - delta),
                "sensitivity": round(2 * math.pi * p.freq_deviation_hz / mod.SAMPLE_RATE_HZ, 4),
            })
        hz = self.season.cycles_per_sec
        return {
            "source": "RMUC 2027 · 通信协议 V1.0.0 §1.5 · 规则手册 V1.1.0 附录 1",
            "modulation": (f"2-GFSK · SPS={mod.SAMPLES_PER_SYMBOL} · BT={mod.GFSK_BT} · "
                           f"{mod.SAMPLE_RATE_HZ / 1e6:g} MS/s · 无前导码/白化/FEC"),
            "access_code_info": self.season.access_code_info.hex().upper(),
            "access_code_interfere": self.season.access_code_interfere.hex().upper(),
            "air_header": self.season.air_header.hex().upper(),
            "air_payload_len": self.season.air_payload_len,
            "info_rate": f"{self.season.info_bytes_per_cycle * hz} B/s · 0x0A01～0x0A05 各 {hz} Hz",
            "jammer_rate": f"{self.season.jammer_bytes_per_cycle * hz} B/s · 0x0A06 {hz} Hz + 随机填充",
            "capacity": self._capacity_snapshot(),
            "profiles": profiles,
        }
