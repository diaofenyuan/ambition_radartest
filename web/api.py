# -*- coding: utf-8 -*-
"""Web API：REST 控制接口 + WebSocket 状态推送。

所有控制接口只调用 TxService 的状态方法，业务校验集中在服务层；
接口层负责参数解析、错误到 HTTP 状态码的映射和静态页服务。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from radar_tx.scheduler.tx_service import TxService
from .ui_session import UiSessions

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SafetyBody(BaseModel):
    confirmed: bool


class TeamBody(BaseModel):
    team: str


class AutoVaryBody(BaseModel):
    enabled: bool


class JammerBody(BaseModel):
    level: int | None = Field(None, ge=1, le=3)
    key: str | None = None


class CommandBody(BaseModel):
    enabled: bool | None = None
    payload_hex: str | None = None


class AttenuationBody(BaseModel):
    wave: str
    attenuation_db: float


class DeviceRoleBody(BaseModel):
    uri: str = Field(..., min_length=1, max_length=256)
    role: str | None = None


class InfoSourceBody(BaseModel):
    source: str


class ReplayCompanionBody(BaseModel):
    filename: str = ""
    metadata: dict[str, Any]
    recording_id: int | None = Field(None, ge=1)


class ReplayConfigBody(BaseModel):
    loop: bool | None = None
    auto_normalize: bool | None = None
    dc_remove: bool | None = None
    use_recording_rf: bool | None = None
    locked_segment: int | None = Field(None, ge=0)
    clear_segment_lock: bool = False
    sample_rate_hz: int | None = None
    freq_hz: int | None = None
    bandwidth_hz: int | None = None
    clear_rf_override: bool = False


class ReplaySeekBody(BaseModel):
    position_s: float = Field(..., ge=0.0)


class ReplaySegmentBody(BaseModel):
    segment_index: int = Field(..., ge=0)
    lock: bool | None = None


def create_app(service: TxService, on_ui_closed: Callable[[], None] | None = None) -> FastAPI:
    sessions = UiSessions()

    async def watch_ui():
        while True:
            await asyncio.sleep(0.5)
            if sessions.should_exit():
                print("所有界面已关闭，正在静音并退出后端……", flush=True)
                try:
                    await asyncio.to_thread(service.mute_all)
                except Exception:
                    logging.exception("退出前执行 MUTE 失败，继续释放设备")
                finally:
                    on_ui_closed()
                return

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        watcher = asyncio.create_task(watch_ui()) if on_ui_closed is not None else None
        try:
            yield
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            await asyncio.to_thread(service.shutdown)

    app = FastAPI(title="雷达无线电自测模拟发射系统", lifespan=lifespan)

    def _call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/")
    def index():
        # 强制浏览器每次回源校验：静态页改动后必须立即生效，避免用户看到旧版界面
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/state")
    async def state(
        ui_session: str | None = Query(None, min_length=1, max_length=64),
        include_waterfall: bool = Query(False),
    ):
        if ui_session is not None:
            sessions.touch(ui_session)
        return service.snapshot(include_waterfall=include_waterfall)

    @app.post("/api/ui/{session_id}/close")
    async def close_ui(session_id: str):
        sessions.discard(session_id, closed=True)
        return {"ok": True}

    @app.post("/api/devices/scan")
    def devices_scan():
        # note 在扫不到设备时说明原因（缺原生库 / 板子未枚举），空字符串表示正常
        return {"devices": service.scan_devices(), "note": service.device_note()}

    @app.post("/api/devices/assign")
    def devices_assign(body: DeviceRoleBody):
        _call(service.set_device_role, body.uri, body.role)
        return {"ok": True}

    @app.post("/api/safety")
    def safety(body: SafetyBody):
        service.set_safety(body.confirmed)
        return {"ok": True}

    @app.post("/api/team")
    def team(body: TeamBody):
        _call(service.set_team, body.team)
        return {"ok": True}

    @app.post("/api/auto_vary")
    def auto_vary(body: AutoVaryBody):
        service.set_auto_vary(body.enabled)
        return {"ok": True}

    @app.post("/api/info/start")
    def info_start():
        _call(service.start, "info")
        return {"ok": True}

    @app.post("/api/info/stop")
    def info_stop():
        service.stop("info")
        return {"ok": True}

    @app.post("/api/info/source")
    def info_source(body: InfoSourceBody):
        _call(service.set_info_source, body.source)
        return {"ok": True}

    @app.post("/api/info/replay/upload")
    async def info_replay_upload(
        request: Request,
        filename: str = Query(..., min_length=1, max_length=256),
        sample_rate_hz: int | None = Query(None, ge=520_833, le=61_440_000),
        freq_hz: int | None = Query(None, ge=70_000_000, le=6_000_000_000),
        bandwidth_hz: int | None = Query(None, ge=50_000, le=56_000_000),
        switch_to_replay: bool = Query(True),
    ):
        safe_name = Path(filename).name
        if not safe_name:
            raise HTTPException(status_code=400, detail="文件名无效")
        staging_path = _call(service.allocate_replay_upload_path, safe_name)
        written = 0
        try:
            with staging_path.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    await asyncio.to_thread(fh.write, chunk)
                    written += len(chunk)
            if written < 8:
                raise ValueError("上传的实录文件为空或不足 1 个 complex64 采样点（8 字节）")
            replay = await asyncio.to_thread(
                service.load_replay_file,
                staging_path,
                safe_name,
                sample_rate_hz=sample_rate_hz,
                freq_hz=freq_hz,
                bandwidth_hz=bandwidth_hz,
                switch_to_replay=switch_to_replay,
            )
            return {"ok": True, "replay": replay}
        except ValueError as exc:
            try:
                if staging_path.exists():
                    os.unlink(staging_path)
            except OSError:
                pass
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            try:
                if staging_path.exists():
                    os.unlink(staging_path)
            except OSError:
                pass
            raise

    @app.post("/api/info/replay/companion")
    def info_replay_companion(body: ReplayCompanionBody):
        replay = _call(
            service.apply_replay_companion, body.metadata, body.filename, recording_id=body.recording_id,
        )
        return {"ok": True, "replay": replay}

    @app.post("/api/info/replay/config")
    def info_replay_config(body: ReplayConfigBody):
        replay = _call(
            service.configure_replay,
            loop=body.loop,
            auto_normalize=body.auto_normalize,
            dc_remove=body.dc_remove,
            use_recording_rf=body.use_recording_rf,
            locked_segment=body.locked_segment,
            clear_segment_lock=body.clear_segment_lock,
            sample_rate_hz=body.sample_rate_hz,
            freq_hz=body.freq_hz,
            bandwidth_hz=body.bandwidth_hz,
            clear_rf_override=body.clear_rf_override,
        )
        return {"ok": True, "replay": replay}

    @app.post("/api/info/replay/seek")
    def info_replay_seek(body: ReplaySeekBody):
        replay = _call(service.seek_replay, body.position_s)
        return {"ok": True, "replay": replay}

    @app.post("/api/info/replay/segment")
    def info_replay_segment(body: ReplaySegmentBody):
        replay = _call(service.seek_replay_segment, body.segment_index, lock=body.lock)
        return {"ok": True, "replay": replay}

    @app.delete("/api/info/replay")
    def info_replay_delete():
        _call(service.unload_replay)
        return {"ok": True}

    @app.post("/api/jammer/start")
    def jammer_start():
        _call(service.start, "jammer")
        return {"ok": True}

    @app.post("/api/jammer/stop")
    def jammer_stop():
        service.stop("jammer")
        return {"ok": True}

    @app.post("/api/jammer/params")
    def jammer_params(body: JammerBody):
        _call(service.set_jammer, level=body.level, key=body.key)
        return {"ok": True}

    @app.post("/api/command/{cmd_id}")
    def set_command(cmd_id: str, body: CommandBody):
        try:
            cid = int(cmd_id, 16)
        except ValueError:
            raise HTTPException(status_code=400, detail="命令号必须为十六进制，如 0x0A01")
        _call(service.set_command, cid, enabled=body.enabled, payload_hex=body.payload_hex)
        return {"ok": True}

    @app.post("/api/command/{cmd_id}/random")
    def random_command(cmd_id: str):
        try:
            cid = int(cmd_id, 16)
        except ValueError:
            raise HTTPException(status_code=400, detail="命令号必须为十六进制")
        _call(service.randomize_command, cid)
        return {"ok": True}

    @app.post("/api/attenuation")
    def attenuation(body: AttenuationBody):
        if body.wave not in ("info", "jammer"):
            raise HTTPException(status_code=400, detail="wave 必须为 info / jammer")
        _call(service.set_attenuation, body.wave, body.attenuation_db)
        return {"ok": True}

    @app.post("/api/mute")
    def mute():
        service.mute_all()
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_push(websocket: WebSocket,
                      ui_session: str | None = Query(None, min_length=1, max_length=64)):
        """每 0.2 s 推送一次状态与实时频谱快照，首帧附带完整瀑布图历史。"""
        await websocket.accept()
        first = True
        try:
            while True:
                if ui_session is not None:
                    sessions.touch(ui_session)
                snap = service.snapshot(include_waterfall=first)
                first = False
                await websocket.send_text(json.dumps(snap, ensure_ascii=False))
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError, ConnectionError):
            # 客户端直接关页/断网时，send 可能抛 RuntimeError/ConnectionError 而不是
            # WebSocketDisconnect；推送循环直接结束即可，不必让异常冒泡刷栈
            pass
        finally:
            if ui_session is not None:
                sessions.discard(ui_session)

    return app
