# -*- coding: utf-8 -*-
"""雷达无线电自测模拟发射系统入口。

用法：python app.py [--host 127.0.0.1] [--port 8780] [--mode sim|pluto]
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from radar_tx.config import load_devices_config, load_season_config
from radar_tx.scheduler.tx_service import TxService
from web.api import create_app


def _open_when_ready(server: uvicorn.Server, url: str) -> None:
    # 等待本服务完成端口绑定，避免启动慢或端口冲突时打开错误页面。
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.1)
    if not webbrowser.open(url):
        print(f"请在浏览器中打开 {url}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="雷达无线电自测模拟发射系统")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=False,
                        help="服务就绪后自动打开控制台")
    parser.add_argument("--mode", choices=["sim", "pluto"], default=None,
                        help="覆盖 config/devices.yaml 中的运行模式")
    args = parser.parse_args()

    season = load_season_config()
    devices = load_devices_config()
    if args.mode:
        devices.mode = args.mode

    service = TxService(season, devices)
    def request_exit() -> None:
        server.should_exit = True

    app = create_app(service, on_ui_closed=request_exit)
    server = uvicorn.Server(uvicorn.Config(
        app, host=args.host, port=args.port, log_level="warning",
    ))
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(args.host, args.host)
    if ":" in host:
        host = f"[{host}]"
    url = f"http://{host}:{args.port}"
    print(f"发射系统启动：{url}  模式={devices.mode}", flush=True)
    if args.open_browser:
        threading.Thread(target=_open_when_ready, args=(server, url), daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        # Uvicorn 完成退出清理后会重新抛出 SIGINT。
        print("服务已退出。")


if __name__ == "__main__":
    main()
