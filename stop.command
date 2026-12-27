#!/bin/zsh
# 仅停止由当前项目启动的服务，避免误操作同端口的其他应用。
set -eu
cd "${0:A:h}"
port=8780
if (( $# )); then
    if [[ $# != 2 || $1 != --port || ${2:-} != <1-65535> ]]; then
        echo "用法：./stop.command [--port 8780]" >&2
        exit 1
    fi
    port=$2
fi

pid=$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN || true)
if [[ -z "$pid" ]]; then
    echo "端口 $port 上没有运行中的服务。"
    exit 0
fi
if [[ "$pid" != <-> || "$(ps -ww -p "$pid" -o command=) " != *" $PWD/app.py "* ]]; then
    echo "无法确认端口 $port 归当前项目独占，已取消停止操作。" >&2
    exit 1
fi

if ! curl --noproxy '*' -fsS --max-time 3 -X POST "http://127.0.0.1:$port/api/mute" >/dev/null; then
    echo "静音接口未响应，将由服务退出流程静音并释放设备。" >&2
fi
kill -INT "$pid"
for attempt in {1..50}; do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "服务已退出。"
        exit 0
    fi
    sleep 0.1
done
echo "服务仍在退出，请检查启动窗口。" >&2
exit 1
