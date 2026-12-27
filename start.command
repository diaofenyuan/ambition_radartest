#!/bin/zsh
# Finder 双击和终端启动均以项目目录为工作目录。
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
python=.venv/bin/python

if [[ ! -x "$python" ]]; then
    echo "正在创建 Python 虚拟环境 ..."
    if command -v uv >/dev/null; then
        uv venv --python 3.11 .venv
    else
        for base in python3.11 python3; do
            if command -v "$base" >/dev/null && "$base" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
                "$base" -m venv .venv
                break
            fi
        done
        if [[ ! -x "$python" ]]; then
            echo "请先安装 uv 或 Python 3.10 及以上版本。" >&2
            exit 1
        fi
    fi
fi

if [[ ! -f .venv/.deps_ok || requirements.txt -nt .venv/.deps_ok ]]; then
    echo "正在安装项目依赖 ..."
    if command -v uv >/dev/null; then
        uv pip install --python "$python" pip -r requirements.txt
    else
        "$python" -m pip install -r requirements.txt
    fi
    # 真机驱动下载失败时仍允许仿真，后续可单独重试安装。
    if ! ./tools/install_libiio_macos.sh; then
        echo "未安装 PlutoSDR 原生库，可稍后运行 ./tools/install_libiio_macos.sh 重试。" >&2
    fi
    touch .venv/.deps_ok
fi

echo "关闭最后一个控制台页面约 3 秒后，服务将自动静音并退出。"
exec "$python" "$PWD/app.py" --open-browser "$@"
