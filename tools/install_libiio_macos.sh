#!/bin/zsh
# 只提取官方 Framework 及其依赖，避免修改系统目录或覆盖其他项目的 libiio。
set -eu
cd "${0:A:h:h}"

dest=.venv/Frameworks
if [[ -f "$dest/iio.framework/iio" ]]; then
    exit 0
fi
case "$(.venv/bin/python -c 'import platform; print(platform.machine())')" in
    arm64)
        arch=arm64
        digest=84e7e3236a89c10821e6b99fd0943a9ade040dae621f6c1943254265d951bc1a
        ;;
    x86_64)
        arch=x64
        digest=181f4b801655dbc5ee47e74b93df4a53fc5723e08a44b0942831a0606e04aef7
        ;;
    *)
        echo "未找到适用于当前 Python 架构的 macOS 版 libiio。" >&2
        exit 1
        ;;
esac

mkdir -p "$dest"
tmp=$(mktemp -d "$dest/.install.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
url="https://github.com/analogdevicesinc/libiio/releases/download/v0.26/libiio-0.26.ga0eca0d-macOS-13-${arch}.tar.gz"
echo "正在安装 macOS 版 libiio 0.26 ($arch) ..."
curl -fsSL --connect-timeout 8 --max-time 45 "$url" -o "$tmp/libiio.tar.gz"
echo "$digest  $tmp/libiio.tar.gz" | shasum -a 256 -c -
tar -xzf "$tmp/libiio.tar.gz" -C "$tmp" ./Library/Frameworks/iio.framework
mv "$tmp/Library/Frameworks/iio.framework" "$dest/"
