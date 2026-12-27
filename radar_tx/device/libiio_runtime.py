# -*- coding: utf-8 -*-
"""libiio 原生库定位与加载准备。

pylibiio 只是一层 ctypes 外壳，本身不含原生库。Windows 下它在导入时执行
`ctypes.util.find_library("libiio.dll")`，**只在 PATH 里查找**，找不到就
`CDLL(None)` 抛 TypeError（注意：不是 ImportError，日志里只显示
"argument of type 'NoneType' is not iterable"，很难看出是缺 DLL）。

因此凡是可能 `import iio` / `import adi` 的路径，都必须先调用
`ensure_libiio_available()`。否则真机模式会表现为"扫描不到任何设备"，
而仿真模式又一切正常，故障点被完全掩盖。

macOS 版使用虚拟环境内的 iio.framework，Windows 版使用随仓库提供的 DLL。
两者均使用 libiio 0.x ABI，不能与 1.x 的 Python 绑定混用。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 随仓库分发的 Windows 原生库目录
_VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor" / "libiio"
_DLL_NAME = "libiio.dll"

# 保持 add_dll_directory 返回的句柄存活：句柄被回收时目录会从搜索路径中移除
_dll_handles: list = []
_ready_dir: Path | None = None


def candidate_dirs() -> list[Path]:
    """按优先级列出可能的 libiio 目录。"""
    dirs: list[Path] = []
    env = os.environ.get("LIBIIO_PATH")
    if env:
        # 允许指到 dll 本身或它所在的目录
        p = Path(env)
        dirs.append(p if p.is_dir() else p.parent)
    dirs.append(_VENDOR_DIR)
    # 官方 Windows 安装包（libiio-*-setup.exe）的默认落点
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    dirs.append(Path(program_files) / "libiio" / "lib")
    dirs.append(Path(program_files) / "libiio" / "bin")
    return [d for d in dirs if d.is_dir()]


def find_libiio_dir() -> Path | None:
    """返回第一个含 libiio.dll 的目录。"""
    for d in candidate_dirs():
        if (d / _DLL_NAME).is_file():
            return d
    return None


def _prepare_macos() -> tuple[bool, str]:
    """让 pylibiio 通过 ctypes 找到项目本地或系统已安装的 Framework。"""
    from ctypes.util import find_library

    frameworks = Path(sys.prefix) / "Frameworks"
    if (frameworks / "iio.framework" / "iio").is_file():
        paths = os.environ.get("DYLD_FRAMEWORK_PATH", "").split(os.pathsep)
        if str(frameworks) not in paths:
            os.environ["DYLD_FRAMEWORK_PATH"] = os.pathsep.join([str(frameworks), *filter(None, paths)])

    library = find_library("iio")
    if not library:
        return False, "未找到 macOS 版 libiio，请运行 ./tools/install_libiio_macos.sh 后重启。仿真模式不受影响。"
    try:
        import iio
        if iio.version[0] != 0:
            return False, f"需要 libiio 0.x，当前加载的库为 {library}（{iio.version}）"
    except (ImportError, OSError, AttributeError, TypeError) as exc:
        return False, f"无法加载 macOS 版 libiio，请检查 Python 架构及依赖：{exc}"
    return True, str(Path(library).parent)


def ensure_libiio_available() -> tuple[bool, str]:
    """准备当前平台的原生库搜索路径。

    返回 (是否可用, 说明)。说明在成功时是目录路径，失败时是给人看的排查提示。
    """
    global _ready_dir
    if _ready_dir is not None:
        return True, str(_ready_dir)
    if sys.platform == "darwin":
        ok, detail = _prepare_macos()
        if ok:
            _ready_dir = Path(detail)
        return ok, detail
    if sys.platform != "win32":
        return True, ""

    d = find_libiio_dir()
    if d is None:
        hint = (
            "未找到 libiio.dll：pluto 模式需要 libiio 0.25 原生库。"
            "把它放到 vendor/libiio/，或用 LIBIIO_PATH 指向该目录。"
            "（仿真模式不受影响）"
        )
        return False, hint

    # find_library 只认 PATH，因此必须先改环境变量；
    # add_dll_directory 负责 libusb/libxml2 等依赖 DLL 的解析。
    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    try:
        _dll_handles.append(os.add_dll_directory(str(d)))
    except (AttributeError, OSError):
        pass
    _ready_dir = d
    return True, str(d)


def unavailable_reason() -> str:
    """给界面用的一句话诊断：为什么扫不到设备。"""
    ok, detail = ensure_libiio_available()
    if ok:
        return "libiio 已加载，但未枚举到 PlutoSDR（检查 USB 线/供电/驱动）"
    return detail
