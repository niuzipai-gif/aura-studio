#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SwarmUI 画布（Simple Studio）无黑框静默启动器
双击桌面快捷方式后通过 pythonw.exe 运行：
  1. 若 127.0.0.1:7888 未启动，则在完全隐藏窗口下启动 simple_studio.py（日志写入 Data/studio.log）
  2. 等待端口就绪后自动打开默认浏览器 http://127.0.0.1:7888
"""
import os
import socket
import subprocess
import sys
import time
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HOST = "127.0.0.1"
PORT = 7888
URL = f"http://{HOST}:{PORT}"
STUDIO_PY = os.path.join(BASE_DIR, "simple_studio.py")
LOG_PATH = os.path.join(BASE_DIR, "Data", "studio.log")


def port_alive(host=HOST, port=PORT, timeout=0.4):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    if not port_alive():
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["PYTHONUTF8"] = "1"
        python_exe = sys.executable
        # 若使用 pythonw.exe，直接无窗口启动；也确保加上 CREATE_NO_WINDOW 双保险
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        log_f = open(LOG_PATH, "a", encoding="utf-8", errors="ignore")
        log_f.write(f"\n=== 启动 Simple Studio ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
        log_f.flush()
        subprocess.Popen(
            [python_exe, STUDIO_PY],
            cwd=BASE_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            creationflags=flags,
            close_fds=True,
        )
        for _ in range(48):
            if port_alive():
                break
            time.sleep(0.25)
        if not port_alive():
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(
                    0,
                    f"Aura Studio 启动超时（端口 {PORT} 未响应），请查看日志：\n{LOG_PATH}",
                    "Aura Studio 启动异常",
                    0x10,
                )
            except Exception:
                pass
            return
    webbrowser.open(URL)


if __name__ == "__main__":
    main()
