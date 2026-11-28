# -*- coding: utf-8 -*-
"""
镜花水月 · 左右声道差分分离 试听工具

原理：
    L = a·x + b·y
    R = b·x + a·y        （x、y 为两个声部，a、b 未知）

    C(k) = L - k·(L+R) = (1-k)·L - k·R
        = (a - k(a+b))·x + (b - k(a+b))·y

    当 k = b/(a+b)  时  → 纯 x（y 被精确消掉）
    当 k = a/(a+b)  时  → 纯 y（x 被精确消掉）

    两个纯点互补：k 与 1-k 分别给出两个声部。
    所以只需拖动 k，用耳朵找"某个声部完全消失"的那一点即可。

依赖：numpy, scipy, soundfile, sounddevice（已装进 conda 环境 jhsy）
运行：conda activate jhsy && python div.py
"""

import os
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf

AUDIO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "镜花水月Vocal.mp3")


# --------------------------------------------------------------------------- #
# 读取音频（soundfile 优先，失败则回退到 ffmpeg 解码）
# --------------------------------------------------------------------------- #
def _load_via_ffmpeg(path):
    tmp = os.path.join(tempfile.gettempdir(), "jhsy_tmp.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", path, "-ac", "2", tmp],
            check=True,
        )
        data, sr = sf.read(tmp, always_2d=True, dtype="float64")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return data, sr


def load_audio(path):
    try:
        data, sr = sf.read(path, always_2d=True, dtype="float64")
    except Exception:
        data, sr = _load_via_ffmpeg(path)
    if data.ndim != 2 or data.shape[1] < 2:
        raise RuntimeError("该文件不是双声道，无法做左右声道差分分离。")
    return sr, data[:, 0], data[:, 1]


# --------------------------------------------------------------------------- #
# 无缝循环播放器（用 OutputStream 回调，循环片段无卡顿）
# --------------------------------------------------------------------------- #
class LoopPlayer:
    def __init__(self, sr):
        self.sr = sr
        self._stop = threading.Event()
        self._thread = None
        self.error_callback = None

    def play(self, samples, device=None, loop=True):
        self.stop()
        samples = np.ascontiguousarray(samples, dtype="float32")
        if samples.size == 0:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(samples, device, loop), daemon=True
        )
        self._thread.start()

    def _run(self, samples, device, loop):
        # 单次播放：直接播一遍，结束时自动停
        if not loop:
            try:
                sd.play(samples, self.sr, device=device)
                sd.wait()
            except Exception as exc:
                if not self._stop.is_set() and self.error_callback:
                    self.error_callback(str(exc))
            return

        # 循环播放：用 OutputStream 回调，片段首尾无缝衔接
        n = len(samples)
        pos = [0]

        def cb(outdata, frames, t, status):
            idxs = (np.arange(frames) + pos[0]) % n
            outdata[:, 0] = samples[idxs]
            pos[0] = (pos[0] + frames) % n

        try:
            with sd.OutputStream(
                samplerate=self.sr, channels=1, dtype="float32",
                callback=cb, device=device,
            ):
                while not self._stop.is_set():
                    time.sleep(0.05)
        except Exception as exc:  # 设备被占用/参数错误等
            if self.error_callback:
                self.error_callback(str(exc))

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root, sr, L, R):
        self.root = root
        self.sr = sr
        self.L = L
        self.R = R
        self.player = LoopPlayer(sr)
        self.player.error_callback = self._on_play_error

        self._build_devices()

        root.title("镜花水月 · 左右声道差分分离试听")
        root.geometry("640x420")

        pad = {"padx": 10, "pady": 4}

        # 说明
        ttk.Label(
            root,
            text="C(k) = L − k·(L+R) = (1−k)·L − k·R\n"
                 "找到“某个声部完全消失”的 k：该 k 出纯声部①，1−k 出纯声部②。",
            justify="left",
        ).pack(anchor="w", **pad)

        # 输出设备
        row = ttk.Frame(root)
        row.pack(fill="x", **pad)
        ttk.Label(row, text="输出设备").pack(side="left")
        self.dev_combo = ttk.Combobox(row, state="readonly", values=self.dev_names, width=48)
        self.dev_combo.current(self.dev_default_idx)
        self.dev_combo.pack(side="left", padx=6)

        # k 滑杆
        ttk.Label(root, text="k =").pack(anchor="w", **pad)
        self.k_var = tk.DoubleVar(value=0.5)
        self.scale = ttk.Scale(
            root, from_=0.0, to=1.0, variable=self.k_var,
            command=lambda _v: self._on_slide(),
        )
        self.scale.pack(fill="x", **pad)
        self.scale.bind("<ButtonRelease-1>", lambda _e: self._on_release())

        # k 数值 + 精细输入
        row = ttk.Frame(root)
        row.pack(fill="x", **pad)
        self.k_entry = ttk.Entry(row, width=8, justify="center")
        self.k_entry.insert(0, "0.500")
        self.k_entry.pack(side="left")
        self.k_entry.bind("<Return>", lambda _e: self._on_entry())
        self.info = ttk.Label(row, text="k=0.500 → 声部①   1−k=0.500 → 声部②")
        self.info.pack(side="left", padx=12)

        # 试听片段
        row = ttk.Frame(root)
        row.pack(fill="x", **pad)
        ttk.Label(row, text="试听起点(秒)").pack(side="left")
        self.start_var = tk.StringVar(value="0")
        ttk.Entry(row, textvariable=self.start_var, width=6).pack(side="left", padx=(4, 12))
        ttk.Label(row, text="时长(秒，0=到结尾)").pack(side="left")
        self.dur_var = tk.StringVar(value="10")
        ttk.Entry(row, textvariable=self.dur_var, width=6).pack(side="left", padx=4)

        # 选项
        row = ttk.Frame(root)
        row.pack(fill="x", **pad)
        self.loop_var = tk.BooleanVar(value=True)
        self.norm_var = tk.BooleanVar(value=True)
        self.auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="循环片段", variable=self.loop_var).pack(side="left")
        ttk.Checkbutton(row, text="响度归一化", variable=self.norm_var).pack(side="left", padx=8)
        ttk.Checkbutton(row, text="松手自动试听", variable=self.auto_var).pack(side="left")

        # 按钮
        row = ttk.Frame(root)
        row.pack(fill="x", **pad)
        ttk.Button(row, text="▶ 声部①  (1−k)L − kR", command=lambda: self.play(1)).pack(
            side="left", fill="x", expand=True, padx=3
        )
        ttk.Button(row, text="▶ 声部②  kL − (1−k)R", command=lambda: self.play(2)).pack(
            side="left", fill="x", expand=True, padx=3
        )
        ttk.Button(row, text="■ 停止", command=self.player.stop).pack(side="left", padx=3)

        # 状态
        self.status = ttk.Label(root, text="就绪", foreground="#555")
        self.status.pack(anchor="w", **pad)

        self._on_slide()

    # ---- 设备 ----
    def _build_devices(self):
        try:
            devs = sd.query_devices()
        except Exception:
            self.dev_names = ["默认输出"]
            self.dev_default_idx = 0
            return
        names, default_idx = [], 0
        default_out = sd.default.device[1] if sd.default.device else -1
        for i, d in enumerate(devs):
            if d.get("max_output_channels", 0) > 0:
                names.append(f"[{i}] {d['name']}")
                if i == default_out:
                    default_idx = len(names) - 1
        if not names:
            names = ["默认输出"]
        self.dev_names = names
        self.dev_default_idx = default_idx

    def _current_device(self):
        try:
            name = self.dev_combo.get()
            return int(name.split("]")[0].lstrip("["))
        except Exception:
            return None

    # ---- k ----
    def _current_k(self):
        return float(self.k_var.get())

    def _on_slide(self):
        k = self._current_k()
        self.info.config(text=f"k={k:.3f} → 声部①    1−k={1-k:.3f} → 声部②")
        self.k_entry.delete(0, tk.END)
        self.k_entry.insert(0, f"{k:.3f}")

    def _on_entry(self):
        try:
            v = float(self.k_entry.get())
            if not (0.0 <= v <= 1.0):
                raise ValueError
            self.k_var.set(v)
        except ValueError:
            pass
        self._on_slide()

    def _on_release(self):
        if self.auto_var.get():
            self.play(1)

    # ---- 混音 ----
    def _mix(self, k):
        return (1.0 - k) * self.L - k * self.R

    def _get_segment(self, k):
        C = self._mix(k)
        try:
            start = max(0.0, float(self.start_var.get()))
        except ValueError:
            start = 0.0
        try:
            dur = float(self.dur_var.get())
        except ValueError:
            dur = 0.0
        n = len(C)
        i0 = int(start * self.sr)
        i0 = max(0, min(i0, n - 1))
        if dur <= 0:
            seg = C[i0:]
        else:
            i1 = int((start + dur) * self.sr)
            i1 = max(i0 + 1, min(i1, n))
            seg = C[i0:i1]
        if self.norm_var.get():
            peak = np.max(np.abs(seg))
            if peak > 1e-9:
                seg = seg * (0.95 / peak)
        return seg

    def play(self, which):
        k = self._current_k()
        if which == 1:
            seg = self._get_segment(k)
            tag = f"声部① k={k:.3f}"
        else:
            seg = self._get_segment(1.0 - k)
            tag = f"声部② 1−k={1-k:.3f}"
        self.player.play(seg, device=self._current_device(), loop=self.loop_var.get())
        self.status.config(text=f"播放中：{tag}", foreground="#555")

    def _on_play_error(self, msg):
        self.status.config(text=f"播放出错：{msg}", foreground="#b00")


# --------------------------------------------------------------------------- #
def main():
    root = tk.Tk()
    if not os.path.exists(AUDIO_PATH):
        messagebox.showerror("缺少文件", f"找不到音频：\n{AUDIO_PATH}")
        return
    try:
        sr, L, R = load_audio(AUDIO_PATH)
    except Exception as exc:
        messagebox.showerror("读取失败", str(exc))
        return
    App(root, sr, L, R)
    root.mainloop()


if __name__ == "__main__":
    main()
    
# 前两段k=0.37
# 末段根本分辨不出来
