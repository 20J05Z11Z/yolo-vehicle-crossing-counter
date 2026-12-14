"""Desktop entry point for the YOLO vehicle crossing counter."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from vehicle_counter import process_video


class VehicleCounterApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("YOLO 车辆越线计数系统")
        self.geometry("760x560")
        self.minsize(680, 500)
        self.configure(bg="#f4f7fa")
        self.result_queue: queue.Queue[dict[str, Any] | Exception] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.source_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(Path("demo") / "vehicle_counting_demo.mp4"))
        self.conf_var = tk.DoubleVar(value=0.25)
        self.line_var = tk.DoubleVar(value=0.62)
        self.max_frames_var = tk.IntVar(value=300)
        self.status_var = tk.StringVar(value="请选择交通视频后开始处理。")
        self._build_ui()
        self.after(200, self._poll_result)

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"), foreground="#16324f")
        style.configure("Hint.TLabel", font=("Microsoft YaHei UI", 9), foreground="#5d7285")
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

        container = ttk.Frame(self, padding=24)
        container.pack(fill="both", expand=True)
        container.columnconfigure(1, weight=1)

        ttk.Label(container, text="YOLO 车辆越线计数系统", style="Title.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w"
        )
        ttk.Label(
            container,
            text="基于 Ultralytics YOLO11 + BoT-SORT，对视频中的车辆执行检测、跟踪和越线统计。",
            style="Hint.TLabel",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 20))

        ttk.Label(container, text="输入视频").grid(row=2, column=0, sticky="w", pady=7)
        ttk.Entry(container, textvariable=self.source_var).grid(row=2, column=1, sticky="ew", padx=10, pady=7)
        ttk.Button(container, text="浏览…", command=self._choose_source).grid(row=2, column=2, pady=7)

        ttk.Label(container, text="输出视频").grid(row=3, column=0, sticky="w", pady=7)
        ttk.Entry(container, textvariable=self.output_var).grid(row=3, column=1, sticky="ew", padx=10, pady=7)
        ttk.Button(container, text="另存为…", command=self._choose_output).grid(row=3, column=2, pady=7)

        ttk.Label(container, text="置信度阈值").grid(row=4, column=0, sticky="w", pady=7)
        ttk.Scale(container, from_=0.05, to=0.9, variable=self.conf_var, orient="horizontal").grid(
            row=4, column=1, sticky="ew", padx=10
        )
        ttk.Label(container, textvariable=self.conf_var).grid(row=4, column=2, sticky="e")

        ttk.Label(container, text="计数线高度").grid(row=5, column=0, sticky="w", pady=7)
        ttk.Scale(container, from_=0.25, to=0.9, variable=self.line_var, orient="horizontal").grid(
            row=5, column=1, sticky="ew", padx=10
        )
        ttk.Label(container, textvariable=self.line_var).grid(row=5, column=2, sticky="e")

        ttk.Label(container, text="最大帧数").grid(row=6, column=0, sticky="w", pady=7)
        ttk.Spinbox(container, from_=0, to=100000, textvariable=self.max_frames_var, increment=30).grid(
            row=6, column=1, sticky="w", padx=10, pady=7
        )
        ttk.Label(container, text="0 表示处理完整视频", style="Hint.TLabel").grid(
            row=6, column=2, sticky="w", pady=7
        )

        self.run_button = ttk.Button(container, text="开始处理", style="Accent.TButton", command=self._start)
        self.run_button.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(18, 10))
        self.progress = ttk.Progressbar(container, mode="indeterminate")
        self.progress.grid(row=8, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Label(container, textvariable=self.status_var, style="Hint.TLabel").grid(
            row=9, column=0, columnspan=3, sticky="w", pady=8
        )
        self.log = tk.Text(container, height=10, wrap="word", state="disabled", bg="#0f1c2a", fg="#d7e5f0", relief="flat")
        self.log.grid(row=10, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
        container.rowconfigure(10, weight=1)

    def _choose_source(self) -> None:
        path = filedialog.askopenfilename(
            title="选择交通视频",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if path:
            self.source_var.set(path)

    def _choose_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="保存标注视频",
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4")],
            initialfile=Path(self.output_var.get()).name,
        )
        if path:
            self.output_var.set(path)

    def _append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        source = Path(self.source_var.get().strip())
        if not source.is_file():
            messagebox.showerror("输入错误", "请选择存在的视频文件。")
            return
        output = Path(self.output_var.get().strip())
        if not output.suffix:
            output = output.with_suffix(".mp4")
            self.output_var.set(str(output))
        self.run_button.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("正在加载模型并处理视频，请稍候…")
        self._append_log(f"输入：{source}")
        self._append_log(f"输出：{output}")
        self.worker = threading.Thread(target=self._run_worker, args=(source, output), daemon=True)
        self.worker.start()

    def _run_worker(self, source: Path, output: Path) -> None:
        try:
            metrics = process_video(
                source=source,
                output_path=output,
                csv_path=output.with_name("crossing_events.csv"),
                metrics_path=output.with_name("metrics.json"),
                line=(0.05, float(self.line_var.get()), 0.95, float(self.line_var.get())),
                confidence=float(self.conf_var.get()),
                max_frames=int(self.max_frames_var.get()),
                device=None,
            )
            self.result_queue.put(metrics)
        except Exception as exc:  # noqa: BLE001 - reported to the user in the dialog
            self.result_queue.put(exc)

    def _poll_result(self) -> None:
        try:
            result = self.result_queue.get_nowait()
        except queue.Empty:
            self.after(200, self._poll_result)
            return
        self.progress.stop()
        self.run_button.configure(state="normal")
        if isinstance(result, Exception):
            self.status_var.set("处理失败，请查看日志。")
            self._append_log(f"错误：{result}")
            messagebox.showerror("处理失败", str(result))
        else:
            self.status_var.set("处理完成。")
            self._append_log("处理完成。")
            self._append_log(f"处理帧数：{result['processed_frames']}")
            self._append_log(f"越线车辆：{result['crossing_events']}")
            self._append_log(f"唯一车辆轨迹：{result['unique_vehicles_seen']}")
            self._append_log(f"平均流水线帧率：{result['pipeline_fps']:.2f} FPS")
            self._append_log(f"标注视频：{result['output_video']}")
        self.after(200, self._poll_result)


def main() -> None:
    app = VehicleCounterApp()
    app.mainloop()


if __name__ == "__main__":
    main()
