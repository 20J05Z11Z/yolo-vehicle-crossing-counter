GitHub: <https://github.com/20J05Z11Z/yolo-vehicle-crossing-counter>

# YOLO 车辆越线计数系统

本项目以 [Ultralytics](https://github.com/ultralytics/ultralytics) 开源目标检测与多目标跟踪框架为基础，扩展实现了一个可直接运行的车辆越线计数应用。系统读取交通视频，对 `car`、`motorcycle`、`bus`、`truck` 四类车辆执行检测与跟踪，统计车辆轨迹穿过自定义虚拟计数线的次数，并输出带标注的视频、事件明细 CSV 和运行指标 JSON。

> 课程作业说明：上游项目为 Ultralytics，本项目的主要扩展是车辆类别过滤、虚拟计数线、轨迹穿越判定、方向统计、桌面操作界面和结构化结果导出。上游项目地址：<https://github.com/ultralytics/ultralytics>。

## 功能

- 使用 YOLO11n 预训练模型检测车辆；
- 使用 BoT-SORT 跟踪器维持车辆 ID；
- 支持自定义虚拟计数线的位置与方向；
- 统计总越线次数、车型次数和方向；
- 输出标注视频、越线事件 CSV、指标 JSON；
- 提供 Tkinter 桌面应用，可选择视频、设置置信度和计数线高度；
- 支持命令行批处理和最大帧数限制，便于实验复现。

## 效果预览

![车辆越线计数效果](assets/demo_preview.jpg)

## 环境

本项目在以下环境中完成验证：

| 项目 | 版本 |
|---|---|
| 操作系统 | Windows |
| Python | 3.14.7 |
| Ultralytics | 8.4.237 |
| PyTorch | 2.15.0+cpu |
| OpenCV | 5.1.0 |
| GPU | NVIDIA RTX 4060 Laptop 8 GB（本实验使用 CPU 推理） |

其他 Python 3.10+ 环境通常也可以运行；不同版本的依赖解析结果可能不同，建议使用独立虚拟环境。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

首次运行会从 Ultralytics 官方资源下载约 5.4 MB 的 `yolo11n.pt` 权重。若目标机器无法联网，请提前将权重文件放到项目根目录，并通过 `--model` 指定。

## 运行

### 桌面界面

```powershell
python app.py
```

打开窗口后选择交通视频，设置置信度、计数线高度和最大帧数，点击“开始处理”。默认输出到 `demo/vehicle_counting_demo.mp4`。

### 命令行

```powershell
python vehicle_counter.py `
  --source "path\to\traffic.mp4" `
  --output "demo\vehicle_counting_demo.mp4" `
  --csv "demo\crossing_events.csv" `
  --metrics "demo\metrics.json" `
  --max-frames 300 `
  --line-y1 0.62 `
  --line-y2 0.62
```

参数说明：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--source` | 必填 | 视频或图片路径 |
| `--model` | `yolo11n.pt` | Ultralytics 权重 |
| `--output` | `demo/vehicle_counting_demo.mp4` | 标注视频 |
| `--csv` | `demo/crossing_events.csv` | 越线事件明细 |
| `--metrics` | `demo/metrics.json` | 实验指标 |
| `--line-x1` / `--line-y1` | `0.05` / `0.62` | 计数线起点，归一化坐标 |
| `--line-x2` / `--line-y2` | `0.95` / `0.62` | 计数线终点，归一化坐标 |
| `--conf` | `0.25` | 检测置信度阈值 |
| `--iou` | `0.5` | NMS IoU 阈值 |
| `--imgsz` | `640` | 推理尺寸 |
| `--tracker` | `botsort.yaml` | 跟踪器配置 |
| `--device` | 自动 | `cpu`、`0` 或 `cuda:0` |
| `--max-frames` | `0` | 最大处理帧数，0 表示完整视频 |
| `--show` | 关闭 | 显示实时窗口 |

## 项目结构

```text
.
├─ app.py                  # Tkinter 桌面应用
├─ vehicle_counter.py      # 检测、跟踪、越线判定与结果导出
├─ requirements.txt        # 运行依赖
├─ README.md               # 项目说明
├─ assets/
│  └─ demo_preview.jpg     # 运行效果截图
├─ demo/
│  ├─ vehicle_counting_demo.mp4
│  ├─ crossing_events.csv
│  └─ metrics.json
└─ report/
   └─ 实验报告.pdf
```

## 判定方法

1. 每隔一帧调用 Ultralytics `model.track()`，得到车辆检测框、类别、置信度和轨迹 ID；
2. 计算检测框中心点作为车辆位置；
3. 将相邻两帧的中心点连成线段，与虚拟计数线做有限线段相交测试；
4. 相交时按照运动方向的纵坐标变化标记 `up` 或 `down`，写入事件表并累加车型计数；
5. 同一轨迹设置短时间冷却，避免车辆在计数线附近抖动导致重复计数；
6. 将标注画面写入视频，并将统计结果保存为 CSV 与 JSON。

## 实验结果

正式演示使用 1920×1080、30 FPS 的公开交通视频，裁取 300 帧（10 秒）进行验证：

| 指标 | 结果 |
|---|---|
| 唯一车辆轨迹 | 63 |
| 越线事件 | 9 次（全部为 car，方向 down） |
| 平均每帧检测数 | 16.82 |
| 平均单帧推理耗时 | 38.50 ms |
| 流水线帧率 | 10.28 FPS（CPU） |

9 个事件均已抽帧复核，完整明细见 `demo/crossing_events.csv`，运行指标见 `demo/metrics.json`，实验报告见 `report/计算机视觉实验报告.pdf`。

## 局限与改进

- 预训练模型在远距离小目标上的置信度较低；
- 车辆被遮挡时间较长时，跟踪 ID 可能切换；
- 默认计数线适用于车辆纵向通过的画面，复杂交叉路口需要调整线段或改用区域计数；
- 本实验使用 CPU 推理，实时性有限；部署到 GPU 后可提高吞吐量。

## 上游项目与许可证

- 上游项目：Ultralytics YOLO，<https://github.com/ultralytics/ultralytics>
- Ultralytics 采用 AGPL-3.0 许可证；分发或部署时应遵循上游许可证要求。
- 本项目代码为课程项目扩展实现，保留上游引用和依赖声明。

