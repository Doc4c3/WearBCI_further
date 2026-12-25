# WearBCI 公开样例复现与运动自适应门控拓展

本仓库是课程期末项目“WearBCI 公开样例复现与运动自适应拓展”的代码、数据与实验结果归档，供小组成员复现实验、核对结果和独立撰写报告使用。

本仓库聚焦原论文的**跨模态 EEG 增强案例研究（Case Study 1）**，不包含论文完整 36 名受试者、8 通道、多阶段数据，也不包含六类基准模型的全表复现和导航视频行为理解案例。

## 1. 项目内容

- **复现**：公开 `Channel8` 单通道慢、中、快三组步行样例（2 / 3 / 4 km/h）。
- **关键诊断**：定位并修正本机 pandas `datetime64[us]` 时间戳被再次除以 `1e9` 导致的 IMU 时间尺度压缩问题。
- **核心对照**：逐窗口 Ridge/Adam vs 严格训练—评估隔离的全局 Ridge/Adam。
- **复现机制分析**：
  - 后处理八组合消融（Clipping / Median / Savitzky–Golay）；
  - 截断阈值来源（训练阈值 vs 评估自适应阈值）；
  - 滞后边界（`np.roll` 环绕 vs 零填充）。
- **算法改进拓展**：训练段校准的运动自适应门控（model gate / output gate，soft / hard）。
- **独立验证**：所有最终指标均从保存信号重新计算校验。

## 2. 重要边界

1. 只使用公开 `Channel8` 单通道三速度步行样例，不能声称完成全数据集复现。
2. `baseline_quiet.csv` 仅称为 quiet reference，其闭眼静息状态未独立核实。
3. 本地 D_PSD、D_alpha 为明确公式的代理指标，不能与论文表 2 或案例研究的绝对数值直接比较。
4. 单通道无法完成多通道 ICA / ICLabel，因此未复现 Brain IC Ratio。
5. 逐窗口方法在评估窗口上重新拟合，属于转导式重建；严格全局方法只在前 70% 完整训练窗口上拟合。
6. 运动门控展示的是“保真—增强权衡”，并非所有指标都优于原方法。

## 3. 仓库结构

```text
.
├── README.md
├── 实验指引.md                         # 脱敏实验指引：运行顺序、指标、结果与写作注意事项
└── eeg_signal_enhancement/
    ├── config.py                       # 采样率、窗口、滞后、Ridge/Adam、后处理参数
    ├── requirements.txt
    ├── main.py                         # 官方公开流程（逐窗口 Ridge+Adam）
    ├── run_official_remaining.py       # 运行剩余两个官方样例
    ├── no_leak_ridge.py                # 首轮严格全局 Ridge 对照（旧版加载器，保留作过程记录）
    ├── core/
    │   ├── data_loader.py              # 官方加载器（integer datetime / 1e9）
    │   ├── data_loader_seconds.py      # 修正时间戳单位的加载器
    │   ├── model.py                    # 滞后特征、逐窗口 Ridge+Adam、Hann OLA
    │   ├── losses.py                   # Temporal / Frequency loss
    │   └── evaluate.py                 # 后处理与指标
    ├── diagnose_imu_alignment.py       # IMU 时间戳单位诊断
    ├── paper_proxy_metrics.py          # D_PSD / D_alpha / EMG 本地代理指标
    ├── ablation_postprocess.py         # 逐窗口/全局 × Ridge/Adam 核心对照
    ├── postprocess_components.py       # 后处理 2^3 八组合
    ├── clipping_threshold_source.py    # 训练/评估阈值来源对照
    ├── lag_boundary_ablation.py        # np.roll vs 零填充滞后边界
    ├── motion_gating.py                # 训练段校准运动自适应门控
    ├── validate_*.py                   # 各实验独立复算与一致性验证
    ├── data/
    │   ├── eeg/                        # 公开 Channel8 样例与 quiet / static 参考
    │   └── imu/                        # head / left_wrist / right_wrist / left_ankle / right_ankle
    └── results/                        # 最终修正版结果（见第 6 节）
```

## 4. 环境安装

建议 Python 3.12，在 `eeg_signal_enhancement/` 目录下安装依赖：

```bash
cd eeg_signal_enhancement
pip install -r requirements.txt
```

`requirements.txt` 包含 `numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`、`torch`。

## 5. 快速开始（修正时间对齐后的最终流程）

所有最终结果都需要设置环境变量 `WEARBCI_ROBUST_SECONDS=1`，让脚本使用 `core/data_loader_seconds.py` 的稳健时间戳转换。若不设置，脚本会走官方转换路径，在当前 pandas 版本下可能复现 IMU 时间尺度压缩问题，并输出到旧版结果目录。

### Linux / macOS / Git Bash

```bash
cd eeg_signal_enhancement

# 1. 时间对齐诊断
python diagnose_imu_alignment.py

# 2. 核心对照（逐窗口/全局 × Ridge/Adam）
WEARBCI_ROBUST_SECONDS=1 python ablation_postprocess.py
WEARBCI_ROBUST_SECONDS=1 python validate_ablation.py

# 3. 后处理八组合
WEARBCI_ROBUST_SECONDS=1 python postprocess_components.py
WEARBCI_ROBUST_SECONDS=1 python validate_postprocess_components.py

# 4. 截断阈值来源
WEARBCI_ROBUST_SECONDS=1 python clipping_threshold_source.py
WEARBCI_ROBUST_SECONDS=1 python validate_clipping_threshold_source.py

# 5. 滞后边界
WEARBCI_ROBUST_SECONDS=1 python lag_boundary_ablation.py
WEARBCI_ROBUST_SECONDS=1 python validate_lag_boundary.py

# 6. 运动自适应门控（依赖 lag_boundary_corrected 的保存信号）
python motion_gating.py
python validate_motion_gating.py
```

### Windows PowerShell

```powershell
cd eeg_signal_enhancement
$env:WEARBCI_ROBUST_SECONDS = "1"

python diagnose_imu_alignment.py
python ablation_postprocess.py
python validate_ablation.py
python postprocess_components.py
python validate_postprocess_components.py
python clipping_threshold_source.py
python validate_clipping_threshold_source.py
python lag_boundary_ablation.py
python validate_lag_boundary.py

Remove-Item Env:WEARBCI_ROBUST_SECONDS

python motion_gating.py
python validate_motion_gating.py
```

说明：

- `motion_gating.py` 固定读取 `results/lag_boundary_corrected/`，因此必须先完成滞后边界实验。
- 重跑脚本会覆盖 `results/` 中对应目录；如只想核对已有结果，请不要运行主实验脚本，直接运行 `validate_*.py` 或查看 CSV。
- `main.py`、`run_official_remaining.py`、`no_leak_ridge.py`、`validate_no_leak.py` 保留用于记录首轮官方流程与诊断过程，不属于修正后的最终结果流程。

## 6. 结果目录

```text
eeg_signal_enhancement/results/
├── imu_time_alignment_diagnostic/     # 时间戳单位诊断（15 个任务×部位）
├── corrected_alignment_ablation/      # 核心对照：30 行指标、保存信号、模型、图
├── corrected_postprocess_components/  # 后处理八组合：120 行指标、主效应、顺序效应
├── corrected_clipping_threshold_source/ # 阈值来源：90 行指标、阈值、乐观偏差比较
├── lag_boundary_corrected/            # 滞后边界：30 行指标、差值统计、图
└── motion_gating_corrected/           # 运动门控：27 行指标、门控统计、图
```

每个目录通常包含 `metrics.csv`、`run_metadata.json`、`run.log`、保存信号 CSV/NPZ 与 PNG 图。具体指标含义、运行顺序和主要结果见 [`实验指引.md`](实验指引.md)。

## 7. 数据与代码来源

- 原论文：Liu H, Jiang H, Hong L, Ouyang X. *WearBCI Dataset: Understanding and Benchmarking Real-World Wearable Brain-Computer Interfaces Signals*. SenSys '26, 2026. DOI: 10.1145/3774906.3802782.
- 原仓库：<https://github.com/HKUST-MINSys-Lab/WearBCI-Dataset>
- 本仓库中的公开样例数据来自原仓库；新增的复现脚本、机制分析脚本、运动门控脚本与结果由本组在课程作业中完成。

## 8. 使用说明

本仓库用于课程项目的复现与核对。小组成员应基于代码、数据和本指引独立完成各自报告，不得相互抄袭或直接复制他人报告。
