[English](README.md) | **简体中文**

# PolicyKF

Python >= 3.10 · 论文在审（IEEE TNNLS） · [在线交互演示](https://yangtaihong59.github.io/policykf/) · [MIT 许可证](LICENSE)

用一个小型 GRU 策略根据新息证据控制保持原样的解析卡尔曼滤波器：一套参数、每步计算量固定，可以在单片机上运行。

| 关键数字 | 数值 | 来源 |
|---|---|---|
| `W16-L2` 参数量 | **5,146** | 发布的 checkpoint；论文方法一节 |
| `W16-L2` 在 STM32H743 上每步耗时（480 MHz，设计精度） | **108 µs** | [`docs/hardware.md`](docs/hardware.md) |
| `W16-L2` 供 C 推理库使用的 FP32 权重文件（`.pkfnet`） | **20,904 B（20.4 KiB）** | `python c/tools/export_weights.py`（320 B 文件头 + 5,146 × 4 B） |
| B1–B8 中 PolicyKF 优于逐场景调参 VB 滤波器的场景数 | **6 / 8**（`W64-L2`），**3 / 8**（`W16-L2`） | [`docs/results.md`](docs/results.md) 中的 B1–B8 表 |
| B1–B8 中 PolicyKF 优于 54 种基线配置中位数的场景数 | **8 / 8**（三种规模均是） | [`docs/results.md`](docs/results.md) 中的 B1–B8 表 |

<p align="center">
  <a href="docs/figures/pareto.svg"><img src="docs/figures/pareto.png" alt="B1-B8 精度与每步计算量" width="720"></a>
</p>

*纵轴为 B1–B8 平均位置 ARMSE，横轴为每步乘加次数（MAC），均为对数坐标。横条表示一类方法的 MAC 区间，不是单个滤波器；VB 指各场景随论文发布的滤波器，灰色虚线为 54 种基线配置逐场景最优值与中位数的 B1–B8 平均。GPB2 在 B6–B8 上的参照不匹配；R-prior（缺 B6–B8）与学习式对照（仓库内没有 B1–B8 数据）未画出。重新生成：`python tools/figures/pareto.py`。*

## 安装

需要 Python `>= 3.10`。所有命令均在**仓库根目录**执行：

```bash
python -m venv .venv && . .venv/bin/activate
# 可按需先安装对应平台的 PyTorch（如纯 CPU 或匹配本机驱动的 CUDA 版本，例如 cu128）：
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[bench,dev]"
```

只执行 `pip install .` 时安装方法包 `policykf`（训练与推理，依赖 PyTorch、NumPy、SciPy、PyYAML）。`[bench]` 补充仅 `policykf_bench` 需要的依赖：`optuna` 与 `matplotlib`（调参、Lorenz-96 对比与绘图）、`numba`（贝叶斯参考核函数）、`threadpoolctl`（统计）。`[plot]` 只补充 `matplotlib`，用于画训练曲线（`policykf plot-train`）。`[dev]` 补充 `pytest`、`pytest-xdist` 与 `ruff`。

## 快速上手

训练使用 `policykf train`（或 `python -m policykf train`）；评测、统计、报告、调参、数据池、数据生成、基线与固定池微调使用 `policykf-bench <cmd>`（或 `python -m policykf_bench <cmd>`）。均在仓库根目录执行，并支持零写入的 `--dry-run`：

```bash
# 1. 检查主训练配方（不写文件）
python -m policykf train \
  --recipe configs/recipes/push03.yaml \
  --seed 2026311101 \
  --out outputs/train-demo \
  --override net.hidden=32 \
  --dry-run

# 2. 短程训练（8 epoch / 256 步）；去掉 --max-updates 即为论文完整 6400 步训练
#    （CUDA 上建议加 --override compile=fused-kf，该选项仅支持 CUDA；多卡用 CUDA_VISIBLE_DEVICES=<id>；RTX 4090 上 W32 约 51 min）
python -m policykf train \
  --recipe configs/recipes/push03.yaml \
  --seed 2026311101 \
  --out outputs/train-demo \
  --override net.hidden=32 \
  --max-updates 256

# 3. 评测、统计与汇总报告（需先通过 fetch_assets 与 pools 准备 $POLICYKF_ASSETS；
#    评测自训权重可直接传 --extra-ckpt NAME=PATH --only-extra-ckpts）
python -m policykf_bench eval   --exp configs/experiments/paper/demo-lamcap.yaml --dry-run
python -m policykf_bench eval   --exp configs/experiments/paper/demo-lamcap.yaml
python -m policykf_bench stats  --exp configs/experiments/paper/demo-lamcap.yaml
python -m policykf_bench report --exp configs/experiments/paper/demo-lamcap.yaml
```

**查看训练过程。** 训练时每个 epoch 在终端打印一行，例如 `epoch 5/200 | train 9686 | val 9667 | val pos RMSE 15.2 m | 15.1 s/epoch | ETA 49 min`（依次为训练损失、验证损失、各验证族位置 RMSE 中位数的平均、每 epoch 耗时与预计剩余时间）；逐 epoch 的完整记录（各损失项、梯度范数、分族验证 RMSE 与 ANEES）写入 `OUT/train_log.jsonl`。用 `python -m policykf plot-train OUT [OUT2 ...] [--ref-ckpt CKPT] [--out PNG]` 画损失与验证 RMSE 曲线（需 `pip install "policykf[plot]"`）；字段说明与示例图见 [`docs/reproduce.md`](docs/reproduce.md#monitoring-training-terminal-output-train_logjsonl-and-curves)。

最简 Python 推理调用（详见 [`docs/architecture.md`](docs/architecture.md)）：

```python
from policykf.core import RunConfig, load_checkpoint, run

net, payload = load_checkpoint(ckpt_path)
net.eval()
out = run(net, model, z, x0_hat, RunConfig(influence_cap=100.0))  # out.x [B, T, 4], out.P, out.lam, ...
```

构建可移植 C99 库与静态归档（详见 [`c/README.md`](c/README.md)）：

```bash
make -C c       # 共享 ctypes 库（fp64/fp32/mixed/o3n/macs）与计时程序
make -C c lib   # 静态库 c/build/fp64/libpolicykf.a 与 c/build/fp32/libpolicykf.a
```

## 概述

论文 *"PolicyKF: Learning to Control a Kalman Filter"* 的配套研究代码。**PolicyKF**（策略控制的卡尔曼滤波器）使用小型循环神经网络，从无量纲新息证据出发输出有界控制动作，实时调节量测与过程噪声协方差并补偿量测偏置，从而控制保持原样的解析卡尔曼滤波器；网络通过穿过滤波器的有监督、摊销反向传播训练，不使用强化学习。

<p align="center">
  <img src="docs/assets/policykf-concept.png" alt="PolicyKF 概念示意图" width="760">
</p>

*PolicyKF 将鲁棒滤波表述为闭环控制：无量纲新息统计量作为传感器，小型 GRU 策略输出有界动作（`λ`、`α`、`b`、`s`、`γ`）控制不变的解析卡尔曼滤波器，滤波误差动力学作为被控对象。*

## 在线交互演示

无需后端部署，直接在浏览器中以 Float64 实时体验 PolicyKF：
**[https://yangtaihong59.github.io/policykf/](https://yangtaihong59.github.io/policykf/)**

也可以在仓库根目录本地启动 [`web/`](web/) 静态站点：

```bash
python -m http.server -d web 8000
```

## 核心亮点

- **解析 KF/EKF 不变 + 有界控制动作**：小型 GRU 策略在不变的解析 KF/EKF 上输出有界动作（`λ`、`α >= 1`、`b`、`s`、`γ`）（[`src/policykf/core/step.py`](src/policykf/core/step.py)），零初始化时与名义滤波器逐位一致，并提供可选推理期影响护栏（[`docs/influence-guard.md`](docs/influence-guard.md)）。
- **单一参数集覆盖 15 个训练噪声族**：有监督摊销训练配方（[`configs/recipes/push03.yaml`](configs/recipes/push03.yaml)）覆盖 15 个噪声族（`F1`–`F14`、`F10m`），在 8 个公开基准（`B1`–`B8`）、族外（`OOF-A`）及时间相关池上统一评测。
- **非线性与高维扩展**：同一策略框架嵌入 EKF，支持 7 维协同转弯雷达跟踪（[`configs/recipes/push03-ct7.yaml`](configs/recipes/push03-ct7.yaml)）和 40 维 Lorenz-96 同化（[`src/policykf_bench/l96/`](src/policykf_bench/l96/)）。
- **从 PC 到微控制器的固定单步开销**：设计精度下（FP32 网络、FP64 递推），`W16-L2` / `W32-L2` / `W64-L2` 在 Threadripper 7970X（C99 `gcc -O2` 单线程，[`c/`](c/)）上为 **3.95 / 8.77 / 23.91 µs/步**，在 STM32H743（480 MHz，Cortex-M7）上为 **108 / 195 / 553 µs/步**，在 STM32F411（100 MHz，Cortex-M4F，全 FP32，[`firmware/`](firmware/)）上为 **650 / 1,289 / 3,615 µs/步**。
- **纯 Python 数据生成器与配套文档**：仅需 NumPy 与 SciPy 即可本地复现 B1–B8 与 15 族数据池（[`docs/datagen.md`](docs/datagen.md)），并附对齐的传统/VB/贝叶斯/学习型基线与 [扩展结果 PDF](docs/paper/extended_results.pdf)。

## 目录结构

| 路径 | 说明 |
|---|---|
| [`src/policykf/`](src/policykf/) | 方法包：策略滤波器（`core`）、训练（`train`，15 族训练数据在 `datagen`）、GPU 加速（`accel`）；只依赖 PyTorch、NumPy、SciPy、PyYAML |
| [`src/policykf_bench/`](src/policykf_bench/) | 基于 `policykf` 的评测包：B1–B8 生成器与数据池（`datagen`）、基线、评测/统计/报告、调参、固定池微调（`finetune`）、Lorenz-96（`l96`） |
| [`configs/`](configs/) | 模型/数据池/基线注册表、训练配方、论文与调参实验配置（[`configs/README.md`](configs/README.md)） |
| [`tools/`](tools/) | Release 资产下载脚本（`fetch_assets.py`、`release-assets.json`）、确认池核对工具（`confirm_check.py`）、15 族表复算脚本（`prior15_table.py`）；族外/时间相关池脚本（`pools/`）、贝叶斯参考辅助（`bayes_ref/`）与参数迁移（`tuning/`） |
| [`tests/`](tests/) | 统一 pytest 套件（`unit`、`parity`、`regression`、`matlab_compare`、`datagen`、`gpu`、`fixtures`） |
| [`c/`](c/) | 可移植独立 C99 库、`.pkfnet` 权重导出工具、ctypes 一致性测试与 PC 计时套件（[`c/README.md`](c/README.md)） |
| [`firmware/`](firmware/) | STM32H743 与 STM32F411 裸机固件、QEMU 校验、主机测试与上板采集包（[`firmware/README.md`](firmware/README.md)） |
| [`web/`](web/) | 浏览器端静态 Float64 交互演示（GitHub Pages 源目录）与 Node.js golden 校验 |
| [`docs/`](docs/) | 架构、影响护栏、调参、数据与资产、论文复现指南、完整结果表、硬件计时与扩展结果 PDF |

## 发布资产与数据池生成

训练好的权重、归档结果及完整池摘要清单（`pools.manifest.json`）通过 6 个 GitHub Release `.tar.zst` 分卷发布（单卷均小于 2 GiB，其中 15 族 `prior54` 基线归档拆至 `vol05`/`vol06`，随 `--groups results` 或 `prior54` 一并拉取），索引见 [`tools/release-assets.json`](tools/release-assets.json)；数据池本身不随 Release 分发，而是由本仓纯 Python 代码（仅依赖 `NumPy` 与 `SciPy`）在本地生成。环境变量（`POLICYKF_ASSETS`、`POLICYKF_DATA`、`POLICYKF_REPO`）与命名约定（`B1`–`B8` 及推偏池 `P0`–`P2`）详见 [`docs/data.md`](docs/data.md) 与 [`docs/datagen.md`](docs/datagen.md)。

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets

# 下载权重、归档结果与 pools.manifest.json
python tools/fetch_assets.py --list
python tools/fetch_assets.py --dest "$POLICYKF_ASSETS" --groups models results manifests

# 本地生成全部数据池并按清单校验（优先整文件 SHA-256，若不同 CPU 的舍入差异改变了压缩包哈希，自动改为逐数组内容校验）
python -m policykf_bench pools --kind all   --out "$POLICYKF_ASSETS" --check
python -m policykf_bench pools --kind bench --out "$POLICYKF_ASSETS" --check
python -m policykf_bench datagen --bench B5 --split confirm --check
```

## 测试

以下测试均在仓库根目录执行：

```bash
pip install -e ".[bench,dev]"

# 全量测试（含 CUDA 用例；无 GPU、缺 Octave 或外部资产时自动跳过对应项）
pytest -q
# 仅运行 CPU 子集
pytest -m "not cuda" -q

# 代码风格检查
ruff check .

# C99 库构建与 Python ctypes 一致性测试（无外部数据时自动使用合成轨迹验证）
make -C c test

# 静态网页演示 golden 数值校验与场景统计核对（需 Node.js 18+）
node web/tests/check_golden.mjs
node web/tests/check_scenario_stats.mjs
```

## 论文复现

按论文各节对应的完整命令、配置与资产分组见 [`docs/reproduce.md`](docs/reproduce.md)（包含训练、五种子 `paper-seeds5.yaml` 评测、本地纯 Python 基线重算、使用 [`tools/confirm_check.py`](tools/confirm_check.py) 复算 B1–B8 确认池 24 个主表数字、7 维雷达、40 维 Lorenz-96 及 [`docs/tuning.md`](docs/tuning.md) 基线调参）。

## 纯 Python 基线复现、数值对齐与原作者代码出处

论文中报告的传统/变分贝叶斯（VB）基线数字由**原作者 MATLAB 代码在 GNU Octave（10.3.0）下**计算，模型基方法（`NUV-OIKF` 与 `MCKF`）由我们的 **C99 参考库**计算；这些预计算参考结果仍照常随 GitHub Release 资产发布（`--groups results`）。

同时，本仓库提供了覆盖 [`configs/pool54.yaml`](configs/pool54.yaml) 全部 54 套冻结基线配置（共 26 个算法键）的**独立、对齐的纯 Python（向量化 NumPy/FP64）复现实现**，并内置贝叶斯参考（`GPB1`/`GPB2`/`R-prior`/`R-gen`）、学习型基线与非线性基线。配合 `python -m policykf_bench pools` / `datagen`，无需 MATLAB、Octave 或外部 C 共享库即可从零生成全部数据池与基线结果。

### 从零运行纯 Python 基线（`policykf-bench baselines`）

CLI 提供三档预设（`--profile`），将快速验真与占总算力约 75% 的昂贵贝叶斯理论界（`R-prior`、`R-gen`）解耦：

```bash
# 1. quick（约 1 核时；8 核约 5–10 分钟；实测 24 核运行 B1/B2 + 15 族 54 配置共 818 项仅 38.3 s）
#    每池取确定性前 n=64 条轨迹；含经典/VB/模型基 + GPB1（跳过 R-gen/R-prior 与 bench54）
python -m policykf_bench baselines --suite bench prior54 --profile quick --workers 16

# 2. paper-core（默认；约 25 核时；32 核约 45–60 分钟 / 8 核约 3 小时）
#    全量轨迹（B1–B8 n=1000，15 族 n=1024，temporal/OOF-A n=256）；全部经典/VB/模型基 + GPB1
#    实测：prior54（54×15×1024）= 3.85 核时（30 核 8.6 分钟，较 Octave 96.8 核时快 25.1×）；
#          bench54 confirm（54×B1–B8）= 4.26 核时（30 核 10.1 分钟）
python -m policykf_bench baselines --suite all --profile paper-core --workers 16

# 3. paper-full（约 125 核时；32 核约 4–4.5 小时 / 8 核约 15–17 小时）
#    在 paper-core 基础上追加昂贵贝叶斯参考 R-gen（B1–B8）、R-prior（B1–B5）及 bench54
python -m policykf_bench baselines --suite all --profile paper-full --workers 16

# 按实验 YAML 定向计算所需的 compare.baselines 键
python -m policykf_bench baselines --exp configs/experiments/paper/paper-seeds5.yaml --profile paper-core --workers 16
```

`eval`、`stats`、`report` 与 `tools/prior15_table.py` 均支持 `--baselines-dir DIR` 和 `--baseline-source {auto,local,release}`（默认 `auto` 优先读取经 SHA-256 校验的本地 `.npz`，缺失时回退至 Release 资产；若需对齐早期开发池 `VB_tuned` `.npy` 存档而非论文主表 `:new` 配置，可加 `--vb-tuned-variant legacy`）。

### 与 Octave / C 参考结果的数值对齐程度

全部 **26 / 26** 个 `pool54` 算法均在 CI 中对照静态 GNU Octave / C 参考夹具验收（[`tests/matlab_compare/`](tests/matlab_compare/)）：

- **逐位一致（`KF-nominal`）**：与 Octave 逐位完全相同（`max_rel_err2 = 0.00e+00`）。
- **严格容差一致（`rtol=1e-6, atol=1e-9`）**：全部收缩型 VB 与模型基滤波器均通过静态夹具整轨检验。在全量 15 族池（`54 × 15 × 1,024 = 810` 单元格，3.318 亿轨步）中，全部 765 个 Tier 1/2 单元格有 **763 / 765（99.74%）** 两位小数 ARMSE 与 Octave/C 完全一致、**764 / 765（99.87%）** 发散计数零差异（`Δ = 0`）。在 `15-fam. tuned`（`10 × 15 × 1,024`）中，9 个非 ASTF 算法 **135 / 135** 单元格两位小数与发散数全一致（`armse_rel <= 2.11e-10`），表列 **15 / 15** 全一致；`OOF-A`（24 池）**24 / 24** 两位小数全一致。
- **未对称化 / 舍入放大型滤波器**：原 MATLAB 公式中 `ASTF@YH10`（`new_stkf`）与 `SWVAKF`（`new_aprivbkf`）未对协方差更新做对称化，在长时域（`T = 200..5000`）上 1-ULP 的 BLAS/LAPACK 舍入差可能被放大并改变个别崩溃时机；`RSTKF_fixed@YH09:new` 与 `SSMKF-S@YH22:new` 在少数重尾轨迹上亦存在 1-ULP 混沌敏感（已通过在 GNU Octave 6.4.0 与 10.3.0 上运行同一份 `.m` 文件产生同量级甚至更大偏离予以证实）。教师强制（teacher-forced）单步检验（`rtol=1e-6, atol=1e-9`）已验证零移植误差。
- **有意的数值稳健性改进**：
  1. `mixture_STKF@YH12`（[`student_t_vb.py`](src/policykf_bench/baselines/student_t_vb.py)）对 12 个过程噪声分量权重采用 `slogdet` 与平移 log-sum-exp（`softmax`），避免超大 `pik >= 50` 时的 `exp(>709.78)` 上溢；在全部论文配置（`pik ∈ {0.18, 5.0, 11.67}`）下 30/30 单元格与 Octave 一致（`max_rel_err2 <= 5.80e-8`、`armse_rel <= 4.03e-14`，发散数 0 差异）。
  2. `YH07` 6 个 GSM 滤波器（[`gsm.py`](src/policykf_bench/baselines/gsm.py)）采用数学等价的有理化求根分支，避免大自由度极限（`w, v -> 1e12`）下的灾难性有效数字抵消，180/180 单元格全部通过 Tier 2（`max_rel_err2 <= 1.07e-9`、`armse_rel <= 3.45e-15`）。
  3. 批处理 LAPACK 求解（`np.linalg.solve` / Cholesky）替代显式 `inv` 与手写 LU（带来 1–2 ULP 舍入顺序差异）。
  4. 非法超参显式抛出 `ValueError`，`NUV-OIKF` / `MCKF` 按轨迹 `NaN` 隔离失败（与 C 参考实现失败掩码 100% 一致）。

在 **B1–B8 主表（56 格）、15 族表（90 格 + 最低单基线总发散数 `177`）、时间相关表（40 格）与 `OOF-A`（48 格）合计 235 个论文基线表值中，纯 Python 复现有 227 / 235（96.6%）与论文两位小数完全一致**。所有最优基线身份、PolicyKF 全部胜场统计、最低单基线总发散数（`177`）、B1–B8 的 `KF` / `VB def.` / `VB tun.` / `O/M`（含 B1 `ASTF` `20.18 / 13.83`）、`15-fam. tuned`（15/15）与 `OOF-A`（24/24）均零变动。其余 **8** 处两位小数差异逐项列出如下：

| # | 所属表 / 场景 | 指标列 | 论文（Octave 10.3） | 纯 Python | 差值 | 实证根因 |
|---|---|---|---:|---:|---:|---|
| 1 | B1–B8 / B3（`T=200`） | `54 configs, Min.` | `17.09 m` | `16.93 m` | `-0.16 m` | `ASTF@YH10:new` 未对称化协方差舍入放大（PolicyKF W16/W32/W64 `15.21/14.34/13.70` 仍全面领先） |
| 2 | B1–B8 / B5（`T=5000`） | `54 configs, Med.` | `25.99 m` | `25.94 m` | `-0.05 m` | `ASTF@YH10:new` 在 Python 出现 26/1000 非有限轨，合格数 `53 -> 52`，中位索引偏移 0.5 格 |
| 3 | 15 族 / F4（`T=400`） | `Med54` | `84.43 m` | `81.36 m` | `-3.07 m` | `ASTF@YH10:new` 出现 1/1024 非有限轨（Octave 为 0/1024），合格数 `53 -> 52`，中位索引偏移 0.5 格（相邻配置 14–15 位一致） |
| 4 | 15 族 / F6（`T=400`） | `Med54` | `103.12 m` | `101.19 m` | `-1.93 m` | 同上（`ASTF@YH10:new` 1/1024 非有限，合格数 `52 -> 51`） |
| 5 | 15 族 / F10m（`T=400`） | `Med54` | `94.89 m` | `93.99 m` | `-0.90 m` | 同上（`ASTF@YH10:new` 1/1024 非有限，合格数 `53 -> 52`） |
| 6 | 15 族 / F12（`T=400`） | `Div. med.` | `3.27 %` | `3.37 %` | `+0.10 pp` | 第 27 位 `RSTKF_fixed@YH09:new` 发散 `35` vs `33`（已证属跨 Octave 6.4 vs 10.3 同源 1-ULP 混沌敏感） |
| 7 | 15 族 / F13（`T=400`） | `Div. med.` | `11.28 %` | `11.23 %` | `-0.05 pp` | 第 27 位 `SWVAKF:default`（未对称化平滑器）发散 `109` vs `110` |
| 8 | 时间相关 / `C3b_async_step_T1000` | `best_VB` | `20.31 m` | `20.26 m` | `-0.05 m` | `SWVAKF-temporal` 未对称化平滑器在 `T=1000` 步上舍入放大（最优者身份与 `0/0` 发散一致） |

### 完全复原论文实验与各方法对应论文出处

若需逐字完全复原论文中的每一项基线数字（包括上述 8 处舍入敏感项），请使用发布的参考结果（`--groups results`），或直接采用**原作者 MATLAB 代码在 GNU Octave 10.3.0 下**（以及 `NUV-OIKF` / `MCKF` 的 C99 参考代码）运行。本仓库不重新分发原作者 `.m` 文件；各基线方法对应的原始论文出处如下（亦可参阅 [`THIRD_PARTY.md`](THIRD_PARTY.md) 与 [`docs/datagen.md`](docs/datagen.md)）：

| 基线方法（`pool54` / 其余基线） | Python 模块 | 对应原始论文 / 出处 |
|---|---|---|
| `KF-nominal` | [`kf.py`](src/policykf_bench/baselines/kf.py) | 标准卡尔曼滤波器参考 |
| `Huber-KF` | [`huber.py`](src/policykf_bench/baselines/huber.py) | 回归形式 Huber-KF（Karlgaard, 2007）；Huber 权重取自 M. Bai, Y. Huang, Y. Zhang, J. Chambers, IEEE TAC 2022（`doi:10.1109/TAC.2022.3176837`） |
| `ASTF@YH10`、`RSTKF@YH10`（B1） | [`stkf.py`](src/policykf_bench/baselines/stkf.py) | Y. Huang, Y. Zhang, Y. Zhao, J. Chambers et al., *"A Novel Kullback–Leibler Divergence Minimization-Based Adaptive Student's t-Filter"*, IEEE TSP 2019（`doi:10.1109/TSP.2019.2939079`） |
| `SSMKF@YH22`、`SSMKF-S@YH22`（B2） | [`ssmkf.py`](src/policykf_bench/baselines/ssmkf.py) | Y. Huang, Y. Zhang, Y. Zhao, J. Chambers, *"A Novel Outlier-Robust Kalman Filtering Framework Based on Statistical Similarity Measure"*, IEEE TAC 2020（`doi:10.1109/TAC.2020.3011443`） |
| `AORKF@YH16`（B3） | [`aorkf.py`](src/policykf_bench/baselines/aorkf.py) | M. Bai, Y. Huang, Y. Zhang, J. Chambers, *"Statistical Similarity Measure-based Adaptive Outlier-Robust State Estimator With Applications"*, IEEE TAC 2022（`doi:10.1109/TAC.2022.3176837`） |
| `RSTKF_adaptive@YH09`、`RSTKF_fixed@YH09`（B4）、`RSTKF@YH07` | [`rstkf.py`](src/policykf_bench/baselines/rstkf.py) | Y. Huang et al., robust Student's t Kalman filter, IEEE TAES 2017（ResearchGate publication 312299203） |
| `SWRKF@YH21`（B5） | [`swrkf.py`](src/policykf_bench/baselines/swrkf.py) | Y. Huang et al., *"A Sliding Window Variational Outlier-Robust Kalman Filter based on Student's t Noise Modelling"*, IEEE TAES 2022（`doi:10.1109/TAES.2022.3164012`） |
| `MORKF@YH13`（B6） | [`ssmkf_multi.py`](src/policykf_bench/baselines/ssmkf_multi.py) | Y. Huang et al., *"A novel multiple-outlier-robust Kalman filter"*, FITEE 2020（`doi:10.1631/FITEE.2000642`） |
| `STKF@YH12`（B7 伴随基线） | [`student_t_vb.py`](src/policykf_bench/baselines/student_t_vb.py) | Y. Huang et al., Gamma 自由度自适应 Student's t VB 滤波器，IEEE/ASME Trans. Mechatronics 2017（B7 伴随基线） |
| `mixture_STKF@YH12`（B7） | [`student_t_vb.py`](src/policykf_bench/baselines/student_t_vb.py) | M. Bai, Y. Huang, Y. Zhang, B. Chen, 协同定位重尾混合鲁棒卡尔曼滤波器，IEEE TII, vol. 17, no. 5, pp. 3671–3681, May 2021（`doi:10.1109/TII.2020.3015001`） |
| `{sl,st,vg}_{ghsst,ghvg}@YH07`（B8，6 个 GSM 滤波器） | [`gsm.py`](src/policykf_bench/baselines/gsm.py) | Y. Huang et al., 高斯尺度混合（GSM）鲁棒卡尔曼滤波器族，IEEE TSMC: Systems 2021（ResearchGate publication 321841282） |
| `IVBKF` | [`ivbkf.py`](src/policykf_bench/baselines/ivbkf.py) | Y. Huang et al., *"A New Robust Kalman Filter with Adaptive Estimate of Time-Varying Measurement Bias"* |
| `VBAKF-PR` | [`vakf.py`](src/policykf_bench/baselines/vakf.py) | Y. Huang et al., 预测误差与量测噪声协方差联合不准确下的逆威沙特变分自适应卡尔曼滤波器，IEEE TAC 2018 |
| `SWVAKF` | [`vakf.py`](src/policykf_bench/baselines/vakf.py) | Y. Huang et al., 滑窗变分自适应卡尔曼滤波器，IEEE TSP 2020 |
| `NUV-OIKF`（AM / EM） | [`modelbased.py`](src/policykf_bench/baselines/modelbased.py) | Truzman et al., NUV-OIKF（交替最小化 / EM 抗离群卡尔曼滤波器） |
| `MCKF` | [`modelbased.py`](src/policykf_bench/baselines/modelbased.py) | Chen et al., Maximum Correntropy Kalman Filter, Automatica 2017 |
| 学习型与非线性基线（`KalmanNet`、`AKNet`、`RKN`、`MA-UKF`、`WoLF-EKF`） | [`learned/`](src/policykf_bench/baselines/learned/)、[`wolf.py`](src/policykf_bench/baselines/wolf.py) | Revach et al. (2022)、Ni et al. (2024)、Mortada et al. (2025)、Majewski et al.（`arXiv:2603.04360v1`）、Duran-Martin et al.（ICML 2024, PMLR 235） |

## 核心结果摘要

以下数字与论文手稿保持一致。完整表格（含 15 族逐族明细、状态维数缩放及 STM32H743/STM32F411 分阶段耗时）见 [`docs/results.md`](docs/results.md) 与 [`docs/hardware.md`](docs/hardware.md)。

### 8 个基准场景 B1–B8（位置 ARMSE，单位 m，确认池 $n = 1000$）

| 场景 | 54 配置最小 | 54 配置中位 | KF | VB 默认 | VB 调参 | PolicyKF W16 | PolicyKF W32 | PolicyKF W64 | GPB2 | R-pr. | R-gen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 13.83 | 72.45 | 60.78 | 20.18 | **13.83** | 16.48 | 15.48 | 14.66 | 12.60 | 12.05 | 11.63 |
| B2 | 11.33 | 37.62 | 40.29 | 15.00 | 13.20 | 11.21† | 10.97 | **10.80** | 10.67 | 10.52 | 10.41 |
| B3 | 17.09 | 100.52 | 75.99 | 44.34 | 28.94 | 15.21 | 14.34 | **13.70** | 12.99 | 12.32 | 12.10 |
| B4 | 12.70 | 26.59 | 27.19 | 13.95 | 12.70 | 13.08 | 12.79† | **12.49** | 12.23 | 12.10 | 11.64 |
| B5 | 11.95 | 25.99 | 26.14 | 14.09 | 11.95 | 12.26 | 11.66 | **11.40** | 11.17 | 11.05 | 11.01 |
| B6 | 15.36 | 38.48 | 37.01 | 19.20 | 19.12 | 13.72 | 13.18 | **12.85** | 12.87* | – | 11.78 |
| B7 | 16.37 | 50.50 | 31.78 | 24.07 | 16.37 | 16.56† | 15.17 | **14.76** | 18.86* | – | 13.69 |
| B8 | 2.52 | 4.61 | 5.00 | 2.63 | **2.52** | 3.90 | 3.83 | 3.80 | 3.80* | – | 2.37 |
| 胜逐场景最优（场景数） | | | | | | 3 | 5 | 6 | | | |
| 胜中位数（场景数） | | | | | | 8 | 8 | 8 | | | |

### 15 个训练先验族（种子 `2026121601`，每族 1,024 条，$T = 400$）

| 指标 | W16 | W32 | W64 |
|---|---|---|---|
| 胜逐族最优（54 配置） | 13 / 15 | 14 / 15 | 14 / 15 |
| 胜逐族中位（54 配置） | 15 / 15 | 15 / 15 | 15 / 15 |
| 15 族总发散数（单基线最低：177） | 8–13 | 3–6 | 3–4 |

### 单步计算开销（PC 与 H743 为设计精度，F411 为全 FP32）

| 方法 | MAC/步 | 7970X (µs) | STM32H743 (µs) | STM32F411 (µs) |
|---|---|---|---|---|
| 名义 KF | 345 | 0.139 | 10.2 | 28.1 |
| 默认 VB（20 套不同默认配置） | 3,181–23,232 | 1.51–16.23 | 96–1,405 | 268–3,750 |
| 调参 VB（18 套配置） | 1,156–103,859 | 0.84–59.75 | 53–3,706 | 148–8,950 |
| **PolicyKF W16-L2** | **5,213** | **3.95** | **108** | **650** |
| **PolicyKF W32-L2** | **13,901** | **8.77** | **195** | **1,289** |
| **PolicyKF W64-L2** | **45,101** | **23.91** | **553** | **3,615** |
| GPB2 / R-prior | 2.46×10⁴–9.79×10⁷ | 11.09–47,800 | – | – |

## 文件格式兼容说明

PolicyKF 产物使用 `.pkfnet`（`PKFNET01`）、`PKFBIN01` 及 `policykf.*.v1` schema 标识（Python 检查点与配方读取端同时兼容已发布 `assets-v1` 权重中的 `lrkf.checkpoint.v1` 与 `lrkf.recipe.v1`）；详见 [`docs/data.md`](docs/data.md) 与 [`tests/parity/test_format_compat.py`](tests/parity/test_format_compat.py)。

## 引用

如果本工作对您的研究有帮助，请引用本论文（亦可参见 [`CITATION.cff`](CITATION.cff)）：

```bibtex
@article{policykf,
  title   = {PolicyKF: Learning to Control a Kalman Filter},
  author  = {Yang, Taihong and others},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  note    = {Under review}
}
```

## 第三方代码与许可证

PolicyKF 以 MIT 许可证发布，详见 [`LICENSE`](LICENSE)。基线移植、前端内嵌库（`uPlot`）及 MCU 构建期依赖的来源与许可证汇总见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
