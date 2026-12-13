# 数据文件、截图与逐帧复算

在仓库根目录运行 `python main.py download` 和 `python main.py verify` 后，可以沿着一条结果依次定位汇总表、单回合、策略权重和原始轨迹。只看统计表和图片时，Git 检出已包含下面的图表。训练和仿真原始文件由 [Release](https://github.com/NayukiChiba/go2locomotion/releases/tag/reproduction-v1) 补齐。

## 从研究问题选目录 {#files}

| 目录 | 存放内容 |
| --- | --- |
| `outputs/figures/go2study-20261212-121328/` | 早期训练、动作平滑分支、角速度补充组。`results/` 和 `holdout/` 分开保存 |
| `outputs/figures/go2study-m3-20261213-01/results/` | 正式六组实验的 CSV 与可视化图 |
| 同批次 `viewer/` | 原生 MuJoCo 截图与 `frames.csv` |
| `outputs/runs/go2study-m3-20261213-01/raw/` | `baseline42` 等模型目录和对应的 `.log`，`dev42` 开发回合及 `main42`、`main43`、`main44` 正式评估 |
| `outputs/runs/identification/` | 辨识采样、估计器、闭环实验、选择记录及冻结清单 |
| `outputs/course/model/` | 入选策略、原始检查点和独立控制回合 |
| `.cache/unitree_go2/` | 回放所需的 `xmls/go2.xml`、网格与许可证 |

目录中的日期、批次字符串属于已保存记录的标识。日常命令按实验目的命名。新做的六组消融默认在 `outputs/runs/ablation/raw/results/` 产出结果，新辨识默认使用 `outputs/runs/adaptive/`，两者与原始归档分开。

### 主实验表格的粒度

| 文件 | 数据行 | 每行代表什么 |
| --- | ---: | --- |
| `runs.csv` | 18 | 一次正式训练，含运行名、种子、SwanLab ID、耗时、终点指标和 SHA-256 |
| `training.csv` | 9,000 | 某个训练运行的一轮更新，含累计交互、回报、回合长度和训练指标 |
| `episodes.csv` | 1,080 | 一次测试，包含场景、噪声、训练种子、评估种子、权重哈希和物理指标 |
| `per_seed.csv` | 108 | 一种方法、场景、噪声和训练种子的十回合均值 |
| `summary.csv` | 36 | 跨训练种子等权均值和样本方差 |
| `paired.csv` | 464 | 同条件下两种方法的一个指标之差及逐种子差值 |
| `effects.csv` | 232 | 奖励与漂移训练的交互效应，或测试时附加漂移引入的变化 |
| `segments.csv` | 5,400 | 单回合中一个 4 秒指令段的速度、偏航、姿态和超调 |
| `recoveries.csv` | 360 | 一次侧推是否按时恢复、成功用时和不限三秒的首次持续达标时间 |

### 辨识和闭环的数据链

1. `collection.json` 记录采样源和轨迹元数据，`samples.npz` 保存 `design`、观测与真值。用 `gate.json` 的接触审计、窗口数和哈希核验数据。
2. `epochs.csv` 对应拟合和早停，`errors.csv` 对应独立验证种子、摩擦档、指令段或接触分组。`validation.npz` 提供验证结果，`estimator.pt` 是冻结模型。
3. `comparison.csv` 一行一个闭环回合。用 `trace` 对应的文件名和 `column` 定位原始序列。固定摩擦记录含 `mu` 和 `pred`，可比较系数与估计值。`statistics.csv` 记录三种子统计，`selection.json` 记录最终决策。

## 50 Hz 评分数据与 10 Hz 姿态 {#arrays}

在正式实验某个 `main<训练种子>/` 下，`level.npz` 合并平地和侧推，`slope.npz` 单独保存上坡。数组按时间、并行列、物理量排列。以下维度仅适用于六组正式实验。

| 键 | level | slope | 取样 |
| --- | --- | --- | --- |
| `trace` | 1,000 × 240 × 13 | 1,000 × 120 × 13 | 每 20 ms 一次，保留全部测试种子 |
| `qpos` | 200 × 24 × 19 | 200 × 12 × 19 | 每 100 ms 一次，保留第一条测试序列 |
| `commands` | 5 × 3 | 5 × 3 | 每 4 秒切换一次，顺序为前进、横移、偏航 |

`qpos` 包含 3 维机身位置、4 维四元数和 12 个关节角。回放恢复这些状态并执行 MuJoCo 前向计算。相机设置只影响画面。评分使用 `trace` 的全部有效控制帧。

| `trace` 零基字段 | 含义 |
| --- | --- |
| 0、1 | 水平速度向量误差平方、偏航角速度误差平方，计算 RMSE 时不要再次平方 |
| 2、3 | 机身倾角（度）、本步动作变化的二范数 |
| 4、5、6 | 机身系前进速度、横移速度、偏航角速度 |
| 7、8 | 提前终止、非法接触标志 |
| 9–12 | 左前、右前、左后、右后的足地接触标志 |

同一文件内，顺序依次是方法、场景、传感器、评估种子。方法顺序为 baseline、fixed、drift、reward_only、progress、balance。`level` 的场景顺序为 flat、push。传感器先 clean 后 drift。设各索引从零开始，`S` 是该文件的场景数。

```text
qpos 列 = (方法索引 × S + 场景索引) × 2 + 传感器索引
trace 列 = qpos 列 × 10 + (评估种子 − 86000)
```

例如 `progress42` 在 `level` 侧推漂移条件下，姿态列为 `(4 × 2 + 1) × 2 + 1 = 19`。评估种子 86000 的真值列为 190。第 5.3 秒的姿态帧是 53，对应控制时间轴上的第 265 步附近。只有首个测试种子有姿态，无法把任意其他种子的 `trace` 当作关节动画。

## 示例一 · 重算平地误差和配对差 {#paired}

在项目根目录用激活环境中的 Python 执行。下面只读 Git 中的回合表，先按训练种子分组，再对三个种子求均值。打印的两个组均值约为 0.548 和 0.154，差值按 progress 减 baseline 为约 −0.395 m/s。

```python
import csv
from pathlib import Path
from statistics import mean, variance

table = Path("outputs/figures/go2study-m3-20261213-01/results/episodes.csv")
with table.open(newline="") as stream:
    rows = list(csv.DictReader(stream))


def errors(method):
    by_seed = []
    for seed in ("42", "43", "44"):
        values = [
            float(r["xy_rmse"])
            for r in rows
            if (r["method"], r["scene"], r["sensor"], r["seed"])
            == (method, "flat", "drift", seed)
        ]
        assert len(values) == 10
        by_seed.append(mean(values))
    return by_seed


base = errors("baseline")
improved = errors("progress")
delta = [a - b for a, b in zip(improved, base, strict=True)]
print(mean(base), mean(improved), mean(delta), variance(delta))
```

## 示例二 · 从真值复算一次超时 {#example}

先下载数据。下面使用 `reward_only44` 在侧推附加漂移下的第一条记录。它是方法索引 3，`level` 的场景索引 1，传感器索引 1，所以 `trace` 列为 150。代码独立计算横移速度、机身倾角同时达标的连续窗口，未调用项目评分函数。

```python
from pathlib import Path

import numpy as np

path = Path("outputs/runs/go2study-m3-20261213-01/raw/main44/level.npz")
with np.load(path, allow_pickle=False) as archive:
    trace = archive["trace"][:, 150]
assert trace.shape == (1000, 13)
assert not trace[:, 7].any()

streak = 0
for elapsed, frame in enumerate(trace[250:], start=1):
    stable = abs(frame[5]) < 0.15 and frame[2] < 8
    streak = streak + 1 if stable else 0
    if streak == 25:
        seconds = elapsed * 0.02
        print(round(seconds, 2), round(5 + seconds, 2), seconds <= 3)
        break
else:
    raise ValueError("回合内未形成连续 25 帧的稳定窗口")
```

得到 `4.22 9.22 False`，分别表示扰动后耗时、回合内绝对时刻和是否在截止前恢复。与[超时案例](./results.md#recovery)中的 `recoveries.csv` 记录一致。

## 三组原生 MuJoCo 截图 {#viewer}

以下 12 张图均使用 `progress42/model_499.pt`，测试种子 86000，附加漂移，MuJoCo 3.11.0 原生查看器。`viewer/frames.csv` 可核对每张图片的 SHA-256、权重摘要、原始轨迹、姿态列与帧号。所有时间均从回合开始计算。

### 平地跟踪 {#flat}

前两帧对应起步和加速，后两帧分别处在正、负偏航指令段。对照转向响应时应结合角速度曲线。 在 `main42/level.npz` 中查 `qpos` 第 17 列，索引从零开始。

| 1.6 秒 | 4.5 秒 |
| --- | --- |
| ![平地跟踪 1.6 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_flat_01.png) | ![平地跟踪 4.5 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_flat_02.png) |
| **8.8 秒** | **13.7 秒** |
| ![平地跟踪 8.8 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_flat_03.png) | ![平地跟踪 13.7 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_flat_04.png) |

```bash
python main.py play --scene flat --at 4.5
```

### 侧推前后 {#push}

第 5 秒施加横向速度增量。这一回合耗时 1.48 秒才满足连续稳定要求，最后一张图仍比判定时刻早 0.08 秒。 在 `main42/level.npz` 中查 `qpos` 第 19 列，索引从零开始。

| 4.8 秒 | 5.3 秒 |
| --- | --- |
| ![侧推前后 4.8 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_push_01.png) | ![侧推前后 5.3 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_push_02.png) |
| **5.7 秒** | **6.4 秒** |
| ![侧推前后 5.7 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_push_03.png) | ![侧推前后 6.4 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_push_04.png) |

```bash
python main.py play --scene push --at 5.3
```

### 4° 上坡 {#slope}

保持相同策略和指令，只把地面改为固定坡面。两次转向之后，机身前进方向与世界正 x 方向会有夹角。 在 `main42/slope.npz` 中查 `qpos` 第 9 列，索引从零开始。

| 1.7 秒 | 4.8 秒 |
| --- | --- |
| ![4° 上坡 1.7 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_slope_01.png) | ![4° 上坡 4.8 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_slope_02.png) |
| **8.4 秒** | **12.8 秒** |
| ![4° 上坡 8.4 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_slope_03.png) | ![4° 上坡 12.8 秒](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_slope_04.png) |

```bash
python main.py play --scene slope --at 4.8
```

## 从图定位统计文件 {#figures}

| 图的内容 | 原始图片或前缀 | 优先核查的记录 |
| --- | --- | --- |
| 18 次策略训练 | `training.png` | `training.csv`、`runs.csv` |
| 六组同条件表现 | `comparison.png` | `summary.csv`、`per_seed.csv` |
| 平地逐步响应 | `tracking.png` | 各种子的 `level.npz` 和 `commands` |
| 方法的配对差 | `paired.png` | `paired.csv`、`effects.csv` |
| 恢复与超时 | `recovery.png`、`timeout.png` | `recoveries.csv`、`main44/level.npz` |
| 三种场景的原生帧 | `mujoco_flat_`、`mujoco_push_`、`mujoco_slope_` | `viewer/frames.csv` 中的 `qpos_frame` 和 `qpos_column` |
| 五段指令 | `segments.png` | `segments.csv` 的首秒误差、末秒偏差与偏航误差 |

## 文件校验与版本匹配 {#hashes}

- `download` 读取 `outputs/runs/reproduction.json`，检查 Release 整包与每个目标文件。发布数据包不含私人署名材料。
- `play` 读取批次的 `SHA256SUMS`，检查当前评估表和轨迹，再核对关节顺序、姿态维度与数值是否有限。
- `verify` 把当前文件与 `outputs/runs/identification/freeze.json` 和绑定原索引摘要的 `source-revision.json` 对齐，重新计算关键指标。源码修订只关联入口、项目依赖和模块源码，不能借此改写模型或轨迹。
- 独立的完整提交包如果提供根目录 `SHA256SUMS`，可在其解压根目录先运行 `shasum -a 256 -c SHA256SUMS`。仅克隆代码并执行 `download` 的用户无需这一步。
