# 四份论文与图表索引

这里按论文顺序列出研究问题、结论和复核入口。公开项目包含实验方法、数值、截图与复算代码。排版源文件和 PDF 由独立仓库管理。只读本页面或复现实验无需访问该仓库。

## 从阶段论文读到终稿

| 论文 | 页数 | 主要问题 | 对应材料 |
| --- | ---: | --- | --- |
| M1《Go2 四足机器人仿真与策略训练环境验证》 | 3 | 如何确认仿真、训练、保存、推理及恢复使用同一套输入输出 | [短训与续训](../project/protocol.md#pilot)、[运行记录](./plan/m1-progress.md) |
| M2《Go2 速度跟踪基线复现与改进方案》 | 9 | 能持续小跑的策略为何明显欠速，放松动作变化惩罚有没有帮助 | [基线及配对差](../project/protocol.md#history)、[奖励设计](../project/control.md#progress) |
| M3《四足机器人速度跟踪策略的消融与闭环验证》 | 19 | 哪项改进起作用，水平精度、转向和抗扰如何权衡 | [六组消融](../project/results.md)、[辨识与闭环](../project/adaptation.md) |
| 终稿《四足机器人速度跟踪与足端摩擦辨识研究》 | 24 | 综合前述证据，确定最终模型并界定结论的适用范围 | [模型接口](../project/policy.md)、[逐帧复算](../project/evidence.md)、[提交核对表](./checklist.md) |

终稿前四页依次为封面、中文摘要、英文摘要和目录。正文与参考文献共 15 页，附录 5 页。下面保留两种语言的摘要。图表索引按正文编号排列，页码从引言起算。

## 阶段报告的原始记录

三份阶段报告末尾均附有可点击的运行编号和文件索引。公开的 [SwanLab 项目](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence) 用于核对标量曲线。[reproduction-v1 发布页](https://github.com/NayukiChiba/go2locomotion/releases/tag/reproduction-v1) 的 Source code (zip) 包含图表和统计文件，`go2-reproduction-v1.zip` 提供正式实验的检查点、训练日志与轨迹。下载和复核步骤见项目根目录 README。

- M1 第 2–3 页分别展示复测曲线和逐轮数据。查看[短训 10 轮](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence/runs/zlf0k4rx/chart)与[恢复 3 轮](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence/runs/u30b434q/chart)。首次验收见[进展记录](./plan/m1-progress.md)，短训原始检查点未收入正式实验包。
- M2 第 3–9 页列出先导试验、早期基线、正式对照和独立检验。按[批次索引](https://github.com/NayukiChiba/go2locomotion/blob/reproduction-v1/outputs/runs/go2study-20261212-121328/swanlab.csv)匹配训练名，在[结果目录](https://github.com/NayukiChiba/go2locomotion/tree/reproduction-v1/outputs/figures/go2study-20261212-121328/results)核对原图与逐回合记录。
- M3 第 14–19 页列出训练曲线、分段跟踪、配对差、侧推超时和 18 个检查点。[运行表](https://github.com/NayukiChiba/go2locomotion/blob/reproduction-v1/outputs/figures/go2study-m3-20261213-01/results/runs.csv)中 15 个编号可查到公开曲线，3 个 `reward_only` 运行使用[逐轮训练表](https://github.com/NayukiChiba/go2locomotion/blob/reproduction-v1/outputs/figures/go2study-m3-20261213-01/results/training.csv)与批次下的 `raw/reward_only*.log` 核验。原生截图见[回放帧清单](https://github.com/NayukiChiba/go2locomotion/blob/reproduction-v1/outputs/figures/go2study-m3-20261213-01/viewer/frames.csv)，摩擦估计与闭环结果见[辨识实验目录](https://github.com/NayukiChiba/go2locomotion/tree/reproduction-v1/outputs/runs/identification)。

## 终稿摘要 {#abstract}

针对四足机器人在保持对角小跑步态时前进速度低于指令的问题，本文在 Unitree Go2 仿真环境中研究速度奖励、陀螺仪零偏和在线摩擦辨识对运动控制的影响。采用近端策略优化算法，设置六组训练条件，每组使用三个随机种子，在平地、侧推和斜坡场景中完成 1080 个配对回合。

平地叠加漂移时，引入速度误差减少量奖励并在训练中模拟时变零偏，使水平速度均方根误差由 0.548 降至 0.154 m/s，但偏航角速度误差由 0.120 增至 0.231 rad/s。仅增加速度奖励时，水平误差进一步降至 0.131 m/s，60 个侧推回合中有 7 个未能按时恢复。

另以 540 条独立采集轨迹训练和验证摩擦估计器。与单帧模型相比，一秒观测历史使平均绝对误差由 0.156 降至 0.034。在三档固定摩擦的闭环实验中，实时估计组的水平速度误差为 0.160 m/s，高于原策略的 0.153 m/s。结果表明，速度跟踪的改善主要来自奖励调整，辨识精度的提高尚未带来稳定的闭环收益。

**关键词**　四足机器人，速度跟踪，近端策略优化，陀螺仪零偏，在线系统辨识

## Abstract {#english}

Quadruped robots can maintain a stable trot while moving substantially more slowly than commanded. This study examines how velocity rewards, gyroscope bias and online friction estimation affect velocity tracking in a simulated Unitree Go2. Six policies were trained with proximal policy optimization, each with three random seeds. We evaluated them in 1,080 paired episodes on level ground, under lateral pushes and on a slope.

On level ground with gyroscope drift, rewarding reductions in velocity error and simulating time-varying bias during training reduced the root mean square error of horizontal velocity from 0.548 to 0.154 m/s. The corresponding yaw rate error increased from 0.120 to 0.231 rad/s. Adding the reward alone yielded the lowest horizontal error of 0.131 m/s, but recovery exceeded the time limit in seven of 60 push trials.

We trained and evaluated a foot–ground friction estimator on 540 separately collected trajectories. Using one second of proprioceptive history reduced the mean absolute error from 0.156 to 0.034 compared with a single observation. In closed-loop tests at three fixed friction levels, the policy using online estimates had a mean horizontal velocity error of 0.160 m/s, compared with 0.153 m/s for the reference policy. The velocity reward accounted for most of the improvement in tracking. More accurate friction estimates did not consistently improve closed-loop control.

**Keywords**　quadruped locomotion, velocity tracking, proximal policy optimization, gyroscope drift, online system identification

## 正文与附录的阅读顺序 {#chapters}

1. **引言**从基线的实际速度出发，讨论稳定步态和速度跟踪的区别。[研究依据](../project/references.md)给出 PPO、大规模并行训练、速度课程、运动适应和系统辨识的来源。
2. **方法**从[一个控制步](../project/control.md#step)读起，依次核对策略可见量、价值网络额外信息、关节目标、奖励和[域随机化](../project/control.md#randomization)。[零偏过程](../project/control.md#noise)说明传感器误差如何随时间变化。
3. **实验设计**先查[训练预算与分组](../project/protocol.md#groups)，再查[配对方式](../project/protocol.md#cohorts)、[五段指令](../project/protocol.md#scenes)和[评分公式](../project/protocol.md#metrics)。早期复现批次和主实验用了不同的测试序列。
4. **跟踪与恢复结果**从[训练曲线](../project/results.md#training)读到[奖励与漂移的交互效应](../project/results.md#interaction)。[完整条件表](../project/results.md#all)可分场景和传感器条件查看。图 5 的机器人仍然站立，是否按时恢复要看连续稳定窗口。
5. **在线摩擦辨识**先验证[接触条件](../project/adaptation.md#contact)，再检查[采集划分](../project/adaptation.md#split)、估计器误差和新策略闭环表现。离线预测误差与控制收益分别检验。
6. **结论与局限**结合[坡面结果](../project/results.md#slope)和[最终选型](../project/adaptation.md#decision)理解为何保留组合策略的 47 维输入。[适用范围](../project/results.md#limits)与[下一轮实验](../project/adaptation.md#next)说明哪些推断仍待验证。
7. **附录**列出超参数、模型接口、[单次运行](../project/commands.md)、[批量实验](../project/batch-commands.md)及图像索引。附录 A 的四小节依次说明如何取得归档、加载模型、运行仿真和管理批量实验，附录 B 按图号定位原始记录。复核已有结果可直接从[下载与验证](../project/reproduction.md)开始。

## 终稿的 13 张表 {#tables}

| 编号 | 核对对象 | 数据与方法 |
| --- | --- | --- |
| 表 1 | 观测分块、索引和量纲 | [47 维策略与 74 维价值输入](../project/policy.md#observations) |
| 表 2 | 奖励公式、符号和权重 | [15 个非零基线项](../project/control.md#rewards) |
| 表 3 | 两阶段指令采样范围 | [指令课程](../project/control.md#curriculum) |
| 表 4 | 六组训练条件及控制变量 | [对照矩阵](../project/protocol.md#groups) |
| 表 5 | 不同窗口的回报和回合长度 | [训练窗口](../project/results.md#training) |
| 表 6 | 平地漂移、姿态和侧推恢复 | [均值与种子间方差](../project/results.md#comparison) |
| 表 7 | 接触参数和支撑期足端速率 | [摩擦核验](../project/adaptation.md#contact) |
| 表 8 | 单帧与历史估计误差 | [独立轨迹验证](../project/adaptation.md#gate) |
| 表 9 | 策略训练时估计误差、耗时 | [在线输入](../project/adaptation.md#online) |
| 表 10 | 三档固定摩擦的水平误差 | [固定摩擦试验](../project/adaptation.md#friction) |
| 表 11 | 独立测试序列的姿态、跟踪与恢复 | [闭环对照与选型](../project/adaptation.md#decision) |
| 表 12 | 正式训练和估计器参数 | [PPO](../project/control.md#ppo)、[估计器](../project/adaptation.md#estimator) |
| 表 13 | 原图、时间和记录来源 | [图像与统计文件](../project/evidence.md#figures) |

## 终稿的 9 幅图 {#figures}

| 编号 | 图中看什么 | 怎样复核 |
| --- | --- | --- |
| 图 1 | 课程扩展后回报下降与恢复 | [对齐交互步数](../project/results.md#training) |
| 图 2 | 六组平地漂移误差和种子离散程度 | [对照图](../project/results.md#comparison)与[配对复算](../project/evidence.md#paired) |
| 图 3 | 前进和转向切换时的迟滞 | [速度轨迹](../project/results.md#tracking) |
| 图 4 | 横移速度与倾角能否同时持续达标 | [侧推恢复曲线](../project/results.md#recovery) |
| 图 5 | 仅奖励组一次超时的窗口画面 | [7.9 秒原图](../project/results.md#recovery)和[4.22 秒恢复耗时的计算](../project/evidence.md#example) |
| 图 6 | 平地四帧，后两帧包含转向 | [平地截图](../project/evidence.md#flat) |
| 图 7 | 侧推前后的四个时刻 | [扰动截图](../project/evidence.md#push) |
| 图 8 | 4° 上坡时的机身姿态 | [坡面截图](../project/evidence.md#slope) |
| 图 9 | 偏航加权对五段误差的影响 | [分段对照](../project/results.md#tracking) |

## 独立编译与提交 {#build}

获得论文仓库访问权限后，在它的根目录操作。需要 GNU Make 和带中文组件的 TeX Live，包括 XeLaTeX、latexmk、Biber、Fandol、TikZ 和 biblatex-gb7714-2015。构建使用仓库中的统计表、矢量图源码和原生截图，无需训练环境。

| 命令 | 作用与输出 |
| --- | --- |
| `make` | 编译四份论文，产物写入 `build/` |
| `make m1`、`make m2`、`make m3` | 分别编译对应阶段论文，生成同名 PDF |
| `make final` | 仅生成 `build/final.pdf` |
| `shasum -a 256 -c template.sha256` | 核对模板原始文件是否发生变化 |

公开项目忽略整个 `go2locomotion-reports/` 目录。克隆项目不会自动下载论文，两个仓库分别提交。全新克隆默认留空署名。需要署名时按私有仓库的说明设置本地署名文件，按[课程要求](./requirements/submission.md)核对文件名、PDF 封面和附件。

## 图表来源与引用 {#integrity}

仿真截图来自 MuJoCo 原生窗口，统计图由同批实验记录绘制。论文用矢量图排版，网页提供对应曲线、原图及数据来源。参见[研究依据与软件来源](../project/references.md)及[课程学术规范](./requirements/submission.md)。
