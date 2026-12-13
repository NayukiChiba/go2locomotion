"""定义 Go2 对照试验、配对分组和固定评估协议。"""

from collections.abc import Iterator
from dataclasses import dataclass

METHODS = ("baseline", "fixed", "drift", "progress")
ABLATION_METHODS = ("baseline", "fixed", "drift", "reward_only", "progress", "balance")
HOLDOUT = ("baseline", "progress", "balance")
SMOOTH = ("smooth1.0", "smooth0.5")
SCENES = ("flat", "push", "slope")
SENSORS = ("clean", "drift")
DT = 0.02
STEPS = 1000
EPISODES = 10
PUSH_STEP = 250
PUSH_SPEED = 0.5
COMMANDS = ((0.4, 0, 0), (0.8, 0, 0), (0.5, 0, 0.45), (0.6, 0, -0.4), (0.8, 0, 0))


@dataclass(frozen=True)
class Trial:
    """表示一段训练及其可选父检查点。

    Attributes:
        method: 训练方法或先导分段标识。
        seed: PPO 训练种子。
        iterations: 新增的更新轮数。
        num_envs: 并行环境数。
        parent: 续训的来源运行名与零基检查点编号。
    """

    method: str
    seed: int
    iterations: int
    num_envs: int
    parent: tuple[str, int] | None = None

    @property
    def name(self) -> str:
        """生成与历史权重目录一致的运行名。"""
        if self.method.startswith(("pilot-", "resume-")):
            return self.method
        sep = "-" if self.method in SMOOTH else ""
        return f"{self.method}{sep}{self.seed}"

    @property
    def reward_only(self) -> bool:
        """判断是否为不附加漂移的速度奖励组及其先导分段。"""
        return self.method in ("reward_only", "pilot-reward_only", "resume-reward_only")

    @property
    def mode(self) -> str:
        """返回实际施加的陀螺仪噪声模式。"""
        if self.reward_only or self.method in SMOOTH:
            return "baseline"
        if self.method in ("progress", "balance"):
            return "drift"
        return self.method.split("-")[-1]

    @property
    def experiment(self) -> str:
        """返回项目训练配置名称。"""
        if self.reward_only:
            return "go2_reward_only"
        if self.method in ("progress", "balance"):
            return f"go2_{self.method}"
        return "go2_baseline_formal"

    @property
    def action_rate_factor(self) -> float:
        """仅减半处理组改变动作惩罚。"""
        return 0.5 if self.method == "smooth0.5" else 1.0

    @property
    def start(self) -> int:
        """返回本段开始时已经完成的更新次数。"""
        return self.parent[1] + 1 if self.parent else 0

    @property
    def checkpoint(self) -> str:
        """返回固定预算结束点对应的权重文件名。"""
        return f"model_{self.start + self.iterations - 1}.pt"


@dataclass(frozen=True)
class StudyPlan:
    """约束独立种子、训练预算和分支关系。

    Attributes:
        seeds: 三个不同的正式训练种子。
        iterations: 每个完整训练的 PPO 更新次数。
        num_envs: 正式训练的并行环境数。
        evaluation_seed: 主评估首个种子。
        holdout_seed: 补充评估首个种子。
        audit_seed: 传感器验证种子。
        pilot_seed: 先导训练种子。
        pilot_envs: 先导并行环境数。
        pilot_iterations: 先导训练轮数。
        resume_iterations: 恢复验证轮数。
        branch_checkpoint: 敏感性分支共用的零基检查点。
        branch_iterations: 每个分支续训的轮数。
        save_interval: 周期性检查点间隔。
        expand_at_iteration: 指令课程推进轮次。
        progress_weight: 新增速度奖励的权重。
        angular_tracking_factor: 补充试验中的角速度奖励倍率。
        protocol: 原始实验 legacy 或六组消融 ablation。
    """

    seeds: tuple[int, ...]
    iterations: int
    num_envs: int
    evaluation_seed: int
    holdout_seed: int
    audit_seed: int
    pilot_seed: int
    pilot_envs: int
    pilot_iterations: int
    resume_iterations: int
    branch_checkpoint: int
    branch_iterations: int
    save_interval: int
    expand_at_iteration: int
    progress_weight: float
    angular_tracking_factor: float
    protocol: str = "legacy"

    def __post_init__(self) -> None:
        if self.protocol not in ("legacy", "ablation"):
            raise ValueError("对照实验协议仅支持 legacy 和 ablation")
        if (
            len(self.seeds) != 3
            or len(set(self.seeds)) != 3
            or self.pilot_seed in self.seeds
        ):
            raise ValueError("需要三个独立训练种子及不同的先导种子")
        if (
            min(
                *self.seeds,
                self.evaluation_seed,
                self.holdout_seed,
                self.audit_seed,
                self.pilot_seed,
            )
            < 0
            or abs(self.evaluation_seed - self.holdout_seed) < EPISODES
        ):
            raise ValueError("种子必须非负，主评估与补充评估不能重叠")
        if (
            min(
                self.iterations,
                self.num_envs,
                self.pilot_envs,
                self.pilot_iterations,
                self.resume_iterations,
                self.branch_iterations,
                self.save_interval,
            )
            < 1
        ):
            raise ValueError("训练规模和保存间隔必须为正")
        if (
            not 0 <= self.branch_checkpoint < self.iterations
            or self.branch_checkpoint % self.save_interval
        ):
            raise ValueError("敏感性分支需要一份实际保存的中期权重")

    def groups(self, holdout: bool = False) -> Iterator[tuple[str, tuple[Trial, ...]]]:
        """按历史轨迹的模型顺序生成同场景配对评估组。"""
        if self.protocol == "ablation":
            if holdout:
                raise ValueError("六组共用独立评估序列")
            for seed in self.seeds:
                yield (
                    f"main{seed}",
                    tuple(
                        Trial(m, seed, self.iterations, self.num_envs)
                        for m in ABLATION_METHODS
                    ),
                )
            return
        for seed in self.seeds:
            methods = HOLDOUT if holdout else METHODS
            label = f"holdout/{seed}" if holdout else f"main{seed}"
            yield (
                label,
                tuple(Trial(m, seed, self.iterations, self.num_envs) for m in methods),
            )
        if not holdout:
            yield (
                "smooth",
                tuple(
                    Trial(
                        m,
                        s,
                        self.branch_iterations,
                        self.num_envs,
                        (f"baseline{s}", self.branch_checkpoint),
                    )
                    for s in self.seeds
                    for m in SMOOTH
                ),
            )

    def training(self, balance: bool = False) -> Iterator[Trial]:
        """安排先导、续训、正式训练及敏感性分支，保证父权重先生成。"""
        if self.protocol == "ablation":
            if balance:
                raise ValueError("六组消融已包含角速度调权组")
            pilot = Trial(
                "pilot-reward_only",
                self.pilot_seed,
                self.pilot_iterations,
                self.pilot_envs,
            )
            yield pilot
            yield Trial(
                "resume-reward_only",
                self.pilot_seed,
                self.resume_iterations,
                self.pilot_envs,
                (pilot.name, self.pilot_iterations - 1),
            )
            # 复用配对评估的完整矩阵，已有终点由训练用例校验后跳过。
            for _, group in self.groups():
                yield from group
            return
        if balance:
            for _, group in self.groups(True):
                yield group[-1]
            return
        for i, (_, group) in enumerate(self.groups()):
            if i == 0:
                yield group[0]
                for mode in ("fixed", "drift"):
                    pilot = Trial(
                        f"pilot-{mode}",
                        self.pilot_seed,
                        self.pilot_iterations,
                        self.pilot_envs,
                    )
                    yield pilot
                    yield Trial(
                        f"resume-{mode}",
                        self.pilot_seed,
                        self.resume_iterations,
                        self.pilot_envs,
                        (pilot.name, pilot.iterations - 1),
                    )
                group = group[1:]
            yield from group
