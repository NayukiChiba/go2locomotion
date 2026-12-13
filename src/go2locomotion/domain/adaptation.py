"""摩擦辨识与策略选择的预注册验收规则。"""

import math
from statistics import mean


def identified(metrics, seeds=(107, 108, 109)):
    """每一个独立种子都需严格胜过两个基准。"""
    for seed in seeds:
        rows = [r for r in metrics if r["seed"] == seed and r["group"] == "all"]
        scores = {r["model"]: r["mae"] for r in rows}
        if (
            len(rows) != 3
            or set(scores) != {"mean", "single", "history"}
            or not all(math.isfinite(v) and v >= 0 for v in scores.values())
        ):
            raise ValueError("验证集指标不完整")
        if scores["history"] >= min(scores["mean"], scores["single"]):
            return False
    return True


def select_policy(rows):
    """基于预定配对条件选择策略，避免按最佳单种子选模型。"""

    def average(arm, scene, sensor=None, seed=None, key="xy_rmse"):
        return mean(
            float(r[key])
            for r in rows
            if r["arm"] == arm
            and r["scene"] == scene
            and (sensor is None or r["sensor"] == sensor)
            and (seed is None or r["seed"] == seed)
        )

    if any(
        average("live", "friction") >= average(other, "friction")
        for other in ("mean", "balance")
    ):
        return "progress"
    for seed in (42, 43, 44):
        if average("live", "flat", "drift", seed) >= average(
            "progress", "flat", "drift", seed
        ):
            return "progress"
    for sensor in ("clean", "drift"):
        for scene in ("flat", "push", "slope"):
            for key in ("completed", "recovery") if scene == "push" else ("completed",):
                if average("live", scene, sensor, key=key) < average(
                    "progress", scene, sensor, key=key
                ):
                    return "progress"
    return "adaptive"
