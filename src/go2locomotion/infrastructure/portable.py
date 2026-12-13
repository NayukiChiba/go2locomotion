"""可在 CPU 部署的确定性 Actor，输入为未标准化的物理观测。"""

import hashlib
import json
import shutil

import torch
from torch import nn


class Actor(nn.Module):
    """与 RSL-RL 5.4.2 的经验归一化和确定性动作均值一致。"""

    def __init__(self, state):
        super().__init__()
        size = state["mlp.0.weight"].shape[1]
        if size not in (47, 48):
            raise ValueError("策略输入宽度不符")
        self.register_buffer("mean", state["obs_normalizer._mean"])
        self.register_buffer("std", state["obs_normalizer._std"])
        self.mlp = nn.Sequential(
            nn.Linear(size, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 12),
        )
        self.mlp.load_state_dict(
            {k[4:]: v for k, v in state.items() if k.startswith("mlp.")}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """按训练统计量标准化且不引入探索噪声。"""
        return self.mlp((x - self.mean) / (self.std + 0.01))


def load_actor(path, device="cpu"):
    """按权重元数据加载普通策略或携带辨识器的策略。"""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    net = Actor(weights["actor_state_dict"]).eval().to(device).requires_grad_(False)
    state = weights["infos"].get("adaptation")
    if (state is not None) != (net.mean.size(1) == 48):
        raise ValueError("缺少配套历史估计器或维数不匹配")
    return net, state


def export_policy(path, destination):
    """导出可移植模块及输入样例，复读校验动作。"""
    actor, state = load_actor(path)
    destination.mkdir(exist_ok=True, parents=True)
    shutil.copy2(path, destination / "model_499.pt")
    shutil.copy2(path.parent / "run.json", destination / "run.json")
    target = destination / "actor.jit"
    torch.jit.script(actor).save(str(target))
    jit = torch.jit.load(str(target), map_location="cpu")
    x = actor.mean + actor.std * torch.randn(
        32, actor.mean.size(1), generator=torch.Generator().manual_seed(42)
    )
    torch.testing.assert_close(jit(x), actor(x), rtol=0, atol=1e-5)
    if state:
        from .study.identification import network

        estimator = network(True)
        estimator.load_state_dict(state["history"])
        torch.jit.script(estimator.eval()).save(str(destination / "history.jit"))
        torch.save(
            {k: state[k] for k in ("mean", "avg", "scale", "window")},
            destination / "history_stats.pt",
        )
    info = dict(
        run=path.parent.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        input=x.shape[1],
        output=12,
        max_abs=float((jit(x) - actor(x)).abs().max()),
    )
    (destination / "policy.json").write_text(json.dumps(info, indent=2))
    print(info)
