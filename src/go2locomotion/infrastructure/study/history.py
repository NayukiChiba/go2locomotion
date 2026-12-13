"""每条环境流单独维护在线历史，冻结拟合阶段的归一化统计。"""

import torch

from .identification import network


class History:
    """读取当前帧和过去帧，重置与新观测在同一调用内生效。"""

    def __init__(self, state, n, device):
        self.model = network(True)
        self.model.load_state_dict(state["history"])
        self.model.to(device).eval().requires_grad_(False)
        self.mean = state["mean"]
        self.avg = state["avg"].to(device)
        self.scale = state["scale"].to(device)
        self.size = state["window"]
        self.buffer = torch.zeros(n, 47, self.size, device=device)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.last = None

    @torch.no_grad()
    def update(self, frame, step, done):
        """同一控制步只更新一次。"""
        if self.last == step:
            return self.value
        self.last = step
        self.age.masked_fill_(done, 0)
        self.buffer.masked_fill_(done[:, None, None], 0)
        self.buffer = self.buffer.roll(-1, 2)
        self.buffer[:, :, -1] = (frame - self.avg) / self.scale
        self.age += 1
        self.value = torch.where(
            self.age >= self.size, self.model(self.buffer).flatten(), self.mean
        )
        return self.value
