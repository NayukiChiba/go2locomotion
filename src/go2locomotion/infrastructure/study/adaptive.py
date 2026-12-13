"""向策略附加摩擦预测，评价真值只用于监测。"""

import torch
from mjlab.rl import RslRlVecEnvWrapper

from .history import History


class AdaptiveWrapper(RslRlVecEnvWrapper):
    """保持 Critic 的原有观测与上游动作约定。"""

    def __init__(self, env, clip_actions, state):
        super().__init__(env, clip_actions)
        self.history = History(state, self.num_envs, self.device)
        self.step_id = 0
        self.cache = None
        feet = [
            i
            for i in range(env.sim.mj_model.ngeom)
            if env.sim.mj_model.geom(i).name.endswith("_foot_collision")
        ]
        if len(feet) != 4:
            raise ValueError("足端数量不符")
        self.labels = env.sim.model.geom_friction[:, feet[0], 0]
        self.stats = torch.zeros(3, device=self.device)

    def _augment(self, obs, done):
        value = self.history.update(obs["actor"], self.step_id, done)
        obs["actor"] = torch.cat([obs["actor"], value[:, None]], 1)
        valid = self.history.age >= self.history.size
        self.stats += torch.stack(
            [
                ((value - self.labels).abs() * valid).sum(),
                ((self.history.mean - self.labels).abs() * valid).sum(),
                valid.sum(),
            ]
        )
        self.cache = obs
        return obs

    def get_observations(self):
        """重复查询沿用当前输入，避免重新采噪。"""
        if self.cache is None:
            return self._augment(
                super().get_observations(),
                torch.ones_like(self.history.age, dtype=torch.bool),
            )
        return self.cache

    def reset(self):
        """全体重置时清空窗口。"""
        obs, extras = super().reset()
        self.step_id += 1
        return self._augment(
            obs, torch.ones_like(self.history.age, dtype=torch.bool)
        ), extras

    def step(self, actions):
        """按终止掩码更新历史。"""
        obs, rewards, dones, extras = super().step(actions)
        self.step_id += 1
        return self._augment(obs, dones.bool()), rewards, dones, extras
