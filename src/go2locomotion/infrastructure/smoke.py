"""在干净的 mjlab 进程中用同一批输入比较上游与导出策略。"""

import json
from dataclasses import asdict

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_rl_cfg
from tensordict import TensorDict

from go2locomotion.domain.study import COMMANDS, STEPS
from go2locomotion.domain.study_metrics import score_episode

from .study.evaluation import DEVICE, TASK, _sensor_sequences, scenario_config


@torch.no_grad()
def smoke(folder, *, result_dir):
    """从 folder 加载策略，逐帧比对 RSL-RL 参考动作并将结果写入 result_dir。"""
    info = json.loads((folder / "policy.json").read_text())
    actor = torch.jit.load(str(folder / "actor.jit"), map_location="cpu").eval()
    trace = []
    env = ManagerBasedRlEnv(
        cfg=scenario_config(False, 1, 89000, trace), device=DEVICE, render_mode=None
    )
    try:
        if info["input"] == 48:
            from .study.adaptive import AdaptiveWrapper

            state = torch.load(
                folder / "model_499.pt", map_location="cpu", weights_only=True
            )["infos"]["adaptation"]
            wrapper = AdaptiveWrapper(env, None, state)
        else:
            wrapper = RslRlVecEnvWrapper(env)
        runner = MjlabOnPolicyRunner(wrapper, asdict(load_rl_cfg(TASK)), device=DEVICE)
        runner.load(
            str(folder / "model_499.pt"), load_cfg={"actor": True}, map_location=DEVICE
        )
        reference = runner.get_inference_policy("cpu").eval()
        obs, _ = env.reset()
        cmd = env.command_manager.get_command("twist")
        noise = _sensor_sequences(89000)
        targets = torch.tensor(COMMANDS, device=DEVICE)
        worst = 0.0
        if info["input"] == 48:
            from .study.history import History

            online = History(state, 1, "cpu")
            online.model = torch.jit.load(
                str(folder / "history.jit"), map_location="cpu"
            )
        for t in range(STEPS):
            cmd[:] = targets[t // 200]
            x = obs["actor"].clone()
            x[:, 6:9] = cmd
            x = (x + noise[t, :1]).cpu()
            if info["input"] == 48:
                estimate = online.update(x, t, torch.tensor([t == 0]))
                x = torch.cat([x, estimate[:, None]], 1)
            a = actor(x)
            ref = reference(TensorDict({"actor": x}, batch_size=[1]))
            torch.testing.assert_close(a, ref, atol=1e-5, rtol=0)
            worst = max(worst, float((a - ref).abs().max()))
            obs, _, done, _, _ = env.step(a.to(DEVICE))
            if done.any():
                break
        data = torch.stack(trace).cpu().numpy()[:, 0]
        score = score_episode(data.tolist(), "flat")
        if not score["completed"]:
            raise RuntimeError("导出模型未完成独立验证回合")
        report = dict(
            run=info["run"],
            sha256=info["sha256"],
            eval_seed=89000,
            frames=len(trace),
            max_abs=worst,
            **score,
        )
        result_dir.mkdir(parents=True, exist_ok=True)
        np.save(result_dir / "smoke.npy", data)
        (result_dir / "smoke.json").write_text(json.dumps(report, indent=2))
        print(report)
    finally:
        env.close()
