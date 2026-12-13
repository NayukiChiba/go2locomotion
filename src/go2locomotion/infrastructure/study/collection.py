"""以冻结的三份策略同步采集接触、滑移和可部署观测。"""

import hashlib
import json
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_rl_cfg

from go2locomotion.domain.study import COMMANDS, EPISODES, PUSH_SPEED, PUSH_STEP, STEPS

from .evaluation import DEVICE, TASK, scenario_config


def set_friction(env, values):
    """逐环境赋值并检查四足共享系数是否实际写入。"""
    feet = [
        i
        for i in range(env.sim.mj_model.ngeom)
        if env.sim.mj_model.geom(i).name.endswith("_foot_collision")
    ]
    if len(feet) != 4:
        raise ValueError("未找到四个足端碰撞体")
    env.sim.expand_model_fields(("geom_friction",))
    field = env.sim.model.geom_friction
    field[:, feet, 0] = values[:, None]
    torch.testing.assert_close(field[:, feet, 0], values[:, None].expand(-1, 4))
    return feet


def contact_sample(env, feet):
    """读取 Warp 活跃的足地接触和切向摩擦。"""
    data = env.sim.wp_data
    n = int(wp.to_torch(data.nacon)[0])
    c = data.contact
    ids = wp.to_torch(c.geom)[:n]
    ground = [
        i
        for i in range(env.sim.mj_model.ngeom)
        if env.sim.mj_model.geom(i).type[0] == 0
    ]
    mask = torch.isin(ids, torch.tensor(feet, device=DEVICE)).any(1) & torch.isin(
        ids, torch.tensor(ground, device=DEVICE)
    ).any(1)
    return wp.to_torch(c.worldid)[:n][mask].long(), wp.to_torch(c.friction)[:n][mask, 0]


def gather(root, source, cfg):
    """保存完整轨迹。早停后不再纳入重置产生的样本。"""
    start = perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "samples.npz").exists():
        raise FileExistsError("请指定空采集目录")
    design = np.array(
        [
            (p, m, s, i)
            for p in cfg.policies
            for m in cfg.friction
            for s in (*cfg.fit, *cfg.validation)
            for i in range(EPISODES)
        ]
    )
    count = len(design)
    labels = torch.tensor(design[:, 1], device=DEVICE, dtype=torch.float32)
    streams = {}
    for _, _, s, i in design:
        if (s, i) in streams:
            continue
        rng = np.random.default_rng([int(s), int(i)])
        streams[s, i] = rng.uniform(-1, 1, (STEPS, 47)).astype("f") * np.repeat(
            [0.2, 0.05, 0, 0.01, 1.5, 0], [3, 3, 5, 12, 12, 12]
        )
    noise = torch.tensor(
        np.stack([streams[s, i] for _, _, s, i in design], axis=1),
        device=DEVICE,
        dtype=torch.float32,
    )
    trace = []
    env = ManagerBasedRlEnv(
        cfg=scenario_config(False, count, cfg.fit[0], trace),
        device=DEVICE,
        render_mode=None,
    )
    try:
        from copy import deepcopy

        runner = MjlabOnPolicyRunner(
            RslRlVecEnvWrapper(env), asdict(load_rl_cfg(TASK)), device=DEVICE
        )
        policies = []
        hashes = {}
        for seed in cfg.policies:
            path = source / f"balance{seed}" / "model_499.pt"
            runner.load(str(path), load_cfg={"actor": True}, map_location=DEVICE)
            policies.append(deepcopy(runner.get_inference_policy(DEVICE)).eval())
            hashes[path.parent.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        feet = set_friction(env, labels)
        obs, _ = env.reset()
        robot = env.scene["robot"]
        sites = robot.find_sites(["FR", "FL", "RR", "RL"], preserve_order=True)[0]
        cmd = env.command_manager.get_command("twist")
        targets = torch.tensor(COMMANDS, device=DEVICE)
        frames, slips, actual = [], [], []
        from tensordict import TensorDict

        with torch.no_grad():
            for t in range(STEPS):
                cmd[:] = targets[t // 200]
                x = obs["actor"].clone()
                x[:, 6:9] = cmd
                x += noise[t]
                frames.append(x)
                a = torch.cat(
                    [
                        p(TensorDict({"actor": b}, batch_size=[len(b)]))
                        for p, b in zip(policies, x.chunk(len(policies)), strict=True)
                    ]
                )
                if t == PUSH_STEP:
                    ids = torch.arange(count, device=DEVICE)
                    v = torch.cat(
                        (
                            robot.data.root_link_lin_vel_b,
                            robot.data.root_link_ang_vel_b,
                        ),
                        1,
                    )
                    v[:, 1] += PUSH_SPEED * (1 - 2 * (ids % 2))
                    robot.write_root_link_velocity_b_to_sim(v, env_ids=ids)
                obs, *_ = env.step(a)
                slips.append(robot.data.site_lin_vel_w[:, sites, :2].norm(dim=2))
                if t % 20 == 10:
                    world, mu = contact_sample(env, feet)
                    torch.testing.assert_close(labels[world], mu)
                    actual.append(torch.stack([world.float(), mu], 1))
        contacts = torch.cat(actual).cpu().numpy()
        if len(np.unique(contacts[:, 1])) != len(cfg.friction):
            raise RuntimeError("接触系数未覆盖各档")
        logs = torch.stack(trace).cpu().numpy()
        slip = torch.stack(slips).cpu().numpy()
        data = {
            "design": design,
            "observations": torch.stack(frames).cpu().numpy(),
            "truth": logs,
            "slip": slip,
            "contacts": contacts,
        }
        np.savez_compressed(root / "samples.npz", **data)
        meta = dict(
            seconds=perf_counter() - start,
            weights=hashes,
            episodes=count,
            feet=feet,
            contact_counts=np.unique(contacts[:, 1], return_counts=True)[1].tolist(),
        )
        (root / "collection.json").write_text(json.dumps(meta, indent=2))
        print(meta)
    finally:
        env.close()
