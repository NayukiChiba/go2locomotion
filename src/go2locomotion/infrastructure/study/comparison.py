"""冻结三组策略，在相同噪声、指令和地形下检验摩擦估计的控制价值。"""

import hashlib
import json
from statistics import mean, variance

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from go2locomotion.domain.adaptation import select_policy
from go2locomotion.domain.study import (
    COMMANDS,
    EPISODES,
    PUSH_SPEED,
    PUSH_STEP,
    SENSORS,
    STEPS,
)
from go2locomotion.domain.study_metrics import score_episode

from ..portable import load_actor
from .collection import contact_sample, set_friction
from .evaluation import DEVICE, _sensor_sequences, scenario_config
from .history import History
from .identification import save_table


def _blocks(root, source, cfg, friction):
    for seed in cfg.policies:
        for arm in (
            ("balance", "live", "mean")
            if friction
            else ("balance", "live", "mean", "progress")
        ):
            path = (
                root / f"adaptive{seed}"
                if arm in ("mean", "live")
                else source / f"{arm}{seed}"
            ) / "model_499.pt"
            net, state = load_actor(path, DEVICE)
            if (
                state
                and state["digest"]
                != hashlib.sha256((root / "estimator.pt").read_bytes()).hexdigest()
            ):
                raise ValueError("策略与估计器不配套")
            yield (
                dict(
                    arm=arm,
                    seed=seed,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ),
                net,
                state,
            )


@torch.no_grad()
def _test(root, source, cfg, name):
    friction = name == "friction"
    scenes = (
        ["friction"] * 3
        if friction
        else ["flat", "push"]
        if name == "level"
        else ["slope"]
    )
    blocks = list(_blocks(root, source, cfg, friction))
    seed = cfg.friction_test if friction else cfg.scene_test
    noise = _sensor_sequences(seed)
    width = len(scenes) * len(SENSORS) * EPISODES
    n = width * len(blocks)
    trace = []
    env = ManagerBasedRlEnv(
        cfg=scenario_config(name == "slope", n, seed, trace),
        device=DEVICE,
        render_mode=None,
    )
    try:
        ids = torch.arange(n, device=DEVICE)
        if friction:
            labels = (
                torch.tensor(cfg.friction, device=DEVICE)
                .repeat_interleave(2 * EPISODES)
                .repeat(len(blocks))
            )
            feet = set_friction(env, labels)
        else:
            foot = next(
                i
                for i in range(env.sim.mj_model.ngeom)
                if env.sim.mj_model.geom(i).name.endswith("_foot_collision")
            )
            labels = torch.full(
                (n,), float(env.sim.mj_model.geom_friction[foot, 0]), device=DEVICE
            )
        obs, _ = env.reset()
        robot = env.scene["robot"]
        cmd = env.command_manager.get_command("twist")
        targets = torch.tensor(COMMANDS, device=DEVICE)
        histories = [
            History(s, width, DEVICE) if meta["arm"] == "live" else None
            for meta, _, s in blocks
        ]
        done = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        timings = [[] for _ in blocks]
        estimates = []
        poses = []
        for t in range(STEPS):
            cmd[:] = targets[t // 200]
            x = obs["actor"].clone()
            x[:, 6:9] = cmd
            x += noise[t].repeat(len(blocks) * len(scenes), 1)
            actions = []
            estimates_t = []
            for j, (meta, net, state) in enumerate(blocks):
                b = x[j * width : (j + 1) * width]
                begin, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                begin.record()
                if state:
                    val = (
                        histories[j].update(b, t, done[j * width : (j + 1) * width])
                        if histories[j]
                        else b.new_full((width,), state["mean"])
                    )
                    b = torch.cat([b, val[:, None]], 1)
                actions.append(net(b))
                end.record()
                timings[j].append((begin, end))
                estimates_t.append(val if state else b.new_zeros(width))
            estimates.append(torch.cat(estimates_t))
            if name == "level" and t == PUSH_STEP:
                push = ids[ids % width >= 2 * EPISODES]
                v = torch.cat(
                    [robot.data.root_link_lin_vel_b, robot.data.root_link_ang_vel_b], 1
                )[push]
                v[:, 1] += PUSH_SPEED * (1 - 2 * (push % 2))
                robot.write_root_link_velocity_b_to_sim(v, env_ids=push)
            if t % 5 == 0:
                poses.append(env.sim.data.qpos[::EPISODES].clone())
            obs, _, term, trunc, _ = env.step(torch.cat(actions))
            done = term | trunc
            if friction and t % 100 == 50:
                world, mu = contact_sample(env, feet)
                torch.testing.assert_close(labels[world], mu)
        traces = torch.stack(trace).cpu().numpy()
        values = torch.stack(estimates).cpu().numpy()
        truth = labels.cpu().numpy()
        np.savez_compressed(
            root / f"{name}.npz",
            trace=traces,
            qpos=torch.stack(poses).cpu().numpy(),
            pred=values,
            mu=truth,
        )
        latencies = [
            mean(a.elapsed_time(b) for a, b in group[50:]) for group in timings
        ]
        rows = []
        for i in range(n):
            j = i // width
            meta = blocks[j][0]
            scene = scenes[(i % width) // (2 * EPISODES)]
            metrics = score_episode(traces[:, i].tolist(), scene)
            stop = round(metrics["duration_s"] / 0.02)
            err = values[cfg.history - 1 : stop, i] - truth[i]
            rows.append(
                dict(
                    **meta,
                    scene=scene,
                    sensor=SENSORS[(i // EPISODES) % 2],
                    eval_seed=seed + i % EPISODES,
                    mu=round(float(truth[i]), 3),
                    mae=float(abs(err).mean()) if blocks[j][2] and len(err) else "",
                    batch_ms=latencies[j],
                    batch=width,
                    trace=name,
                    column=i,
                    **metrics,
                )
            )
        print(name, len(rows), flush=True)
        return rows
    finally:
        env.close()


def compare(root, source, cfg):
    """生成逐回合清单、跨种子均值和样本方差。"""
    if (root / "selection.json").exists():
        raise FileExistsError("已有闭环结果，请指定新批次")
    rows = [
        row
        for name in ("friction", "level", "slope")
        for row in _test(root, source, cfg, name)
    ]
    save_table(root / "comparison.csv", rows)
    summary = []
    for scene, sensor, arm, mu in sorted(
        {(r["scene"], r["sensor"], r["arm"], r["mu"]) for r in rows}
    ):
        group = [
            r
            for r in rows
            if (r["scene"], r["sensor"], r["arm"], r["mu"]) == (scene, sensor, arm, mu)
        ]
        result = dict(scene=scene, sensor=sensor, arm=arm, mu=mu)
        for key in (
            "xy_rmse",
            "yaw_rmse",
            "tilt_rmse_deg",
            "completed",
            "recovery",
            "mae",
            "batch_ms",
        ):
            values = [
                [r[key] for r in group if r["seed"] == s and r[key] != ""]
                for s in cfg.policies
            ]
            if all(values):
                avg = list(map(mean, values))
                result[key] = mean(avg)
                result[key + "_var"] = variance(avg)
            else:
                result[key] = result[key + "_var"] = ""
        summary.append(result)
    save_table(root / "statistics.csv", summary)
    decision = dict(selected=select_policy(rows), seed=42, episodes=len(rows))
    (root / "selection.json").write_text(json.dumps(decision, indent=2))
    print(decision)
