"""离线拟合因果摩擦估计器，独立轨迹仅在定型后评分。"""

import csv
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from go2locomotion.domain.adaptation import identified


def network(history):
    """构建历史卷积或单帧基准，输出一个连续标量。"""
    if history:
        return nn.Sequential(
            nn.Conv1d(47, 32, 5),
            nn.ELU(),
            nn.Conv1d(32, 32, 5),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 1),
        )
    return nn.Sequential(
        nn.Linear(47, 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 1)
    )


def save_table(path, rows):
    """按一致列序写入统计表。"""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identify(root, cfg):
    """训练集每十条保留一条做早停，独立种子仅用于最终判定。"""
    if (root / "gate.json").exists():
        raise FileExistsError("已有辨识结果，请指定新批次")
    start = perf_counter()
    torch.manual_seed(cfg.seed)
    device = "cuda"
    path = root / "samples.npz"
    raw = np.load(path)
    design = raw["design"]
    truth = raw["truth"]
    steps, n, _ = truth.shape
    h = cfg.history
    expected = [
        (p, m, s, i)
        for p in cfg.policies
        for m in cfg.friction
        for s in (*cfg.fit, *cfg.validation)
        for i in range(10)
    ]
    if set(cfg.fit) & set(cfg.validation) or not np.array_equal(design, expected):
        raise ValueError("采集轨迹重复、缺失或跨集")
    valid = truth[:, :, 7].cumsum(0) == 0
    fit = np.isin(design[:, 2], cfg.fit)
    train = fit & (design[:, 3] != 9)
    dev = fit & ~train
    test = ~fit
    data = torch.as_tensor(raw["observations"], device=device)
    labels = torch.as_tensor(design[:, 1], dtype=torch.float32, device=device)
    center = float(labels[train].mean())
    std, avg = torch.std_mean(data[valid & train], dim=0)
    scale = std.clamp_min(0.01)
    windows = ((data - avg) / scale).unfold(0, h, 1)

    def indices(mask, stride):
        t, i = np.where(
            valid[h - 1 :] & mask & (np.arange(steps - h + 1)[:, None] % stride == 0)
        )
        return torch.as_tensor(np.stack([t, i], 1), device=device)

    tr, stop, held = (
        indices(train, cfg.stride),
        indices(dev, cfg.stride),
        indices(test, 1),
    )
    stamp = held[:, 0].cpu().numpy() + h - 1
    col = held[:, 1].cpu().numpy()
    errors, epochs = [], []
    payload = {"mean": center, "avg": avg, "scale": scale, "window": h}
    predictions = {"mean": np.full(len(col), center)}
    for name in ("single", "history"):
        net = network(name == "history").to(device)
        optim = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)

        def predict(idx):
            x = windows[idx[:, 0], idx[:, 1]]
            return net(x if name == "history" else x[:, :, -1]).flatten()

        best = float("inf")
        checkpoint = None
        for epoch in range(cfg.epochs):
            loss_sum = torch.tensor(0.0, device=device)
            for idx in tr[torch.randperm(len(tr), device=device)].split(cfg.batch_size):
                optim.zero_grad()
                loss = (predict(idx) - labels[idx[:, 1]]).square().mean()
                loss.backward()
                optim.step()
                loss_sum += loss.detach() * len(idx)
            with torch.no_grad():
                score = float((predict(stop) - labels[stop[:, 1]]).square().mean())
            epochs.append(
                dict(
                    model=name,
                    epoch=epoch + 1,
                    mse=float(loss_sum / len(tr)),
                    dev_mse=score,
                )
            )
            print(epochs[-1], flush=True)
            if score < best:
                checkpoint = {
                    k: v.detach().clone() for k, v in net.state_dict().items()
                }
                best, last = score, epoch
            elif checkpoint is None or epoch - last >= cfg.patience:
                break
        net.load_state_dict(checkpoint)
        payload[name] = checkpoint
        with torch.no_grad():
            predictions[name] = (
                torch.cat([predict(b) for b in held.split(2048)]).cpu().numpy()
            )
    np.savez_compressed(
        root / "validation.npz",
        step=stamp,
        column=col,
        target=design[col, 1],
        **predictions,
    )
    torch.save(payload, root / "estimator.pt")
    save_table(root / "epochs.csv", epochs)
    for seed in cfg.validation:
        groups = {"all": np.ones(len(col), bool)}
        groups.update({f"mu-{m}": design[col, 1] == m for m in cfg.friction})
        groups.update({f"segment-{j + 1}": stamp // 200 == j for j in range(5)})
        groups.update(
            {f"feet-{j}": truth[stamp, col, 9:].sum(1) == j for j in range(5)}
        )
        for group, mask in groups.items():
            use = mask & (design[col, 2] == seed)
            if not use.any():
                continue
            for name, pred in predictions.items():
                err = pred[use] - design[col[use], 1]
                errors.append(
                    dict(
                        seed=seed,
                        group=group,
                        model=name,
                        n=len(err),
                        mae=float(abs(err).mean()),
                        rmse=float(np.sqrt((err**2).mean())),
                    )
                )
    save_table(root / "errors.csv", errors)
    # 站点顺序 FR FL RR RL，接触顺序 FL FR RL RR。
    slip = raw["slip"][:, :, [1, 0, 3, 2]]
    contacts = raw["contacts"]
    audit = []
    for m in cfg.friction:
        active = valid & (design[:, 1] == m)
        speed = slip[active][truth[active][:, 9:] > 0]
        effective = contacts[design[contacts[:, 0].astype(int), 1] == m, 1]
        if not len(speed) or not len(effective) or not np.allclose(effective, m):
            raise ValueError("未观测到预期足地接触")
        audit.append(
            dict(
                mu=m,
                actual=float(effective.mean(dtype=float)),
                contacts=len(effective),
                slip_m_s=float(speed.mean()),
            )
        )
    if len(set(a["slip_m_s"] for a in audit)) != len(audit):
        raise ValueError("不同标签滑移没有区分度")
    result = dict(
        passed=identified(errors, cfg.validation),
        seconds=perf_counter() - start,
        audit=audit,
        windows=[len(tr), len(stop), len(held)],
        warmup=h - 1,
        mean=center,
        early_terminations=int((~valid[-1]).sum()),
        hashes={
            p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
            for p in root.iterdir()
            if p.is_file() and p.suffix in (".npz", ".pt", ".csv")
        },
    )
    (root / "gate.json").write_text(json.dumps(result, indent=2))
    print(result)
