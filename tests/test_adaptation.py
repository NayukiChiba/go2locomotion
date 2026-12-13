"""独立检查辨识门槛、历史窗口、导出和选择逻辑。"""

from itertools import product

import pytest

from go2locomotion.domain.adaptation import identified, select_policy


def test_validation_is_strict_per_seed():
    rows = [
        dict(seed=s, group="all", model=m, mae=v)
        for s in (107, 108, 109)
        for m, v in (("mean", 0.33), ("single", 0.15), ("history", 0.04))
    ]
    assert identified(rows)
    rows[-1]["mae"] = 0.15
    assert not identified(rows)
    with pytest.raises(ValueError):
        identified(rows[:-1])


def test_policy_requires_both_controls_and_recovery():
    rows = [
        dict(
            arm=arm,
            scene=scene,
            seed=seed,
            sensor=sensor,
            completed=1,
            recovery=1,
            xy_rmse=0.1 if arm == "live" else 0.2,
        )
        for arm, scene, seed, sensor in product(
            ("balance", "progress", "live", "mean"),
            ("flat", "slope", "push", "friction"),
            (42, 43, 44),
            ("clean", "drift"),
        )
    ]
    assert select_policy(rows) == "adaptive"
    for key, scene, score in [
        ("recovery", "push", 0),
        ("completed", "slope", 0),
        ("xy_rmse", "flat", 0.2),
        ("xy_rmse", "friction", 1.0),
    ]:
        trial = [
            {**r, key: score}
            if r["scene"] == scene and r["arm"] == "live" and r["seed"] == 44
            else r
            for r in rows
        ]
        assert select_policy(trial) == "progress"


def test_online_history_is_causal_and_reset_is_local():
    torch = pytest.importorskip("torch")
    from go2locomotion.infrastructure.study.history import History
    from go2locomotion.infrastructure.study.identification import network

    torch.manual_seed(42)
    state = dict(
        history=network(True).state_dict(),
        window=50,
        avg=torch.zeros(47),
        scale=torch.ones(47),
        mean=0.9,
    )
    history = History(state, 2, "cpu")
    x = torch.randn(52, 2, 47)
    for i, frame in enumerate(x[:50]):
        value = history.update(frame, i, torch.zeros(2, dtype=torch.bool))
        if i < 49:
            assert torch.allclose(value, torch.tensor([0.9, 0.9]))
    expected = history.model(x[:50].permute(1, 2, 0)).flatten()
    torch.testing.assert_close(value, expected)
    assert history.update(x[-1], 49, torch.ones(2, dtype=torch.bool)) is value
    new = history.update(x[50], 50, torch.tensor([True, False]))
    assert history.age.tolist() == [1, 51]
    assert new[0] == pytest.approx(0.9)
    torch.testing.assert_close(new[1], history.model(x[1:51].permute(1, 2, 0))[1, 0])
    assert not history.buffer[0, :, :-1].any()


@pytest.mark.parametrize("size", [47, 48])
def test_joint_checkpoint_and_portable_actions(tmp_path, size):
    torch = pytest.importorskip("torch")
    from go2locomotion.infrastructure.portable import load_actor
    from go2locomotion.infrastructure.study.identification import network

    state = {
        "obs_normalizer._mean": torch.zeros(1, size),
        "obs_normalizer._std": torch.ones(1, size),
    }
    for j, (n, m) in enumerate(
        zip((size, 512, 256, 128), (512, 256, 128, 12), strict=True)
    ):
        state[f"mlp.{2 * j}.weight"] = torch.randn(m, n) * 0.01
        state[f"mlp.{2 * j}.bias"] = torch.randn(m)
    ckpt = dict(actor_state_dict=state, infos={})
    path = tmp_path / "weights.pt"
    torch.save(ckpt, path)
    if size == 48:
        with pytest.raises(ValueError):
            load_actor(path)
        ckpt["infos"]["adaptation"] = {
            "history": network(True).state_dict(),
            "window": 50,
        }
        torch.save(ckpt, path)
    net, extra = load_actor(path)
    assert (extra is not None) == (size == 48)
    x = torch.randn(8, size)
    jit = torch.jit.script(net)
    assert jit(x).shape == (8, 12)
    torch.testing.assert_close(jit(x), net.mlp(x / 1.01))
