"""用小型合成数据检验消融实验矩阵、分段评分和断点备份。"""

import hashlib
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import Mock

import pytest

from go2locomotion.api.go2_study import _plan
from go2locomotion.application.use_cases.study import _paired_rows, run_study
from go2locomotion.domain.study import (
    ABLATION_METHODS,
    EPISODES,
    PUSH_STEP,
    SCENES,
    SENSORS,
    STEPS,
)
from go2locomotion.domain.study_metrics import (
    METRICS,
    ablation_contrasts,
    aggregate,
    command_segments,
    score_episode,
    sustained_recovery,
)
from go2locomotion.infrastructure.study.storage import FileStudyStore
from go2locomotion.launchers import cli


def test_ablation_schedule():
    plan = _plan("ablation")
    assert plan.evaluation_seed == 86000
    pilot, resume, *formal = plan.training()
    assert pilot.seed == resume.seed == 103
    assert resume.parent == (pilot.name, 5)
    assert resume.checkpoint == "model_9.pt"
    assert (resume.start + resume.iterations) * resume.num_envs * 24 == 15360
    assert len(formal) == 18
    assert formal == [trial for _, group in plan.groups() for trial in group]
    reward = [trial for trial in formal if trial.reward_only]
    assert [trial.name for trial in reward] == [
        "reward_only42",
        "reward_only43",
        "reward_only44",
    ]
    for trial in reward:
        assert trial.mode == "baseline" and trial.experiment == "go2_reward_only"
        assert trial.checkpoint == "model_499.pt"
        assert trial.iterations * trial.num_envs * 24 == 6144000
    groups = list(plan.groups())
    assert len(groups) == 3
    for (_, group), trial in zip(groups, reward, strict=True):
        assert tuple(t.method for t in group) == ABLATION_METHODS
        assert group[3] == trial
        assert group[4].mode == group[5].mode == "drift"
    with pytest.raises(ValueError):
        replace(plan, protocol="other")
    with pytest.raises(ValueError):
        run_study("run", plan, Path("unused"), Mock())


def test_prepare_cli(monkeypatch):
    study = Mock()
    monkeypatch.setattr(cli, "run_go2_study", study)
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "ablation", "prepare", "--reference", "old"],
    )
    cli.run_cli()
    study.assert_called_once_with(
        stage="prepare", study=None, protocol="ablation", reference=Path("old")
    )


def test_factorial_contrasts_separate_sensor_from_method():
    seeds = _plan("ablation").seeds
    values = dict(baseline=10, fixed=8, drift=9, reward_only=6, progress=3, balance=4)
    rows = []
    for scene, sensor, method, seed, index in product(
        SCENES, SENSORS, ABLATION_METHODS, seeds, range(EPISODES)
    ):
        value = values[method] + (2 if sensor == "drift" else 0) + index
        row = dict.fromkeys(METRICS, value)
        if scene != "push" or seed == 42:
            row["recovery_s"] = ""
        rows.append(dict(scene=scene, sensor=sensor, method=method, seed=seed, **row))
    by_seed, summary, paired = aggregate(rows, seeds, protocol="ablation")
    assert (len(rows), len(by_seed), len(summary)) == (1080, 108, 36)
    assert {
        r["mean"]
        for r in paired
        if r["contrast"] == "reward_only-baseline" and r["metric"] == "xy_rmse"
    } == {-4}
    effects = ablation_contrasts(by_seed, seeds)
    subset = [r for r in effects if r["scene"] == "push" and r["metric"] == "xy_rmse"]
    assert len(subset) == 8
    assert {
        (r["sensor"], r["mean"]) for r in subset if r["contrast"] == "interaction"
    } == {("drift", -2), ("clean", -2)}
    assert {
        (r["method"], r["mean"]) for r in subset if r["contrast"] == "drift-clean"
    } == {(m, 2) for m in ABLATION_METHODS}
    assert all(r["d42"] == "" for r in effects if r["metric"] == "recovery_s")
    with pytest.raises(ValueError, match="回合数"):
        aggregate(rows[:-1], seeds, protocol="ablation")


def test_pairing_rejects_repeated_missing_and_wrong_model():
    plan = _plan("ablation")
    trial = next(plan.groups())[1][3]
    models = {trial.name: (trial, "correct")}
    row = dict.fromkeys(METRICS, "1")
    row.update(
        run=trial.name, checkpoint=trial.checkpoint, seed=trial.seed, sha256="correct"
    )
    records = [
        dict(row, scene=scene, sensor=sensor, eval_seed=plan.evaluation_seed + i)
        for scene, sensor, i in product(SCENES, SENSORS, range(EPISODES))
    ]
    assert len(_paired_rows(records, models, plan.evaluation_seed)) == 60
    for bad in [
        records[:-1],
        records + [records[0]],
        [dict(records[0], sha256="wrong"), *records[1:]],
    ]:
        with pytest.raises(ValueError):
            _paired_rows(bad, models, plan.evaluation_seed)


def test_incomplete_segment_and_late_push_recovery():
    trace = [[0.0] * 13 for _ in range(STEPS)]
    for row in trace[PUSH_STEP : PUSH_STEP + 126]:
        row[5] = 0.15
    assert sustained_recovery(trace) == pytest.approx(3.02)
    assert score_episode(trace, "push")["recovery"] == 0
    trace[208][7] = 1
    trace[209][4] = 100
    first, second, third, *_ = command_segments(trace)
    assert first["last_second_bias"] == pytest.approx(-0.4)
    assert second["steps"] == 9 and second["overshoot"] == 0
    assert second["first_second_mae"] == second["last_second_bias"] == ""
    assert third["steps"] == 0 and third["xy_rmse"] == ""
    assert sustained_recovery(trace) == ""


def test_backup_checkpoint_is_idempotent_and_rejects_conflicts(tmp_path, monkeypatch):
    target = tmp_path / "drive"
    with pytest.raises(RuntimeError):
        FileStudyStore.check_archive(target)
    monkeypatch.setattr(
        FileStudyStore,
        "check_archive",
        staticmethod(lambda path: path.mkdir(exist_ok=True)),
    )
    source = tmp_path / "model_50.pt"
    source.write_bytes(b"checkpoint")
    for _ in range(2):
        FileStudyStore.backup_checkpoint(source, target)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    assert (
        target / "model_50.pt.sha256"
    ).read_text().strip() == checksum + "  model_50.pt"
    assert not list(target.glob("*.partial"))
    source.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        FileStudyStore.backup_checkpoint(source, target)
    assert (target / source.name).read_bytes() == b"checkpoint"


def test_ablation_archive_reproduces_six_groups():
    """仅从版本库中的小表重算正式批次，拒绝混入开发序列。"""
    import csv

    batch = "go2study-m3-20261213-01"
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    root = outputs / "figures" / batch / "results"

    def rows(file):
        with file.open(newline="") as stream:
            return list(csv.DictReader(stream))

    index = outputs / "runs" / batch
    files = {
        line[66:]: line[:64] for line in (index / "SHA256SUMS").read_text().splitlines()
    }
    for file in [*root.glob("*.csv"), *root.glob("*.png"), index / "swanlab.csv"]:
        content = file.read_bytes()
        if file.suffix == ".csv":
            content = content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        key = "results/" + file.name if file.parent == root else file.name
        assert hashlib.sha256(content).hexdigest() == files[key]
    new = rows(index / "swanlab.csv")
    assert len(new) == 5
    assert sum(int(r["env_steps"]) for r in new) == 18_432_000 + 15_360
    assert new[1]["parent_run_id"] == new[0]["swanlab_id"]
    old = rows(outputs / "runs" / "go2study-20261212-121328" / "swanlab.csv")
    models = {r["run"]: r["sha256"] for r in new + old}
    runs = rows(root / "runs.csv")
    assert len(runs) == len({r["sha256"] for r in runs}) == 18
    assert all(models[r["run"]] == r["sha256"] for r in runs)
    episodes = rows(root / "episodes.csv")
    keys = {(r["run"], r["scene"], r["sensor"], r["eval_seed"]) for r in episodes}
    assert len(keys) == len(episodes) == 1080
    assert {int(k[-1]) for k in keys} == set(range(86000, 86010))
    assert all(models[r["run"]] == r["sha256"] for r in episodes)
    seeds = (42, 43, 44)
    by_seed, summary, paired = aggregate(episodes, seeds, protocol="ablation")
    for name, records in [
        ("per_seed", by_seed),
        ("summary", summary),
        ("paired", paired),
        ("effects", ablation_contrasts(by_seed, seeds)),
    ]:
        for record, saved in zip(records, rows(root / (name + ".csv")), strict=True):
            assert record.keys() == saved.keys()
            for field, value in record.items():
                if isinstance(value, (float, int)):
                    assert float(saved[field]) == pytest.approx(
                        value, rel=1e-10, abs=1e-12
                    )
                else:
                    assert saved[field] == value
    segments = rows(root / "segments.csv")
    assert len(segments) == 5400
    assert sum(int(r["steps"]) for r in segments) == round(
        sum(float(r["duration_s"]) for r in episodes) / 0.02
    )
    recoveries = rows(root / "recoveries.csv")
    assert len(recoveries) == 360
    for r in recoveries:
        success = (
            r["completed"] == "1"
            and r["first_sustained_s"] != ""
            and float(r["first_sustained_s"]) <= 3
        )
        assert (r["recovery"] == "1") == success
        assert (r["recovery_s"] != "") == success
