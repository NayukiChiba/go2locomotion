"""读取带校验清单的消融实验仿真状态并用 MuJoCo 原生窗口显示。"""

import csv
import hashlib
import time
from pathlib import Path
from threading import Event

from go2locomotion.application.use_cases.play import FRAME_DT, FRAMES, Playback
from go2locomotion.domain.study import ABLATION_METHODS, SENSORS


def _model(xml: Path, slope: bool):
    import mujoco as mj
    import numpy as np

    text = xml.read_text().replace('meshdir="assets"', f'meshdir="{xml.parent}/assets"')
    text = text.replace(
        "<asset>",
        """<visual>
   <global offwidth="1664" offheight="1024"/>
   <quality shadowsize="4096" offsamples="4"/>
   <headlight diffuse=".60 .60 .60" ambient=".37 .37 .37" specular=".1 .1 .1"/>
 </visual>
 <asset>
   <texture type="skybox" builtin="gradient" rgb1=".22 .38 .53" rgb2=".80 .88 .96" width="512" height="2048"/>
   <texture name="floor" type="2d" builtin="checker" rgb1=".18 .26 .34" rgb2=".27 .37 .47" mark="edge" markrgb=".42 .53 .62" width="512" height="512"/>
   <material name="ground" texture="floor" texrepeat="2 2" texuniform="true" reflectance=".07"/>
 """,
    )
    text = text.replace(
        "<worldbody>",
        f"""<worldbody>
    <geom name="ground" type="plane" size="0 0 .1" material="ground" euler="0 {-np.deg2rad(4) if slope else 0} 0"/>
    <light mode="targetbody" target="base_link" pos="-2 -3 6" diffuse=".43 .43 .43" type="directional"/>
 """,
    )
    m = mj.MjModel.from_xml_string(text)
    if m.nq != 19 or [m.joint(j).name for j in range(1, 13)] != [
        leg + "_" + joint + "_joint"
        for leg in ("FL", "FR", "RL", "RR")
        for joint in ("hip", "thigh", "calf")
    ]:
        raise ValueError("Go2 模型的关节顺序与消融实验轨迹不一致")
    return m


def _trajectory(batch: Path, selection: Playback):
    import numpy as np

    folder = f"main{selection.seed}"
    checks = {s[66:]: s[:64] for s in (batch / "SHA256SUMS").read_text().splitlines()}
    if f"{folder}/episodes.csv" not in checks:
        raise ValueError(f"批次中没有训练种子 {selection.seed} 的评估记录")

    def checked(name):
        key = f"{folder}/{name}"
        path = batch / "raw" / key
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少归档文件 {path}，请按 docs/deployment/go2study.md 的回放说明恢复"
            )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checks.get(key):
                raise ValueError(f"轨迹归档校验失败 {key}")
        return path

    with checked("episodes.csv").open(newline="") as f:
        col = selection.column(list(csv.DictReader(f)))
    with np.load(checked(selection.archive + ".npz"), allow_pickle=False) as archive:
        state = archive["qpos"]
    width = (
        len(ABLATION_METHODS) * len(SENSORS) * (1 if selection.scene == "slope" else 2)
    )
    if state.shape != (FRAMES, width, 19) or not np.isfinite(state[:, col]).all():
        raise ValueError("姿态数据不完整或形状不符")
    return state[:, col]


def show_episode(batch: Path, selection: Playback, *, xml: Path) -> None:
    """以原始记录频率循环显示姿态，允许暂停、继续与调整镜头。"""
    import mujoco as mj
    import mujoco.viewer as viewer
    import numpy as np

    if not xml.is_file():
        raise FileNotFoundError(
            f"未找到 {xml}，请按 docs/deployment/go2study.md 准备 Unitree 模型"
        )
    poses = _trajectory(batch, selection)
    model = _model(xml, selection.scene == "slope")
    data = mj.MjData(model)
    index = (
        0 if selection.at is None else min(FRAMES - 1, round(selection.at / FRAME_DT))
    )
    paused = selection.at is not None
    toggle = Event()

    def on_key(key):
        if key == 32:
            toggle.set()

    def set_frame(frame):
        data.time = frame * FRAME_DT
        data.qpos[:] = poses[frame]
        mj.mj_forward(model, data)

    set_frame(index)
    scene = {
        "flat": "Level ground",
        "push": "Lateral push at 5.0 s",
        "slope": "4 deg uphill",
    }[selection.scene]
    sensor = "gyro drift" if selection.sensor == "drift" else "white noise"
    title = f"Go2   /   MuJoCo {mj.__version__}   /   state replay\n{selection.run}   /   eval {selection.eval_seed}   /   {sensor}\n{scene}"
    with viewer.launch_passive(
        model, data, key_callback=on_key, show_left_ui=True, show_right_ui=False
    ) as view:
        with view.lock():
            view.cam.distance = 1.28
            view.cam.azimuth = 122 + np.degrees(
                2 * np.arctan2(data.qpos[6], data.qpos[3])
            )
            view.cam.elevation = -16
            view.opt.geomgroup[3] = 0
        print(
            f"MuJoCo 回放已开启 {selection.run} {selection.scene} {selection.sensor}，空格暂停或继续，关闭窗口退出",
            flush=True,
        )
        start = time.monotonic() - index * FRAME_DT
        last = None
        while view.is_running():
            if toggle.is_set():
                toggle.clear()
                paused = not paused
                start = time.monotonic() - index * FRAME_DT
            if not paused:
                index = int((time.monotonic() - start) / FRAME_DT) % FRAMES
            if last != (index, paused):
                with view.lock():
                    set_frame(index)
                    view.cam.lookat[:] = data.qpos[:3]
                    view.cam.lookat[2] -= 0.05
                label = "Paused" if paused else "Replay"
                view.set_texts(
                    (
                        mj.mjtFont.mjFONT_NORMAL,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        f"{title}   /   {data.time:.1f} s   /   {label}",
                        "",
                    )
                )
                last = index, paused
            view.sync()
            toggle.wait(0.025)
