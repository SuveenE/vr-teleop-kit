"""Pure-simulation VR teleop — no hardware follower.

Runs `BiQuestTeleoperator` against the Quest pose stream. For YAM this
opens yam-ik's MuJoCo viewer on the live `ArmController` — the same
`launch_passive` + `sync` loop as `yam-ik/examples/04_mujoco_viewer.py`.
The controller owns `qpos`; the window only redraws. Do not `mj_step`.

DK1 still publishes `ik_state` for `tools/viewer_client.py`.

Quick test workflow:
  1. Relay server up:        vr-teleop-relay
  2. This loop:              python examples/pure_sim.py --robot yam
  3. Quest browser → http://localhost:8443/ → Start Teleop → grip.
"""

from __future__ import annotations

import argparse
import logging
import time

from vr_teleop_kit.lerobot.bi_quest_teleop import (
    BiQuestTeleoperator,
    BiQuestTeleoperatorConfig,
)
from vr_teleop_kit.lerobot.cli import (
    add_ik_cli_args,
    ik_kwargs_from_args,
    parse_rest_pose_env,
)
from vr_teleop_kit.ik.profiles import PROFILES, get_profile

from lerobot.utils.utils import init_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="dk1", choices=sorted(PROFILES),
                    help="arm profile (default: dk1). Selects model, rest pose "
                         "and gripper convention.")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:8443/ws")
    ap.add_argument("--freq", type=int, default=200, help="IK loop rate (Hz)")
    ap.add_argument("--id", default="vr-teleop-sim",
                    help="teleop id stamped into ik_state broadcasts; pair with "
                         "viewer_client --from-id to run several sims side by side")
    ap.add_argument("--arm", choices=("left", "right"), default="right",
                    help="which yam-ik ArmController the MuJoCo viewer attaches to")
    ap.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=None,
                    help="Open yam-ik's mujoco viewer on the live ArmController "
                         "(sync only, no mj_step). Default on for --robot yam.")
    add_ik_cli_args(ap)
    args = ap.parse_args()
    use_viewer = args.viewer if args.viewer is not None else (args.robot == "yam")

    init_logging()
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # Rest-pose fallback comes from the selected profile; LEFT/RIGHT_REST_POSE
    # env vars still override per arm.
    fallback = [float(x) for x in get_profile(args.robot).q_rest]
    rest_left = parse_rest_pose_env("LEFT_REST_POSE", fallback)
    rest_right = parse_rest_pose_env("RIGHT_REST_POSE", fallback)

    ik_overrides = ik_kwargs_from_args(args)
    logger.info("======== pure-sim vr-teleop config ========")
    logger.info("robot        : %s", args.robot)
    logger.info("ws_url       : %s", args.ws_url)
    logger.info("freq         : %d Hz", args.freq)
    logger.info("viewer       : %s (%s)", use_viewer, args.arm)
    logger.info("rest         : left=%s  right=%s",
                [round(x, 3) for x in rest_left],
                [round(x, 3) for x in rest_right])
    if ik_overrides:
        logger.info("CLI IK overrides: %s", ik_overrides)
    logger.info("==========================================")

    teleop = BiQuestTeleoperator(BiQuestTeleoperatorConfig(
        id=args.id,
        robot=args.robot,
        ws_url=args.ws_url,
        rest_qpos_left=rest_left,
        rest_qpos_right=rest_right,
        **ik_overrides,
    ))

    teleop.connect()

    viewer = None
    ctrl = teleop.yam_ik_controller(args.arm) if use_viewer else None
    if use_viewer:
        if ctrl is None:
            raise SystemExit(
                "--viewer needs --robot yam (yam_ik.ArmController). "
                "For DK1 use tools/viewer_client.py."
            )
        try:
            import mujoco.viewer
            # Same construction as yam-ik/examples/04_mujoco_viewer.py.
            viewer = mujoco.viewer.launch_passive(
                model=ctrl.model, data=ctrl.configuration.data
            )
        except Exception as exc:
            teleop.disconnect()
            raise SystemExit(f"could not open yam-ik mujoco viewer ({exc})") from exc
        # 04_mujoco_viewer starts folded at zeros then eases to a working
        # pose for 3 s. Re-apply home after launch so the window cannot
        # pick up compiled qpos0 (all zeros) or that scripted reach.
        teleop.pin_yam_viewer_home(args.arm)
        viewer.sync()
        logger.info(
            "yam-ik viewer at home %s — no rest-zero, no slow reach",
            [round(x, 3) for x in (rest_right if args.arm == "right" else rest_left)],
        )

    logger.info("pure-sim loop running at %d Hz — Ctrl-C to stop", args.freq)

    period = 1.0 / args.freq
    next_tick = time.perf_counter()
    try:
        while True:
            if viewer is not None and not viewer.is_running():
                break
            teleop.get_action()
            if ctrl is not None:
                teleop.sync_yam_viewer(args.arm)
                viewer.sync()
            next_tick += period
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_tick = time.perf_counter()
    except KeyboardInterrupt:
        logger.info("interrupted")
    finally:
        if viewer is not None:
            viewer.close()
        if ctrl is not None:
            ctrl.close()
        teleop.disconnect()


if __name__ == "__main__":
    main()
