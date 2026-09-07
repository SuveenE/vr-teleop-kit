"""Bridge from `yam_ik.ArmController` into BiQuestTeleoperator.

Same construction as `yam-ik/examples/04_mujoco_viewer.py`: stock
`ControlConfig` so joint limits, velocity limits, wrist gates, singularity
gate, yaw taper and the command clamp all stay on. Clutch is `calibrate`;
each tick is `step`. The viewer must only `sync` — never `mj_step`.
"""

from __future__ import annotations

import numpy as np

try:
    import mujoco
    from yam_ik import ArmController, ControlConfig, NullBackend
    from yam_ik.kinematics import arm_q, set_arm_q
    from yam_ik.solver import control_pose
    from yam_ik.shaping import orthonormalize, parse_axes
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "YAM IK needs the yam-ik package (and mink). "
        "Install with: pip install -e /path/to/yam-ik"
    ) from e


# Position map: same as BiQuestTeleoperatorConfig.r_calib / DEFAULT_R_CALIB.
QUEST_AXES = "-z,-x,y"
# Body-delta permutation so Quest yaw/pitch/roll match the YAM tool frame.
QUEST_TOOL_AXES = "-y,-x,-z"


def _quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, dtype=float))
    return out.reshape(3, 3)


def _R_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.ascontiguousarray(R, dtype=float).ravel())
    return out


class YamIkArm:
    """Thin wrapper so teleop can treat yam_ik like the DK1 solver."""

    def __init__(
        self,
        q_rest: np.ndarray,
        *,
        scale: float = 1.5,
        rot_scale: float = 1.5,
        speed: float = 0.5,
        end_effector: str = "yam_gripper",
        nominal_hz: float = 200.0,
    ) -> None:
        self.max_dq_per_joint = None
        self.ctrl = ArmController(
            end_effector=end_effector,
            config=ControlConfig(
                speed=float(speed),
                nominal_hz=float(nominal_hz),
                # No target ease and no command-rate slew. Wrist / singularity
                # / flip / yaw guards stay on.
                follow=False,
                vmax=100.0,
                wmax=100.0,
                joint_vel=20.0,
                joint_clamp=0.0,
            ),
            backend=NullBackend(),
            axes=QUEST_AXES,
            R_tool_from_sensor=parse_axes(QUEST_TOOL_AXES),
            scale=scale,
            rot_scale=rot_scale,
            # Elbow-up home keyframe, not folded zeros. 04_mujoco_viewer
            # starts at rest (all zeros) and then eases out for 3 s — we
            # skip that reach and sit at home immediately.
            start_rest=False,
        )
        self.set_q(q_rest)
        self.last_limit_pressure: float = 0.0
        self.last_pos_err_norm: float = 0.0
        self.last_singularity_proximity: float = 0.0
        self.last_wrist_gimbal_proximity: float = 0.0
        self.last_note: str = ""

    def set_q(self, q6: np.ndarray) -> None:
        q6 = np.asarray(q6, dtype=float).reshape(6)
        set_arm_q(self.ctrl.configuration, q6)
        self.ctrl.clamp.reset(arm_q(self.ctrl.configuration))
        self.ctrl.T_target = control_pose(self.ctrl.configuration, self.ctrl.split)
        # launch_passive / the viewer's Reset copy model.qpos0. The compiled
        # default is folded zeros, which looks like a slow move out of rest
        # if we leave it.
        self.ctrl.model.qpos0[:] = self.ctrl.configuration.data.qpos

    def set_R(self, R: np.ndarray) -> None:
        self.ctrl.map.R_robot_from_sensor = orthonormalize(np.asarray(R, dtype=float))

    def set_scale(self, scale: float, rot_scale: float) -> None:
        self.ctrl.map.scale = float(scale)
        self.ctrl.map.rot_scale = float(rot_scale)

    def fk(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        set_arm_q(self.ctrl.configuration, np.asarray(qpos, dtype=float)[:6])
        T = self.ctrl.tool_tip_pose()
        return T.translation().copy(), _R_to_quat_wxyz(T.rotation().as_matrix())

    def lock_position_anchor(self, qpos: np.ndarray) -> None:
        self.set_q(qpos[:6])

    def clear_position_anchor(self) -> None:
        return

    def calibrate(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
        self.ctrl.calibrate(pos, _quat_wxyz_to_R(quat_wxyz))

    def step(self, pos: np.ndarray, quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
        result = self.ctrl.step(pos, _quat_wxyz_to_R(quat_wxyz), dt)
        self.last_pos_err_norm = float(result.pos_err_m)
        self.last_limit_pressure = (
            0.35 if (result.flip_refused or result.pinned_joint) else
            (0.15 if result.clamped else 0.0)
        )
        self.last_singularity_proximity = 1.0 if result.singular_hold else 0.0
        sig_ori = float(result.sigma[1]) if result.sigma else 1.0
        self.last_wrist_gimbal_proximity = float(
            max(0.0, min(1.0, 1.0 - sig_ori / 0.3))
        )
        self.last_note = result.note
        return np.asarray(result.q, dtype=float).reshape(6)
