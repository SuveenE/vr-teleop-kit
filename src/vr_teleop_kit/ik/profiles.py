"""Robot profiles for the decoupled IK.

Everything that is genuinely arm-specific in the IK layer is a small set
of constants: which model file to load, the names/placement of the two
IK sites (the end-effector target and the wrist-invariant position
anchor), the rest pose, the gripper qpos convention, and one damping
threshold that scales with the arm's geometry. Collecting them into an
`ArmProfile` lets the same `DecoupledIKSolver` and `BiQuestTeleoperator`
drive different 6-DoF arms.

Two profiles ship today:

  DK1  — the TRLC-DK1 follower (URDF, not vendored; see `DK1_URDF`). This
         reproduces the original hard-coded constants exactly.
  YAM  — the I2RT YAM arm (MuJoCo MJCF from mujoco_menagerie; see
         `YAM_MJCF`).

Both are 6-DoF arms with a roughly spherical wrist whose joints split
3+3 into a position sub-problem (joints 1-3) and an orientation
sub-problem (joints 4-6). That decoupling assumption is baked into
`decoupled_ik.py`; a profile only carries the per-arm numbers, not a
different solver structure. `arm_dofs` is asserted to be 6 by the solver
so a mismatched arm fails loudly.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SiteSpec:
    """A named IK site.

    If `parent_body` is None the site is expected to already exist in the
    loaded model (e.g. YAM's `grasp_site`, defined in the MJCF). Otherwise
    the site is attached to `parent_body` at `pos` (metres) with optional
    `rpy` orientation (radians, XYZ), which is how the DK1 sites are built
    because the URDF importer collapses the fixed-joint child that would
    otherwise carry them.
    """

    name: str
    parent_body: str | None = None
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ArmProfile:
    """Per-arm constants consumed by the IK model builder, the solver, and
    the teleop adapter. See module docstring for the shared assumptions.
    """

    name: str
    # Environment variable consulted for the model path when none is passed
    # explicitly (URDF for DK1, MJCF for YAM — MjSpec.from_file loads both).
    model_env_var: str
    # End-effector target site (the frame the operator's controller drives).
    tool_site: SiteSpec
    # Wrist-invariant position-task anchor (upstream of joint 4).
    anchor_site: SiteSpec
    # Rest pose for the 6 arm joints (rad): where the arm parks and what the
    # position sub-solve's Tikhonov term biases toward.
    q_rest: tuple[float, ...]
    # Gripper qpos endpoints for the primary finger joint. `open`/`closed`
    # are the values the normalized trigger 0/1 map to.
    gripper_qpos_open: float
    gripper_qpos_closed: float
    # Per-finger sign applied to the gripper qpos. DK1's two prismatic
    # fingers share the same scale (+1, +1); YAM's are anti-symmetric
    # (+1, -1) via an MJCF equality constraint.
    gripper_finger_signs: tuple[float, ...] = (1.0, 1.0)
    # Kinematics bookkeeping. arm_dofs must be 6 (decoupling assumption);
    # nq is the full model qpos width (arm joints + gripper finger joints).
    arm_dofs: int = 6
    nq: int = 8
    # Manipulability threshold where the joints-1-3 singularity damping ramp
    # starts. Scales with arm geometry, so it lives per-profile rather than
    # as a shared default.
    w0: float = 0.05
    # Appended to the "model not found" error to point at the right asset.
    setup_hint: str = ""


# ---------------------------------------------------------------------------
# TRLC-DK1 — reproduces the original hard-coded constants in model.py /
# decoupled_ik.py / bi_quest_teleop.py exactly. Do not change without a
# matching change to those defaults; the DK1 URDF is not present in every
# environment, so this profile is the regression contract.
# ---------------------------------------------------------------------------
DK1 = ArmProfile(
    name="dk1",
    model_env_var="DK1_URDF",
    # URDF gripper_tool0 fixed-joint geometry, transcribed from the URDF and
    # re-attached as a site because the importer merges the fixed child.
    tool_site=SiteSpec(
        name="tool0",
        parent_body="link6-7",
        pos=(0.158, 0.0, 0.0),
        rpy=(-3.141592653589793 / 2, 0.0, -3.141592653589793 / 2),
    ),
    # On link3-4, 10 cm past joint 4's pivot along the link3->link4
    # direction. Joint 4 URDF origin in link3-4 frame: (0.244, 0, 0.060),
    # magnitude 0.251 m; unit dir (0.972, 0, 0.239); +10 cm -> anchor
    # (0.3412, 0, 0.0839).
    anchor_site=SiteSpec(
        name="j4_anchor",
        parent_body="link3-4",
        pos=(0.3412, 0.0, 0.0839),
    ),
    q_rest=(0.0, 3.141592653589793 / 2, 3.141592653589793 / 2, 0.0, 0.0, 0.0),
    gripper_qpos_open=0.001,
    gripper_qpos_closed=-0.045,
    gripper_finger_signs=(1.0, 1.0),
    w0=0.05,
    setup_hint=(
        "Pass model_path=... or set the DK1_URDF environment variable to "
        ".../trlc-dk1/urdf/follower/TRLC-DK1-Follower.urdf (clone "
        "https://github.com/robot-learning-co/trlc-dk1)."
    ),
)


# ---------------------------------------------------------------------------
# I2RT YAM — MuJoCo MJCF from mujoco_menagerie (i2rt_yam/scene.xml, which
# includes yam.xml and adds a floor + skybox). See the plan's geometry
# notes: forearm geometry nearly matches DK1, so the j4_anchor recipe
# transcribes directly; the wrist is orthogonal (|det J_rot| ~= |cos θ5|)
# so the gimbal model carries over; w0 is lowered because the position
# Jacobian determinant runs smaller on this arm.
# ---------------------------------------------------------------------------
YAM = ArmProfile(
    name="yam",
    model_env_var="YAM_MJCF",
    # grasp_site is defined in the MJCF on link_6 at (0, 0, 0.1347), between
    # the fingertips. Already present -> parent_body=None (no construction).
    # Its axis convention is irrelevant: the pose mapping is clutch-relative.
    tool_site=SiteSpec(name="grasp_site"),
    # Joint 4 origin in link_3 (see yam.xml link_4 pos). Position IK tracks
    # this point — same idea as gello's joint4_site — so joints 4-6 cannot
    # move the position task. Do NOT copy DK1's "+10 cm past joint 4";
    # YAM's J5/J6 are offset from J4 and that extra 10 cm is not a wrist
    # center.
    anchor_site=SiteSpec(
        name="j4_anchor",
        parent_body="link_3",
        pos=(-0.245, -0.06, 0.0),
    ),
    # YAM's `home` keyframe (qpos[:6]).
    q_rest=(0.0, 1.047, 1.047, 0.0, 0.0, 0.0),
    # left_finger range: open -0.00205, closed 0.037524 (increasing = close).
    # right_finger is coupled anti-symmetrically via an MJCF equality.
    gripper_qpos_open=-0.00205,
    gripper_qpos_closed=0.037524,
    gripper_finger_signs=(1.0, -1.0),
    w0=0.01,
    setup_hint=(
        "Pass model_path=... or set the YAM_MJCF environment variable to "
        ".../mujoco_menagerie/i2rt_yam/scene.xml (from "
        "https://github.com/google-deepmind/mujoco_menagerie)."
    ),
)


PROFILES: dict[str, ArmProfile] = {
    "dk1": DK1,
    "yam": YAM,
}


def get_profile(name: str | ArmProfile) -> ArmProfile:
    """Resolve a profile by name (case-insensitive) or pass one through."""
    if isinstance(name, ArmProfile):
        return name
    key = str(name).strip().lower()
    if key not in PROFILES:
        raise KeyError(
            f"unknown robot profile {name!r}; known profiles: "
            f"{sorted(PROFILES)}"
        )
    return PROFILES[key]
