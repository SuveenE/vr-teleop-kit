"""Mujoco model construction for the decoupled IK.

Loads an arm model (URDF or MJCF) via `MjSpec` and decorates it with the
two named sites the IK pipeline needs:

  tool site    — the end-effector target the operator's controller drives.
  anchor site  — the position-task anchor, placed upstream of joint 4 so
                 it is wrist-invariant.

Which model to load and where the sites go is described by an
`ArmProfile` (see `profiles.py`). A site whose `parent_body` is None is
assumed to already exist in the model (e.g. YAM's `grasp_site`); a site
with a `parent_body` is attached to that body at the given pose (e.g. the
DK1 sites, which the URDF importer would otherwise collapse).

The models themselves are deliberately NOT vendored:

  DK1  — clone https://github.com/robot-learning-co/trlc-dk1 and point at
         urdf/follower/TRLC-DK1-Follower.urdf (or set DK1_URDF).
  YAM  — from mujoco_menagerie: i2rt_yam/scene.xml (or set YAM_MJCF).

The IK math itself lives in decoupled_ik.py.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import mujoco
import numpy as np

from .profiles import DK1, ArmProfile, SiteSpec, get_profile

# Back-compat: the DK1 URDF env var and rest pose used to live here. Kept
# so existing imports (`from ..ik.model import DEFAULT_Q_REST`,
# `DK1_URDF_ENV`) keep working.
DK1_URDF_ENV = DK1.model_env_var
DEFAULT_Q_REST = np.array(DK1.q_rest)

# DK1 gripper_tool0 fixed-joint geometry — retained as module constants for
# any external importer; the canonical source is now DK1.tool_site.
TOOL0_OFFSET_XYZ = np.array(DK1.tool_site.pos)
TOOL0_OFFSET_RPY = np.array(DK1.tool_site.rpy)


def rpy_to_wxyz(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def resolve_model_path(
    profile: ArmProfile,
    explicit: str | Path | None = None,
) -> Path:
    """Resolve the model path: an explicit argument wins, otherwise the
    profile's environment variable. Raises with the profile's setup hint
    when neither is configured or the file is missing."""
    raw = explicit or os.environ.get(profile.model_env_var)
    if not raw:
        raise FileNotFoundError(
            f"No {profile.name} model configured. {profile.setup_hint}"
        )
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{profile.name} model not found at {path}")
    return path


# Back-compat alias for the DK1-only resolver.
def resolve_urdf_path(explicit: str | Path | None = None) -> Path:
    return resolve_model_path(DK1, explicit)


def _add_site(spec: mujoco.MjSpec, site: SiteSpec) -> None:
    """Attach `site` to its parent body. No-op when `parent_body` is None
    (the site is expected to already exist in the model)."""
    if site.parent_body is None:
        return
    body = spec.body(site.parent_body)
    if body is None:
        raise RuntimeError(
            f"body {site.parent_body!r} not found in model spec "
            f"(needed for site {site.name!r})"
        )
    kwargs: dict = {"name": site.name, "pos": list(site.pos)}
    if site.rpy is not None:
        kwargs["quat"] = rpy_to_wxyz(np.array(site.rpy)).tolist()
    body.add_site(**kwargs)


def build_model(
    profile: ArmProfile | str = DK1,
    model_path: str | Path | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load `profile`'s model and attach its IK sites. Returns
    (MjModel, MjData). `MjSpec.from_file` handles URDF and MJCF alike."""
    profile = get_profile(profile)
    spec = mujoco.MjSpec.from_file(str(resolve_model_path(profile, model_path)))
    _add_site(spec, profile.tool_site)
    _add_site(spec, profile.anchor_site)
    model = spec.compile()
    # Fail loudly if a declared "already exists" site is actually missing,
    # rather than surfacing a cryptic -1 site id later in the solver.
    for site in (profile.tool_site, profile.anchor_site):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site.name) == -1:
            raise RuntimeError(
                f"site {site.name!r} not present in the compiled {profile.name} "
                f"model (parent_body={site.parent_body!r})"
            )
    return model, mujoco.MjData(model)


def build_model_with_tool0_site(
    urdf_path: str | Path | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Back-compat shim: build the DK1 model with its tool0 / j4_anchor
    sites. Prefer `build_model(profile, model_path)` for new code."""
    return build_model(DK1, urdf_path)


def build_bimanual_model(
    profile: ArmProfile | str = DK1,
    model_path: str | Path | None = None,
    base_offset: float = 0.25,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build a two-arm scene: two copies of `profile`'s model placed at
    y = +base_offset (left) and y = -base_offset (right) on a shared world,
    with `left_` / `right_` name prefixes.

    For kinematic playback only (the viewer writes qpos and calls
    mj_forward). Each attached arm contributes a contiguous block of
    `profile.nq` qpos values in attach order, so the left arm occupies
    qpos[0 : nq] and the right arm qpos[nq : 2*nq]. See `bimanual_qpos_slices`.

    IK sites are NOT added here (the viewer doesn't need them); if the
    model file already carries a floor plane, the two coincident infinite
    planes are harmless.
    """
    profile = get_profile(profile)
    path = str(resolve_model_path(profile, model_path))
    parent = mujoco.MjSpec()
    # Match the arm model's integrator so the attach doesn't warn; it is
    # irrelevant to mj_forward-only playback either way.
    try:
        parent.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    except Exception:
        pass
    for hand, y in (("left", base_offset), ("right", -base_offset)):
        child = mujoco.MjSpec.from_file(path)
        frame = parent.worldbody.add_frame(pos=[0.0, float(y), 0.0])
        # Attach conflicts on shared visual/statistic settings are benign
        # (parent values win) and only surface as warnings.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parent.attach(child, prefix=f"{hand}_", frame=frame)
    model = parent.compile()
    return model, mujoco.MjData(model)


def bimanual_qpos_slices(
    profile: ArmProfile | str = DK1,
) -> tuple[slice, slice]:
    """(left, right) qpos slices for a `build_bimanual_model` scene."""
    profile = get_profile(profile)
    nq = profile.nq
    return slice(0, nq), slice(nq, 2 * nq)
