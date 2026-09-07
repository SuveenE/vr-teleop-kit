"""Mujoco viewer driven by the VR teleop server.

Connects to the server's `/ws` as a *passive listener*, reads broadcast
`ik_state` messages, and applies the qpos to a local mujoco model + viewer.

`--robot` selects the arm profile (dk1 | yam); the model path defaults to
that profile's env var (DK1_URDF / YAM_MJCF) or is passed with --model.

Two ways to watch both arms:

  Bimanual (one window, two arms side by side):
    python tools/viewer_client.py --robot yam --bimanual

  One viewer per arm (the teleop publishes `left_qpos` and `right_qpos`
  in each `ik_state`; `--arm` picks one, default right):
    python tools/viewer_client.py --robot yam --arm right &
    python tools/viewer_client.py --robot yam --arm left

Examples (while the relay is running):
    python tools/viewer_client.py                       # dk1, right arm
    python tools/viewer_client.py --robot yam --bimanual
    python tools/viewer_client.py --url wss://<lan-ip>:8443/ws --arm left

On macOS the script transparently re-execs itself under `mjpython`
(shipped with the mujoco wheel) — `mujoco.viewer.launch_passive` needs
the main thread for UI on Darwin, which the regular Python launcher
doesn't provide. The behavior on Linux is unchanged.

Quit by closing the viewer window.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import sys
from pathlib import Path


def _reexec_under_mjpython_if_needed() -> None:
    """On macOS, `mujoco.viewer.launch_passive` only works under `mjpython`.
    If we're on Darwin and not already running under it, find mjpython in the
    current venv (sibling of sys.executable, since uv-managed envs install it
    there) or PATH and `os.execve` into it. No-op on Linux."""
    if platform.system() != "Darwin":
        return
    if os.environ.get("_MJPYTHON_REEXEC") == "1":
        return  # already re-execed
    cand = Path(sys.executable).with_name("mjpython")
    mjpython = str(cand) if cand.exists() else shutil.which("mjpython")
    if mjpython is None:
        raise RuntimeError(
            "macOS requires `mjpython` for mujoco's passive viewer, but no "
            "mjpython binary was found next to sys.executable or in PATH. "
            "Ensure `mujoco` is installed in the same environment."
        )
    env = os.environ.copy()
    env["_MJPYTHON_REEXEC"] = "1"
    os.execve(mjpython, [mjpython, *sys.argv], env)


_reexec_under_mjpython_if_needed()

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import websockets  # noqa: E402

from vr_teleop_kit.ik.model import (  # noqa: E402
    bimanual_qpos_slices,
    build_bimanual_model,
    build_model,
)
from vr_teleop_kit.ik.profiles import get_profile  # noqa: E402

DEFAULT_URL = "ws://127.0.0.1:8443/ws"


def _apply_qpos(model, data, qpos, dst: slice) -> None:
    """Write qpos into data, clipped to each hinge's MJCF range."""
    width = dst.stop - dst.start
    n = min(len(qpos), width)
    vals = np.asarray(qpos[:n], dtype=float)
    for j in range(model.njnt):
        adr = int(model.jnt_qposadr[j])
        if dst.start <= adr < dst.start + n and int(model.jnt_limited[j]):
            lo, hi = model.jnt_range[j]
            vals[adr - dst.start] = min(hi, max(lo, float(vals[adr - dst.start])))
    data.qpos[dst.start : dst.start + n] = vals


async def consume(
    ws,
    model,
    data,
    viewer,
    from_id: str | None,
    *,
    bimanual: bool,
    qpos_key: str,
    slices: tuple[slice, slice] | None,
) -> None:
    while viewer.is_running():
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.1)
        except asyncio.TimeoutError:
            # Keep the viewer responsive between messages (window events).
            viewer.sync()
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            continue
        if msg.get("type") != "ik_state":
            continue
        # When several teleops publish to the same relay (e.g. a
        # with/without-limit comparison), --from-id picks one stream.
        if from_id is not None and msg.get("teleop_id") != from_id:
            continue

        updated = False
        if bimanual:
            # Render both arms into their qpos blocks (left first, then right).
            left, right = slices
            lq = msg.get("left_qpos")
            rq = msg.get("right_qpos")
            if lq and len(lq) >= 6:
                _apply_qpos(model, data, lq, left)
                updated = True
            if rq and len(rq) >= 6:
                _apply_qpos(model, data, rq, right)
                updated = True
        else:
            # Prefer the per-arm key; fall back to the legacy compat field
            # `qpos` (which the teleop populates with the right arm's qpos
            # for older clients). 6 = arm only, 8 = arm + gripper sliders.
            qpos = msg.get(qpos_key) or msg.get("qpos")
            if qpos and len(qpos) >= 6:
                _apply_qpos(model, data, qpos, slice(0, model.nq))
                updated = True

        if updated:
            mujoco.mj_forward(model, data)
            viewer.sync()


def _ssl_context_for(url: str):
    """For `wss://` we build a permissive SSL context (no cert validation,
    no hostname check). The relay uses a self-signed LAN cert that no
    third party trusts; the viewer is a dev tool talking to a known
    machine on the operator's own network, so validation adds no
    security but would otherwise refuse the handshake."""
    if not url.startswith("wss://"):
        return None
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


async def runner(
    url: str,
    model,
    data,
    viewer,
    from_id: str | None,
    *,
    bimanual: bool,
    qpos_key: str,
    slices: tuple[slice, slice] | None,
) -> None:
    what = "left+right qpos" if bimanual else f"{qpos_key!r}"
    print(f"connecting to {url}  (reading {what}"
          + (f", teleop id {from_id!r})" if from_id else ")"))
    async with websockets.connect(url, ssl=_ssl_context_for(url)) as ws:
        print("connected, listening for ik_state ...")
        await consume(ws, model, data, viewer, from_id,
                      bimanual=bimanual, qpos_key=qpos_key, slices=slices)


def main() -> None:
    from vr_teleop_kit.ik.profiles import PROFILES

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL, help=f"WebSocket URL (default: {DEFAULT_URL})")
    ap.add_argument("--robot", default="dk1", choices=sorted(PROFILES),
                    help="arm profile (default: dk1). Selects the model and rest pose.")
    ap.add_argument("--bimanual", action="store_true",
                    help="render both arms in one window (left at +y, right at -y).")
    ap.add_argument("--base-offset", type=float, default=0.25,
                    help="half the distance between the two arm bases in bimanual mode (m).")
    ap.add_argument("--arm", choices=("left", "right"), default="right",
                    help="single-arm mode: which arm's qpos to render "
                         "(ignored with --bimanual).")
    ap.add_argument("--from-id", default=None,
                    help="only render ik_state from this teleop id (for running "
                         "several teleops against one relay side by side).")
    ap.add_argument("--urdf", "--model", dest="model_path", default=None,
                    help="path to the arm model (URDF or MJCF); default: the "
                         "profile's model env var (DK1_URDF / YAM_MJCF).")
    args = ap.parse_args()

    profile = get_profile(args.robot)
    qpos_key = f"{args.arm}_qpos"
    q_rest = np.asarray(profile.q_rest, dtype=float)

    if args.bimanual:
        model, data = build_bimanual_model(profile, args.model_path, args.base_offset)
        slices = bimanual_qpos_slices(profile)
        data.qpos[:] = 0
        model.qpos0[:] = 0
        for sl in slices:
            data.qpos[sl.start : sl.start + len(q_rest)] = q_rest
            model.qpos0[sl.start : sl.start + len(q_rest)] = q_rest
    else:
        model, data = build_model(profile, args.model_path)
        slices = None
        data.qpos[:] = 0
        model.qpos0[:] = 0
        data.qpos[: len(q_rest)] = q_rest
        model.qpos0[: len(q_rest)] = q_rest
        hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if hid >= 0:
            mujoco.mj_resetDataKeyframe(model, data, hid)
            model.qpos0[:] = data.qpos
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        try:
            asyncio.run(runner(args.url, model, data, viewer, args.from_id,
                               bimanual=args.bimanual, qpos_key=qpos_key,
                               slices=slices))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
