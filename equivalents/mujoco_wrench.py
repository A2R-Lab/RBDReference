"""External-force adapters between the project layout and MuJoCo's ``xfrc_applied``.

Project layout (``grid_link_origin``): one wrench per body, expressed in that
body's link frame about the link origin, ordered ``[angular; linear]``, held
constant in the link frame.

MuJoCo layout (``mujoco_world_com``): one row per body, world-aligned
``[force; torque]`` about the body's centre of mass, held constant in the world.

Rows here are indexed by project body id (the child link of joint ``i``). They
are not MuJoCo body ids: MuJoCo adds a world row and merges links joined by
fixed joints. Map rows by link name before using a raw ``data.xfrc_applied``.

The two layouts agree on values at one configuration after conversion. They do
not agree under motion: a world-fixed force keeps its world direction while the
link turns, so anything that evaluates dynamics at more than one configuration
(a multistage integrator, a derivative in ``q``) must convert at each
configuration.
"""
from __future__ import annotations

import numpy as np

WRENCH_CONVENTIONS = ("grid_link_origin", "mujoco_world_com")


def _link_frames(ref, q):
    """World rotation (link to world) and link-frame centre of mass per body."""
    Xw = ref._world_transforms(q)
    NB = ref.robot.get_num_bodies()
    R = np.empty((NB, 3, 3))
    c = np.zeros((NB, 3))
    for i in range(NB):
        R[i] = np.asarray(Xw[i], dtype=np.float64)[:3, :3]
        I6 = np.asarray(ref.robot.get_Imat_by_id(i), dtype=np.float64)
        m = I6[5, 5]
        if m > 0.0:
            mcx = I6[:3, 3:]  # m * skew(c)
            c[i] = np.array([mcx[2, 1], mcx[0, 2], mcx[1, 0]]) / m
    return R, c


def _as_rows(x, NB, name):
    x = np.asarray(x, dtype=np.float64)
    if x.shape == (6 * NB,):
        x = x.reshape(NB, 6)
    if x.shape != (NB, 6):
        raise ValueError(f"{name} must have shape ({NB}, 6) or ({6 * NB},), got {x.shape}")
    return x


def xfrc_to_link_wrench(ref, q, xfrc):
    """Convert world-aligned ``[force; torque]`` at each centre of mass to the
    project's link-frame ``[angular; linear]`` wrench at each link origin."""
    NB = ref.robot.get_num_bodies()
    xfrc = _as_rows(xfrc, NB, "xfrc")
    R, c = _link_frames(ref, q)
    out = np.empty((NB, 6))
    for i in range(NB):
        f_l = R[i].T @ xfrc[i, :3]
        out[i, :3] = R[i].T @ xfrc[i, 3:] + np.cross(c[i], f_l)
        out[i, 3:] = f_l
    return out


def link_wrench_to_xfrc(ref, q, f_ext):
    """Inverse of :func:`xfrc_to_link_wrench` at configuration ``q``."""
    NB = ref.robot.get_num_bodies()
    f_ext = _as_rows(f_ext, NB, "f_ext")
    R, c = _link_frames(ref, q)
    out = np.empty((NB, 6))
    for i in range(NB):
        f_l = f_ext[i, 3:]
        out[i, :3] = R[i] @ f_l
        out[i, 3:] = R[i] @ (f_ext[i, :3] - np.cross(c[i], f_l))
    return out


def link_wrench_at(ref, q, wrench, wrench_convention):
    """The project-layout wrench to apply at configuration ``q``."""
    if wrench is None:
        return None
    if wrench_convention == "grid_link_origin":
        return _as_rows(wrench, ref.robot.get_num_bodies(), "f_ext")
    if wrench_convention == "mujoco_world_com":
        return xfrc_to_link_wrench(ref, q, wrench)
    raise ValueError(f"wrench_convention must be one of {WRENCH_CONVENTIONS}, got {wrench_convention!r}")


def integrator(ref, q, qd, u, dt, integrator_type="euler", *, wrench=None,
               wrench_convention="mujoco_world_com"):
    """One integration step with the wrench converted at every stage
    configuration, so a world-fixed force stays fixed in the world.

    Same stage rule as ``RBDReference.integrator``. With
    ``wrench_convention="grid_link_origin"`` it reproduces that method.
    """
    c_list, b_list = ref._integrator_butcher(integrator_type)
    q = np.asarray(q, dtype=np.float64)
    qd = np.asarray(qd, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)

    def accel(q_s, qd_s):
        f = link_wrench_at(ref, q_s, wrench, wrench_convention)
        f = None if f is None else list(f)
        return np.asarray(ref.forward_dynamics(q_s, qd_s, u, f_ext=f)).reshape(-1)

    qdd1 = accel(q, qd)
    if integrator_type == "euler":
        return np.concatenate([ref.integrate(q, dt * qd), qd + dt * qdd1])
    if integrator_type == "semi_implicit_euler":
        v_new = qd + dt * qdd1
        return np.concatenate([ref.integrate(q, dt * v_new), v_new])
    if integrator_type == "constant_acceleration":
        return np.concatenate([ref.integrate(q, dt * qd + 0.5 * dt * dt * qdd1), qd + dt * qdd1])
    qdd_list, qd_list = [qdd1], [qd]
    for stage in range(1, len(b_list)):
        c_prev = c_list[stage - 1]
        p_q = ref.integrate(q, c_prev * dt * qd_list[-1])
        p_qd = qd + c_prev * dt * qdd_list[-1]
        qdd_list.append(accel(p_q, p_qd))
        qd_list.append(p_qd)
    accel_sum = sum(b * a for b, a in zip(b_list, qdd_list))
    vel_sum = sum(b * v for b, v in zip(b_list, qd_list))
    return np.concatenate([ref.integrate(q, dt * vel_sum), qd + dt * accel_sum])
