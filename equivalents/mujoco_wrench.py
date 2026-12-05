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

Joint damping and friction. MuJoCo applies the URDF's ``<dynamics damping>``
and ``<dynamics friction>`` by default. ``RBDReference`` applies them only when
built with ``use_joint_dynamics=True``, and its default is off (Pinocchio
applies neither). To agree with MuJoCo, build the reference with
:func:`mujoco_reference`, which turns them on. Two caveats remain. MuJoCo
treats friction loss as a constraint and the reference as a ``sign`` (or
``tanh``) torque: they agree for a moving joint and differ at rest, where
MuJoCo holds the joint against a torque below the friction level and the
reference lets it accelerate. And MuJoCo adds joint limits and contacts that
the reference does not model.
"""
from __future__ import annotations

import numpy as np

WRENCH_CONVENTIONS = ("grid_link_origin", "mujoco_world_com")


def mujoco_reference(robot, **kwargs):
    """An ``RBDReference`` whose dynamics match a MuJoCo model loaded from the
    same URDF: joint damping and friction on. See the module note for the
    friction caveat at rest."""
    from RBDReference import RBDReference
    kwargs.setdefault("use_joint_dynamics", True)
    return RBDReference(robot, **kwargs)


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


def link_wrench_dq(ref, q, xfrc):
    """Derivative of :func:`xfrc_to_link_wrench` in the configuration tangent.

    Returns ``(NB, 6, nv)``. A world-fixed vector seen from link ``i`` turns
    against the link: ``d(R_i^T v)/dq_k = -w_ik x (R_i^T v)``, with ``w_ik`` the
    angular part of column ``k`` of body ``i``'s Jacobian in its own frame.
    """
    NB = ref.robot.get_num_bodies()
    nv = ref.robot.get_num_vel()
    xfrc = _as_rows(xfrc, NB, "xfrc")
    R, c = _link_frames(ref, q)
    JT = np.asarray(ref.f_ext_jacobian_transpose(q), dtype=np.float64)
    out = np.zeros((NB, 6, nv))
    for i in range(NB):
        f_l = R[i].T @ xfrc[i, :3]
        t_l = R[i].T @ xfrc[i, 3:]
        W = JT[:, 6 * i:6 * i + 3]          # (nv, 3): row k is w_ik
        for k in range(nv):
            df = -np.cross(W[k], f_l)
            out[i, :3, k] = -np.cross(W[k], t_l) + np.cross(c[i], df)
            out[i, 3:, k] = df
    return out


def inverse_dynamics_gradient(ref, q, qd, qdd, xfrc, GRAVITY=-9.81):
    """``(dtau/dq, dtau/dqd)`` with ``xfrc`` held fixed in the world."""
    nv = ref.robot.get_num_vel()
    f = xfrc_to_link_wrench(ref, q, xfrc)
    dq, dqd = np.hsplit(np.asarray(ref.inverse_dynamics_gradient(q, qd, qdd, GRAVITY, list(f))), [nv])
    JT = np.asarray(ref.f_ext_jacobian_transpose(q))
    df = link_wrench_dq(ref, q, xfrc).reshape(-1, nv)
    return dq - JT @ df, dqd


def forward_dynamics_gradient(ref, q, qd, u, xfrc):
    """``(dqdd/dq, dqdd/dqd)`` with ``xfrc`` held fixed in the world."""
    nv = ref.robot.get_num_vel()
    f = xfrc_to_link_wrench(ref, q, xfrc)
    dq, dqd = ref.forward_dynamics_gradient(q, qd, u, f_ext=list(f))
    JT = np.asarray(ref.f_ext_jacobian_transpose(q))
    df = link_wrench_dq(ref, q, xfrc).reshape(-1, nv)
    return np.asarray(dq) + np.asarray(ref.minv(q)) @ (JT @ df), np.asarray(dqd)


def link_wrench_d2q(ref, q, xfrc):
    """Second derivative of :func:`xfrc_to_link_wrench`: ``(NB, 6, nv, nv)``,
    entry ``[i, :, k, m] = d/dq_m (d f_i / dq_k)`` in the configuration tangent.
    On a floating base the two tangent directions do not commute at the root, so
    the result is not symmetric in ``(k, m)`` there."""
    NB = ref.robot.get_num_bodies()
    nv = ref.robot.get_num_vel()
    xfrc = _as_rows(xfrc, NB, "xfrc")
    R, c = _link_frames(ref, q)
    JT = np.asarray(ref.f_ext_jacobian_transpose(q), dtype=np.float64)
    dJT = np.asarray(ref.f_ext_jacobian_transpose_dq(q), dtype=np.float64)
    out = np.zeros((NB, 6, nv, nv))
    for i in range(NB):
        f_l = R[i].T @ xfrc[i, :3]
        t_l = R[i].T @ xfrc[i, 3:]
        W = JT[:, 6 * i:6 * i + 3]
        dW = dJT[:, 6 * i:6 * i + 3, :]     # [k, :, m] = d w_ik / dq_m
        for k in range(nv):
            for m in range(nv):
                d2f = -np.cross(dW[k, :, m], f_l) + np.cross(W[k], np.cross(W[m], f_l))
                d2t = -np.cross(dW[k, :, m], t_l) + np.cross(W[k], np.cross(W[m], t_l))
                out[i, :3, k, m] = d2t + np.cross(c[i], d2f)
                out[i, 3:, k, m] = d2f
    return out


def inverse_dynamics_hessian_correction(ref, q, xfrc):
    """What a world-fixed ``xfrc`` adds to ``d2tau/dq2`` beyond the link-constant
    second derivative evaluated at the converted wrench: ``(nv, nv, nv)`` with
    the two ``q`` axes last. The other second-order blocks do not change."""
    nv = ref.robot.get_num_vel()
    P = np.asarray(ref.f_ext_jacobian_transpose(q))
    dP = np.asarray(ref.f_ext_jacobian_transpose_dq(q))
    df = link_wrench_dq(ref, q, xfrc).reshape(-1, nv)
    d2f = link_wrench_d2q(ref, q, xfrc).reshape(-1, nv, nv)
    cross = np.einsum('ick,cm->ikm', dP, df)
    return -(cross + cross.transpose(0, 2, 1) + np.einsum('ic,ckm->ikm', P, d2f))
