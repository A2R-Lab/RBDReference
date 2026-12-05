"""External-force adapters between the project layout and MuJoCo's ``xfrc_applied``.

Project layout (``grid_link_origin``): one wrench per body, expressed in that
body's link frame about the link origin, ordered ``[angular; linear]``, held
constant in the link frame.

MuJoCo layout (``mujoco_world_com``): one row per body, world-aligned
``[force; torque]`` about the body's centre of mass, held constant in the world.

Point of application. By default the force acts at the centre of mass of the
project body, which includes every link joined to it by fixed joints. MuJoCo's
URDF loader merges those links the same way by default (``fusestatic``). A
MuJoCo model that keeps them as separate bodies has a different centre of mass
for the parent body; pass ``point`` (one link-frame point per project body, for
example ``model.body_ipos``) so the force acts where MuJoCo applies it.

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

from .._dynamics_common import compose_fd_hessian, integrate_step

WRENCH_CONVENTIONS = ("grid_link_origin", "mujoco_world_com")


def mujoco_reference(robot, **kwargs):
    """An ``RBDReference`` whose dynamics match a MuJoCo model loaded from the
    same URDF: joint damping and friction on. See the module note for the
    friction caveat at rest."""
    from RBDReference import RBDReference
    kwargs.setdefault("use_joint_dynamics", True)
    return RBDReference(robot, **kwargs)


def _link_frames(ref, q, point=None):
    """World rotation (link to world) and the link-frame point each force acts
    at: ``point`` if given, else the body's centre of mass."""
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
    if point is not None:
        c = np.asarray(point, dtype=np.float64)
        if c.shape != (NB, 3):
            raise ValueError(f"point must have shape ({NB}, 3), got {c.shape}")
    return R, c


def _as_rows(x, NB, name):
    x = np.asarray(x, dtype=np.float64)
    if x.shape == (6 * NB,):
        x = x.reshape(NB, 6)
    if x.shape != (NB, 6):
        raise ValueError(f"{name} must have shape ({NB}, 6) or ({6 * NB},), got {x.shape}")
    return x


def xfrc_to_link_wrench(ref, q, xfrc, *, point=None):
    """Convert world-aligned ``[force; torque]`` at each centre of mass to the
    project's link-frame ``[angular; linear]`` wrench at each link origin."""
    NB = ref.robot.get_num_bodies()
    xfrc = _as_rows(xfrc, NB, "xfrc")
    R, c = _link_frames(ref, q, point)
    out = np.empty((NB, 6))
    for i in range(NB):
        f_l = R[i].T @ xfrc[i, :3]
        out[i, :3] = R[i].T @ xfrc[i, 3:] + np.cross(c[i], f_l)
        out[i, 3:] = f_l
    return out


def link_wrench_to_xfrc(ref, q, f_ext, *, point=None):
    """Inverse of :func:`xfrc_to_link_wrench` at configuration ``q``."""
    NB = ref.robot.get_num_bodies()
    f_ext = _as_rows(f_ext, NB, "f_ext")
    R, c = _link_frames(ref, q, point)
    out = np.empty((NB, 6))
    for i in range(NB):
        f_l = f_ext[i, 3:]
        out[i, :3] = R[i] @ f_l
        out[i, 3:] = R[i] @ (f_ext[i, :3] - np.cross(c[i], f_l))
    return out


def link_wrench_at(ref, q, wrench, wrench_convention, *, point=None):
    """The project-layout wrench to apply at configuration ``q``."""
    if wrench is None:
        return None
    if wrench_convention == "grid_link_origin":
        return _as_rows(wrench, ref.robot.get_num_bodies(), "f_ext")
    if wrench_convention == "mujoco_world_com":
        return xfrc_to_link_wrench(ref, q, wrench, point=point)
    raise ValueError(f"wrench_convention must be one of {WRENCH_CONVENTIONS}, got {wrench_convention!r}")


def integrator(ref, q, qd, u, dt, integrator_type="euler", *, gravity=-9.81, wrench=None,
               wrench_convention="mujoco_world_com", point=None):
    """One integration step with the wrench converted at every stage
    configuration, so a world-fixed force stays fixed in the world.

    Uses the reference's own stage loop. With
    ``wrench_convention="grid_link_origin"`` it reproduces
    ``RBDReference.integrator``.
    """
    def acceleration(q_s, qd_s, u_s):
        f = link_wrench_at(ref, q_s, wrench, wrench_convention, point=point)
        return ref.forward_dynamics(q_s, qd_s, u_s, gravity=gravity, f_ext=f)

    return integrate_step(ref.integrate, acceleration, q, qd, u, dt, integrator_type)


def link_wrench_dq(ref, q, xfrc, *, point=None):
    """Derivative of :func:`xfrc_to_link_wrench` in the configuration tangent.

    Returns ``(NB, 6, nv)``. A world-fixed vector seen from link ``i`` turns
    against the link: ``d(R_i^T v)/dq_k = -w_ik x (R_i^T v)``, with ``w_ik`` the
    angular part of column ``k`` of body ``i``'s Jacobian in its own frame.
    """
    NB = ref.robot.get_num_bodies()
    nv = ref.robot.get_num_vel()
    xfrc = _as_rows(xfrc, NB, "xfrc")
    R, c = _link_frames(ref, q, point)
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


def inverse_dynamics_gradient(ref, q, qd, qdd, xfrc, *, gravity=-9.81, point=None):
    """``(dtau/dq, dtau/dqd)`` with ``xfrc`` held fixed in the world."""
    nv = ref.robot.get_num_vel()
    f = xfrc_to_link_wrench(ref, q, xfrc, point=point)
    dq, dqd = np.hsplit(np.asarray(ref.inverse_dynamics_gradient(q, qd, qdd, gravity=gravity, f_ext=f)), [nv])
    JT = np.asarray(ref.f_ext_jacobian_transpose(q))
    df = link_wrench_dq(ref, q, xfrc, point=point).reshape(-1, nv)
    return dq - JT @ df, dqd


def forward_dynamics_gradient(ref, q, qd, u, xfrc, *, gravity=-9.81, point=None):
    """``(dqdd/dq, dqdd/dqd)`` with ``xfrc`` held fixed in the world."""
    nv = ref.robot.get_num_vel()
    f = xfrc_to_link_wrench(ref, q, xfrc, point=point)
    dq, dqd = ref.forward_dynamics_gradient(q, qd, u, gravity=gravity, f_ext=f)
    JT = np.asarray(ref.f_ext_jacobian_transpose(q))
    df = link_wrench_dq(ref, q, xfrc, point=point).reshape(-1, nv)
    return np.asarray(dq) + np.asarray(ref.minv(q)) @ (JT @ df), np.asarray(dqd)


def link_wrench_d2q(ref, q, xfrc, *, point=None):
    """Second derivative of :func:`xfrc_to_link_wrench`: ``(NB, 6, nv, nv)``,
    entry ``[i, :, k, m] = d/dq_m (d f_i / dq_k)`` in the configuration tangent.
    On a floating base the two tangent directions do not commute at the root, so
    the result is not symmetric in ``(k, m)`` there."""
    NB = ref.robot.get_num_bodies()
    nv = ref.robot.get_num_vel()
    xfrc = _as_rows(xfrc, NB, "xfrc")
    R, c = _link_frames(ref, q, point)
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


def inverse_dynamics_hessian_correction(ref, q, xfrc, *, point=None):
    """What a world-fixed ``xfrc`` adds to ``d2tau/dq2`` beyond the link-constant
    second derivative evaluated at the converted wrench: ``(nv, nv, nv)`` with
    the two ``q`` axes last. The other second-order blocks do not change."""
    nv = ref.robot.get_num_vel()
    P = np.asarray(ref.f_ext_jacobian_transpose(q))
    dP = np.asarray(ref.f_ext_jacobian_transpose_dq(q))
    df = link_wrench_dq(ref, q, xfrc, point=point).reshape(-1, nv)
    d2f = link_wrench_d2q(ref, q, xfrc, point=point).reshape(-1, nv, nv)
    cross = np.einsum('ick,cm->ikm', dP, df)
    return -(cross + cross.transpose(0, 2, 1) + np.einsum('ic,ckm->ikm', P, d2f))


def idsva_so(ref, q, qd, qdd, xfrc, *, gravity=-9.81, point=None):
    """Second-order inverse dynamics with ``xfrc`` held fixed in the world, in
    the reference's block order. Only the configuration block differs from the
    link-constant result at the converted wrench."""
    blocks = list(ref.idsva_so(q, qd, qdd, gravity=gravity, f_ext=xfrc_to_link_wrench(ref, q, xfrc, point=point)))
    blocks[0] = np.asarray(blocks[0]) + inverse_dynamics_hessian_correction(ref, q, xfrc, point=point)
    return tuple(blocks)


def fdsva_so(ref, q, qd, u, xfrc, *, gravity=-9.81, point=None):
    """Second-order forward dynamics with ``xfrc`` held fixed in the world."""
    f = xfrc_to_link_wrench(ref, q, xfrc, point=point)
    qdd = ref.forward_dynamics(q, qd, u, gravity=gravity, f_ext=f)
    return compose_fd_hessian(
        np.asarray(ref.minv(q)),
        idsva_so(ref, q, qd, qdd, xfrc, gravity=gravity, point=point),
        forward_dynamics_gradient(ref, q, qd, u, xfrc, gravity=gravity, point=point))


class WorldWrenchView:
    """The reference with one ``xfrc`` applied and held fixed in the world.

    Every method of the wrapped reference is available. The dynamics entry
    points below convert the wrench at the configuration they are evaluated at
    and add the derivative of that conversion, so composed methods that call
    them (``integrator``, ``integrator_gradient``, ``plant_step`` and its
    derivatives) see a world-fixed load at every stage. The methods here take
    ``gravity`` only; passing ``f_ext`` as well is an error.
    """

    def __init__(self, ref, xfrc, *, point=None):
        self._ref = ref
        self._xfrc = _as_rows(xfrc, ref.robot.get_num_bodies(), "xfrc")
        self._point = point

    def __getattr__(self, name):
        attr = getattr(self._ref, name)
        func = getattr(attr, "__func__", None)
        if func is not None and getattr(attr, "__self__", None) is self._ref:
            return func.__get__(self, type(self))     # rebind so internal calls reach the overrides
        return attr

    @staticmethod
    def _no_link_wrench(f_ext):
        if f_ext is not None:
            raise ValueError("WorldWrenchView already applies a world-fixed wrench; f_ext must be None")

    def _link(self, q):
        return xfrc_to_link_wrench(self._ref, q, self._xfrc, point=self._point)

    def inverse_dynamics(self, q, qd, qdd=None, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        return self._ref.inverse_dynamics(q, qd, qdd, gravity=gravity, f_ext=self._link(q))

    def forward_dynamics(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        return self._ref.forward_dynamics(q, qd, u, gravity=gravity, f_ext=self._link(q))

    def aba(self, q, qd, tau, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        return self._ref.aba(q, qd, tau, gravity=gravity, f_ext=self._link(q))

    def inverse_dynamics_gradient(self, q, qd, qdd=None, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        qdd = np.zeros(self._ref.robot.get_num_vel()) if qdd is None else qdd
        return np.hstack(inverse_dynamics_gradient(self._ref, q, qd, qdd, self._xfrc, gravity=gravity, point=self._point))

    def forward_dynamics_gradient(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        return forward_dynamics_gradient(self._ref, q, qd, u, self._xfrc, gravity=gravity, point=self._point)

    def idsva_so(self, q, qd, qdd, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        return idsva_so(self._ref, q, qd, qdd, self._xfrc, gravity=gravity, point=self._point)

    def fdsva_so(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        self._no_link_wrench(f_ext)
        return fdsva_so(self._ref, q, qd, u, self._xfrc, gravity=gravity, point=self._point)


def project_body_names(ref):
    """Link name of each project body, in project body order."""
    return [ref.robot.get_joint_by_id(j).get_child() for j in range(ref.robot.get_num_bodies())]


def xfrc_from_mujoco(ref, mujoco_body_names, xfrc_applied):
    """Rows of a raw ``data.xfrc_applied`` reordered to project bodies.

    ``mujoco_body_names`` lists the model's body names in MuJoCo body order
    (row 0 is the world). Bodies are matched by link name. A project body that
    MuJoCo does not have, or a nonzero wrench on a MuJoCo body the project does
    not have (the world, or a link MuJoCo kept that the project merged), cannot
    be represented and raises.
    """
    names = list(mujoco_body_names)
    raw = np.asarray(xfrc_applied, dtype=np.float64)
    if raw.shape != (len(names), 6):
        raise ValueError(f"xfrc_applied must have shape ({len(names)}, 6), got {raw.shape}")
    mine = project_body_names(ref)
    missing = [n for n in mine if n not in names]
    if missing:
        raise ValueError(f"MuJoCo model has no body for project link(s) {missing}")
    extra = [n for i, n in enumerate(names) if n not in mine and np.any(raw[i] != 0.0)]
    if extra:
        raise ValueError(f"nonzero xfrc_applied on bodies the project does not model: {extra}")
    return raw[[names.index(n) for n in mine]].copy()


def xfrc_to_mujoco(ref, mujoco_body_names, xfrc):
    """Inverse of :func:`xfrc_from_mujoco`: a full ``(nbody, 6)`` array with zeros
    on the rows the project does not model."""
    names = list(mujoco_body_names)
    mine = project_body_names(ref)
    xfrc = _as_rows(xfrc, len(mine), "xfrc")
    missing = [n for n in mine if n not in names]
    if missing:
        raise ValueError(f"MuJoCo model has no body for project link(s) {missing}")
    raw = np.zeros((len(names), 6))
    raw[[names.index(n) for n in mine]] = xfrc
    return raw
