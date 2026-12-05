"""Shared time integration and implicit forward-dynamics derivatives."""
import numpy as np


def butcher(integrator_type: str):
    """Return (c_list, b_list) for the given integrator.

    Each noninitial stage retracts from the original q using the preceding
    stage velocity, and updates the original v using the preceding stage
    acceleration. b weights BOTH stage velocities and accelerations.
    Lengths: len(c_list) = N-1, len(b_list) = N (N = stage count).
    """
    if integrator_type == "euler":
        return [], [1.0]
    if integrator_type in ("semi_implicit_euler", "constant_acceleration"):
        return [], [1.0]
    if integrator_type == "midpoint":
        return [0.5], [0.0, 1.0]
    if integrator_type == "trapezoidal":  # explicit trapezoidal / Heun
        return [1.0], [0.5, 0.5]
    if integrator_type == "rk4":
        return [0.5, 0.5, 1.0], [1.0 / 6.0, 2.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0]
    raise ValueError(f"Unknown integrator_type: {integrator_type}")


def integrate_step(retract, acceleration, q, qd, u, dt, integrator_type, **loads):
    """Advance one step with the supplied manifold retraction and dynamics."""
    c_list, b_list = butcher(integrator_type)
    q = np.asarray(q, dtype=np.float64)
    qd = np.asarray(qd, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    qdd1 = np.asarray(acceleration(q, qd, u, **loads)).reshape(-1)
    if integrator_type == "euler":
        q_new = retract(q, dt * qd)
        v_new = qd + dt * qdd1
        return np.concatenate([q_new, v_new])
    if integrator_type == "semi_implicit_euler":
        v_new = qd + dt * qdd1
        q_new = retract(q, dt * v_new)
        return np.concatenate([q_new, v_new])
    if integrator_type == "constant_acceleration":
        # Single-stage constant acceleration: v reads qdd Euler-style; q
        # retracts the combined tangent dt*qd + 0.5*dt^2*qdd in ONE step. For
        # fixed-base this is q + dt*qd + 0.5*dt^2*qdd; for floating-base
        # retract applies the SE(3) Lie retract of the combined tangent.
        v_new = qd + dt * qdd1
        q_new = retract(q, dt * qd + 0.5 * dt * dt * qdd1)
        return np.concatenate([q_new, v_new])
    # Full-state stages, each retracted from the original configuration.
    N = len(b_list)
    qdd_list = [qdd1]
    qd_list = [qd]
    prev_qdd = qdd1
    for stage_idx in range(1, N):
        c_prev = c_list[stage_idx - 1]
        p_q  = retract(q, c_prev * dt * qd_list[-1])
        p_qd = qd + c_prev * dt * prev_qdd
        stage_qdd = np.asarray(acceleration(p_q, p_qd, u, **loads)).reshape(-1)
        qdd_list.append(stage_qdd)
        qd_list.append(p_qd)
        prev_qdd = stage_qdd
    accel = sum(b * qdd for b, qdd in zip(b_list, qdd_list))
    velocity = sum(b * v for b, v in zip(b_list, qd_list))
    q_new = retract(q, dt * velocity)
    v_new = qd + dt * accel
    return np.concatenate([q_new, v_new])


def compose_fd_hessian(Minv, id_blocks, fd_gradient):
    """Implicit derivatives of M(q) qdd + bias(q, v) = u, in public block order."""
    di2_dq, di2_dqd, di2_dvdq, dm_dq = id_blocks
    fd_dq, fd_dqd = fd_gradient
    daba_dqdq = -np.einsum('il,ljk->ijk', Minv, di2_dq + np.einsum('ilk,lj->ijk', dm_dq, fd_dq) + np.einsum('ilk,lj->ikj', dm_dq, fd_dq))
    daba_dvdq = -np.einsum('il,ljk->ijk', Minv, di2_dvdq + np.einsum('ilk,lj->ijk', dm_dq, fd_dqd))
    daba_dvdv = -np.einsum('il,ljk->ijk', Minv, di2_dqd)
    daba_dtdq = -np.einsum('il,ljk->ijk', Minv, np.einsum('ilk,lj->ijk', dm_dq, Minv))
    return daba_dqdq, daba_dvdq, daba_dvdv, daba_dtdq


def _root_acceleration(gravity):
    """Spatial acceleration of the inertial frame in the RNEA/ABA convention."""
    acceleration = np.zeros(6)
    acceleration[5] = -gravity
    return acceleration
