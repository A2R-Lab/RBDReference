"""Joint-torque regressor numpy reference (D.4 / G.x of the sysID plan).

`tau_inertial = Y(q, qd, qdd) . pi`, where `pi = [pi_1; ...; pi_NB]` stacks each link's
10 standard inertial parameters and `Y` is the joint-torque regressor
(nv x 10*NB). Inverse dynamics is exactly affine in each link's spatial inertia,
so `Y = d(tau)/d(pi)` is exact (no finite differences).
Armature, joint friction and external-force offsets are separate from these columns.

Parameter basis (per link, GRiD/URDF convention):
    pi_i = [ m, h(3)=m*c, I_O(6)=[Ixx, Ixy, Ixz, Iyy, Iyz, Izz] ]
with I_O the inertia about the link-frame ORIGIN (the parser's `topLeft`, the
top-left 3x3 of `get_Imat_by_id`). This is the same basis the D.4 runtime path
stores. Pinocchio's `toDynamicParameters` uses `[m, mc(3), [Ixx,Ixy,Iyy,Ixz,
Iyz,Izz]]` and `[linear; angular]` spatial order; the pinocchio backend applies
the constant 10x10 permutation `P` (a 6x6 swap on the inertia block) so the two
bases line up — see `pinocchio_backend.inverse_dynamics_regressor`.

Spatial convention: internal `[angular; linear]` (Featherstone), matching
`RBDReference.inverse_dynamics` / `cross_operator` / `dual_cross_operator`. The body
regressor `Y_body,i` (6x10) satisfies `f_i = Y_body,i . pi_i` with
`f_i = I_i a_i + v_i x* (I_i v_i)`; the joint regressor is the RNEA backward
force sweep run with a 6x10 right-hand side instead of a 6x1 force.
"""

import numpy as np


# The 10 basis spatial-inertia derivatives dI/dpi_k in GRiD [angular; linear]
# 6x6 order, for pi = [m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz].
#   I(pi) = [[ I_O,        skew(h) ],
#            [ skew(h)^T,  m * I3  ]]
# with skew(h) = [[0,-hz,hy],[hz,0,-hx],[-hy,hx,0]].
def _basis_spatial_inertias():
    bases = []

    # m: lower-right 3x3 = I3
    dm = np.zeros((6, 6))
    dm[3, 3] = dm[4, 4] = dm[5, 5] = 1.0
    bases.append(dm)

    # hx, hy, hz: top-right skew(h) and its transpose (bottom-left)
    def h_basis(axis):
        d = np.zeros((6, 6))
        S = np.zeros((3, 3))
        if axis == 0:  # hx -> skew entries at (1,2)=-1,(2,1)=1
            S[1, 2] = -1.0
            S[2, 1] = 1.0
        elif axis == 1:  # hy -> (0,2)=1,(2,0)=-1
            S[0, 2] = 1.0
            S[2, 0] = -1.0
        else:  # hz -> (0,1)=-1,(1,0)=1
            S[0, 1] = -1.0
            S[1, 0] = 1.0
        d[:3, 3:] = S
        d[3:, :3] = S.T
        return d

    bases.append(h_basis(0))
    bases.append(h_basis(1))
    bases.append(h_basis(2))

    # I_O entries [Ixx, Ixy, Ixz, Iyy, Iyz, Izz] -> symmetric top-left 3x3
    def I_basis(r, c):
        d = np.zeros((6, 6))
        d[r, c] = 1.0
        if r != c:
            d[c, r] = 1.0
        return d

    bases.append(I_basis(0, 0))  # Ixx
    bases.append(I_basis(0, 1))  # Ixy
    bases.append(I_basis(0, 2))  # Ixz
    bases.append(I_basis(1, 1))  # Iyy
    bases.append(I_basis(1, 2))  # Iyz
    bases.append(I_basis(2, 2))  # Izz
    return bases


_BASIS_I = _basis_spatial_inertias()


class _RegressorMixin:
    """Joint-torque / body regressor numpy reference."""

    def body_regressor(self, v, a):
        """6x10 body regressor Y_body with f = Y_body . pi for a single link.

        f = I a + v x* (I v), linear in I, so column k is
            dI_k a + crf(v) dI_k v
        with dI_k the k-th basis spatial inertia and crf = dual_cross_operator.
        Spatial order is internal [angular; linear]; param basis is
        [m, h(3), I_O(6)] (URDF symmetric ordering).
        """
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        crf = self.dual_cross_operator(v)  # 6x6
        Y = np.zeros((6, 10), dtype=np.float64)
        for k, dI in enumerate(_BASIS_I):
            Y[:, k] = dI @ a + crf @ (dI @ v)
        return Y

    def inverse_dynamics_regressor(self, q, qd, qdd, GRAVITY=-9.81):
        """Joint-torque regressor Y (nv x 10*NB) with tau = Y . pi.

        Runs the RNEA forward sweep to get each link's (v_i, a_i), builds each
        link's 6x10 body regressor, and back-propagates the 6x10 blocks up the
        tree exactly like the RNEA force backward pass (X^T accumulation +
        S^T projection onto each ancestor DOF). The link param blocks are
        ordered by body id (column block i = link i's 10 params).
        """
        if getattr(self, '_embedding', None) is not None:
            return self._embedding.inverse_dynamics_regressor(q, qd, qdd, GRAVITY)
        q = np.array(q, dtype=np.float64)
        qd = np.array(qd, dtype=np.float64)
        qdd = np.array(qdd, dtype=np.float64)

        NB = self.robot.get_num_bodies()
        nv = self.robot.get_num_vel()

        # Forward pass: per-link spatial velocity v_i and acceleration a_i.
        v, a, _f = self.inverse_dynamics_fpass(q, qd, qdd, GRAVITY)

        # Backward force sweep with a 6 x (10*NB) right-hand side per link.
        # `Fblk[i]` carries the spatial-force regressor (wrt EVERY link's param
        # block) accumulated at link i — its own 6x10 block lives in columns
        # [10*i:10*i+10], descendants are propagated up via X^T.
        Fblk = [np.zeros((6, 10 * NB), dtype=np.float64) for _ in range(NB)]
        for i in range(NB):
            Fblk[i][:, 10 * i:10 * i + 10] = self.body_regressor(v[:, i], a[:, i])
        Y = np.zeros((nv, 10 * NB), dtype=np.float64)

        for curr_id in range(NB - 1, -1, -1):
            parent_id = self.robot.get_parent_id(curr_id)
            S = np.asarray(self.robot.get_S_by_id(curr_id), dtype=np.float64)
            if S.ndim == 1:
                S = S.reshape(-1, 1)
            inds_f = self.robot.get_joint_index_f(curr_id)
            if not isinstance(inds_f, (list, tuple, np.ndarray)):
                inds_f = [inds_f]
            else:
                inds_f = list(inds_f)
            mimic_scale = self._mimic_multiplier(curr_id)
            if mimic_scale == 0.0:
                inds_f = []  # Keep propagating the body's force block upward.

            # Project the accumulated 6 x (10*NB) onto this link's DOF rows.
            proj = mimic_scale * (S.T @ Fblk[curr_id])  # (ndof_curr, 10*NB)
            for r, fidx in enumerate(inds_f):
                Y[fidx, :] += proj[r, :]

            if parent_id != -1:
                _q = self.robot.q_for_joint(curr_id, q)
                Xmat = np.asarray(
                    self.robot.get_Xmat_Func_by_id(curr_id)(_q), dtype=np.float64
                )
                Fblk[parent_id] = Fblk[parent_id] + Xmat.T @ Fblk[curr_id]

        return Y

    def body_regressor_gradient_col(self, v, a, dv, da):
        """6x10 derivative of the body regressor along ONE state direction.

        Y_body col k = dI_k a + crf(v) (dI_k v) is linear in a and bilinear in
        v, so its directional derivative under (v,a) -> (v+eps dv, a+eps da) is
            dI_k da + crf(dv) (dI_k v) + crf(v) (dI_k dv)
        (three terms — the crf(v)(dI v) product rule; dI_k is a constant basis).
        This is the same shape the RNEA gradient fpass uses for df:
        I da + fx(dv) Iv + fx(v) I dv, with the basis dI_k in place of I.
        """
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        dv = np.asarray(dv, dtype=np.float64).reshape(-1)
        da = np.asarray(da, dtype=np.float64).reshape(-1)
        crf_v = self.dual_cross_operator(v)
        crf_dv = self.dual_cross_operator(dv)
        dY = np.zeros((6, 10), dtype=np.float64)
        for k, dI in enumerate(_BASIS_I):
            dY[:, k] = dI @ da + crf_dv @ (dI @ v) + crf_v @ (dI @ dv)
        return dY

    def inverse_dynamics_regressor_gradient(self, q, qd, qdd, GRAVITY=-9.81):
        """State derivative of the joint-torque regressor (the du x pi cell).

        Returns (dY_dq, dY_dqd), each (nv, nv, 10*NB) with dY_dq[c] = the
        (nv x 10*NB) derivative of Y along tangent direction q_c. Because
        tau = Y . pi with constant pi, these satisfy dY_dq[c] @ pi ==
        (dtau/dq)[:, c] (and likewise for qd) — the B.0 identity, which the
        tests pin against the analytic RNEA gradient.

        Structure mirrors inverse_dynamics_regressor exactly, with the two
        derivative sources the scalar summary hides:
          1. the body-regressor product rule (body_regressor_gradient_col),
             fed by the RNEA gradient fpass's dv/dx, da/dx staging;
          2. the backward X^T propagation differentiates too (dq only): the
             joint's own tangent columns pick up X^T (S_j x* F) exactly as
             the RNEA gradient bpass does for its force RHS (fxS idiom),
             here with the 6 x 10*NB block RHS instead of a force vector.
        """
        q = np.array(q, dtype=np.float64)
        qd = np.array(qd, dtype=np.float64)
        qdd = np.array(qdd, dtype=np.float64)
        NB = self.robot.get_num_bodies()
        nv = self.robot.get_num_vel()
        W = 10 * NB

        v, a, _f = self.inverse_dynamics_fpass(q, qd, qdd, GRAVITY)
        dv_dq, da_dq, _ = self.inverse_dynamics_gradient_fpass_dq(q, qd, v, a, GRAVITY)
        dv_dqd, da_dqd, _ = self.inverse_dynamics_gradient_fpass_dqd(q, qd, v)

        # Base blocks + their per-direction derivatives.
        Fblk = np.zeros((NB, 6, W), dtype=np.float64)
        dFq = np.zeros((NB, nv, 6, W), dtype=np.float64)
        dFqd = np.zeros((NB, nv, 6, W), dtype=np.float64)
        for i in range(NB):
            Fblk[i][:, 10 * i:10 * i + 10] = self.body_regressor(v[:, i], a[:, i])
            for c in range(nv):
                dFq[i, c][:, 10 * i:10 * i + 10] = self.body_regressor_gradient_col(
                    v[:, i], a[:, i], dv_dq[:, c, i], da_dq[:, c, i])
                dFqd[i, c][:, 10 * i:10 * i + 10] = self.body_regressor_gradient_col(
                    v[:, i], a[:, i], dv_dqd[:, c, i], da_dqd[:, c, i])

        dY_dq = np.zeros((nv, nv, W), dtype=np.float64)
        dY_dqd = np.zeros((nv, nv, W), dtype=np.float64)
        for curr_id in range(NB - 1, -1, -1):
            parent_id = self.robot.get_parent_id(curr_id)
            S = np.asarray(self.robot.get_S_by_id(curr_id), dtype=np.float64)
            if S.ndim == 1:
                S = S.reshape(-1, 1)
            inds_f = self.robot.get_joint_index_f(curr_id)
            inds_f = list(inds_f) if isinstance(inds_f, (list, tuple, np.ndarray)) else [inds_f]
            idx = self.robot.get_joint_index_v(curr_id)
            idx_cols = list(idx) if isinstance(idx, (list, tuple, np.ndarray)) else [idx]
            mimic_scale = self._mimic_multiplier(curr_id)
            if mimic_scale == 0.0:
                inds_f = []
                idx_cols = []

            # Projection: S is q-independent, so only the block derivative
            # projects (dY[c] rows += alpha * S^T dF[c]).
            for c in range(nv):
                proj_q = mimic_scale * (S.T @ dFq[curr_id, c])
                proj_qd = mimic_scale * (S.T @ dFqd[curr_id, c])
                for r, fidx in enumerate(inds_f):
                    dY_dq[c][fidx, :] += proj_q[r, :]
                    dY_dqd[c][fidx, :] += proj_qd[r, :]

            if parent_id != -1:
                _q = self.robot.q_for_joint(curr_id, q)
                Xmat = np.asarray(
                    self.robot.get_Xmat_Func_by_id(curr_id)(_q), dtype=np.float64
                )
                XT = Xmat.T
                for c in range(nv):
                    dFq[parent_id, c] += XT @ dFq[curr_id, c]
                    dFqd[parent_id, c] += XT @ dFqd[curr_id, c]
                # dq-only: the propagation's own X(q_j) derivative — the
                # joint's tangent columns get X^T (S_j x* Fblk), the block
                # form of the RNEA gradient bpass's
                #   df_dq[:, vcol, parent] += alpha * X^T fxS(S_col, f).
                S_cols = np.asarray(S).reshape(6, -1)
                for j, vcol in enumerate(idx_cols):
                    dFq[parent_id, vcol] += mimic_scale * (
                        XT @ (self.dual_cross_operator(S_cols[:, j]) @ Fblk[curr_id]))
                Fblk[parent_id] += XT @ Fblk[curr_id]

        # Arrays already have shape (nv, nv, W), including nv == 0.
        return dY_dq, dY_dqd

    def forward_dynamics_parameter_gradient(self, q, qd, u, GRAVITY=-9.81):
        """Forward-dynamics gradient w.r.t. the inertial params: ∂q̈/∂π.

        From `M(π)·q̈ + c(q,q̇,π) = u` with `u` fixed, differentiating in π gives
        `∂q̈/∂π = − M⁻¹ · Y(q, q̇, q̈_actual)` because `ID(q,q̇,q̈,π) = M q̈ + c`
        is affine in π with Jacobian `Y` at the *actual* acceleration. So:

          1. q̈_actual = forward_dynamics(q, q̇, u)
          2. Y = inverse_dynamics_regressor(q, q̇, q̈_actual)   (nv x 10*NB)
          3. ∂q̈/∂π = − minv(q) · Y                          (nv x 10*NB)

        reuses the existing minv + regressor; no new factorization (mirrors the
        CUDA emit `forward_dynamics_parameter_gradient` = −Minv·Y). Result is nv x 10*NB.
        """
        qdd = self._forward_dynamics(q, qd, u, f_ext=None, gravity=GRAVITY)
        Y = np.asarray(
            self.inverse_dynamics_regressor(q, qd, qdd, GRAVITY=GRAVITY), dtype=np.float64
        )
        Minv = np.asarray(self.minv(q), dtype=np.float64)
        return -(Minv @ Y)

    @property
    def armature_slots(self):
        """Independent scalar velocity slots, in compact parameter-column order."""
        slots = []
        for jid in range(self.robot.get_num_joints()):
            joint = self.robot.get_joint_by_id(jid)
            if ((self.robot.floating_base and jid == 0)
                    or self.robot.joint_is_spherical(jid) or joint.is_mimic):
                continue
            slots.append(int(self.robot.get_joint_index_v(jid)))
        return tuple(sorted(set(slots)))

    def armature_regressor(self, qdd):
        """Return diag(qdd) S, shape (nv, n_a), in ``armature_slots`` order.

        This block is independent of q and qd. Its qdd derivative is the constant
        selection structure: column j has derivative one only at row/slot slots[j].
        Link-inertia regressor columns are unchanged.
        """
        qdd = np.asarray(qdd, dtype=np.float64)
        nv, slots = self.robot.get_num_vel(), self.armature_slots
        if qdd.shape != (nv,):
            raise ValueError(f"qdd must have shape ({nv},)")
        result = np.zeros((nv, len(slots)))
        result[list(slots), np.arange(len(slots))] = qdd[list(slots)]
        return result

    def forward_dynamics_armature_gradient(self, q, qd, u, f_ext=None, GRAVITY=-9.81):
        """Return -Minv_eff diag(qdd_actual) S, shape (nv, n_a).

        State, input torque, gravity and external loads are held fixed. Both the
        inverse mass and actual acceleration use this model's installed parameters.
        No derivative of a setter or higher derivative of this result is promised.
        """
        bias, *_ = self.inverse_dynamics(q, qd, f_ext=f_ext, GRAVITY=GRAVITY)
        minv = np.asarray(self.minv(q))
        qdd = minv @ (np.asarray(u) - bias)
        slots = list(self.armature_slots)
        return -minv[:, slots] * qdd[slots][None, :]
