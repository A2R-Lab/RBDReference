import contextlib
import copy
import io
from dataclasses import dataclass
from typing import List

import numpy as np
from bs4 import BeautifulSoup

from .. import RBDReference
from URDFParser.Joint import Joint
from URDFParser.Robot import Robot
from URDFParser.URDFParser import URDFParser

from .conventions import (
    ConventionMismatch,
    movable_joint_names_excluding_floating_root,
    normalize_matrix,
    normalize_vector,
)


class ProjectParseError(RuntimeError):
    """Raised when the strict GRiD-side parser flow fails."""


@dataclass
class ProjectModelAdapter:
    spec: object
    base_mode: str
    robot: Robot
    reference: RBDReference
    parse_output: str
    mismatches: List[ConventionMismatch]

    @property
    def nq(self) -> int:
        return self.robot.get_num_pos()

    @property
    def nv(self) -> int:
        return self.robot.get_num_vel()

    @property
    def joint_names(self) -> List[str]:
        return [joint.get_name() for joint in self.robot.get_joints_ordered_by_id()]

    @property
    def actuated_joint_names(self) -> List[str]:
        return movable_joint_names_excluding_floating_root(self.base_mode, self.joint_names)

    @property
    def fixed_joint_names(self) -> List[str]:
        return self.robot.get_fixed_joint_names()

    @property
    def joint_types_by_id(self):
        return self.robot.get_joint_types_by_id()

    @property
    def joint_types_by_name(self):
        return self.robot.get_joint_types_by_name()

    def inverse_dynamics(self, q, qd, qdd, *, gravity=-9.81, f_ext=None):
        c, _v, _a, _f = self.reference.inverse_dynamics(q, qd, qdd, f_ext=f_ext, gravity=gravity)
        return normalize_vector(c)

    def aba(self, q, qd, tau, *, gravity=-9.81, f_ext=None):
        return normalize_vector(self.reference.aba(q, qd, tau, f_ext=f_ext, gravity=gravity))

    def forward_dynamics(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        return normalize_vector(self.reference.forward_dynamics(q, qd, u, f_ext=f_ext, gravity=gravity))

    def minv(self, q):
        return normalize_matrix(self.reference.minv(q))

    def crba(self, q):
        return normalize_matrix(self.reference.crba(q))

    # ----- Energy / generalized gravity / Coriolis (R1) -----

    def generalized_gravity(self, q, *, gravity=-9.81):
        return normalize_vector(self.reference.generalized_gravity(q))

    def nonlinear_effects(self, q, qd, *, gravity=-9.81, f_ext=None):
        return normalize_vector(self.reference.nonlinear_effects(q, qd))

    def kinetic_energy(self, q, qd):
        return float(self.reference.kinetic_energy(q, qd))

    def potential_energy(self, q, *, gravity=-9.81):
        return float(self.reference.potential_energy(q))

    def mechanical_energy(self, q, qd, *, gravity=-9.81):
        return float(self.reference.mechanical_energy(q, qd))

    def coriolis_matrix(self, q, qd):
        return normalize_matrix(self.reference.coriolis_matrix(q, qd))

    # ----- CoM / centroidal (R2/R3) -----

    def com(self, q):
        return normalize_vector(self.reference.com(q))

    def jacobian_com(self, q):
        return normalize_matrix(self.reference.jacobian_com(q))

    def ccrba(self, q, qd):
        A, h = self.reference.ccrba(q, qd)
        return normalize_matrix(A), normalize_vector(h)

    def centroidal_momentum(self, q, qd):
        return normalize_vector(self.reference.centroidal_momentum(q, qd))

    def centroidal_momentum_time_variation(self, q, qd, qdd):
        return normalize_vector(
            self.reference.centroidal_momentum_time_variation(q, qd, qdd)
        )

    def centroidal_dynamics_derivatives(self, q, qd, qdd):
        dh_dq, dhdot_dq, dhdot_dv, dhdot_da = self.reference.centroidal_dynamics_derivatives(
            q, qd, qdd
        )
        return (
            normalize_matrix(dh_dq),
            normalize_matrix(dhdot_dq),
            normalize_matrix(dhdot_dv),
            normalize_matrix(dhdot_da),
        )

    # ----- Joint-torque regressor (sysID) -----

    @property
    def body_joint_names(self):
        """Ordered project joint name per body id (for the regressor column map)."""
        nb = self.robot.get_num_bodies()
        names = []
        for b in range(nb):
            joint = self.robot.get_joint_by_id(b)
            names.append(joint.get_name() if joint is not None else None)
        return names

    def inverse_dynamics_regressor(self, q, qd, qdd, *, gravity=-9.81):
        return normalize_matrix(self.reference.inverse_dynamics_regressor(q, qd, qdd))

    def inverse_dynamics_regressor_gradient(self, q, qd, qdd, *, gravity=-9.81):
        """State derivative of the joint-torque regressor: (dY_dq, dY_dqd),
        each (nv, nv, 10*NB) with slice [c] = dY/d(x_c) (the B.0 du x pi cell)."""
        dY_dq, dY_dqd = self.reference.inverse_dynamics_regressor_gradient(q, qd, qdd)
        return np.asarray(dY_dq, dtype=np.float64), np.asarray(dY_dqd, dtype=np.float64)

    def forward_dynamics_parameter_gradient(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        """Forward-dynamics inertial-parameter gradient dqdd/dpi (nv x 10*NB)."""
        return normalize_matrix(self.reference.forward_dynamics_parameter_gradient(q, qd, u))

    def inverse_dynamics_gradient(self, q, qd, qdd, *, gravity=-9.81, f_ext=None):
        dc_du = normalize_matrix(self.reference.inverse_dynamics_gradient(q, qd, qdd, f_ext=f_ext, gravity=gravity))
        return dc_du[:, : self.nv], dc_du[:, self.nv :]

    def forward_dynamics_gradient(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        dqdd_dq, dqdd_dqd = self.reference.forward_dynamics_gradient(q, qd, u, f_ext=f_ext, gravity=gravity)
        return normalize_matrix(dqdd_dq), normalize_matrix(dqdd_dqd)

    def f_ext_gradient(self, q):
        """Project numpy oracle for the f_ext gradient column (section A).

        Returns (dtau_dfext, dqdd_dfext, did_du_dfext_dq) matching the
        pinocchio backend's `f_ext_gradient`."""
        g = self.reference.f_ext_gradient(q)
        return (
            normalize_matrix(g["dtau_dfext"]),
            normalize_matrix(g["dqdd_dfext"]),
            np.asarray(g["did_du_dfext_dq"], dtype=np.float64),
        )

    def idsva_so_body_frame(self, q, qd, qdd, *, gravity=-9.81, f_ext=None):
        d2tau_dq, d2tau_dqd, d2tau_dvdq, dM_dq = self.reference.idsva_so_body_frame(q, qd, qdd, gravity=gravity, f_ext=f_ext)
        return (
            np.asarray(d2tau_dq, dtype=np.float64),
            np.asarray(d2tau_dqd, dtype=np.float64),
            np.asarray(d2tau_dvdq, dtype=np.float64),
            np.asarray(dM_dq, dtype=np.float64),
        )

    def fdsva_so(self, q, qd, u, *, gravity=-9.81, f_ext=None):
        daba_dqdq, daba_dvdq, daba_dvdv, daba_dtdq = self.reference.fdsva_so(q, qd, u, gravity=gravity, f_ext=f_ext)
        return (
            np.asarray(daba_dqdq, dtype=np.float64),
            np.asarray(daba_dvdq, dtype=np.float64),
            np.asarray(daba_dvdv, dtype=np.float64),
            np.asarray(daba_dtdq, dtype=np.float64),
        )

    # ----- Time integrators -----
    # Thin pass-through to `RBDReference.integrator` / `.integrator_gradient`,
    # which host the canonical Python implementation (same layering as
    # forward_dynamics, minv, etc.). Floating-base support is implemented
    # in RBDReference via Lie-group retract + SO(3) right-Jacobian.

    def integrator(self, q, qd, u, dt, integrator_type: str = "euler", *, gravity=-9.81, f_ext=None):
        return normalize_vector(
            self.reference.integrator(q, qd, u, dt, integrator_type=integrator_type, f_ext=f_ext, gravity=gravity)
        )

    def integrator_gradient(self, q, qd, u, dt, integrator_type: str = "euler", *, gravity=-9.81, f_ext=None):
        """Return [A | B] of shape (2*nv, 3*nv) in tangent-space column order
        [d/dq | d/dqd | d/du]. For floating-base the d/dq columns are in the
        nv-tangent of q (not the nq scalar perturbation). `f_ext` (optional,
        body-major local-frame) is threaded into every FD value/gradient eval."""
        return normalize_matrix(
            self.reference.integrator_gradient(q, qd, u, dt, integrator_type=integrator_type, f_ext=f_ext, gravity=gravity)
        )

    # ----- General-frame Jacobians + operational-space inertia (E2) -----

    def frame_jacobian(self, q, frame_name: str, reference_frame="LOCAL_WORLD_ALIGNED"):
        return normalize_matrix(
            self.reference.frame_jacobian(q, frame_name, reference_frame)
        )

    def frame_jacobian_dot(self, q, qd, frame_name: str,
                           reference_frame="LOCAL_WORLD_ALIGNED"):
        return normalize_matrix(
            self.reference.frame_jacobian_dot(q, qd, frame_name, reference_frame)
        )

    def frame_velocity(self, q, qd, frame_name: str, reference_frame="LOCAL_WORLD_ALIGNED"):
        return normalize_vector(self.reference.frame_velocity(q, qd, frame_name, reference_frame))

    def frame_acceleration(self, q, qd, qdd, frame_name: str, reference_frame="LOCAL_WORLD_ALIGNED"):
        return normalize_vector(self.reference.frame_acceleration(q, qd, qdd, frame_name, reference_frame))

    def frame_velocity_derivatives(self, q, qd, frame_name: str, reference_frame="LOCAL_WORLD_ALIGNED"):
        return tuple(normalize_matrix(m) for m in
                     self.reference.frame_velocity_derivatives(q, qd, frame_name, reference_frame))

    def frame_acceleration_derivatives(self, q, qd, qdd, frame_name: str, reference_frame="LOCAL_WORLD_ALIGNED"):
        return tuple(normalize_matrix(m) for m in
                     self.reference.frame_acceleration_derivatives(q, qd, qdd, frame_name, reference_frame))

    def osc_inertia(self, q, frame_name: str, reference_frame="LOCAL_WORLD_ALIGNED"):
        return normalize_matrix(
            self.reference.osc_inertia(q, frame_name, reference_frame)
        )

    def end_effector_pose(self, q, target_name: str, offset=None):
        if offset is None:
            offset = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        ee_pose = self.reference.end_effector_pose(
            q,
            ee_joint_names=target_name,
            ee_offsets=[offset],
        )[0]
        return normalize_vector(np.asarray(ee_pose).reshape(-1))

    def end_effector_rotation_matrix(self, q, target_name: str):
        if target_name in self.joint_names:
            joint = self.robot.get_joint_by_name(target_name)
            target_id = joint.get_id()
            xmat_hom = np.eye(4)
            curr_id = target_id
            while curr_id != -1:
                curr_x = self.robot.get_Xmat_hom_Func_by_id(curr_id)(self.robot.q_for_joint(curr_id, q))
                xmat_hom = np.matmul(curr_x, xmat_hom)
                curr_id = self.robot.get_parent_id(curr_id)
            return normalize_matrix(np.asarray(xmat_hom[:3, :3], dtype=np.float64))

        fixed_joint = self.robot.get_fixed_joint_by_name(target_name)
        if fixed_joint is None:
            raise ValueError(f"Could not find joint or fixed joint named: {target_name}")
        if fixed_joint.parent_name == -1:
            xmat_hom = fixed_joint.get_transformation_matrix_hom()
        else:
            parent = self.robot.get_joint_by_name(fixed_joint.parent_name)
            xmat_hom = fixed_joint.get_transformation_matrix_hom()
            curr_id = parent.get_id()
            while curr_id != -1:
                curr_x = self.robot.get_Xmat_hom_Func_by_id(curr_id)(self.robot.q_for_joint(curr_id, q))
                xmat_hom = np.matmul(curr_x, xmat_hom)
                curr_id = self.robot.get_parent_id(curr_id)
        return normalize_matrix(np.asarray(xmat_hom[:3, :3], dtype=np.float64))

    def end_effector_pose_gradient(self, q, target_name: str, offset=None):
        if offset is None:
            offset = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        dee_pose = self.reference.end_effector_pose_gradient(
            q,
            ee_joint_names=target_name,
            ee_offsets=[offset],
        )[0]
        return normalize_matrix(dee_pose)

    def end_effector_pose_hessian(self, q, target_name: str, offset=None):
        if offset is None:
            offset = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        if self.base_mode == "floating":
            d2ee_pose = self.reference.end_effector_pose_hessian(
                q,
                offsets=[offset],
                ee_joint_names=target_name,
            )[0]
            return np.asarray(d2ee_pose, dtype=np.float64)

        target_joint = self.robot.get_joint_by_name(target_name)
        if target_joint is None:
            raise ValueError(f"Hessian helper only supports articulated joint targets, got {target_name}.")
        leaf_ids = self.robot.get_leaf_nodes()
        if target_joint.get_id() not in leaf_ids:
            raise ValueError(
                f"Hessian helper analytic path currently expects a leaf joint target, got {target_name}."
            )
        leaf_index = leaf_ids.index(target_joint.get_id())
        d2ee_pose = self.reference.end_effector_pose_hessian(
            q,
            offsets=[offset],
        )[leaf_index]
        return np.asarray(d2ee_pose, dtype=np.float64)


def build_project_adapter(
    spec,
    resolved_model,
    base_mode: str,
) -> ProjectModelAdapter:
    floating_base = base_mode == "floating"
    robot, parse_output = strict_parse_robot(
        resolved_model.urdf_path,
        floating_base=floating_base,
    )
    mismatches = [
        ConventionMismatch(
            category="joint_order",
            detail="Joint order follows parser-defined DFS order with Pinocchio-style sibling sorting by child subtree name.",
        ),
    ]
    if floating_base:
        mismatches.append(
            ConventionMismatch(
                category="floating_base_quaternion",
                detail=(
                    "GRiD floating-base configurations use Pinocchio's layout: "
                    "q = [xyz, quaternion xyzw, joints], v = [linear, angular, joints]."
                ),
            )
        )
    return ProjectModelAdapter(
        spec=spec,
        base_mode=base_mode,
        robot=robot,
        reference=RBDReference(robot),
        parse_output=parse_output,
        mismatches=mismatches,
    )


def strict_parse_robot(
    urdf_path: str,
    floating_base: bool,
):
    parser = URDFParser()
    output_capture = io.StringIO()

    try:
        with contextlib.redirect_stdout(output_capture):
            Joint.floating_base = floating_base
            with open(urdf_path, "r", encoding="utf-8") as urdf_file:
                parser.soup = BeautifulSoup(urdf_file.read(), "xml").find("robot")
            if parser.soup is None:
                raise ValueError("URDF file did not contain a <robot> root element.")
            parser.robot = Robot(
                parser.soup["name"],
                floating_base,
                True,
            )
            parser.parse_links()
            parser.parse_joints()
            parser.renumber_linksJoints(using_quaternion=True, joint_ordering="pinocchio_order")
            parser.print_joint_order()
            robot = copy.deepcopy(parser.robot)
    except Exception as exc:
        raise ProjectParseError(str(exc)) from exc

    return robot, output_capture.getvalue()
