"""Loaded analytic dynamics on planar and spherical mid-chain joints."""
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from RBDReference import RBDReference
from URDFParser import URDFParser


@pytest.fixture(params=["spherical", "planar"])
def midchain(tmp_path, request):
    kind = request.param
    import xml.etree.ElementTree as ET
    from RBDReference.tests.test_spherical_joint_equivalence import (
        FIX, _build_pin_mixed, _grid, _q_mixed
    )

    rng = np.random.default_rng(326)
    if kind == "spherical":
        ref = RBDReference(_grid("mixed_spherical_arm.urdf"))
        model = _build_pin_mixed()
        q = _q_mixed(rng)
    else:
        # GRiD exposes three independent coordinates for a planar joint.
        # Build the corresponding Pinocchio chain explicitly, with massless
        # sliders and real joints on both sides of the planar block.
        tree = ET.parse(Path(FIX) / "planar_arm.urdf")
        root = tree.getroot()
        root.append(ET.fromstring('<link name="pedestal"/>'))
        root.append(ET.fromstring('<joint name="upstream" type="revolute"><parent link="pedestal"/>'
                                  '<child link="base"/><axis xyz="1 0 0"/>'
                                  '<limit effort="10" velocity="10" lower="-2" upper="2"/></joint>'))
        path = tmp_path / "midchain.urdf"
        tree.write(path)
        ref = RBDReference(URDFParser().parse(str(path), floating_base=False))
        root.remove(root.find("joint[@name='planar_joint']"))
        for link in ("x_link", "y_link"):
            root.append(ET.fromstring(f'<link name="{link}"/>'))
        for name, joint_type, parent, child, axis, origin in (
            ("px","prismatic","base","x_link","1 0 0","0.1 0 0.15"),
            ("py","prismatic","x_link","y_link","0 1 0","0 0 0"),
            ("rz","revolute","y_link","link1","0 0 1","0 0 0")
        ):
            root.append(ET.fromstring(f'<joint name="{name}" type="{joint_type}">'
                                      f'<parent link="{parent}"/><child link="{child}"/>'
                                      f'<axis xyz="{axis}"/><origin xyz="{origin}"/>'
                                      '<limit effort="10" velocity="10" lower="-2" upper="2"/></joint>'))
        model = pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
        q = rng.normal(size=model.nq)
    v, a = rng.normal(size=(2, model.nv))
    model.gravity.linear = np.array([0., 0., -2.3])
    data = model.createData()
    wrench = rng.normal(size=(ref.robot.get_num_bodies(), 6))
    forces = pin.StdVec_Force()
    forces.append(pin.Force.Zero())
    for row in wrench:
        forces.append(pin.Force(row[3:], row[:3]))
    loads = dict(gravity=-2.3, f_ext=wrench)

    tau = pin.rnea(model, data, q, v, a, forces).copy()
    return ref, model, data, q, v, a, forces, loads, tau


def test_midchain_value_round_trip(midchain):
    ref, model, data, q, v, a, forces, loads, tau = midchain
    np.testing.assert_allclose(ref.inverse_dynamics(q,v,a,**loads)[0], tau, atol=1e-12)
    np.testing.assert_allclose(ref.aba(q,v,tau,**loads), a, atol=2e-12)
    np.testing.assert_allclose(ref.forward_dynamics(q,v,tau,**loads), a, atol=2e-12)


def test_midchain_energy_and_regressors(midchain):
    ref, model, data, q, v, a, forces, loads, tau = midchain
    np.testing.assert_allclose(ref.nonlinear_effects(q,v,**loads),
                               pin.rnea(model,data,q,v,np.zeros_like(v),forces), atol=2e-12)
    np.testing.assert_allclose(ref.generalized_gravity(q,gravity=-2.3),
                               pin.computeGeneralizedGravity(model,data,q), atol=2e-12)
    np.testing.assert_allclose(ref.mechanical_energy(q,v,gravity=-2.3),
                               pin.computeMechanicalEnergy(model,data,q,v), atol=2e-12)
    def regressor(position, velocity):
        raw = pin.computeJointTorqueRegressor(model,data,position,velocity,a)
        blocks = raw.reshape(model.nv,-1,10)[:,:,[0,1,2,3,4,5,7,6,8,9]]
        return blocks.reshape(model.nv,-1)
    Y = regressor(q,v)
    np.testing.assert_allclose(ref.inverse_dynamics_regressor(q,v,a,gravity=-2.3),Y,atol=2e-12)
    minv = np.linalg.inv(pin.crba(model,data,q))
    np.testing.assert_allclose(ref.forward_dynamics_parameter_gradient(q,v,tau,**loads),-minv@Y,atol=2e-10)
    slots = list(ref.armature_slots)
    np.testing.assert_allclose(ref.forward_dynamics_armature_gradient(q,v,tau,**loads),
                               -minv[:,slots]*a[slots],atol=2e-10)
    Yq,Yv = ref.inverse_dynamics_regressor_gradient(q,v,a,gravity=-2.3)
    h = 1e-5
    for k,step in enumerate(h*np.eye(model.nv)):
        qp, qm = pin.integrate(model,q,step), pin.integrate(model,q,-step)
        np.testing.assert_allclose(Yq[k],(regressor(qp,v)-regressor(qm,v))/(2*h),atol=2e-8)
        np.testing.assert_allclose(Yv[k],(regressor(q,v+step)-regressor(q,v-step))/(2*h),atol=2e-8)


def test_midchain_fd_and_step_derivatives(midchain):
    ref, model, data, q, v, a, forces, loads, tau = midchain
    h = 1e-5
    def fd_gradient(position):
        return np.stack(pin.computeABADerivatives(model,data,position,v,tau,forces))
    actual = ref.forward_dynamics_gradient(q,v,tau,**loads)
    np.testing.assert_allclose(actual,fd_gradient(q)[:2],atol=2e-10)
    H = ref.fdsva_so(q,v,tau,**loads)
    for k,step in enumerate(h*np.eye(model.nv)):
        qp, qm = pin.integrate(model,q,step), pin.integrate(model,q,-step)
        delta = (fd_gradient(qp)-fd_gradient(qm))/(2*h)
        for block,expected in zip((H[0],H[1],H[3]),delta):
            np.testing.assert_allclose(block[:,:,k],expected,atol=3e-7,rtol=2e-7)
    # For a single stage the independent oracle is just pin.integrate plus
    # the Pinocchio ABA Jacobians. Differentiate it in the same moving basis.
    dt = .003
    def step_gradient(position):
        acceleration = pin.aba(model,data,position,v,tau,forces).copy()
        velocity = v + dt*acceleration
        qjac,vjac,minv = fd_gradient(position)
        bottom = np.hstack((dt*qjac,np.eye(model.nv)+dt*vjac,dt*minv))
        top = dt*pin.dIntegrate(model,position,dt*velocity,pin.ARG1) @ bottom
        top[:,:model.nv] += pin.dIntegrate(model,position,dt*velocity,pin.ARG0)
        return np.vstack((top,bottom))
    args = q,v,tau,dt,"semi_implicit_euler"
    expected = np.r_[pin.integrate(model,q,dt*(v+dt*a)),v+dt*a]
    np.testing.assert_allclose(ref.plant_step(*args,**loads),expected,atol=2e-12)
    np.testing.assert_allclose(ref.plant_step_gradient(*args,**loads),step_gradient(q),atol=2e-10)
    step_hessian = ref.plant_step_hessian(*args,**loads)
    for k,step in enumerate(h*np.eye(model.nv)):
        qp, qm = pin.integrate(model,q,step), pin.integrate(model,q,-step)
        np.testing.assert_allclose(step_hessian[:,k,:],(step_gradient(qp)-step_gradient(qm))/(2*h),
                                   atol=2e-7,rtol=2e-7)


def test_midchain_force_hessian(midchain):
    ref, model, data, q, v, a, forces, loads, _ = midchain
    def gradient(position, active):
        force_args = (forces,) if active else ()
        return pin.computeRNEADerivatives(model,data,position,v,a,*force_args)[0].copy()
    h = 1e-5
    def delta(position):
        return gradient(position, True) - gradient(position, False)
    expected = np.stack([(delta(pin.integrate(model,q,e)) - delta(pin.integrate(model,q,-e))) / (2*h)
                         for e in h*np.eye(model.nv)], axis=-1)
    assert np.max(np.abs(expected)) > .1
    for sweep in (ref.idsva_so_world_frame, ref.idsva_so_body_frame):
        bare = sweep(q,v,a,gravity=-2.3)
        loaded = sweep(q,v,a,**loads)
        np.testing.assert_allclose(loaded[0]-bare[0],expected,atol=2e-8)
        for old,new in zip(bare[1:],loaded[1:]):
            np.testing.assert_array_equal(old,new)
