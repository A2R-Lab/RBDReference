"""A follower wrench enters the configuration Hessian on either IDSVA sweep."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from RBDReference import RBDReference
from RBDReference.equivalents.pinocchio_backend import build_pinocchio_adapter
from URDFParser import URDFParser


@pytest.mark.parametrize("model, floating", [
    ("signed_axis_arm", False), ("signed_axis_arm", True), ("fr3", False), ("fr3", True)
])
def test_loaded_idsva_matches_independent_pinocchio_jacobians(model, floating):
    path = str(Path(__file__).resolve().parents[1] / "robot_assets" / (model + ".urdf"))
    robot = URDFParser().parse(path, floating_base=floating)
    ref = RBDReference(robot)
    oracle = build_pinocchio_adapter(None, SimpleNamespace(urdf_path=path), "floating" if floating else "fixed")
    q = np.linspace(-.16, .32, robot.get_num_pos())
    if floating:
        q[3:7] /= np.linalg.norm(q[3:7])
    v = np.linspace(-.31, .27, robot.get_num_vel())
    a = v[::-1].copy()
    f = np.random.default_rng(271).normal(size=(robot.get_num_bodies(), 6))
    def delta_gradient(position):
        loaded, _ = oracle.inverse_dynamics_gradient(position, v, a, gravity=-2.3, f_ext=f)
        bare, _ = oracle.inverse_dynamics_gradient(position, v, a, gravity=-2.3)
        return loaded - bare

    h = 1e-5
    expected = np.stack([(delta_gradient(oracle._pin_integrate(q, e)) -
                          delta_gradient(oracle._pin_integrate(q, -e))) / (2*h)
                         for e in h*np.eye(len(v))], axis=-1)
    assert np.max(np.abs(expected)) > .1
    for sweep in (ref.idsva_so_body_frame, ref.idsva_so_world_frame, ref.idsva_so):
        bare = sweep(q, v, a, gravity=-2.3)
        loaded = sweep(q, v, a, gravity=-2.3, f_ext=f)
        double = sweep(q, v, a, gravity=-2.3, f_ext=(2*f).ravel())
        np.testing.assert_allclose(loaded[0] - bare[0], expected, atol=5e-8, rtol=1e-8)
        np.testing.assert_allclose(double[0] - bare[0], 2*(loaded[0] - bare[0]), atol=2e-12)
        for old, new in zip(bare[1:], loaded[1:]):
            np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("floating", [False, True])
def test_polynomial_hessian_through_reduced_chart(tmp_path, floating):
    from RBDReference.tests.test_joint_dynamics_coupling_fold import _urdf, _parse, _state

    robot = _parse(_urdf(tmp_path, "polynomial"), floating)
    ref = RBDReference(robot, use_joint_dynamics=True, friction_model="tanh", friction_width=.8)
    rng = np.random.default_rng(703)
    y, v, a = _state(rng, robot)
    armature = np.zeros_like(v)
    armature[-2:] = [.01, .1]
    ref.set_armature(armature)
    loads = dict(gravity=-2.3, f_ext=rng.normal(size=(robot.get_num_bodies(), 6)))
    result = ref.idsva_so(y, v, a, **loads)
    h = 2e-5
    for k, e in enumerate(h*np.eye(len(v))):
        plus, minus = ref.integrate(y, e), ref.integrate(y, -e)
        dq = (ref.inverse_dynamics_gradient(plus, v, a, **loads)
              - ref.inverse_dynamics_gradient(minus, v, a, **loads)) / (2*h)
        dv = (ref.inverse_dynamics_gradient(y, v+e, a, **loads)
              - ref.inverse_dynamics_gradient(y, v-e, a, **loads)) / (2*h)
        dm = (ref.crba(plus) - ref.crba(minus)) / (2*h)
        for slab, expected in zip(result, (dq[:,:len(v)], dv[:,len(v):], dq[:,len(v):], dm)):
            np.testing.assert_allclose(slab[:,:,k], expected, atol=2e-7, rtol=2e-7)


def test_polynomial_body_pass_and_regressor_derivatives(tmp_path):
    from RBDReference.tests.test_embedding_projection import _parse, _poly_urdf, _random_state
    robot = _parse(_poly_urdf(tmp_path), True)
    ref = RBDReference(robot)
    q, v, a = _random_state(robot, np.random.default_rng(507))
    f = np.linspace(-.2, 1., 6*robot.get_num_bodies())
    g = dict(gravity=-2.3)
    def spatial(q):
        return ref.inverse_dynamics_fpass(q,v,a,f_ext=f,**g)
    velocity, acceleration, _ = spatial(q)
    result = ref.inverse_dynamics_gradient_fpass_dq(q,v,velocity,acceleration,**g)
    Yq, Yv = ref.inverse_dynamics_regressor_gradient(q,v,a,**g)
    def reg(q, v):
        return ref.inverse_dynamics_regressor(q,v,a,**g)
    h = 1e-5
    for k,e in enumerate(h*np.eye(len(v))):
        qp, qm = ref.integrate(q,e), ref.integrate(q,-e)
        for jac,plus,minus in zip(result,spatial(qp),spatial(qm)):
            np.testing.assert_allclose(jac[:,k,:], (plus-minus)/(2*h), atol=2e-7,rtol=2e-7)
        np.testing.assert_allclose(Yq[k],(reg(qp,v)-reg(qm,v))/(2*h),atol=2e-7,rtol=2e-7)
        np.testing.assert_allclose(Yv[k],(reg(q,v+e)-reg(q,v-e))/(2*h),atol=2e-7,rtol=2e-7)


@pytest.mark.parametrize("floating", [False, True])
def test_polynomial_force_hessian_against_unconstrained_pinocchio(tmp_path, floating):
    """Expand two scalar followers independently before projecting Pinocchio's Jacobian."""
    import xml.etree.ElementTree as ET
    import pinocchio as pin
    from RBDReference.tests.test_embedding_projection import _parse, _poly_urdf, _random_state

    path = _poly_urdf(tmp_path)
    ref = RBDReference(_parse(path, floating))
    x, v, a = _random_state(ref.robot, np.random.default_rng(261))
    tree = ET.parse(path)
    for joint in tree.findall("joint[mimic]"):
        joint.remove(joint.find("mimic"))
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    model = pin.buildModelFromXML(xml, pin.JointModelFreeFlyer()) if floating else pin.buildModelFromXML(xml)
    data = model.createData()
    model.gravity.linear = np.array([0.,0.,-2.3])
    w = np.random.default_rng(79).normal(size=(model.njoints-1,6))
    external = pin.StdVec_Force()
    external.append(pin.Force.Zero())
    for row in w:
        external.append(pin.Force(row[3:], row[:3]))
    zero = np.zeros(model.nv)
    def delta_jacobian(y):
        a, b = y[-2:]
        d = a - .2
        # The fixture's two polynomials, independently of EmbeddedReference.
        Q = np.r_[y[:-2], a, .1+.6*d+.25*d**2-.1*d**3+.04*d**4,
                  b, 1.5*b+.3*b**3]
        G = np.zeros((model.nv,len(v)))
        if floating:
            G[:6,:6] = np.eye(6)
        G[-4:,-2:] = [[1,0],[.6+.5*d-.3*d**2+.16*d**3,0],
                       [0,1],[0,1.5+.9*b**2]]
        def torque_and_jacobian(*forces):
            tau = pin.rnea(model,data,Q,zero,zero,*forces).copy()
            J = pin.computeRNEADerivatives(model,data,Q,zero,zero,*forces)[0].copy()
            out = G.T @ J @ G
            out[-2,-2] += (.5-.6*d+.48*d**2)*tau[-3]
            out[-1,-1] += 1.8*b*tau[-1]
            return out
        return torque_and_jacobian(external) - torque_and_jacobian()
    h = 1e-5
    expected = np.stack([(delta_jacobian(ref.integrate(x,e))-delta_jacobian(ref.integrate(x,-e)))/(2*h)
                         for e in h*np.eye(len(v))], axis=-1)
    assert np.max(abs(expected)) > .1
    for sweep in (ref.idsva_so_body_frame,ref.idsva_so_world_frame):
        bare = sweep(x,v,a,gravity=-2.3)
        loaded = sweep(x,v,a,gravity=-2.3,f_ext=w)
        doubled = sweep(x,v,a,gravity=-2.3,f_ext=2*w)
        np.testing.assert_allclose(loaded[0]-bare[0],expected,atol=5e-8)
        np.testing.assert_allclose(doubled[0]-bare[0],2*(loaded[0]-bare[0]),atol=2e-12)
        for old,new in zip(bare[1:],loaded[1:]):
            np.testing.assert_array_equal(old,new)
