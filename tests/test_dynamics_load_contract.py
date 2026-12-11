"""Exercise the public load keywords against Pinocchio and chart derivatives."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from RBDReference.equivalents.pinocchio_backend import build_pinocchio_adapter
from RBDReference.equivalents.reference_backend import build_project_adapter


@pytest.fixture(params=[("signed_axis_arm", "fixed"), ("signed_axis_arm", "floating"),
                        ("fr3", "fixed"), ("fr3", "floating")])
def adapters(request):
    robot, mode = request.param
    path = Path(__file__).resolve().parents[1] / "robot_assets" / (robot + ".urdf")
    model = SimpleNamespace(urdf_path=str(path))
    project = build_project_adapter(None, model, mode)
    pin = build_pinocchio_adapter(None, model, mode)
    rng = np.random.default_rng(763)
    q = rng.normal(0., .2, project.nq)
    if mode == "floating":
        q[3:7] /= np.linalg.norm(q[3:7])
    v, u = rng.normal(size=(2, project.nv))
    loads = dict(gravity=-2.3, f_ext=rng.normal(size=(project.robot.get_num_bodies(), 6)))
    return project, pin, q, v, u, loads


def test_public_loads_across_adapters(adapters):
    project, pin, q, v, u, loads = adapters
    ref = project.reference
    g = dict(gravity=loads["gravity"])
    baseline_g = np.array(pin.model.gravity.linear, copy=True)
    for name, args, kw in (
        ("inverse_dynamics", (q,v,u), loads), ("forward_dynamics", (q,v,u), loads),
        ("nonlinear_effects", (q,v), loads), ("generalized_gravity", (q,), g),
        ("aba", (q,v,u), loads), ("inverse_dynamics_gradient",(q,v,u), loads),
        ("forward_dynamics_gradient", (q,v,u), loads), ("potential_energy",(q,),g),
        ("mechanical_energy",(q,v),g), ("idsva_so_body_frame",(q,v,u),loads),
        ("fdsva_so",(q,v,u),loads)
    ):
        actual = getattr(project, name)(*args, **kw)
        expected = getattr(pin, name)(*args, **kw)
        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=2e-7, err_msg=name)
    np.testing.assert_array_equal(pin.model.gravity.linear, baseline_g)
    np.testing.assert_allclose(ref.gravity_torque(q, **g), pin.generalized_gravity(q, **g), atol=2e-13)
    a = pin.aba(q,v,u, **loads)
    Y = pin.inverse_dynamics_regressor(q,v,a, project.body_joint_names, **g)
    np.testing.assert_allclose(project.inverse_dynamics_regressor(q,v,a, **g), Y, atol=2e-7)
    expected = -pin.minv(q) @ Y
    np.testing.assert_allclose(project.forward_dynamics_parameter_gradient(q,v,u, **loads), expected,
                               atol=3e-7, rtol=2e-7)
    expected_armature = -pin.minv(q) * a
    expected_armature = expected_armature[:, list(ref.armature_slots)]
    actual_armature = ref.forward_dynamics_armature_gradient(q,v,u, **loads)
    np.testing.assert_allclose(actual_armature, expected_armature, atol=3e-7, rtol=2e-7)
    eps = 1e-5
    direction = np.eye(len(v))[-1] * eps
    qp, qm = pin._pin_integrate(q, direction), pin._pin_integrate(q,-direction)
    Yq, Yv = project.inverse_dynamics_regressor_gradient(q,v,a, **g)
    for actual, plus, minus in (
        (Yq[-1],(qp,v),(qm,v)), (Yv[-1],(q,v+direction),(q,v-direction))
    ):
        def reg(state):
            return pin.inverse_dynamics_regressor(*state,a,project.body_joint_names, **g)
        np.testing.assert_allclose(actual,(reg(plus)-reg(minus))/(2*eps),atol=2e-7,rtol=2e-7)
    energy_row = pin.potential_energy_regressor(q,project.body_joint_names, **g)
    np.testing.assert_allclose(ref.potential_energy_regressor(q, **g), energy_row, atol=2e-7)


def test_step_loads_at_every_stage(adapters):
    project, pin, q, v, u, loads = adapters
    ref = project.reference
    dt = .003
    for scheme in ("euler", "semi_implicit_euler", "constant_acceleration",
                   "midpoint", "trapezoidal", "rk4"):
        args = q,v,u,dt,scheme
        for public, alias in (("integrator","plant_step"), ("integrator_gradient","plant_step_gradient")):
            expected = getattr(pin,public)(*args, **loads)
            np.testing.assert_allclose(getattr(project,public)(*args, **loads),expected,
                                       atol=3e-7,rtol=2e-7,err_msg=scheme)
            np.testing.assert_allclose(getattr(ref,alias)(*args, **loads),expected,
                                       atol=3e-7,rtol=2e-7,err_msg=alias)
        if scheme in ("euler","semi_implicit_euler"):
            H = ref.plant_step_hessian(*args, **loads)
            h = 2e-5
            e = np.eye(len(v))[-1]*h
            def gradient(sign):
                return pin.integrator_gradient(pin._pin_integrate(q,sign*e),v,u,dt,scheme,**loads)
            np.testing.assert_allclose(H[:,len(v)-1,:], (8*(gradient(1)-gradient(-1)) - (gradient(2)-gradient(-2)))/(12*h),
                                       atol=2e-7,rtol=2e-7)


def test_load_keywords_and_default_isolation(adapters):
    project, pin, q, v, u, loads = adapters
    for backend in (project, pin):
        base = backend.forward_dynamics(q,v,u).copy()
        changed = backend.forward_dynamics(q,v,u, **loads)
        assert np.max(abs(changed-base)) > 1e-3
        for wrong in ([], [None]*project.robot.get_num_bodies()):
            with pytest.raises(ValueError):
                backend.forward_dynamics(q,v,u,gravity=-2.3,f_ext=wrong)
        with pytest.raises(TypeError):
            backend.forward_dynamics(q,v,u,loads["f_ext"])
        with pytest.raises(TypeError):
            backend.forward_dynamics(q,v,u,GRAVITY=-2.3)
        np.testing.assert_array_equal(base,backend.forward_dynamics(q,v,u))
