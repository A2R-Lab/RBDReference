"""World-fixed wrenches on spherical, planar and polynomial-coupled joints.

Value: a world-fixed force at a centre of mass is conservative, so the
generalized force it applies is the tangent gradient of ``sum_i F_i . x_i(q)``.
That check uses only kinematics, not the dynamics sweeps. Derivatives: Lie
central differences of the world-fixed acceleration and gradient.
"""
import numpy as np
import pytest
from URDFParser import URDFParser
from RBDReference import RBDReference
from RBDReference.equivalents import mujoco_wrench as mw
from RBDReference.tests.test_spherical_joint_equivalence import _grid, _grid_floating, _q_mixed

_INERTIAL = ('<inertial><origin xyz="0.05 0.02 0.1"/><mass value="1.3"/>'
             '<inertia ixx="0.04" ixy="0.001" ixz="0.002" iyy="0.05" iyz="0.003" izz="0.03"/></inertial>')
_ROOT = np.array([0.1, -0.2, 0.3, 0.5, -0.5, 0.5, 0.5])


def _joint(name, parent, child, axis, xyz, rpy, mimic=""):
    return (f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
            f'<axis xyz="{axis}"/><origin xyz="{xyz}" rpy="{rpy}"/>'
            '<limit lower="-3" upper="3" effort="10" velocity="10"/>' + mimic + '</joint>')


def _polynomial(tmp_path, floating):
    links = '<link name="base"/>' + "".join(f'<link name="l{k}">{_INERTIAL}</link>' for k in range(1, 5))
    joints = (_joint("j1", "base", "l1", "0 0 1", "0 0 0.1", "0 0 0")
              + _joint("j2", "l1", "l2", "0 1 0", "0.2 0 0.05", "0.1 0 0",
                       '<mimic joint="j1" polycoef="0.1 0.6 0.25 -0.1 0.04" q0="0.2"/>')
              + _joint("j3", "l2", "l3", "1 0 0", "0.15 0.05 0", "0 0.2 0")
              + _joint("j4", "l3", "l4", "0 1 0", "0.1 0 0.1", "0 0 0.3",
                       '<mimic joint="j3" polycoef="0 1.5 0 0.3"/>'))
    path = tmp_path / "poly_chain.urdf"
    path.write_text(f'<robot name="poly_chain">{links}{joints}</robot>')
    return URDFParser().parse(str(path), floating_base=floating)


@pytest.fixture(params=["spherical", "planar", "spherical_floating", "polynomial", "polynomial_floating"])
def case(request, tmp_path):
    rng = np.random.default_rng(326)
    kind = request.param
    if kind == "spherical":
        robot, q = _grid("mixed_spherical_arm.urdf"), _q_mixed(rng)
    elif kind == "planar":
        robot = _grid("planar_arm.urdf")
        q = rng.uniform(-0.7, 0.7, robot.get_num_pos())
    elif kind == "spherical_floating":
        robot = _grid_floating("mixed_spherical_arm.urdf")
        q = np.concatenate([_ROOT, _q_mixed(rng)])
    elif kind == "polynomial":
        robot = _polynomial(tmp_path, False)
        q = rng.uniform(-0.7, 0.7, robot.get_num_pos())
    else:
        robot = _polynomial(tmp_path, True)
        q = np.concatenate([_ROOT, [0.3, -0.4]])
    ref = RBDReference(robot)
    nv, NB = robot.get_num_vel(), robot.get_num_bodies()
    return ref, q, rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv), rng.uniform(-3, 3, (NB, 6))


def _lie(ref, fun, q, h=1e-6):
    nv = ref.robot.get_num_vel()
    cols = []
    for m in range(nv):
        e = np.zeros(nv)
        e[m] = h
        cols.append((fun(ref.integrate(q, e)) - fun(ref.integrate(q, -e))) / (2 * h))
    return np.stack(cols, axis=-1)


def test_world_force_is_the_gradient_of_its_potential(case):
    ref, q, _, _, xfrc = case
    NB = ref.robot.get_num_bodies()
    force = xfrc.copy()
    force[:, 3:] = 0.0

    def potential(x):
        frames = ref._world_transforms(x)
        R, c = mw._link_frames(ref, x)
        return np.array([sum(force[i, :3] @ (np.asarray(frames[i])[:3, 3] + R[i] @ c[i]) for i in range(NB))])

    got = np.asarray(ref.f_ext_jacobian_transpose(q)) @ mw.xfrc_to_link_wrench(ref, q, force).reshape(-1)
    assert np.abs(got).max() > 0.1
    np.testing.assert_allclose(got, _lie(ref, potential, q)[0], rtol=0, atol=1e-7)


def test_world_force_derivatives(case):
    ref, q, qd, u, xfrc = case
    nv = ref.robot.get_num_vel()
    gravity = -3.7
    view = mw.WorldWrenchView(ref, xfrc)

    def accel(x):
        return np.asarray(view.forward_dynamics(x, qd, u, gravity=gravity))

    def grad(x):
        return np.hstack(view.forward_dynamics_gradient(x, qd, u, gravity=gravity))

    first = _lie(ref, accel, q)
    np.testing.assert_allclose(grad(q)[:, :nv], first, rtol=0, atol=1e-7 * np.abs(first).max())
    second = _lie(ref, grad, q)
    qq, vq, _, _ = view.fdsva_so(q, qd, u, gravity=gravity)
    tol = 1e-7 * np.abs(second).max()
    np.testing.assert_allclose(qq, second[:, :nv, :], rtol=0, atol=tol)
    np.testing.assert_allclose(vq, second[:, nv:, :], rtol=0, atol=tol)
    link = ref.fdsva_so(q, qd, u, gravity=gravity, f_ext=mw.xfrc_to_link_wrench(ref, q, xfrc))
    assert np.abs(np.asarray(link[0]) - second[:, :nv, :]).max() > 1e-3 * np.abs(second).max()


def _plain(asset, floating):
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "robot_assets" / asset
    robot = URDFParser().parse(str(path), floating_base=floating)
    rng = np.random.default_rng(2)
    q = rng.uniform(-1, 1, robot.get_num_pos())
    if floating:
        q[3:7] /= np.linalg.norm(q[3:7])
    ref = RBDReference(robot)
    nv, NB = robot.get_num_vel(), robot.get_num_bodies()
    return ref, q, rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv), rng.uniform(-3, 3, (NB, 6))


@pytest.fixture(params=["arm", "fetch_prismatic", "fr3_mimic", "arm_floating", "go2_floating",
                        "spherical", "planar", "spherical_floating",
                        "serial_mimic", "constant_follower", "helical"])
def two_routes(request, tmp_path):
    rng = np.random.default_rng(326)
    kind = request.param
    if kind in ("serial_mimic", "constant_follower", "helical"):
        # Serial followers share a slot with their ancestors; a constant follower
        # has a zero multiplier; a helical joint couples rotation and translation.
        if kind == "serial_mimic":
            from RBDReference.tests.test_mimic_chain_equivalence import _parse
            robot = _parse(tmp_path, "adversarial", ("j1", 2, 0.1), ("j2", -1.5, 0.2))
        elif kind == "constant_follower":
            from RBDReference.tests.test_constant_mimic import model
            robot = model(tmp_path)
        else:
            from RBDReference.tests.test_helical_joint_equivalence import _grid as helical
            robot = helical()
        ref = RBDReference(robot)
        nv, NB = robot.get_num_vel(), robot.get_num_bodies()
        return (ref, rng.uniform(-0.5, 0.5, robot.get_num_pos()), rng.uniform(-1, 1, nv),
                rng.uniform(-1, 1, nv), rng.uniform(-3, 3, (NB, 6)))
    if kind == "spherical":
        robot, q = _grid("mixed_spherical_arm.urdf"), _q_mixed(rng)
    elif kind == "planar":
        robot = _grid("planar_arm.urdf")
        q = rng.uniform(-0.7, 0.7, robot.get_num_pos())
    elif kind == "spherical_floating":
        robot = _grid_floating("mixed_spherical_arm.urdf")
        q = np.concatenate([_ROOT, _q_mixed(rng)])
    else:
        asset, floating = {"arm": ("signed_axis_arm.urdf", False), "fetch_prismatic": ("fetch.urdf", False),
                           "fr3_mimic": ("fr3.urdf", False), "arm_floating": ("signed_axis_arm.urdf", True),
                           "go2_floating": ("go2.urdf", True)}[kind]
        return _plain(asset, floating)
    ref = RBDReference(robot)
    nv, NB = robot.get_num_vel(), robot.get_num_bodies()
    return ref, q, rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv), rng.uniform(-3, 3, (NB, 6))


def test_world_frame_form_agrees_with_the_link_frame_route(two_routes):
    """Two independent derivations of the same three quantities."""
    ref, q, qd, qdd, xfrc = two_routes
    nv, NB = ref.robot.get_num_vel(), ref.robot.get_num_bodies()
    point = np.random.default_rng(104).uniform(-0.15, 0.2, (NB, 3))      # displaced from the centre of mass
    for where in (None, point):
        _check_two_routes(ref, q, qd, qdd, xfrc, where)


def _check_two_routes(ref, q, qd, qdd, xfrc, point):
    nv = ref.robot.get_num_vel()
    tau, C, H = mw.applied_force_world_form(ref, q, xfrc, point=point)
    applied = np.asarray(ref.f_ext_jacobian_transpose(q)) @ mw.xfrc_to_link_wrench(ref, q, xfrc, point=point).reshape(-1)
    np.testing.assert_allclose(tau, applied, rtol=0, atol=1e-12 * max(1.0, np.abs(applied).max()))
    plain_q = np.hsplit(np.asarray(ref.inverse_dynamics_gradient(q, qd, qdd)), [nv])[0]
    first = plain_q - mw.inverse_dynamics_gradient(ref, q, qd, qdd, xfrc, point=point)[0]
    assert np.abs(first).max() > 1e-3
    np.testing.assert_allclose(C, first, rtol=0, atol=1e-9 * max(1.0, np.abs(first).max()))
    second = np.asarray(ref.idsva_so(q, qd, qdd)[0]) - np.asarray(mw.idsva_so(ref, q, qd, qdd, xfrc, point=point)[0])
    assert np.abs(second).max() > 1e-3
    np.testing.assert_allclose(H, second, rtol=0, atol=1e-9 * max(1.0, np.abs(second).max()))
    np.testing.assert_array_equal(mw.applied_force_world_form(ref, q, xfrc, point=point, order=1)[1], C)


@pytest.fixture(params=["helical", "polynomial"])
def viewed(request, tmp_path):
    rng = np.random.default_rng(420)
    if request.param == "helical":
        from RBDReference.tests.test_helical_joint_equivalence import _grid as helical
        robot = helical()
    else:
        robot = _polynomial(tmp_path, False)
    ref = RBDReference(robot)
    nv, NB = robot.get_num_vel(), robot.get_num_bodies()
    q = rng.uniform(-0.4, 0.4, robot.get_num_pos())
    xfrc, point = rng.normal(size=(NB, 6)), rng.uniform(-0.15, 0.2, (NB, 3))
    return ref, mw.WorldWrenchView(ref, xfrc, point=point), q, rng.normal(size=nv), rng.normal(size=nv), xfrc, point


def test_view_load_semantics_are_explicit(viewed):
    """Ordinary and embedded dispatch: gravity-only calls ignore the load, every
    force-sensitive entry point applies it, and the named sweeps agree."""
    ref, view, q, qd, u, xfrc, point = viewed
    g = -3.7
    f = mw.xfrc_to_link_wrench(ref, q, xfrc, point=point)
    np.testing.assert_array_equal(view.generalized_gravity(q, gravity=g), ref.generalized_gravity(q, gravity=g))
    np.testing.assert_array_equal(view.gravity_torque(q, gravity=g), ref.gravity_torque(q, gravity=g))
    np.testing.assert_array_equal(view.crba(q), ref.crba(q))
    loaded = ref.nonlinear_effects(q, qd, gravity=g, f_ext=f)
    assert np.abs(np.asarray(loaded) - np.asarray(ref.nonlinear_effects(q, qd, gravity=g))).max() > 0.1
    np.testing.assert_array_equal(view.nonlinear_effects(q, qd, gravity=g), loaded)
    np.testing.assert_array_equal(view.aba(q, qd, u, gravity=g), ref.aba(q, qd, u, gravity=g, f_ext=f))
    want = view.idsva_so(q, qd, u, gravity=g)
    for sweep in (view.idsva_so_body_frame, view.idsva_so_world_frame):
        for a, b in zip(sweep(q, qd, u, gravity=g), want):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(
        view.plant_step(q, qd, u, 0.017, "rk4", gravity=g),
        mw.integrator(ref, q, qd, u, 0.017, "rk4", gravity=g, wrench=xfrc, point=point))
    for call in (lambda: view.nonlinear_effects(q, qd, f_ext=f), lambda: view.aba(q, qd, u, f_ext=f),
                 lambda: view.idsva_so_body_frame(q, qd, u, f_ext=f), lambda: view.f_ext_gradient(q)):
        with pytest.raises(ValueError):
            call()


def test_world_layout_force_columns(viewed):
    """Columns in the world layout: a unit world force or torque at a displaced
    point changes the acceleration, and its configuration gradient, by exactly
    the reported column (both are affine in the wrench)."""
    ref, view, q, qd, u, xfrc, point = viewed
    nv, NB = ref.robot.get_num_vel(), ref.robot.get_num_bodies()
    grad = view.xfrc_gradient(q)
    base = np.asarray(view.forward_dynamics(q, qd, u))
    base_q = np.asarray(view.forward_dynamics_gradient(q, qd, u)[0])
    tau0 = np.asarray(view.inverse_dynamics(q, qd, u)[0])
    for col in range(6 * NB):
        bumped = xfrc.copy()
        bumped[col // 6, col % 6] += 1.0
        other = mw.WorldWrenchView(ref, bumped, point=point)
        scale = max(1.0, np.abs(grad["dqdd_dxfrc"]).max())
        np.testing.assert_allclose(np.asarray(other.forward_dynamics(q, qd, u)) - base,
                                   grad["dqdd_dxfrc"][:, col], rtol=0, atol=1e-10 * scale)
        np.testing.assert_allclose(np.asarray(other.inverse_dynamics(q, qd, u)[0]) - tau0,
                                   grad["dtau_dxfrc"][:, col], rtol=0, atol=1e-10 * scale)
        np.testing.assert_allclose(np.asarray(other.forward_dynamics_gradient(q, qd, u)[0]) - base_q,
                                   grad["dqdd_dxfrc_dq"][:, col, :], rtol=0,
                                   atol=1e-9 * max(1.0, np.abs(grad["dqdd_dxfrc_dq"]).max()))
    # The link-layout columns are a different basis and must not be mistaken for these.
    assert np.abs(ref.f_ext_gradient(q)["dqdd_dfext"] - grad["dqdd_dxfrc"]).max() > 0.1


def test_view_covers_every_force_taking_method():
    """A reference method that takes ``f_ext`` and is not classified on the view
    would silently run unloaded. Adding one must fail here until it is placed."""
    import inspect
    view = mw.WorldWrenchView
    takes_force = {name for name in dir(RBDReference)
                   if not name.startswith("_") and callable(getattr(RBDReference, name))
                   and "f_ext" in inspect.signature(getattr(RBDReference, name)).parameters}
    placed = set(view._COMPOSED) | set(view._CONVERTED) | {n for n in takes_force if n in view.__dict__}
    assert takes_force - placed == set()
    assert not (set(view._COMPOSED) & set(view._CONVERTED))


def test_view_parameter_and_armature_gradients_see_the_load(viewed):
    ref, view, q, qd, u, xfrc, point = viewed
    g = -2.3
    f = mw.xfrc_to_link_wrench(ref, q, xfrc, point=point)
    for name in ("forward_dynamics_parameter_gradient", "forward_dynamics_armature_gradient"):
        try:
            loaded = np.asarray(getattr(ref, name)(q, qd, u, gravity=g, f_ext=f))
        except (TypeError, NotImplementedError):
            continue                                   # not offered for this robot
        plain = np.asarray(getattr(ref, name)(q, qd, u, gravity=g))
        assert np.abs(loaded - plain).max() > 1e-3     # the unloaded result is a real negative control
        np.testing.assert_array_equal(getattr(view, name)(q, qd, u, gravity=g), loaded)
        with pytest.raises(ValueError):
            getattr(view, name)(q, qd, u, f_ext=f)
