"""World-fixed MuJoCo wrenches on the reference: adapters and stage-wise integration.

The oracle is MuJoCo itself: ``mj_forward`` with ``xfrc_applied`` gives the
acceleration under a world-fixed force at any configuration, and the stage loop
below is written out independently of the reference integrator.
"""
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from URDFParser import URDFParser
from RBDReference import RBDReference
from RBDReference.equivalents import mujoco_wrench as mw

URDF = Path(__file__).resolve().parents[1] / "robot_assets" / "signed_axis_arm.urdf"
STAGES = {
    "midpoint": ([0.5], [0.0, 1.0]),
    "trapezoidal": ([1.0], [0.5, 0.5]),
    "rk4": ([0.5, 0.5, 1.0], [1 / 6, 2 / 6, 2 / 6, 1 / 6]),
}


@pytest.fixture(scope="module")
def arm():
    # MuJoCo applies the URDF's joint damping and friction loss by default, so
    # the reference is built with joint dynamics on and the model is used as
    # loaded. The test state keeps every joint moving: MuJoCo's friction loss is
    # a constraint that saturates to the reference's sign model away from rest.
    ref = mw.mujoco_reference(URDFParser().parse(str(URDF), floating_base=False))
    assert ref.use_joint_dynamics
    model = mujoco.MjModel.from_xml_path(str(URDF))
    assert model.dof_damping.min() > 0 and model.dof_frictionloss.min() > 0
    data = mujoco.MjData(model)
    NB = ref.robot.get_num_bodies()
    names = [ref.robot.get_joint_by_id(j).get_child() for j in range(NB)]
    rows = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    assert min(rows) > 0, "every project body must map to a MuJoCo body"
    return ref, model, data, rows


def _state():
    q = np.array([0.23, -0.32, 0.41, -0.12])
    qd = np.array([1.7, -2.1, 2.4, -1.5])       # moving: the links turn within one step
    u = np.array([0.37, -0.11, 0.56, -0.26])
    return q, qd, u


def _transverse_world_force(NB):
    xfrc = np.zeros((NB, 6))
    xfrc[-1, :3] = [0.0, 25.0, 0.0]             # world y on the last link
    xfrc[1, :3] = [-9.0, 0.0, 4.0]
    xfrc[2, 3:] = [0.0, 0.0, 1.5]               # a world torque as well
    return xfrc


def _mj_accel(model, data, rows, q, qd, u, xfrc):
    data.qpos[:] = q
    data.qvel[:] = qd
    data.qfrc_applied[:] = u
    data.xfrc_applied[:] = 0.0
    for i, b in enumerate(rows):
        data.xfrc_applied[b] = xfrc[i]
    mujoco.mj_forward(model, data)
    return data.qacc.copy()


def _mj_step(model, data, rows, q, qd, u, xfrc, dt, kind):
    c, b = STAGES[kind]
    acc, vel = [_mj_accel(model, data, rows, q, qd, u, xfrc)], [qd]
    for s in range(1, len(b)):
        p_qd = qd + c[s - 1] * dt * acc[-1]
        p_q = q + c[s - 1] * dt * vel[-1]
        acc.append(_mj_accel(model, data, rows, p_q, p_qd, u, xfrc))
        vel.append(p_qd)
    return np.concatenate([q + dt * sum(w * v for w, v in zip(b, vel)),
                           qd + dt * sum(w * a for w, a in zip(b, acc))])


def test_models_agree_without_a_force(arm):
    ref, model, data, rows = arm
    q, qd, u = _state()
    want = _mj_accel(model, data, rows, q, qd, u, np.zeros((len(rows), 6)))
    np.testing.assert_allclose(ref.forward_dynamics(q, qd, u), want, rtol=1e-9, atol=1e-9)


def test_conversion_matches_mujoco_acceleration_and_round_trips(arm):
    ref, model, data, rows = arm
    q, qd, u = _state()
    xfrc = _transverse_world_force(len(rows))
    f_link = mw.xfrc_to_link_wrench(ref, q, xfrc)
    got = ref.forward_dynamics(q, qd, u, f_ext=f_link)
    want = _mj_accel(model, data, rows, q, qd, u, xfrc)
    assert np.abs(want - _mj_accel(model, data, rows, q, qd, u, 0 * xfrc)).max() > 1.0
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mw.link_wrench_to_xfrc(ref, q, f_link), xfrc, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mw.xfrc_to_link_wrench(ref, q, xfrc.reshape(-1)), f_link, rtol=0, atol=0)
    with pytest.raises(ValueError):
        mw.xfrc_to_link_wrench(ref, q, xfrc[:, :3])


@pytest.mark.parametrize("kind", sorted(STAGES))
def test_world_force_is_converted_at_every_stage(arm, kind):
    ref, model, data, rows = arm
    q, qd, u = _state()
    xfrc = _transverse_world_force(len(rows))
    dt = 0.02
    want = _mj_step(model, data, rows, q, qd, u, xfrc, dt, kind)
    got = mw.integrator(ref, q, qd, u, dt, kind, wrench=xfrc)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    # Negative control: converting once at the initial pose lets the load turn
    # with the link and must miss by far more than the tolerance.
    once = ref.integrator(q, qd, u, dt, kind, f_ext=mw.xfrc_to_link_wrench(ref, q, xfrc))
    assert np.abs(once - want).max() > 1e-4


@pytest.mark.parametrize("kind", ["euler", "semi_implicit_euler", "constant_acceleration", "midpoint", "trapezoidal", "rk4"])
def test_link_convention_reproduces_the_reference_integrator(arm, kind):
    ref, model, data, rows = arm
    q, qd, u = _state()
    f = np.random.default_rng(0).uniform(-3, 3, (len(rows), 6))
    got = mw.integrator(ref, q, qd, u, 0.02, kind, wrench=f, wrench_convention="grid_link_origin")
    np.testing.assert_array_equal(got, ref.integrator(q, qd, u, 0.02, kind, f_ext=f))
    with pytest.raises(ValueError):
        mw.link_wrench_at(ref, q, f, "world")


def _central(fun, x, h=1e-6):
    cols = []
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = h
        cols.append((fun(x + e) - fun(x - e)) / (2 * h))
    return np.stack(cols, axis=-1)


def test_world_force_gradients_match_mujoco_differences(arm):
    ref, model, data, rows = arm
    q, qd, u = _state()
    xfrc = _transverse_world_force(len(rows))
    want_q = _central(lambda x: _mj_accel(model, data, rows, x, qd, u, xfrc), q)
    want_v = _central(lambda x: _mj_accel(model, data, rows, q, x, u, xfrc), qd)
    got_q, got_v = mw.forward_dynamics_gradient(ref, q, qd, u, xfrc)
    np.testing.assert_allclose(got_q, want_q, rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(got_v, want_v, rtol=1e-6, atol=2e-6)
    # Negative control: the link-constant gradient at the converted wrench.
    link_q, _ = ref.forward_dynamics_gradient(q, qd, u, f_ext=mw.xfrc_to_link_wrench(ref, q, xfrc))
    assert np.abs(link_q - want_q).max() > 1.0

    qdd = _mj_accel(model, data, rows, q, qd, u, xfrc)

    def tau(x):
        f = mw.xfrc_to_link_wrench(ref, x, xfrc)
        return np.asarray(ref.inverse_dynamics(x, qd, qdd, f_ext=f)[0])

    id_q, _ = mw.inverse_dynamics_gradient(ref, q, qd, qdd, xfrc)
    np.testing.assert_allclose(id_q, _central(tau, q), rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(tau(q), u, rtol=1e-9, atol=1e-9)


def test_world_force_second_order_correction(arm):
    ref, model, data, rows = arm
    q, qd, u = _state()
    nv = q.size
    qdd = np.array([0.4, -0.7, 0.2, 0.9])
    xfrc = _transverse_world_force(len(rows))
    frozen = mw.xfrc_to_link_wrench(ref, q, xfrc)

    def world(x):
        return mw.inverse_dynamics_gradient(ref, x, qd, qdd, xfrc)[0]

    def link(x):
        return np.hsplit(np.asarray(ref.inverse_dynamics_gradient(x, qd, qdd, f_ext=frozen)), [nv])[0]

    want = _central(world, q) - _central(link, q)
    got = mw.inverse_dynamics_hessian_correction(ref, q, xfrc)
    assert np.abs(want).max() > 0.1
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(got, got.transpose(0, 2, 1), rtol=0, atol=1e-12)


def test_default_reference_omits_what_mujoco_applies(arm):
    """The plain reference has joint dynamics off and must not match MuJoCo."""
    _, model, data, rows = arm
    plain = RBDReference(URDFParser().parse(str(URDF), floating_base=False))
    q, qd, u = _state()
    want = _mj_accel(model, data, rows, q, qd, u, np.zeros((len(rows), 6)))
    assert np.abs(np.asarray(plain.forward_dynamics(q, qd, u)) - want).max() > 1.0


def test_friction_models_differ_at_rest(arm):
    """Documents the known difference: at rest, under a torque of half the
    friction level beyond gravity compensation, MuJoCo's friction constraint
    nearly holds the joints and the reference's sign model does not resist."""
    ref, model, data, rows = arm
    q, _, _ = _state()
    zero = np.zeros_like(q)
    hold = np.asarray(ref.inverse_dynamics(q, zero, zero)[0])
    u = hold + 0.5 * model.dof_frictionloss
    mj = _mj_accel(model, data, rows, q, zero, u, np.zeros((len(rows), 6)))
    got = np.asarray(ref.forward_dynamics(q, zero, u))
    assert np.abs(got).max() > 5.0
    assert np.abs(mj).max() < 0.2 * np.abs(got).max()


@pytest.mark.parametrize("asset", ["signed_axis_arm.urdf", "go2.urdf"])
def test_world_force_derivatives_on_a_floating_base(asset):
    """First and second order in the Lie tangent, against differences of the
    reference with the wrench converted at each perturbed configuration."""
    ref = RBDReference(URDFParser().parse(str(URDF.parent / asset), floating_base=True))
    rng = np.random.default_rng(4)
    nq, nv, NB = ref.robot.get_num_pos(), ref.robot.get_num_vel(), ref.robot.get_num_bodies()
    q = rng.uniform(-1, 1, nq)
    q[3:7] /= np.linalg.norm(q[3:7])
    qd, qdd, u = (rng.uniform(-1, 1, nv) for _ in range(3))
    xfrc = rng.uniform(-3, 3, (NB, 6))
    frozen = mw.xfrc_to_link_wrench(ref, q, xfrc)

    def lie(fun, h=1e-6):
        cols = []
        for m in range(nv):
            e = np.zeros(nv)
            e[m] = h
            cols.append((fun(ref.integrate(q, e)) - fun(ref.integrate(q, -e))) / (2 * h))
        return np.stack(cols, axis=-1)

    def accel(x):
        return np.asarray(ref.forward_dynamics(x, qd, u, f_ext=mw.xfrc_to_link_wrench(ref, x, xfrc)))

    want = lie(accel)
    got, _ = mw.forward_dynamics_gradient(ref, q, qd, u, xfrc)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6 * np.abs(want).max())

    def world(x):
        return mw.inverse_dynamics_gradient(ref, x, qd, qdd, xfrc)[0]

    def link(x):
        return np.hsplit(np.asarray(ref.inverse_dynamics_gradient(x, qd, qdd, f_ext=frozen)), [nv])[0]

    want2 = lie(world) - lie(link)
    got2 = mw.inverse_dynamics_hessian_correction(ref, q, xfrc)
    np.testing.assert_allclose(got2, want2, rtol=1e-6, atol=1e-6)
    # The root tangent directions do not commute: the block is not symmetric.
    assert np.abs(got2 - got2.transpose(0, 2, 1)).max() > 1.0


@pytest.mark.parametrize("asset,floating", [("signed_axis_arm.urdf", False), ("fr3.urdf", False),
                                            ("signed_axis_arm.urdf", True), ("go2.urdf", True)])
def test_world_force_second_order_forward_dynamics(asset, floating):
    """All of it together at non-default gravity: differences of the world-fixed
    gradient against the composed second-order blocks. On a floating base the
    configuration block is not symmetric, so its transpose must fail."""
    gravity = -3.7
    ref = RBDReference(URDFParser().parse(str(URDF.parent / asset), floating_base=floating))
    rng = np.random.default_rng(6)
    nq, nv, NB = ref.robot.get_num_pos(), ref.robot.get_num_vel(), ref.robot.get_num_bodies()
    q = rng.uniform(-0.8, 0.8, nq)
    if floating:
        q[3:7] /= np.linalg.norm(q[3:7])
    qd, u = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)
    xfrc = rng.uniform(-3, 3, (NB, 6))

    def grad(x):
        return np.hstack(mw.forward_dynamics_gradient(ref, x, qd, u, xfrc, gravity=gravity))

    h = 1e-6
    want = np.zeros((nv, 2 * nv, nv))
    for m in range(nv):
        e = np.zeros(nv)
        e[m] = h
        want[:, :, m] = (grad(ref.integrate(q, e)) - grad(ref.integrate(q, -e))) / (2 * h)
    qq, vq, vv, uq = mw.fdsva_so(ref, q, qd, u, xfrc, gravity=gravity)
    tol = 1e-8 * np.abs(want).max()
    np.testing.assert_allclose(qq, want[:, :nv, :], rtol=0, atol=tol)
    np.testing.assert_allclose(vq, want[:, nv:, :], rtol=0, atol=tol)
    link = ref.fdsva_so(q, qd, u, gravity=gravity, f_ext=mw.xfrc_to_link_wrench(ref, q, xfrc))
    assert np.abs(link[0] - want[:, :nv, :]).max() > 0.1 * np.abs(want).max()
    np.testing.assert_array_equal(vv, link[2])
    np.testing.assert_array_equal(uq, link[3])
    if floating:
        assert np.abs(qq.transpose(0, 2, 1) - want[:, :nv, :]).max() > 0.1 * np.abs(want).max()


def _fixed(asset, seed=8):
    ref = RBDReference(URDFParser().parse(str(URDF.parent / asset), floating_base=False))
    rng = np.random.default_rng(seed)
    nv, NB = ref.robot.get_num_vel(), ref.robot.get_num_bodies()
    q, qd, u = (rng.uniform(-1, 1, nv) for _ in range(3))
    return ref, q, qd, u, rng.uniform(-3, 3, (NB, 6))


@pytest.mark.parametrize("asset", ["signed_axis_arm.urdf", "fr3.urdf"])
@pytest.mark.parametrize("kind", ["euler", "semi_implicit_euler", "constant_acceleration",
                                  "midpoint", "trapezoidal", "rk4"])
def test_view_integrator_gradient_under_a_world_force(asset, kind):
    gravity, dt = -3.7, 0.02
    ref, q, qd, u, xfrc = _fixed(asset)
    nv = q.size
    view = mw.WorldWrenchView(ref, xfrc)
    np.testing.assert_array_equal(
        view.integrator(q, qd, u, dt, kind, gravity=gravity),
        mw.integrator(ref, q, qd, u, dt, kind, gravity=gravity, wrench=xfrc))

    def step(x):
        return mw.integrator(ref, x[:nv], x[nv:2 * nv], x[2 * nv:], dt, kind, gravity=gravity, wrench=xfrc)

    want = _central(step, np.concatenate([q, qd, u]))
    got = np.asarray(view.integrator_gradient(q, qd, u, dt, kind, gravity=gravity))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)
    link = np.asarray(ref.integrator_gradient(q, qd, u, dt, kind, gravity=gravity,
                                              f_ext=mw.xfrc_to_link_wrench(ref, q, xfrc)))
    assert np.abs(link - want).max() > 1.0


@pytest.mark.parametrize("kind", ["euler", "semi_implicit_euler"])
def test_view_step_hessian_under_a_world_force(kind):
    gravity, dt = -3.7, 0.02
    ref, q, qd, u, xfrc = _fixed("signed_axis_arm.urdf")
    nv = q.size
    view = mw.WorldWrenchView(ref, xfrc)

    def grad(x):
        return np.asarray(view.plant_step_gradient(x[:nv], x[nv:2 * nv], x[2 * nv:], dt, kind, gravity=gravity))

    x0 = np.concatenate([q, qd, u])
    np.testing.assert_array_equal(grad(x0), np.asarray(view.integrator_gradient(q, qd, u, dt, kind, gravity=gravity)))
    want = _central(grad, x0)
    got = np.asarray(view.plant_step_hessian(q, qd, u, dt, kind, gravity=gravity))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * max(1.0, np.abs(want).max()))
    link = np.asarray(ref.plant_step_hessian(q, qd, u, dt, kind, gravity=gravity,
                                             f_ext=mw.xfrc_to_link_wrench(ref, q, xfrc)))
    assert np.abs(link - want).max() > 1e-2 * np.abs(want).max()


def test_view_refuses_a_second_wrench():
    ref, q, qd, u, xfrc = _fixed("signed_axis_arm.urdf")
    view = mw.WorldWrenchView(ref, xfrc)
    with pytest.raises(ValueError):
        view.forward_dynamics(q, qd, u, f_ext=xfrc)
    with pytest.raises(ValueError):
        view.integrator(q, qd, u, 0.01, "rk4", f_ext=xfrc)


def test_raw_xfrc_applied_rows_map_by_name(arm):
    ref, model, data, rows = arm
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
    assert names[0] == "world" and model.nbody == len(rows) + 1
    xfrc = _transverse_world_force(len(rows))
    raw = mw.xfrc_to_mujoco(ref, names, xfrc)
    assert raw.shape == (model.nbody, 6) and not raw[0].any()
    np.testing.assert_array_equal(mw.xfrc_from_mujoco(ref, names, raw), xfrc)
    # The raw array drives MuJoCo directly and matches the reference.
    q, qd, u = _state()
    data.qpos[:] = q
    data.qvel[:] = qd
    data.qfrc_applied[:] = u
    data.xfrc_applied[:] = raw
    mujoco.mj_forward(model, data)
    got = mw.WorldWrenchView(ref, mw.xfrc_from_mujoco(ref, names, data.xfrc_applied)).forward_dynamics(q, qd, u)
    np.testing.assert_allclose(got, data.qacc, rtol=1e-9, atol=1e-9)
    on_world = raw.copy()
    on_world[0, 2] = 1.0
    with pytest.raises(ValueError, match="does not model"):
        mw.xfrc_from_mujoco(ref, names, on_world)
    with pytest.raises(ValueError, match="no body"):
        mw.xfrc_from_mujoco(ref, names[:-1], raw[:-1])
    with pytest.raises(ValueError, match="shape"):
        mw.xfrc_from_mujoco(ref, names, raw[:, :3])


def test_floating_base_against_mujoco_with_separate_fixed_links():
    """go2 with a free joint, loaded in MuJoCo with its fixed-joint links kept as
    separate bodies. Values are compared in MuJoCo's own coordinates. The force
    must act at MuJoCo's body centre of mass, which differs from the project
    body's (it merges the fixed links), so ``point`` is required here."""
    import re
    from RBDReference.equivalents import mujoco_convention as mc

    path = URDF.parent / "go2.urdf"
    text = re.sub(r"<(visual|collision)>.*?</\1>", "", path.read_text(), flags=re.S)
    spec = mujoco.MjSpec.from_string(text)
    spec.compiler.fusestatic = False
    spec.body("base").add_freejoint()
    model = spec.compile()
    data = mujoco.MjData(model)
    ref = mw.mujoco_reference(URDFParser().parse(str(path), floating_base=True))
    NB, nv = ref.robot.get_num_bodies(), ref.robot.get_num_vel()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    assert joints == [ref.robot.get_joint_by_id(j).get_name() for j in range(1, NB)]
    point = model.body_ipos[[names.index(n) for n in mw.project_body_names(ref)]]

    rng = np.random.default_rng(3)
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]      # stay inside MuJoCo's joint limits
    q = np.concatenate([rng.uniform(-0.5, 0.5, 3), rng.normal(size=4), lo + (hi - lo) * rng.uniform(0.3, 0.7, nv - 6)])
    q[3:7] /= np.linalg.norm(q[3:7])
    qd = rng.uniform(0.5, 1.5, nv) * rng.choice([-1, 1], nv)
    u_mj = rng.uniform(-1, 1, nv)
    R = mc.base_rotation(q)
    u = mc.force_mjx_to_pin(u_mj, R)
    xfrc = rng.uniform(-3, 3, (NB, 6))

    def mj(raw):
        data.qpos[:] = mc.q_pin_to_mjx(q)
        data.qvel[:] = mc.v_pin_to_mjx(qd, R)
        data.qfrc_applied[:] = u_mj
        data.xfrc_applied[:] = raw
        mujoco.mj_forward(model, data)
        assert data.nefc == 0
        return data.qacc.copy()

    def ours(view):
        return mc.fd_qdd_pin_to_mjx(np.asarray(view.forward_dynamics(q, qd, u)), qd, R)

    free = mj(0.0)
    tol = 1e-6 * np.abs(free).max()          # MuJoCo reads the URDF in single precision
    np.testing.assert_allclose(ours(ref), free, rtol=0, atol=tol)
    forced = mj(mw.xfrc_to_mujoco(ref, names, xfrc))
    assert np.abs(forced - free).max() > 100.0
    np.testing.assert_allclose(ours(mw.WorldWrenchView(ref, xfrc, point=point)), forced, rtol=0, atol=tol)
    # At the merged centre of mass the same force gives a different motion.
    assert np.abs(ours(mw.WorldWrenchView(ref, xfrc)) - forced).max() > 1.0
    with pytest.raises(ValueError, match="point"):
        mw.xfrc_to_link_wrench(ref, q, xfrc, point=point[:, :2])


@pytest.fixture(scope="module")
def go2_free():
    """Floating go2 in MuJoCo (fixed links kept separate) and the matching
    reference, at a state inside MuJoCo's joint limits with every joint moving."""
    import re
    from types import SimpleNamespace
    from RBDReference.equivalents import mujoco_convention as mc

    path = URDF.parent / "go2.urdf"
    text = re.sub(r"<(visual|collision)>.*?</\1>", "", path.read_text(), flags=re.S)
    spec = mujoco.MjSpec.from_string(text)
    spec.compiler.fusestatic = False
    spec.body("base").add_freejoint()
    model = spec.compile()
    data = mujoco.MjData(model)
    ref = mw.mujoco_reference(URDFParser().parse(str(path), floating_base=True))
    NB, nv = ref.robot.get_num_bodies(), ref.robot.get_num_vel()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
    point = model.body_ipos[[names.index(n) for n in mw.project_body_names(ref)]]
    rng = np.random.default_rng(3)
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    q = np.concatenate([rng.uniform(-0.5, 0.5, 3), rng.normal(size=4), lo + (hi - lo) * rng.uniform(0.3, 0.7, nv - 6)])
    q[3:7] /= np.linalg.norm(q[3:7])
    qd = rng.uniform(0.5, 1.5, nv) * rng.choice([-1, 1], nv)
    u_mj = rng.uniform(-1, 1, nv)
    xfrc = rng.uniform(-3, 3, (NB, 6))
    raw = mw.xfrc_to_mujoco(ref, names, xfrc)
    R = mc.base_rotation(q)
    qvel = mc.v_pin_to_mjx(qd, R)

    def accel(qpos, v):
        data.qpos[:] = qpos
        data.qvel[:] = v
        data.qfrc_applied[:] = u_mj
        data.xfrc_applied[:] = raw
        mujoco.mj_forward(model, data)
        assert data.nefc == 0
        return data.qacc.copy()

    def gradient_in_mujoco_coordinates(q_at):
        """World-fixed first-order gradient at ``q_at`` with MuJoCo's velocity and
        applied force held fixed, transformed to MuJoCo's coordinates."""
        R_at = mc.base_rotation(q_at)
        qd_at, u_at = mc.v_mjx_to_pin(qvel, R_at), mc.force_mjx_to_pin(u_mj, R_at)
        view = mw.WorldWrenchView(ref, xfrc, point=point)
        gq, gv = view.forward_dynamics_gradient(q_at, qd_at, u_at)
        a = np.asarray(view.forward_dynamics(q_at, qd_at, u_at))
        return mc.fd_gradient_pin_to_mjx(np.asarray(gq), np.asarray(gv), np.asarray(ref.minv(q_at)), a, qd_at, u_at, R_at)

    return SimpleNamespace(**locals())


def test_floating_gradient_in_mujoco_coordinates(go2_free):
    """The existing pin-to-MuJoCo gradient transform applies unchanged to the
    world-fixed gradient: MuJoCo central differences in its own tangent."""
    g = go2_free
    nv, h = g.nv, 1e-6
    qpos = g.mc.q_pin_to_mjx(g.q)
    want_q, want_v = np.zeros((nv, nv)), np.zeros((nv, nv))
    for k in range(nv):
        e = np.zeros(nv)
        e[k] = h
        plus, minus = qpos.copy(), qpos.copy()
        mujoco.mj_integratePos(g.model, plus, e, 1.0)
        mujoco.mj_integratePos(g.model, minus, -e, 1.0)
        want_q[:, k] = (g.accel(plus, g.qvel) - g.accel(minus, g.qvel)) / (2 * h)
        want_v[:, k] = (g.accel(qpos, g.qvel + e) - g.accel(qpos, g.qvel - e)) / (2 * h)
    got_q, got_v = g.gradient_in_mujoco_coordinates(g.q)
    # Entries MuJoCo reports as exactly zero are structural and are gated on
    # their own; a whole-matrix allowance would hide an error there. The rest
    # get a per-entry relative term plus a floor set from the measured residual
    # of this comparison (3.2e-5 and 8.1e-7 at this step; MuJoCo reads the URDF
    # in single precision).
    for got, want, floor in ((got_q, want_q, 6e-5), (got_v, want_v, 3e-6)):
        zero = want == 0.0
        assert zero.any() and np.abs(got[zero]).max() < 1e-9
        np.testing.assert_allclose(got[~zero], want[~zero], rtol=1e-6, atol=floor)
    mutated = got_q.copy()
    mutated[np.argwhere(want_q == 0.0)[0][0], np.argwhere(want_q == 0.0)[0][1]] += 1e-4
    assert np.abs(mutated[want_q == 0.0]).max() > 1e-9          # the gate above would catch it
    # Negative control: the link-constant gradient at the converted wrench.
    u = g.mc.force_mjx_to_pin(g.u_mj, g.R)
    f = mw.xfrc_to_link_wrench(g.ref, g.q, g.xfrc, point=g.point)
    lq, lv = g.ref.forward_dynamics_gradient(g.q, g.qd, u, f_ext=f)
    a = np.asarray(g.ref.forward_dynamics(g.q, g.qd, u, f_ext=f))
    link_q, _ = g.mc.fd_gradient_pin_to_mjx(np.asarray(lq), np.asarray(lv), np.asarray(g.ref.minv(g.q)), a, g.qd, u, g.R)
    assert np.abs(link_q - want_q).max() > 0.1 * np.abs(want_q).max()


def test_floating_second_order_in_mujoco_coordinates(go2_free):
    """Second order composes the same way: differences of the gradient checked
    above, along MuJoCo's retraction, against the transformed world-fixed blocks."""
    g = go2_free
    nv, h, layout = g.nv, 1e-6, g.mc.FloatingRootLayout()
    want = np.zeros((nv, 2 * nv, nv))
    for k in range(nv):
        e = np.zeros(nv)
        e[k] = h
        plus = np.hstack(g.gradient_in_mujoco_coordinates(g.mc.mjx_retract(g.q, e, g.ref, layout)))
        minus = np.hstack(g.gradient_in_mujoco_coordinates(g.mc.mjx_retract(g.q, -e, g.ref, layout)))
        want[:, :, k] = (plus - minus) / (2 * h)
    u = g.mc.force_mjx_to_pin(g.u_mj, g.R)
    view = mw.WorldWrenchView(g.ref, g.xfrc, point=g.point)
    gq, gv = view.forward_dynamics_gradient(g.q, g.qd, u)
    a = np.asarray(view.forward_dynamics(g.q, g.qd, u))
    qq, vq, _, _ = g.mc.second_order_fd_pin_to_mjx(
        view.fdsva_so(g.q, g.qd, u), np.asarray(gq), np.asarray(gv), np.asarray(g.ref.minv(g.q)), a, g.qd, u, g.R)
    tol = 1e-7 * np.abs(want).max()
    np.testing.assert_allclose(qq, want[:, :nv, :], rtol=0, atol=tol)
    np.testing.assert_allclose(vq, want[:, nv:, :], rtol=0, atol=tol)
    assert np.abs(qq.transpose(0, 2, 1) - want[:, :nv, :]).max() > 0.1 * np.abs(want).max()
