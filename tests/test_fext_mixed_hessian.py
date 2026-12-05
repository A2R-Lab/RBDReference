"""Mixed force-configuration second derivative of forward dynamics."""
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest
from URDFParser import URDFParser
from RBDReference import RBDReference

ASSETS = Path(__file__).resolve().parents[1] / "robot_assets"


def _case(asset, floating):
    ref = RBDReference(URDFParser().parse(str(ASSETS / asset), floating_base=floating))
    rng = np.random.default_rng(3)
    nq, nv, NB = ref.robot.get_num_pos(), ref.robot.get_num_vel(), ref.robot.get_num_bodies()
    q = rng.uniform(-1, 1, nq)
    if floating:
        q[3:7] /= np.linalg.norm(q[3:7])
    return ref, q, rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv), rng.uniform(-3, 3, (NB, 6))


@pytest.mark.parametrize("asset,floating", [
    ("signed_axis_arm.urdf", False), ("fr3.urdf", False),
    ("signed_axis_arm.urdf", True), ("go2.urdf", True),
])
def test_mixed_block_is_the_force_derivative_of_the_gradient(asset, floating):
    """The gradient is affine in the force, so a unit step in one force
    component gives the mixed block exactly, and the velocity block is fixed."""
    ref, q, qd, u, f0 = _case(asset, floating)
    H = ref.f_ext_gradient(q)["dqdd_dfext_dq"]
    base = ref.forward_dynamics_gradient(q, qd, u, f_ext=list(f0))
    assert np.abs(H).max() > 1.0
    for c in range(f0.size):
        f1 = f0.copy()
        f1[c // 6, c % 6] += 1.0
        step = ref.forward_dynamics_gradient(q, qd, u, f_ext=list(f1))
        np.testing.assert_allclose(step[0] - base[0], H[:, c, :], rtol=0, atol=1e-9 * np.abs(H).max())
        np.testing.assert_array_equal(step[1], base[1])


def test_mixed_block_matches_pinocchio():
    ref, q, qd, u, f0 = _case("signed_axis_arm.urdf", False)
    model = pin.buildModelFromUrdf(str(ASSETS / "signed_axis_arm.urdf"))
    data = model.createData()

    def ddq_dq(f):
        fext = pin.StdVec_Force()
        fext.append(pin.Force.Zero())
        for row in f:
            fext.append(pin.Force(row[3:], row[:3]))     # pinocchio is [linear; angular]
        pin.computeABADerivatives(model, data, q, qd, u, fext)
        return data.ddq_dq.copy()

    H = ref.f_ext_gradient(q)["dqdd_dfext_dq"]
    base = ddq_dq(f0)
    # A coefficient whose transpose differs guards the (row, force, q) axis order.
    assert np.abs(H[1, :, 2] - H[2, :, 1]).max() > 0.1
    for c in range(f0.size):
        f1 = f0.copy()
        f1[c // 6, c % 6] += 1.0
        np.testing.assert_allclose(ddq_dq(f1) - base, H[:, c, :], rtol=0, atol=1e-9)
