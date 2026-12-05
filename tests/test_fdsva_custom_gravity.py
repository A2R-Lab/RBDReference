"""CPU forward-dynamics derivatives at two gravities on a fixed, moving arm."""
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest
from URDFParser import URDFParser
from RBDReference import RBDReference


@pytest.fixture(params=[-9.81, -2.30])
def moving_arm(request):
    gravity = request.param
    path = Path(__file__).resolve().parents[1] / "robot_assets" / "signed_axis_arm.urdf"
    ref = RBDReference(URDFParser().parse(str(path), floating_base=False))
    model = pin.buildModelFromUrdf(str(path))
    model.gravity.linear = np.array([0., 0., gravity])
    data = model.createData()
    q = np.array([0.23, -0.32, 0.41, -0.12])
    v = np.array([-0.27, 0.12, 0.44, -0.35])
    torque = np.array([0.37, -0.11, 0.56, -0.26])

    return ref, model, data, q, v, torque, gravity


def test_fdsva_gravity_matches_aba_derivatives(moving_arm):
    ref, model, data, q, v, torque, gravity = moving_arm
    qq, vq, vv, tq = ref.fdsva_so(q, v, torque, GRAVITY=gravity)

    def jacobian(position, velocity):
        # Pinocchio reuses buffers in data; stack copies all three Jacobians.
        return np.stack(pin.computeABADerivatives(model, data, position, velocity, torque))

    h = 1e-4
    for k, delta in enumerate(h * np.eye(model.nv)):
        dq = (jacobian(q + delta, v) - jacobian(q - delta, v)) / (2 * h)
        dv = (jacobian(q, v + delta) - jacobian(q, v - delta)) / (2 * h)
        for block, expected in ((qq, dq[0]), (vq, dq[1]), (vv, dv[1]), (tq, dq[2])):
            np.testing.assert_allclose(block[:, :, k], expected, rtol=1e-7, atol=2e-7)


def test_fd_parameter_gradient_matches_pinocchio(moving_arm):
    ref, model, data, q, v, torque, gravity = moving_arm
    acceleration = pin.aba(model, data, q, v, torque).copy()
    regressor = pin.computeJointTorqueRegressor(model, data, q, v, acceleration)
    # This serial fixture has the same joint order in both models. Pinocchio
    # stores Iyy before Ixz in each ten-column inertial block, GRiD after it.
    columns = regressor.reshape(model.nv, -1, 10)[:, :, [0, 1, 2, 3, 4, 5, 7, 6, 8, 9]]
    expected = -np.linalg.solve(pin.crba(model, data, q), columns.reshape(model.nv, -1))
    actual = ref.forward_dynamics_parameter_gradient(q, v, torque, GRAVITY=gravity)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=2e-7)
