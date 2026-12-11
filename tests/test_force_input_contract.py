"""Per-evaluation external force and public recursion contracts."""
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from RBDReference import RBDReference
from RBDReference.equivalents.pinocchio_backend import build_pinocchio_adapter
from URDFParser import URDFParser

ASSETS = Path(__file__).resolve().parents[1] / "robot_assets"


@pytest.fixture(scope="module", params=["reference", "pinocchio"])
def inverse(request):
    path = str(ASSETS / "signed_axis_arm.urdf")
    if request.param == "pinocchio":
        return build_pinocchio_adapter(None, SimpleNamespace(urdf_path=path), "fixed").inverse_dynamics
    ref = RBDReference(URDFParser().parse(path, floating_base=False))
    return lambda *args, **kwargs: ref.inverse_dynamics(*args, **kwargs)[0]


def test_flat_and_matrix_wrenches_produce_identical_loaded_torque(inverse):
    q = np.linspace(0.1, 0.4, 4)
    wrench = np.linspace(0.1, 1, 24).reshape(4, 6)
    loaded = inverse(q, q, q, f_ext=wrench)
    assert np.max(np.abs(loaded - inverse(q, q, q))) > 0.1
    np.testing.assert_array_equal(inverse(q, q, q, f_ext=wrench.ravel()), loaded)


@pytest.mark.parametrize("shape", [(6, 4), (3, 6), (5, 6), (4, 6, 1), (23,), (0,)])
def test_bad_wrench_layout_is_rejected(inverse, shape):
    q = np.zeros(4)
    with pytest.raises(ValueError, match="f_ext"):
        inverse(q, q, q, f_ext=np.zeros(shape))


@pytest.mark.parametrize("floating", [False, True])
def test_public_minv_on_mimic_uses_reduced_mass(floating):
    robot = URDFParser().parse(str(ASSETS / "fr3.urdf"), floating_base=floating)
    ref = RBDReference(robot)
    q = np.zeros(robot.get_num_pos())
    if floating:
        q[6] = 1
    np.testing.assert_allclose(ref.minv(q) @ ref.crba(q), np.eye(robot.get_num_vel()), atol=1e-10)
    assert not hasattr(ref, "minv_bpass") and not hasattr(ref, "minv_fpass")


def test_reference_defaults_and_dead_helper():
    assert inspect.signature(RBDReference.aba).parameters["f_ext"].default is None
    assert not hasattr(RBDReference, "crm")
