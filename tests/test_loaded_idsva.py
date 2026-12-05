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
