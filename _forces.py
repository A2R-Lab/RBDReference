"""Standard body-major wrench input for a single dynamics evaluation."""
import numpy as np


def _coerce_f_ext(f_ext, num_bodies):
    if f_ext is None:
        return None
    forces = np.asarray(f_ext, dtype=np.float64)
    if forces.shape == (6 * num_bodies,):
        return forces.reshape(num_bodies, 6)
    if forces.shape != (num_bodies, 6):
        raise ValueError(
            f"f_ext must have shape ({num_bodies}, 6) or ({6 * num_bodies},), "
            f"got {forces.shape}"
        )
    return forces
