import numpy as np


def spherical_to_cartesian(theta, phi):
    """Convert spherical angles (theta, phi) on the unit sphere to (x, y, z).

    theta: polar angle in [0, pi], measured down from the north pole (+z).
    phi:   azimuthal angle in [0, 2*pi), measured from +x toward +y.
    """
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return x, y, z


TARGETS = {
    "xz": lambda x, y, z: x * z,
    "xy": lambda x, y, z: x * y,
    "yz": lambda x, y, z: y * z,
    "x2-y2": lambda x, y, z: x**2 - y**2,
    "3z2-1": lambda x, y, z: 3.0 * z**2 - 1.0,
    "scaled_3z2-1": lambda x, y, z: 0.5 * (3.0 * z**2 - 1.0),
    "deg2_rank3": lambda x, y, z: 0.5 * (x * y + x * z + y * z),
    "z2": lambda x, y, z: z**2,
    "xyz": lambda x, y, z: x * y * z,
}


def sample_sphere(n, rng):
    """Sample n directions uniformly by surface area on the unit sphere S^2.

    Draws z values before phi values to match the workshop's RNG order (Slide 34).
    """
    z = rng.uniform(-1.0, 1.0, size=n)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    theta = np.arccos(z)
    x, y, z = spherical_to_cartesian(theta, phi)
    return theta, phi, x, y, z


def sample_symmetric_sphere(n_base, rng):
    """Draw n_base uniform directions and append each x -> -x reflection.

    Returns 2 * n_base directions paired across the plane x = 0 (Slides 32-33).
    """
    theta_b, phi_b, x_b, y_b, z_b = sample_sphere(n_base, rng)
    theta_r = theta_b.copy()
    phi_r = (np.pi - phi_b) % (2.0 * np.pi)
    x_r = -x_b
    y_r = y_b.copy()
    z_r = z_b.copy()
    return (
        np.concatenate([theta_b, theta_r]),
        np.concatenate([phi_b, phi_r]),
        np.concatenate([x_b, x_r]),
        np.concatenate([y_b, y_r]),
        np.concatenate([z_b, z_r]),
    )


def evaluate_target(name, x, y, z):
    """Evaluate named spherical target functions on unit-sphere coordinates."""
    if name not in TARGETS:
        raise ValueError(f"Unknown target name: {name}")
    return TARGETS[name](x, y, z)


def binary_labels(values):
    """Classification extension from Slide 34: 1 if value > 0 else 0."""
    return (np.asarray(values) > 0.0).astype(int)
