import numpy as np

KET_0 = np.array([1.0, 0.0], dtype=complex)

PAULI_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
CNOT = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=complex,
)


def ry(angle):
    """Single-qubit Y-rotation matrix R_y(angle)."""
    c = np.cos(angle / 2.0)
    s = np.sin(angle / 2.0)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(angle):
    """Single-qubit Z-rotation matrix R_z(angle)."""
    return np.array(
        [[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]],
        dtype=complex,
    )


def kron_all(ops):
    """Return the Kronecker (tensor) product of a sequence of arrays."""
    result = ops[0]
    for op in ops[1:]:
        result = np.kron(result, op)
    return result


def bloch_state(theta, phi):
    """Prepare the single-qubit Bloch encoding R_z(phi) R_y(theta) |0>."""
    return rz(phi) @ ry(theta) @ KET_0


def density_matrix(state):
    """Pure-state density matrix |state><state|."""
    return np.outer(state, np.conj(state))


def expectation(state, observable):
    """Compute <state| observable |state> as a real number."""
    return float(np.vdot(state, observable @ state).real)


def sample_shots(state, observable, n_shots, rng, eig=None):
    """Simulate n_shots projective measurements of a Hermitian observable."""
    eigvals, eigvecs = np.linalg.eigh(observable) if eig is None else eig
    amps = eigvecs.conj().T @ state
    probs = np.abs(amps) ** 2
    probs = probs / probs.sum()
    outcomes = rng.choice(eigvals.real, size=n_shots, p=probs)
    return float(np.mean(outcomes))
