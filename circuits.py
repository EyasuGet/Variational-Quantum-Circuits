import numpy as np

from quantum import (
    CNOT,
    KET_0,
    PAULI_I,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    bloch_state,
    expectation,
    kron_all,
    ry,
    rz,
    sample_shots,
)

# Prebuilt multi-qubit Pauli observables
ZZ = kron_all([PAULI_Z, PAULI_Z])
ZI = kron_all([PAULI_Z, PAULI_I])
IZ = kron_all([PAULI_I, PAULI_Z])
XY = kron_all([PAULI_X, PAULI_Y])
XZ = kron_all([PAULI_X, PAULI_Z])
XYZ = kron_all([PAULI_X, PAULI_Y, PAULI_Z])
ZXZ = kron_all([PAULI_Z, PAULI_X, PAULI_Z])
ZZZ = kron_all([PAULI_Z, PAULI_Z, PAULI_Z])
_ZZ_EIG = (np.array([1.0, -1.0, -1.0, 1.0]), np.eye(4, dtype=complex))
_ZZ_DIAG = _ZZ_EIG[0]


# ---- Statevector constructors (single example) ----


def state_model_a(theta, phi, w):
    return kron_all([ry(w) @ ry(theta) @ KET_0, ry(phi) @ KET_0])


def state_model_a_local(theta, phi, params):
    w0, w1, w2, w3 = params
    return kron_all([ry(w1) @ rz(w0) @ ry(theta) @ KET_0, ry(w3) @ rz(w2) @ ry(phi) @ KET_0])


def state_model_a3(theta, phi, params):
    w0, w1, w2, w3, w4, w5 = params
    return kron_all([
        ry(w1) @ rz(w0) @ ry(theta) @ KET_0,
        ry(w3) @ rz(w2) @ ry(theta) @ KET_0,
        ry(w5) @ rz(w4) @ ry(phi) @ KET_0,
    ])


def state_model_a3_zxz(theta, phi):
    return kron_all([ry(theta) @ KET_0, ry(theta) @ KET_0, ry(phi) @ KET_0])


def state_model_b(theta, phi, w):
    return ry(w) @ bloch_state(theta, phi)


def state_model_c(theta, phi, w):
    q = bloch_state(theta, phi)
    return kron_all([ry(w) @ q, q])


def state_model_c_cnot(theta, phi, w):
    return CNOT @ state_model_c(theta, phi, w)


def state_model_d_local(theta, phi, params):
    w0, w1, w2, w3 = params
    # RZ first, then RY, so the Z readout can select any 3D axis (X, Y, or Z).
    q = bloch_state(theta, phi)
    return kron_all([ry(w1) @ rz(w0) @ q, ry(w3) @ rz(w2) @ q])


def state_model_d_entangled(theta, phi, params):
    w0, w1, w2, w3, w4, w5, w6, w7 = params
    q = bloch_state(theta, phi)
    u1 = kron_all([ry(w1) @ rz(w0), ry(w3) @ rz(w2)])
    u2 = kron_all([ry(w5) @ rz(w4), ry(w7) @ rz(w6)])
    return u2 @ CNOT @ u1 @ kron_all([q, q])


def state_three_bloch(theta, phi):
    q = bloch_state(theta, phi)
    return kron_all([q, q, q])


# ---- Single-example statevector expectation helpers ----


def sv_predict_a(theta, phi, w):
    return expectation(state_model_a(theta, phi, w), ZZ)


def sv_predict_a_local(theta, phi, params):
    return expectation(state_model_a_local(theta, phi, params), ZZ)


def sv_predict_a3(theta, phi, params):
    return expectation(state_model_a3(theta, phi, params), ZZZ)


def sv_predict_a3_zxz(theta, phi):
    return expectation(state_model_a3_zxz(theta, phi), ZXZ)


def sv_predict_b(theta, phi, w):
    return expectation(state_model_b(theta, phi, w), PAULI_Z)


def sv_predict_c(theta, phi, w):
    return expectation(state_model_c(theta, phi, w), ZZ)


def sv_predict_c_local(theta, phi, w):
    return expectation(state_model_c(theta, phi, w), ZI)


def sv_predict_c_cnot(theta, phi, w):
    return expectation(state_model_c_cnot(theta, phi, w), IZ)


def sv_predict_c_xy(theta, phi):
    q = bloch_state(theta, phi)
    return expectation(kron_all([q, q]), XY)


def sv_predict_c_xz(theta, phi):
    q = bloch_state(theta, phi)
    return expectation(kron_all([q, q]), XZ)


def sv_predict_d_local(theta, phi, params):
    return expectation(state_model_d_local(theta, phi, params), ZZ)


def sv_predict_d_entangled(theta, phi, params):
    return expectation(state_model_d_entangled(theta, phi, params), ZZ)


def sv_predict_three_bloch_xyz(theta, phi):
    return expectation(state_three_bloch(theta, phi), XYZ)


# ---- Batched exact predictors (verified against statevector in verify.py) ----


def predict_batch_a(theta, phi, w):
    return np.cos(theta + w) * np.cos(phi)


def predict_batch_b(theta, phi, w):
    x = np.sin(theta) * np.cos(phi)
    z = np.cos(theta)
    return z * np.cos(w) - x * np.sin(w)


def predict_batch_c(theta, phi, w):
    x = np.sin(theta) * np.cos(phi)
    z = np.cos(theta)
    return (z**2) * np.cos(w) - (x * z) * np.sin(w)


predict_batch_c_local = predict_batch_b


def _batch_bloch_vectors(theta, phi):
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], axis=-1)


def _ry_bloch(angle):
    return np.stack([np.sin(angle), np.zeros_like(angle), np.cos(angle)], axis=-1)


def _axis(wz, wy):
    return np.array([-np.sin(wy) * np.cos(wz), np.sin(wy) * np.sin(wz), np.cos(wy)])


def predict_batch_a_local_fast(theta, phi, params):
    """Exact analytic batched evaluator for 2-qubit angle (theta, phi) + 4 local params."""
    w0, w1, w2, w3 = params
    return (_ry_bloch(theta) @ _axis(w0, w1)) * (_ry_bloch(phi) @ _axis(w2, w3))


def predict_batch_a3_fast(theta, phi, params):
    """Exact analytic batched evaluator for 3-qubit angle (theta, theta, phi) + 6 local params."""
    w0, w1, w2, w3, w4, w5 = params
    rt = _ry_bloch(theta)
    rp = _ry_bloch(phi)
    return (rt @ _axis(w0, w1)) * (rt @ _axis(w2, w3)) * (rp @ _axis(w4, w5))


def predict_batch_d_local_fast(theta, phi, params):
    """Exact analytic batched evaluator for Model D-local (4 params)."""
    w0, w1, w2, w3 = params
    r = _batch_bloch_vectors(theta, phi)
    return (r @ _axis(w0, w1)) * (r @ _axis(w2, w3))


def predict_batch_d_entangled_fast(theta, phi, params):
    """Vectorized statevector evaluator for Model D-entangled (8 params)."""
    w0, w1, w2, w3, w4, w5, w6, w7 = params
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    phase = np.exp(1.0j * phi)
    q = np.stack([c, phase * s], axis=-1)  # (N, 2), matches Rz(phi)Ry(theta)|0> up to global phase
    states = (q[:, :, None] * q[:, None, :]).reshape(-1, 4)  # q^(tensor 2)
    u1 = kron_all([ry(w1) @ rz(w0), ry(w3) @ rz(w2)])
    u2 = kron_all([ry(w5) @ rz(w4), ry(w7) @ rz(w6)])
    u = u2 @ CNOT @ u1
    final_states = states @ u.T
    probs = np.abs(final_states) ** 2
    return probs @ _ZZ_DIAG


def predict_batch_c_shots(theta, phi, w, n_shots, rng):
    """Finite-shot simulation of Model C (Z(0) @ Z(1)) using precomputed ZZ basis."""
    return np.array(
        [
            sample_shots(state_model_c(t, p, w), ZZ, n_shots, rng, eig=_ZZ_EIG)
            for t, p in zip(theta, phi)
        ]
    )
