"""PennyLane QNode implementations mirroring the NumPy circuits (Slide 31)."""

import pennylane as qml

dev1 = qml.device("default.qubit", wires=1)
dev2 = qml.device("default.qubit", wires=2)
dev3 = qml.device("default.qubit", wires=3)


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_a(theta, phi, w):
    qml.RY(theta, wires=0)
    qml.RY(phi, wires=1)
    qml.RY(w, wires=0)
    return qml.expval(qml.Z(0) @ qml.Z(1))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_a_local(theta, phi, params):
    qml.RY(theta, wires=0)
    qml.RY(phi, wires=1)
    qml.RZ(params[0], wires=0)
    qml.RY(params[1], wires=0)
    qml.RZ(params[2], wires=1)
    qml.RY(params[3], wires=1)
    return qml.expval(qml.Z(0) @ qml.Z(1))


@qml.qnode(dev3, diff_method="parameter-shift")
def predict_model_a3_local(theta, phi, params):
    qml.RY(theta, wires=0)
    qml.RY(theta, wires=1)
    qml.RY(phi, wires=2)
    qml.RZ(params[0], wires=0)
    qml.RY(params[1], wires=0)
    qml.RZ(params[2], wires=1)
    qml.RY(params[3], wires=1)
    qml.RZ(params[4], wires=2)
    qml.RY(params[5], wires=2)
    return qml.expval(qml.Z(0) @ qml.Z(1) @ qml.Z(2))


@qml.qnode(dev3, diff_method="parameter-shift")
def predict_model_a3_zxz(theta, phi):
    qml.RY(theta, wires=0)
    qml.RY(theta, wires=1)
    qml.RY(phi, wires=2)
    return qml.expval(qml.Z(0) @ qml.X(1) @ qml.Z(2))


@qml.qnode(dev1, diff_method="parameter-shift")
def predict_model_b(theta, phi, w):
    qml.RY(theta, wires=0)
    qml.RZ(phi, wires=0)
    qml.RY(w, wires=0)
    return qml.expval(qml.Z(0))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_c(theta, phi, w):
    """Exact QNode from Slide 31."""
    for j in (0, 1):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    qml.RY(w, wires=0)
    return qml.expval(qml.Z(0) @ qml.Z(1))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_c_local(theta, phi, w):
    for j in (0, 1):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    qml.RY(w, wires=0)
    return qml.expval(qml.Z(0))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_c_cnot(theta, phi, w):
    for j in (0, 1):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    qml.RY(w, wires=0)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.Z(1))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_c_xy(theta, phi):
    for j in (0, 1):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    return qml.expval(qml.X(0) @ qml.Y(1))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_d_local(theta, phi, params):
    for j in (0, 1):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    qml.RZ(params[0], wires=0)
    qml.RY(params[1], wires=0)
    qml.RZ(params[2], wires=1)
    qml.RY(params[3], wires=1)
    return qml.expval(qml.Z(0) @ qml.Z(1))


@qml.qnode(dev2, diff_method="parameter-shift")
def predict_model_d_entangled(theta, phi, params):
    for j in (0, 1):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    qml.RZ(params[0], wires=0)
    qml.RY(params[1], wires=0)
    qml.RZ(params[2], wires=1)
    qml.RY(params[3], wires=1)
    qml.CNOT(wires=[0, 1])
    qml.RZ(params[4], wires=0)
    qml.RY(params[5], wires=0)
    qml.RZ(params[6], wires=1)
    qml.RY(params[7], wires=1)
    return qml.expval(qml.Z(0) @ qml.Z(1))


@qml.qnode(dev3, diff_method="parameter-shift")
def predict_three_bloch_xyz(theta, phi):
    for j in (0, 1, 2):
        qml.RY(theta, wires=j)
        qml.RZ(phi, wires=j)
    return qml.expval(qml.X(0) @ qml.Y(1) @ qml.Z(2))
