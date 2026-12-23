"""Comprehensive mathematical, circuit, and gradient verification suite."""

import math
import numpy as np

from circuits import (
    CNOT,
    IZ,
    PAULI_I,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    ZZ,
    predict_batch_a,
    predict_batch_a3_fast,
    predict_batch_a_local_fast,
    predict_batch_b,
    predict_batch_c,
    predict_batch_c_local,
    predict_batch_d_entangled_fast,
    predict_batch_d_local_fast,
    state_model_c,
    sv_predict_a,
    sv_predict_a3,
    sv_predict_a3_zxz,
    sv_predict_a_local,
    sv_predict_b,
    sv_predict_c,
    sv_predict_c_cnot,
    sv_predict_c_local,
    sv_predict_c_xy,
    sv_predict_c_xz,
    sv_predict_d_entangled,
    sv_predict_d_local,
    sv_predict_three_bloch_xyz,
)
from quantum import (
    KET_0,
    bloch_state,
    density_matrix,
    expectation,
    kron_all,
    ry,
    rz,
    sample_shots,
)
from sphere import (
    evaluate_target,
    sample_sphere,
    sample_symmetric_sphere,
    spherical_to_cartesian,
)
from training import mse_loss, param_shift_grad, param_shift_grad_vec, train_scalar

TOL = 1e-12


def _check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        raise AssertionError(f"Verification failed: {name} ({detail})")


def run_all_checks():
    rng = np.random.default_rng(12345)

    # 1. Sphere geometry and uniform sampling
    theta, phi, x, y, z = sample_sphere(20_000, rng)
    max_norm_err = float(np.max(np.abs(x**2 + y**2 + z**2 - 1.0)))
    _check("Unit sphere norm", max_norm_err < TOL, f"max |r^2-1|={max_norm_err:.2e}")
    frac_north = float(np.mean(z >= 0.0))
    frac_cap = float(np.mean(z >= np.cos(np.pi / 6.0)))
    expected_cap = 0.5 * (1.0 - np.cos(np.pi / 6.0))
    _check(
        "Uniform sphere area check",
        abs(frac_north - 0.5) < 0.02 and abs(frac_cap - expected_cap) < 0.01,
        f"north={frac_north:.4f}, cap={frac_cap:.4f} vs {expected_cap:.4f}",
    )

    # 2. Bloch encoding & Slide 19 Pauli expectations
    t_s, p_s, x_s, y_s, z_s = sample_sphere(25, rng)
    bloch_err = 0.0
    rho_err = 0.0
    for t, p, xv, yv, zv in zip(t_s, p_s, x_s, y_s, z_s):
        st = bloch_state(t, p)
        bloch_err = max(
            bloch_err,
            abs(expectation(st, PAULI_X) - xv),
            abs(expectation(st, PAULI_Y) - yv),
            abs(expectation(st, PAULI_Z) - zv),
        )
        rho_exact = 0.5 * (PAULI_I + xv * PAULI_X + yv * PAULI_Y + zv * PAULI_Z)
        rho_err = max(rho_err, float(np.max(np.abs(density_matrix(st) - rho_exact))))
    _check("Bloch Pauli expectations = (x, y, z)", bloch_err < TOL, f"err={bloch_err:.2e}")
    _check("Density matrix rho = (I + r.sigma)/2", rho_err < TOL, f"err={rho_err:.2e}")

    # 3. Slide 13 invisible gate table & Slide 14-16 frequency doubling / CNOT parity
    u = 0.73
    err_s13 = 0.0
    for w in [-1.1, 0.0, 0.4, 1.5]:
        err_s13 = max(
            err_s13,
            abs(expectation(rz(w) @ ry(u) @ KET_0, PAULI_Z) - np.cos(u)),
            abs(expectation(ry(w) @ ry(u) @ KET_0, PAULI_Z) - np.cos(u + w)),
            abs(expectation(rz(w) @ ry(u) @ KET_0, PAULI_X) - np.sin(u) * np.cos(w)),
        )
    _check("Slide 13 invisible-gate table", err_s13 < TOL, f"err={err_s13:.2e}")

    q_u = ry(u) @ KET_0
    f_1 = lambda a: expectation(rz(0.3) @ ry(0.8) @ ry(a) @ KET_0, PAULI_X)
    _check(
        "Slide 14 single-rotation identity f(u)+f(u+pi)=const",
        abs((f_1(0.2) + f_1(0.2 + np.pi)) - (f_1(1.3) + f_1(1.3 + np.pi))) < TOL,
    )
    two_u = kron_all([q_u, q_u])
    cnot_parity_op = CNOT.conj().T @ IZ @ CNOT
    _check(
        "Slide 15-16 CNOT^(dag)(I x Z)CNOT == Z x Z",
        float(np.max(np.abs(cnot_parity_op - ZZ))) < TOL
        and abs(expectation(CNOT @ two_u, IZ) - np.cos(u) ** 2) < TOL,
    )

    # 4. Statevector vs analytic/fast batched predictors for all models
    p4 = rng.uniform(-np.pi, np.pi, size=4)
    p6 = rng.uniform(-np.pi, np.pi, size=6)
    p8 = rng.uniform(-np.pi, np.pi, size=8)
    ws = rng.uniform(-np.pi, np.pi, size=len(t_s))
    batched = {
        "A": predict_batch_a(t_s, p_s, ws),
        "A_local": predict_batch_a_local_fast(t_s, p_s, p4),
        "A3": predict_batch_a3_fast(t_s, p_s, p6),
        "B": predict_batch_b(t_s, p_s, ws),
        "C": predict_batch_c(t_s, p_s, ws),
        "C_local": predict_batch_c_local(t_s, p_s, ws),
        "D_local": predict_batch_d_local_fast(t_s, p_s, p4),
        "D_ent": predict_batch_d_entangled_fast(t_s, p_s, p8),
    }
    max_sv_err = 0.0
    for i, (t, p, xv, yv, zv, w) in enumerate(zip(t_s, p_s, x_s, y_s, z_s, ws)):
        checks = [
            (sv_predict_a(t, p, w), batched["A"][i]),
            (sv_predict_a_local(t, p, p4), batched["A_local"][i]),
            (sv_predict_a3(t, p, p6), batched["A3"][i]),
            (sv_predict_a3_zxz(t, p), xv * zv),
            (sv_predict_b(t, p, w), batched["B"][i]),
            (sv_predict_c(t, p, w), batched["C"][i]),
            (sv_predict_c_local(t, p, w), batched["C_local"][i]),
            (sv_predict_c_cnot(t, p, w), batched["C"][i]),
            (sv_predict_c_xy(t, p), xv * yv),
            (sv_predict_c_xz(t, p), xv * zv),
            (sv_predict_d_local(t, p, p4), batched["D_local"][i]),
            (sv_predict_d_entangled(t, p, p8), batched["D_ent"][i]),
            (sv_predict_three_bloch_xyz(t, p), xv * yv * zv),
        ]
        max_sv_err = max(max_sv_err, max(abs(a - b) for a, b in checks))
    _check("Statevector == analytic/fast for ALL models", max_sv_err < TOL, f"max err={max_sv_err:.2e}")

    # 5. Slide 31 exact unit tests on Model C
    val_unit = sv_predict_c(np.pi / 4.0, 0.0, -np.pi / 2.0)
    val_eq = max(abs(sv_predict_c(np.pi / 2.0, 0.7, w)) for w in [-2.0, 0.0, 0.9, 1.57])
    _check(
        "Slide 31 unit tests (theta=pi/4,phi=0,w=-pi/2 -> 0.5; equator -> 0)",
        abs(val_unit - 0.5) < TOL and val_eq < TOL,
        f"val={val_unit:.6f}, eq_max={val_eq:.2e}",
    )

    # 6. Slide 20 Pole Test
    b_pole_0 = sv_predict_b(0.0, 0.0, 0.4)
    b_pole_pi = sv_predict_b(0.0, np.pi, 0.4)
    c_pole_0 = sv_predict_c(0.0, 0.0, 0.4)
    c_pole_pi = sv_predict_c(0.0, np.pi, 0.4)
    a_pole_0 = sv_predict_a(0.0, 0.0, 0.0)
    a_pole_pi = sv_predict_a(0.0, np.pi, 0.0)
    a3_pole_0 = sv_predict_a3(0.0, 0.0, np.zeros(6))
    a3_pole_pi = sv_predict_a3(0.0, np.pi, np.zeros(6))
    a3_zxz_0 = sv_predict_a3_zxz(0.0, 0.0)
    a3_zxz_pi = sv_predict_a3_zxz(0.0, np.pi)
    _check(
        "Slide 20 pole test (Bloch invariant; 2q and 3q angle fail under Z readout)",
        abs(b_pole_0 - b_pole_pi) < TOL
        and abs(c_pole_0 - c_pole_pi) < TOL
        and abs(a_pole_0 - 1.0) < TOL
        and abs(a_pole_pi - (-1.0)) < TOL
        and abs(a3_pole_0 - 1.0) < TOL
        and abs(a3_pole_pi - (-1.0)) < TOL
        and abs(a3_zxz_0) < TOL
        and abs(a3_zxz_pi) < TOL,
        f"A={a_pole_0:+.1f}/{a_pole_pi:+.1f}, A3(ZZZ)={a3_pole_0:+.1f}/{a3_pole_pi:+.1f}, A3(ZXZ)={a3_zxz_0:+.1f}/{a3_zxz_pi:+.1f}, C diff={abs(c_pole_0-c_pole_pi):.1e}",
    )

    # 7. Slide 21 Kernel Fidelity k_n(gamma) = ((1 + cos gamma)/2)^n
    kern_err = 0.0
    for n_copies in (1, 2, 3):
        t1, p1 = 0.6, 0.2
        t2, p2 = 1.4, 2.1
        r1 = np.array(spherical_to_cartesian(t1, p1))
        r2 = np.array(spherical_to_cartesian(t2, p2))
        cos_g = float(np.dot(r1, r2))
        s1 = kron_all([bloch_state(t1, p1)] * n_copies)
        s2 = kron_all([bloch_state(t2, p2)] * n_copies)
        fid = abs(np.vdot(s1, s2)) ** 2
        kern_err = max(kern_err, abs(fid - ((1.0 + cos_g) / 2.0) ** n_copies))
    _check("Slide 21 fidelity kernel k_n(gamma)", kern_err < TOL, f"err={kern_err:.2e}")

    # 8. Slide 26 Opposite-points contradiction & 1-copy affine bound
    opp_err = 0.0
    for w in [-1.2, 0.0, 0.8]:
        f_np = sv_predict_b(0.0, 0.0, w)
        f_sp = sv_predict_b(np.pi, 0.0, w)
        f_d1 = sv_predict_b(np.pi / 4.0, 0.0, w)
        f_d2 = sv_predict_b(3.0 * np.pi / 4.0, np.pi, w)
        opp_err = max(opp_err, abs(0.5 * (f_np + f_sp) - 0.5 * (f_d1 + f_d2)))
    _check(
        "Slide 26 opposite-points identity for 1-copy Bloch",
        opp_err < TOL,
        f"antipodal avg diff={opp_err:.2e}",
    )

    # 9. Parameter-shift gradient vs analytic & finite difference
    w_test = 0.65
    t_arr, p_arr, x_arr, y_arr, z_arr = sample_sphere(50, rng)
    y_xz = x_arr * z_arr
    pred_c = lambda w: predict_batch_c(t_arr, p_arr, w)
    g_ps = param_shift_grad(pred_c, w_test, y_xz)
    f_val = pred_c(w_test)
    df_exact = -(z_arr**2) * np.sin(w_test) - (x_arr * z_arr) * np.cos(w_test)
    g_exact = float(np.mean(2.0 * (f_val - y_xz) * df_exact))
    eps = 1e-7
    g_fd = (mse_loss(pred_c(w_test + eps), y_xz) - mse_loss(pred_c(w_test - eps), y_xz)) / (2 * eps)
    _check(
        "Parameter-shift grad == analytic & finite-diff (Model C)",
        abs(g_ps - g_exact) < TOL and abs(g_ps - g_fd) < 1e-8,
        f"ps-exact={abs(g_ps-g_exact):.2e}, ps-fd={abs(g_ps-g_fd):.2e}",
    )

    # Multi-parameter gradient check on Model D-entangled
    pred_de = lambda params: predict_batch_d_entangled_fast(t_arr, p_arr, params)
    gv_ps = param_shift_grad_vec(pred_de, p8, y_xz)
    gv_fd = np.zeros_like(p8)
    for k in range(len(p8)):
        pp, pm = p8.copy(), p8.copy()
        pp[k] += eps
        pm[k] -= eps
        gv_fd[k] = (mse_loss(pred_de(pp), y_xz) - mse_loss(pred_de(pm), y_xz)) / (2 * eps)
    _check(
        "Vector parameter-shift grad (Model D-entangled, 8 params)",
        float(np.max(np.abs(gv_ps - gv_fd))) < 1e-7,
        f"max diff={np.max(np.abs(gv_ps-gv_fd)):.2e}",
    )

    # 10. Slide 8 worked example
    g_s8 = param_shift_grad(lambda w: np.array([np.cos(w)]), np.pi / 2.0, np.array([1.0]))
    _check("Slide 8 worked example (grad=+2, w_new=1.3708)", abs(g_s8 - 2.0) < TOL)

    # 11. Slide 32-33 exact reproduction & gradient cancellation
    rng_s32 = np.random.default_rng(7)
    tr_t, tr_p, tr_x, tr_y, tr_z = sample_symmetric_sphere(64, rng_s32)
    te_t, te_p, te_x, te_y, te_z = sample_sphere(1024, rng_s32)
    tr_targ = tr_x * tr_z
    te_targ = te_x * te_z
    f_tr = lambda w: predict_batch_c(tr_t, tr_p, w)
    f_te = lambda w: predict_batch_c(te_t, te_p, w)
    h0 = train_scalar(f_tr, 0.0, tr_targ, lr=1.0, steps=20, eval_fn=f_te, eval_targets=te_targ)
    hpi = train_scalar(f_tr, np.pi / 2.0, tr_targ, lr=1.0, steps=20, eval_fn=f_te, eval_targets=te_targ)
    _check(
        "Slide 33 zero gradient at w=+pi/2 on symmetric set",
        abs(hpi["grad"][0]) < TOL and abs(hpi["w"][-1] - np.pi / 2.0) < TOL,
        f"grad={hpi['grad'][0]:.2e}",
    )
    print(
        f"  [INFO] Slide 32 run (rng=7): w0=0 -> w20={h0['w'][-1]:.6f}, test_mse={h0['test_mse'][-1]:.8e} "
        f"(deck: -1.5704, 3.15298125e-08)"
    )
    print(
        f"  [INFO] Slide 32 run (rng=7): w0=+pi/2 -> w20={hpi['w'][-1]:.6f}, test_mse={hpi['test_mse'][-1]:.9f} "
        f"(deck: +1.5708, 0.262617164)"
    )

    # 12. Slide 40 numerical Laplacian check
    def num_laplacian(fn, pt, h=1e-4):
        total = 0.0
        for axis in range(3):
            dp = np.zeros(3)
            dp[axis] = h
            total += (fn(*(pt + dp)) - 2.0 * fn(*pt) + fn(*(pt - dp))) / (h**2)
        return total

    pt = np.array([0.37, -0.52, 0.61])
    for name in ["xy", "xz", "yz", "x2-y2", "xyz"]:
        lap = num_laplacian(lambda a, b, c, nm=name: evaluate_target(nm, a, b, c), pt)
        _check(f"Slide 40 Laplacian({name}) == 0", abs(lap) < 1e-6, f"lap={lap:.2e}")
    # Slide 23 note: homogenize 3z^2 - 1 -> 3z^2 - (x^2 + y^2 + z^2) = 2z^2 - x^2 - y^2
    lap_3z2 = num_laplacian(lambda a, b, c: 2.0 * c**2 - a**2 - b**2, pt)
    eq_on_s2 = float(
        np.max(np.abs(evaluate_target("3z2-1", x_s, y_s, z_s) - (2.0 * z_s**2 - x_s**2 - y_s**2)))
    )
    _check(
        "Slide 40 Laplacian(2z^2-x^2-y^2) == 0 and equals 3z^2-1 on S^2",
        abs(lap_3z2) < 1e-6 and eq_on_s2 < TOL,
        f"lap={lap_3z2:.2e}, s2_err={eq_on_s2:.2e}",
    )
    lap_z2 = num_laplacian(lambda a, b, c: evaluate_target("z2", a, b, c), pt)
    _check("Slide 40 Laplacian(z^2) == 2", abs(lap_z2 - 2.0) < 1e-6, f"lap={lap_z2:.6f}")

    # 13. Slide 41 kernel eigenvalues via Gauss-Legendre quadrature (exact for deg <= 2n-1)
    n_c = 2
    nodes, weights = np.polynomial.legendre.leggauss(16)
    p_polys = [
        np.ones_like(nodes),
        nodes,
        0.5 * (3.0 * nodes**2 - 1.0),
        0.5 * (5.0 * nodes**3 - 3.0 * nodes),
    ]
    evals_expected = [
        (math.factorial(n_c) ** 2) / (math.factorial(n_c - l) * math.factorial(n_c + l + 1))
        if l <= n_c
        else 0.0
        for l in range(4)
    ]
    eval_err = 0.0
    for l in range(4):
        lam = 0.5 * float(np.sum(weights * ((1.0 + nodes) / 2.0) ** n_c * p_polys[l]))
        eval_err = max(eval_err, abs(lam - evals_expected[l]))
    mult_sum = sum((2 * l + 1) * evals_expected[l] for l in range(3))
    _check(
        "Slide 41 kernel eigenvalues at n=2 (1/3, 1/6, 1/30, 0)",
        eval_err < TOL and abs(mult_sum - 1.0) < TOL,
        f"err={eval_err:.2e}, weighted_sum={mult_sum:.12f}",
    )

    # 14. Shot-sampling sanity check
    st_c = state_model_c(np.pi / 4.0, 0.0, -np.pi / 2.0)
    exact_c = expectation(st_c, ZZ)
    shot_est = sample_shots(st_c, ZZ, 20_000, rng)
    _check(
        "Shot sampler matches exact expectation (20k shots)",
        abs(shot_est - exact_c) < 0.03,
        f"shots={shot_est:.4f} vs exact={exact_c:.4f}",
    )

    # 14b. Fourier-series form of 1- and 2-copy degree <= 2 harmonics in (theta, phi)
    deg2_fourier_err = max(
        float(np.max(np.abs(3.0 * z_s**2 - 1.0 - 0.5 * (3.0 * np.cos(2.0 * t_s) + 1.0)))),
        float(np.max(np.abs(x_s * z_s - 0.5 * np.sin(2.0 * t_s) * np.cos(p_s)))),
        float(np.max(np.abs(y_s * z_s - 0.5 * np.sin(2.0 * t_s) * np.sin(p_s)))),
        float(np.max(np.abs(x_s**2 - y_s**2 - 0.5 * (1.0 - np.cos(2.0 * t_s)) * np.cos(2.0 * p_s)))),
        float(np.max(np.abs(x_s * y_s - 0.25 * (1.0 - np.cos(2.0 * t_s)) * np.sin(2.0 * p_s)))),
    )
    # 2-copy Ry(u)^(x2) has Fourier spectrum strictly in {-2,-1,0,1,2} (check |k|=3 vanishes)
    u_grid = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    e_2copy = np.array([
        expectation(
            kron_all([ry(0.5) @ ry(ug) @ KET_0, ry(-0.3) @ ry(ug) @ KET_0]),
            ZZ,
        )
        for ug in u_grid
    ])
    fft_abs = np.abs(np.fft.rfft(e_2copy)) / len(u_grid)
    _check(
        "Fourier spectrum of 2-copy Ry(u) (deg<=2) & deg-2 (theta,phi) identities",
        deg2_fourier_err < TOL and float(np.max(fft_abs[3:])) < TOL,
        f"id_err={deg2_fourier_err:.2e}, max_|k|>=3={np.max(fft_abs[3:]):.2e}",
    )

    # 15. Optional PennyLane cross-check
    try:
        import pennylane as qml
        import pennylane_circuits as plc

        pl_err = 0.0
        for t, p, w in zip(t_s[:8], p_s[:8], ws[:8]):
            pl_err = max(
                pl_err,
                abs(float(plc.predict_model_a(t, p, w)) - sv_predict_a(t, p, w)),
                abs(float(plc.predict_model_a_local(t, p, p4)) - sv_predict_a_local(t, p, p4)),
                abs(float(plc.predict_model_a3_local(t, p, p6)) - sv_predict_a3(t, p, p6)),
                abs(float(plc.predict_model_a3_zxz(t, p)) - sv_predict_a3_zxz(t, p)),
                abs(float(plc.predict_model_b(t, p, w)) - sv_predict_b(t, p, w)),
                abs(float(plc.predict_model_c(t, p, w)) - sv_predict_c(t, p, w)),
                abs(float(plc.predict_model_c_local(t, p, w)) - sv_predict_c_local(t, p, w)),
                abs(float(plc.predict_model_c_cnot(t, p, w)) - sv_predict_c_cnot(t, p, w)),
                abs(float(plc.predict_model_c_xy(t, p)) - sv_predict_c_xy(t, p)),
                abs(float(plc.predict_model_d_local(t, p, p4)) - sv_predict_d_local(t, p, p4)),
                abs(float(plc.predict_model_d_entangled(t, p, p8)) - sv_predict_d_entangled(t, p, p8)),
                abs(float(plc.predict_three_bloch_xyz(t, p)) - sv_predict_three_bloch_xyz(t, p)),
            )
        # Verify PennyLane's own parameter-shift gradient matches ours on Model C
        pl_grad_fn = qml.grad(lambda w: plc.predict_model_c(0.8, 0.3, w))
        g_pl = float(pl_grad_fn(qml.numpy.array(0.5, requires_grad=True)))
        g_sv_df = 0.5 * (sv_predict_c(0.8, 0.3, 0.5 + np.pi / 2) - sv_predict_c(0.8, 0.3, 0.5 - np.pi / 2))
        _check(
            f"PennyLane {qml.__version__} QNodes & parameter-shift grad == NumPy SV",
            pl_err < TOL and abs(g_pl - g_sv_df) < TOL,
            f"val_err={pl_err:.2e}, grad_err={abs(g_pl-g_sv_df):.2e}",
        )
        # Exact Slide 31 unit test via PennyLane
        pl_u = float(plc.predict_model_c(np.pi / 4.0, 0.0, -np.pi / 2.0))
        _check("PennyLane Slide 31 unit test -> 0.5", abs(pl_u - 0.5) < TOL, f"val={pl_u:.6f}")
    except ImportError:
        print("[SKIP] PennyLane not installed in this Python interpreter")

    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_all_checks()
