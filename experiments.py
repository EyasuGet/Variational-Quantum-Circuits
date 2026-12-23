"""Run the complete VQC spherical-harmonics experiment suite and save metrics."""

import json
from pathlib import Path

import numpy as np

from circuits import (
    predict_batch_a,
    predict_batch_a3_fast,
    predict_batch_a_local_fast,
    predict_batch_b,
    predict_batch_c,
    predict_batch_c_local,
    predict_batch_c_shots,
    predict_batch_d_entangled_fast,
    predict_batch_d_local_fast,
    sv_predict_a3_zxz,
    sv_predict_three_bloch_xyz,
)
from sphere import (
    binary_labels,
    evaluate_target,
    sample_sphere,
    sample_symmetric_sphere,
)
from training import mse_loss, train_scalar, train_vec

RESULTS_DIR = Path("results")


def _confusion_and_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": float(np.mean(y_true == y_pred))}


def _best_linear_span_mse(x_tr, y_tr, z_tr, target_tr, x_te, y_te, z_te, target_te, max_deg):
    """Exact ordinary least squares fit over all polynomials of degree <= max_deg."""

    def design(x, y, z):
        cols = [np.ones_like(x)]
        if max_deg >= 1:
            cols.extend([x, y, z])
        if max_deg >= 2:
            cols.extend([x * x, y * y, x * y, x * z, y * z])  # z^2 = 1 - x^2 - y^2
        if max_deg >= 3:
            cols.extend([x**3, y**3, x**2 * y, x * y**2, x**2 * z, y**2 * z, x * y * z])
        return np.column_stack(cols)

    a_tr = design(x_tr, y_tr, z_tr)
    a_te = design(x_te, y_te, z_te)
    coef, *_ = np.linalg.lstsq(a_tr, target_tr, rcond=None)
    return {
        "train_mse": mse_loss(a_tr @ coef, target_tr),
        "test_mse": mse_loss(a_te @ coef, target_te),
        "rank": int(np.linalg.matrix_rank(a_tr)),
    }


def _run_model_comparison(tr, te, lr=1.0, steps=40, init_angles=None):
    tr_t, tr_p, tr_x, tr_y, tr_z = tr
    te_t, te_p, te_x, te_y, te_z = te
    y_tr = evaluate_target("xz", tr_x, tr_y, tr_z)
    y_te = evaluate_target("xz", te_x, te_y, te_z)

    models = {
        "A_separate_angles": predict_batch_a,
        "B_one_bloch": predict_batch_b,
        "C_two_bloch": predict_batch_c,
        "C_local_readout": predict_batch_c_local,
    }
    grid = np.linspace(-np.pi, np.pi, 1001)
    out = {}
    for name, fn in models.items():
        f_tr = lambda w, fn=fn: fn(tr_t, tr_p, w)
        f_te = lambda w, fn=fn: fn(te_t, te_p, w)
        h_zero = train_scalar(f_tr, 0.0, y_tr, lr=lr, steps=steps)
        w_final_0 = h_zero["w"][-1]
        multi = []
        for w0 in init_angles:
            h = train_scalar(f_tr, float(w0), y_tr, lr=lr, steps=steps)
            wf = h["w"][-1]
            multi.append(
                {
                    "w0": float(w0),
                    "w_final": float(wf),
                    "train_mse": float(h["train_mse"][-1]),
                    "test_mse": mse_loss(f_te(wf), y_te),
                }
            )
        grid_te = [mse_loss(f_te(w), y_te) for w in grid]
        best_idx = int(np.argmin(grid_te))
        te_mses = [m["test_mse"] for m in multi]
        out[name] = {
            "history_w0": {
                "w_final": float(w_final_0),
                "train_mse": h_zero["train_mse"],
                "final_test_mse": mse_loss(f_te(w_final_0), y_te),
            },
            "multi_start": multi,
            "mean_test_mse_multistart": float(np.mean(te_mses)),
            "oracle_grid_w": float(grid[best_idx]),
            "oracle_grid_test_mse": float(grid_te[best_idx]),
        }
    return out


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    metrics = {}

    rng_sym = np.random.default_rng(7)
    tr_sym = sample_symmetric_sphere(64, rng_sym)
    te = sample_sphere(1024, rng_sym)
    rng_unsym = np.random.default_rng(19)
    tr_unsym = sample_sphere(128, rng_unsym)
    rng_init = np.random.default_rng(42)
    init_angles = rng_init.uniform(-np.pi, np.pi, size=8).tolist()

    metrics["config"] = {
        "symmetric_train_seed": 7,
        "symmetric_train_n": 128,
        "nonsymmetric_train_seed": 19,
        "nonsymmetric_train_n": 128,
        "test_n": 1024,
        "multistart_seed": 42,
        "init_angles": init_angles,
        "lr_1param": 1.0,
        "steps_1param": 40,
    }

    # --- Experiment 1: Main model comparison on g = xz ---
    print("=== Experiment 1: Model comparison on target g = xz ===")
    exp1_unsym = _run_model_comparison(tr_unsym, te, lr=1.0, steps=40, init_angles=init_angles)
    exp1_sym = _run_model_comparison(tr_sym, te, lr=1.0, steps=40, init_angles=init_angles)
    metrics["exp1_nonsymmetric"] = exp1_unsym
    metrics["exp1_symmetric"] = exp1_sym
    for label, res in [("Non-symmetric (128)", exp1_unsym), ("Symmetric (64+64)", exp1_sym)]:
        print(f"  {label}:")
        for name, d in res.items():
            print(
                f"    {name:20s} | w0=0 test_mse={d['history_w0']['final_test_mse']:.3e} "
                f"| oracle={d['oracle_grid_test_mse']:.3e} (w*={d['oracle_grid_w']:+.3f}) "
                f"| multi mean={d['mean_test_mse_multistart']:.3e}"
            )

    # --- Experiment 1b: Stronger angle baselines (2q A-local 4p; 3q A3 6p & exact ZXZ) ---
    print("\n=== Experiment 1b: Stronger angle baselines (2q A-local, 3q A3) ===")
    rng_ang = np.random.default_rng(77)
    a4_inits = [rng_ang.uniform(-np.pi, np.pi, size=4) for _ in range(5)]
    a6_inits = [rng_ang.uniform(-np.pi, np.pi, size=6) for _ in range(5)]
    tr_u_t_b, tr_u_p_b, tr_u_x_b, tr_u_y_b, tr_u_z_b = tr_unsym
    te_t_b, te_p_b, te_x_b, te_y_b, te_z_b = te
    fair_angles = {
        "pop_opt_2q_angle_xz": float(1.0 / 15.0 - 3.0 * np.pi**2 / 512.0),
        "A3_zxz_3q_xz_test_mse": mse_loss(
            np.array([sv_predict_a3_zxz(t, p) for t, p in zip(te_t_b, te_p_b)]),
            te_x_b * te_z_b,
        ),
    }
    for tname in ["xz", "yz", "xy"]:
        yt_tr = evaluate_target(tname, tr_u_x_b, tr_u_y_b, tr_u_z_b)
        yt_te = evaluate_target(tname, te_x_b, te_y_b, te_z_b)
        best_a2 = min(
            (train_vec(lambda p: predict_batch_a_local_fast(tr_u_t_b, tr_u_p_b, p), p0, yt_tr, lr=0.15, steps=250)
             for p0 in a4_inits),
            key=lambda h: h["train_mse"][-1],
        )
        best_a3 = min(
            (train_vec(lambda p: predict_batch_a3_fast(tr_u_t_b, tr_u_p_b, p), p0, yt_tr, lr=0.15, steps=250)
             for p0 in a6_inits),
            key=lambda h: h["train_mse"][-1],
        )
        a2_te = mse_loss(predict_batch_a_local_fast(te_t_b, te_p_b, best_a2["params"]), yt_te)
        a3_te = mse_loss(predict_batch_a3_fast(te_t_b, te_p_b, best_a3["params"]), yt_te)
        fair_angles[tname] = {
            "A_local_2q_4p_train_mse": float(best_a2["train_mse"][-1]),
            "A_local_2q_4p_test_mse": float(a2_te),
            "A3_local_3q_6p_train_mse": float(best_a3["train_mse"][-1]),
            "A3_local_3q_6p_test_mse": float(a3_te),
        }
        print(
            f"  {tname:4s} | A-local(2q,4p)={best_a2['train_mse'][-1]:.4e}/{a2_te:.4e} "
            f"| A3-local(3q,6p)={best_a3['train_mse'][-1]:.4e}/{a3_te:.4e} (tr/te)"
        )
    print(f"  2q angle exact pop opt on xz = {fair_angles['pop_opt_2q_angle_xz']:.6f}")
    print(f"  3q A3 Z@X@Z test MSE on xz   = {fair_angles['A3_zxz_3q_xz_test_mse']:.2e}")
    metrics["exp1b_fair_angles"] = fair_angles

    # --- Experiment 2: Slide 32-33 symmetry trap ---
    print("\n=== Experiment 2: Two training paths & symmetry trap (Slides 32-33) ===")
    tr_s_t, tr_s_p, tr_s_x, _, tr_s_z = tr_sym
    tr_u_t, tr_u_p, tr_u_x, tr_u_y, tr_u_z = tr_unsym
    te_t, te_p, te_x, te_y, te_z = te
    y_sym = tr_s_x * tr_s_z
    y_unsym = tr_u_x * tr_u_z
    y_te = te_x * te_z

    f_sym = lambda w: predict_batch_c(tr_s_t, tr_s_p, w)
    f_unsym = lambda w: predict_batch_c(tr_u_t, tr_u_p, w)
    f_te = lambda w: predict_batch_c(te_t, te_p, w)

    h_sym_0 = train_scalar(f_sym, 0.0, y_sym, lr=1.0, steps=20)
    h_sym_pi = train_scalar(f_sym, np.pi / 2.0, y_sym, lr=1.0, steps=20)
    h_unsym_pi = train_scalar(f_unsym, np.pi / 2.0, y_unsym, lr=1.0, steps=20)
    h_sym_near = train_scalar(f_sym, np.pi / 2.0 - 0.05, y_sym, lr=1.0, steps=60)

    w_grid = np.linspace(-np.pi, np.pi, 361)
    l_sym_grid = [mse_loss(f_sym(w), y_sym) for w in w_grid]
    g_sym_grid = [
        float(np.mean(2.0 * (f_sym(w) - y_sym) * (-(tr_s_z**2) * np.sin(w) - y_sym * np.cos(w))))
        for w in w_grid
    ]

    def _summarize(h):
        return {
            "w_final": float(h["w"][-1]),
            "grad0": float(h["grad"][0]),
            "train_mse": h["train_mse"],
            "final_test_mse": mse_loss(f_te(h["w"][-1]), y_te),
        }

    s0, spi, supi, snear = map(_summarize, [h_sym_0, h_sym_pi, h_unsym_pi, h_sym_near])
    metrics["exp2_symmetry"] = {
        "sym_start_0": s0,
        "sym_start_pi2": spi,
        "unsym_start_pi2": supi,
        "sym_start_near_pi2": snear,
        "w_grid": w_grid.tolist(),
        "loss_sym_grid": l_sym_grid,
        "grad_sym_grid": g_sym_grid,
    }
    print(f"  Sym w0=0       -> w20={s0['w_final']:+.6f}, test_mse={s0['final_test_mse']:.3e}, grad0={s0['grad0']:+.4f}")
    print(f"  Sym w0=+pi/2   -> w20={spi['w_final']:+.6f}, test_mse={spi['final_test_mse']:.6f}, grad0={spi['grad0']:.2e}")
    print(f"  Sym w0=pi/2-.05-> w60={snear['w_final']:+.6f}, test_mse={snear['final_test_mse']:.6f}, grad0={snear['grad0']:+.4f}")
    print(f"  Unsym w0=+pi/2 -> w20={supi['w_final']:+.6f}, test_mse={supi['final_test_mse']:.6f}, grad0={supi['grad0']:+.4f}")

    # --- Experiment 3: Readout, depth, and entanglement ablations ---
    print("\n=== Experiment 3: Readout, depth & entanglement across targets ===")
    exp3 = {}
    targets_e3 = ["xz", "xy", "deg2_rank3", "scaled_3z2-1"]
    rng_e3 = np.random.default_rng(77)
    d4_inits = [rng_e3.uniform(-np.pi, np.pi, size=4) for _ in range(5)]
    d8_inits = [rng_e3.uniform(-np.pi, np.pi, size=8) for _ in range(5)]
    grid_c = np.linspace(-np.pi, np.pi, 721)
    for tname in targets_e3:
        yt_tr = evaluate_target(tname, tr_u_x, tr_u_y, tr_u_z)
        yt_te = evaluate_target(tname, te_x, te_y, te_z)
        c_best = min(mse_loss(f_te(w), yt_te) for w in grid_c)

        # Select best initialization strictly by train MSE (no test-set leakage).
        best_dl = min(
            (
                train_vec(
                    lambda p: predict_batch_d_local_fast(tr_u_t, tr_u_p, p),
                    p0,
                    yt_tr,
                    lr=0.15,
                    steps=250,
                )
                for p0 in d4_inits
            ),
            key=lambda h: h["train_mse"][-1],
        )
        best_de = min(
            (
                train_vec(
                    lambda p: predict_batch_d_entangled_fast(tr_u_t, tr_u_p, p),
                    p0,
                    yt_tr,
                    lr=0.1,
                    steps=300,
                )
                for p0 in d8_inits
            ),
            key=lambda h: h["train_mse"][-1],
        )
        dl_test = mse_loss(predict_batch_d_local_fast(te_t, te_p, best_dl["params"]), yt_te)
        de_test = mse_loss(predict_batch_d_entangled_fast(te_t, te_p, best_de["params"]), yt_te)
        exp3[tname] = {
            "C_two_bloch_oracle_test_mse": float(c_best),
            "D_local_train_mse": float(best_dl["train_mse"][-1]),
            "D_local_test_mse": float(dl_test),
            "D_local_train_history": best_dl["train_mse"],
            "D_entangled_train_mse": float(best_de["train_mse"][-1]),
            "D_entangled_test_mse": float(de_test),
            "D_entangled_train_history": best_de["train_mse"],
            "target_variance": float(np.mean(yt_te**2)),
        }
        print(
            f"  {tname:14s} | var={exp3[tname]['target_variance']:.4f} | C={c_best:.4e} "
            f"| D_local={exp3[tname]['D_local_train_mse']:.4e}/{dl_test:.4e} "
            f"| D_ent={exp3[tname]['D_entangled_train_mse']:.4e}/{de_test:.4e} (tr/te)"
        )
    metrics["exp3_readout_ansatz"] = exp3

    # --- Experiment 4: Measurement (shot) noise diagnostic ---
    print("\n=== Experiment 4: Measurement shot-noise scaling ===")
    shot_counts = [16, 64, 256, 1024, 4096]
    rng_shot = np.random.default_rng(2026)
    es_t, es_p, es_x, es_z = te_t[:200], te_p[:200], te_x[:200], te_z[:200]
    exact_eval = predict_batch_c(es_t, es_p, -np.pi / 2.0)
    exact_targets = es_x * es_z
    shot_eval = []
    for n_shots in shot_counts:
        rep_mses, rep_rmses = [], []
        for _ in range(5):
            preds_s = predict_batch_c_shots(es_t, es_p, -np.pi / 2.0, n_shots, rng_shot)
            rep_mses.append(mse_loss(preds_s, exact_targets))
            rep_rmses.append(float(np.sqrt(np.mean((preds_s - exact_eval) ** 2))))
        theory_rmse = float(np.sqrt(np.mean(1.0 - exact_eval**2) / n_shots))
        shot_eval.append(
            {
                "shots": n_shots,
                "mean_mse_vs_target": float(np.mean(rep_mses)),
                "mean_rmse_vs_exact": float(np.mean(rep_rmses)),
                "theory_rmse_vs_exact": theory_rmse,
            }
        )
        print(
            f"  shots={n_shots:4d} | MSE vs target={np.mean(rep_mses):.5f} "
            f"| RMSE vs exact={np.mean(rep_rmses):.5f} (theory={theory_rmse:.5f})"
        )

    st_t, st_p, st_x, st_z = tr_u_t[:32], tr_u_p[:32], tr_u_x[:32], tr_u_z[:32]
    st_y = st_x * st_z
    n_noisy_seeds = 10
    shot_train = {"n_seeds": n_noisy_seeds}
    for n_shots in [16, 128, 1024]:
        all_te = np.zeros((n_noisy_seeds, 21))
        final_ws = []
        for s in range(n_noisy_seeds):
            rng_st = np.random.default_rng(314 + 100 * n_shots + s)
            w = 0.0
            all_te[s, 0] = mse_loss(f_te(w), y_te)
            for step in range(1, 21):
                preds = predict_batch_c_shots(st_t, st_p, w, n_shots, rng_st)
                fp = predict_batch_c_shots(st_t, st_p, w + np.pi / 2.0, n_shots, rng_st)
                fm = predict_batch_c_shots(st_t, st_p, w - np.pi / 2.0, n_shots, rng_st)
                g = float(np.mean(2.0 * (preds - st_y) * 0.5 * (fp - fm)))
                w = w - 1.0 * g
                all_te[s, step] = mse_loss(f_te(w), y_te)
            final_ws.append(w)
        q25, med, q75 = np.percentile(all_te, [25, 50, 75], axis=0)
        mean_final_mse = float(np.mean(all_te[:, -1]))
        std_final_mse = float(np.std(all_te[:, -1]))
        std_final_w = float(np.std(final_ws))
        shot_train[str(n_shots)] = {
            "median_test_mse": med.tolist(),
            "q25_test_mse": q25.tolist(),
            "q75_test_mse": q75.tolist(),
            "mean_final_test_mse": mean_final_mse,
            "std_final_test_mse": std_final_mse,
            "std_final_w": std_final_w,
        }
        print(
            f"  noisy train (10 seeds) shots={n_shots:4d} | step-20 median={med[-1]:.2e} "
            f"| mean={mean_final_mse:.2e} | IQR=[{q25[-1]:.2e}, {q75[-1]:.2e}] | std(w)={std_final_w:.4f}"
        )
    h_exact_sub = train_scalar(
        lambda w: predict_batch_c(st_t, st_p, w),
        0.0,
        st_y,
        lr=1.0,
        steps=20,
        eval_fn=f_te,
        eval_targets=y_te,
    )
    shot_train["exact"] = {"test_mse": h_exact_sub["test_mse"]}
    metrics["exp4_shot_noise"] = {"eval_scaling": shot_eval, "noisy_training": shot_train}

    # --- Experiment 5: Binary classification extension ---
    print("\n=== Experiment 5: Binary classification (class 1 if xz > 0 else 0) ===")
    y_cls_te = binary_labels(y_te)
    sign_tr = 2.0 * binary_labels(y_unsym) - 1.0
    exp5 = {}
    for name, fn in [
        ("A_separate_angles", predict_batch_a),
        ("B_one_bloch", predict_batch_b),
        ("C_two_bloch", predict_batch_c),
        ("C_local_readout", predict_batch_c_local),
    ]:
        best_h = min(
            (train_scalar(lambda w, fn=fn: fn(tr_u_t, tr_u_p, w), float(w0), sign_tr, lr=0.5, steps=40)
             for w0 in [0.0] + init_angles),
            key=lambda h: h["train_mse"][-1],
        )
        w_star = best_h["w"][-1]
        stats = _confusion_and_accuracy(y_cls_te, (fn(te_t, te_p, w_star) > 0.0).astype(int))
        stats["w_final"] = float(w_star)
        exp5[name] = stats
        print(
            f"  {name:20s} | w={w_star:+.4f} | acc={stats['accuracy']:.4f} "
            f"| TN={stats['tn']}, FP={stats['fp']}, FN={stats['fn']}, TP={stats['tp']}"
        )
    metrics["exp5_classification"] = exp5

    # --- Experiment 6: Degree-3 target xyz ---
    print("\n=== Experiment 6: Degree-3 target g = xyz (1, 2, vs 3 copies) ===")
    xyz_tr = tr_u_x * tr_u_y * tr_u_z
    xyz_te = te_x * te_y * te_z
    span1 = _best_linear_span_mse(tr_u_x, tr_u_y, tr_u_z, xyz_tr, te_x, te_y, te_z, xyz_te, max_deg=1)
    span2 = _best_linear_span_mse(tr_u_x, tr_u_y, tr_u_z, xyz_tr, te_x, te_y, te_z, xyz_te, max_deg=2)
    span3 = _best_linear_span_mse(tr_u_x, tr_u_y, tr_u_z, xyz_tr, te_x, te_y, te_z, xyz_te, max_deg=3)
    mse_3copy = mse_loss(np.array([sv_predict_three_bloch_xyz(t, p) for t, p in zip(te_t, te_p)]), xyz_te)
    metrics["exp6_xyz_deg3"] = {
        "target_mse_zero_baseline": float(np.mean(xyz_te**2)),
        "exact_theoretical_var_1_over_105": 1.0 / 105.0,
        "span_deg1_1copy": span1,
        "span_deg2_2copy": span2,
        "span_deg3_3copy": span3,
        "circuit_3copy_XYZ_test_mse": mse_3copy,
    }
    print(f"  Zero baseline MSE = {np.mean(xyz_te**2):.6f} (theory 1/105 = {1/105:.6f})")
    print(f"  Best 1-copy (deg<=1, dim {span1['rank']}) test MSE = {span1['test_mse']:.6f}")
    print(f"  Best 2-copy (deg<=2, dim {span2['rank']}) test MSE = {span2['test_mse']:.6f}")
    print(f"  Best 3-copy (deg<=3, dim {span3['rank']}) test MSE = {span3['test_mse']:.2e}")
    print(f"  3-copy X@Y@Z circuit test MSE      = {mse_3copy:.2e}")

    out_path = RESULTS_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved all metrics to {out_path}")


if __name__ == "__main__":
    main()
