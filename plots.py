"""Generate publication-quality figures from results/metrics.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sphere import evaluate_target, sample_sphere

RESULTS_DIR = Path("results")

# Clean palette inspired by the workshop deck
NAVY = "#0F2A3F"
TEAL = "#007A78"
ORANGE = "#D95F02"
SLATE = "#5B6C7D"
GOLD = "#D99B00"
PURPLE = "#6A4C93"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def fig1_sampling_and_target():
    fig = plt.figure(figsize=(13.5, 4.4))
    rng = np.random.default_rng(7)
    n = 1500
    # Naive uniform theta
    th_bad = rng.uniform(0, np.pi, size=n)
    ph_bad = rng.uniform(0, 2 * np.pi, size=n)
    x_bad, y_bad, z_bad = np.sin(th_bad) * np.cos(ph_bad), np.sin(th_bad) * np.sin(ph_bad), np.cos(th_bad)
    # Uniform area (z first)
    th_ok, ph_ok, x_ok, y_ok, z_ok = sample_sphere(n, rng)

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.scatter(x_bad, y_bad, z_bad, s=4, alpha=0.55, color=ORANGE)
    ax1.set_title("Naive: Uniform θ (crowds poles)")
    ax1.set_box_aspect([1, 1, 1])
    ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_zticks([-1, 0, 1])

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax2.scatter(x_ok, y_ok, z_ok, s=4, alpha=0.55, color=TEAL)
    ax2.set_title("Uniform Area: z ~ Uniform[−1, 1]")
    ax2.set_box_aspect([1, 1, 1])
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([-1, 0, 1])

    # Target xz colored on the sphere
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    u = np.linspace(0, 2 * np.pi, 90)
    v = np.linspace(0, np.pi, 45)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    vals = evaluate_target("xz", xs, ys, zs)
    norm_vals = (vals + 0.5) / 1.0
    cmap = plt.cm.RdYlBu_r
    ax3.plot_surface(xs, ys, zs, facecolors=cmap(norm_vals), rstride=1, cstride=1, antialiased=False, shade=False)
    ax3.view_init(elev=15, azim=65)
    ax3.set_title("Target Harmonic: g(x, y, z) = xz")
    ax3.set_box_aspect([1, 1, 1])
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([-1, 0, 1])

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_sphere_sampling_and_target.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig2_model_comparison(metrics):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    exp = metrics["exp1_nonsymmetric"]
    fair = metrics["exp1b_fair_angles"]
    labels = {
        "A_separate_angles": ("A. Separate angles (2q, 1p)", ORANGE, "--"),
        "B_one_bloch": ("B. One Bloch copy (1q, 1p)", SLATE, "-."),
        "C_local_readout": ("C-local. 2 Bloch, Z₀ only", PURPLE, ":"),
        "C_two_bloch": ("C. Two Bloch copies (2q, 1p)", TEAL, "-"),
    }
    for key, (lbl, col, ls) in labels.items():
        mse = exp[key]["history_w0"]["train_mse"]
        steps = np.arange(len(mse))
        ax1.plot(steps, mse, label=lbl, color=col, linestyle=ls, linewidth=2.2)
    ax1.set_title("Training MSE (1-Param Models, Non-Sym 128 pts, w₀ = 0)")
    ax1.set_xlabel("Gradient updates")
    ax1.set_ylabel("Training MSE")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-10, 1.0)
    ax1.grid(True, which="major", alpha=0.8)
    ax1.legend(frameon=True, fontsize=8.4)

    short = [
        "A\n(2q, 1p)",
        "A-local\n(2q, 4p)",
        "B\n(1q, 1p)",
        "C-local\n(Z₀ only)",
        "C\n(2q, 1p)",
        "A3-local\n(3q, 6p)",
    ]
    trained_vals = [
        exp["A_separate_angles"]["history_w0"]["final_test_mse"],
        fair["xz"]["A_local_2q_4p_test_mse"],
        exp["B_one_bloch"]["history_w0"]["final_test_mse"],
        exp["C_local_readout"]["history_w0"]["final_test_mse"],
        exp["C_two_bloch"]["history_w0"]["final_test_mse"],
        fair["xz"]["A3_local_3q_6p_test_mse"],
    ]
    bar_colors = [ORANGE, GOLD, SLATE, PURPLE, TEAL, NAVY]
    x = np.arange(len(short))
    bars = ax2.bar(x, trained_vals, width=0.62, color=bar_colors, alpha=0.92)
    ax2.axhline(1.0 / 15.0, color=ORANGE, linestyle="--", linewidth=1.3, label="Predict 0 (1/15 ≈ 0.0667)")
    ax2.axhline(fair["pop_opt_2q_angle_xz"], color=GOLD, linestyle=":", linewidth=1.6, label="2q angle pop. opt. (0.0088)")
    ax2.set_title("Held-Out Test MSE on xz (1,024 Uniform Points)")
    ax2.set_xticks(x, short)
    ax2.set_ylabel("Test MSE")
    ax2.set_ylim(0, 0.50)
    ax2.grid(True, axis="y", alpha=0.8)
    for bar, val in zip(bars, trained_vals):
        txt = f"{val:.1e}" if val < 1e-3 else f"{val:.4f}"
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.009, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.legend(frameon=True, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig3_symmetry_trap(metrics):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    s2 = metrics["exp2_symmetry"]
    steps = np.arange(len(s2["sym_start_0"]["train_mse"]))
    ax1.plot(steps, s2["sym_start_0"]["train_mse"], "o-", color=TEAL, linewidth=2.2, markersize=4, label="Symmetric: w₀ = 0 → learns xz")
    ax1.plot(steps, s2["sym_start_pi2"]["train_mse"], "s-", color=ORANGE, linewidth=2.2, markersize=4, label="Symmetric: w₀ = +π/2 → frozen")
    ax1.plot(steps, s2["unsym_start_pi2"]["train_mse"], "^--", color=NAVY, linewidth=2.0, markersize=4, label="Non-symmetric: w₀ = +π/2 → shifted local min (+1.31)")
    ax1.set_title("Model C: Two Paths & Symmetry-Broken Control")
    ax1.set_xlabel("Gradient updates (η = 1.0)")
    ax1.set_ylabel("Training MSE")
    ax1.set_ylim(-0.01, 0.30)
    ax1.grid(True, alpha=0.8)
    ax1.legend(frameon=True, fontsize=8.3)

    w_grid = np.array(s2["w_grid"])
    ax2.plot(w_grid, s2["loss_sym_grid"], color=NAVY, linewidth=2.2, label="Loss L(w) — symmetric set")
    ax2.plot(w_grid, s2["grad_sym_grid"], color=ORANGE, linewidth=1.6, linestyle="--", label="Gradient dL/dw")
    ax2.axhline(0, color="#94A3B8", linewidth=0.9)
    ax2.axvline(-np.pi / 2, color=TEAL, linestyle=":", linewidth=1.4)
    ax2.axvline(np.pi / 2, color=ORANGE, linestyle=":", linewidth=1.4)
    ax2.scatter([-np.pi / 2], [0.0], color=TEAL, s=60, zorder=5)
    ax2.scatter([np.pi / 2], [s2["sym_start_pi2"]["train_mse"][0]], color=ORANGE, s=60, zorder=5)
    ax2.annotate("Global min\nw = −π/2 (xz)", xy=(-np.pi / 2, 0.0), xytext=(-2.95, 0.14), arrowprops=dict(arrowstyle="->", color=TEAL), fontsize=8.5, color=TEAL, fontweight="bold")
    ax2.annotate("Local min trap\nw = +π/2 (−xz)\ndL/dw = 0", xy=(np.pi / 2, s2["sym_start_pi2"]["train_mse"][0]), xytext=(0.45, 0.32), arrowprops=dict(arrowstyle="->", color=ORANGE), fontsize=8.5, color=ORANGE, fontweight="bold")
    ax2.set_title("Loss & Gradient Landscape (Symmetric Set)")
    ax2.set_xlabel("Trainable angle w (radians)")
    ax2.set_ylabel("Value")
    ax2.set_ylim(-0.26, 0.44)
    ax2.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["−π", "−π/2", "0", "+π/2", "+π"])
    ax2.grid(True, alpha=0.8)
    ax2.legend(frameon=True, fontsize=8.6, loc="lower left")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_symmetry_trap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig4_readout_and_ansatz(metrics):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    exp3 = metrics["exp3_readout_ansatz"]
    tnames = ["xz", "xy", "deg2_rank3", "scaled_3z2-1"]
    tlabels = ["xz\n(rank 2)", "xy\n(equator ≠ 0)", "0.5(xy+xz+yz)\n(rank 3)", "0.5(3z²−1)\n(rank 3)"]
    c_vals = [exp3[t]["C_two_bloch_oracle_test_mse"] for t in tnames]
    dl_vals = [max(exp3[t]["D_local_test_mse"], 1e-8) for t in tnames]
    de_vals = [max(exp3[t]["D_entangled_test_mse"], 1e-8) for t in tnames]
    var_vals = [exp3[t]["target_variance"] for t in tnames]

    x = np.arange(len(tnames))
    w = 0.20
    ax1.bar(x - 1.5 * w, var_vals, w, label="Predict 0 E[g²]", color="#CBD5E1")
    ax1.bar(x - 0.5 * w, c_vals, w, label="C (1p, Z₀⊗Z₁)", color=ORANGE)
    ax1.bar(x + 0.5 * w, dl_vals, w, label="D-local (4p)", color=SLATE)
    ax1.bar(x + 1.5 * w, de_vals, w, label="D-ent (8p, +CNOT)", color=TEAL)
    ax1.set_yscale("log")
    ax1.set_ylim(1e-8, 2.5)
    ax1.set_xticks(x, tlabels)
    ax1.set_ylabel("Held-Out Test MSE (log scale)")
    ax1.set_title("Final Test MSE Across Targets", pad=44)
    ax1.text(0.5, 0.03, "Bars < 1e-8: exact fit (10⁻¹³–10⁻³³)", transform=ax1.transAxes, ha="center", va="bottom", fontsize=8.0, color=NAVY, bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1"))
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.legend(frameon=True, fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)

    curve_colors = {"xz": TEAL, "xy": ORANGE, "deg2_rank3": PURPLE, "scaled_3z2-1": NAVY}
    curve_labels = {"xz": "xz", "xy": "xy", "deg2_rank3": "0.5(xy+xz+yz)", "scaled_3z2-1": "0.5(3z²−1)"}
    for t in tnames:
        col = curve_colors[t]
        lbl = curve_labels[t]
        dl_h = np.maximum(exp3[t]["D_local_train_history"], 1e-16)
        de_h = np.maximum(exp3[t]["D_entangled_train_history"], 1e-16)
        ax2.plot(np.arange(len(dl_h)), dl_h, linestyle="--", linewidth=1.6, color=col, alpha=0.8, label=f"{lbl} (D-local)")
        ax2.plot(np.arange(len(de_h)), de_h, linestyle="-", linewidth=2.0, color=col, label=f"{lbl} (D-ent)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-14, 0.5)
    ax2.set_xlabel("Adam updates")
    ax2.set_ylabel("Training MSE (log scale)")
    ax2.set_title("Learning Curves: D-local (dashed) vs. D-ent (solid)", pad=44)
    ax2.grid(True, alpha=0.7)
    ax2.legend(frameon=True, fontsize=7.4, loc="lower left", ncol=2)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig4_readout_and_ansatz.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig5_shot_noise(metrics):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    sn = metrics["exp4_shot_noise"]
    shots = np.array([r["shots"] for r in sn["eval_scaling"]])
    rmse = np.array([r["mean_rmse_vs_exact"] for r in sn["eval_scaling"]])
    theory = np.array([r["theory_rmse_vs_exact"] for r in sn["eval_scaling"]])

    ax1.loglog(shots, rmse, "o-", color=TEAL, linewidth=2.2, markersize=6, label="Empirical RMSE vs. exact")
    ax1.loglog(shots, theory, "--", color=NAVY, linewidth=1.8, label="Theory: √(E[1−f²] / S)")
    ax1.set_title("Evaluation Noise Shrinks as O(1/√S)")
    ax1.set_xlabel("Shots per evaluation (S)")
    ax1.set_ylabel("RMSE vs. exact expectation")
    ax1.grid(True, which="both", alpha=0.6)
    ax1.legend(frameon=True, fontsize=9)

    nt = sn["noisy_training"]
    n_seeds = nt["n_seeds"]
    styles = [("16", "16 shots (median + IQR)", ORANGE), ("128", "128 shots (median + IQR)", GOLD), ("1024", "1,024 shots (median + IQR)", TEAL)]
    for key, lbl, col in styles:
        med = np.array(nt[key]["median_test_mse"])
        q25 = np.array(nt[key]["q25_test_mse"])
        q75 = np.array(nt[key]["q75_test_mse"])
        steps = np.arange(len(med))
        ax2.plot(steps, med, label=lbl, color=col, linewidth=2.0)
        ax2.fill_between(steps, np.maximum(q25, 1e-7), np.maximum(q75, 1e-7), color=col, alpha=0.18)
    exact_vals = nt["exact"]["test_mse"]
    ax2.plot(np.arange(len(exact_vals)), exact_vals, label="Exact expectation", color=NAVY, linestyle="--", linewidth=2.0)
    ax2.set_title(f"Noisy Parameter-Shift Training ({n_seeds} Seeds, Median & IQR)")
    ax2.set_xlabel("Gradient updates (32-pt train subset, η = 1.0)")
    ax2.set_ylabel("Exact Test MSE (1,024 pts)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-6, 1.0)
    ax2.grid(True, alpha=0.7)
    ax2.legend(frameon=True, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig5_shot_noise.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig6_classification_and_xyz(metrics):
    fig = plt.figure(figsize=(13.2, 4.1))
    exp5 = metrics["exp5_classification"]
    names = [
        ("A_separate_angles", "A. Separate angles"),
        ("B_one_bloch", "B. 1 Bloch copy"),
        ("C_local_readout", "C-local (Z₀ only)"),
        ("C_two_bloch", "C. 2 Bloch (Z₀⊗Z₁)"),
    ]
    for idx, (key, title) in enumerate(names):
        ax = fig.add_subplot(1, 5, idx + 1)
        st = exp5[key]
        mat = np.array([[st["tn"], st["fp"]], [st["fn"], st["tp"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=550)
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                ax.text(c, r, str(val), ha="center", va="center", color="white" if val > 280 else NAVY, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["0", "1"])
        ax.set_yticks([0, 1], ["0", "1"])
        ax.set_xlabel("Predicted")
        if idx == 0:
            ax.set_ylabel("True class (xz > 0)")
        ax.set_title(f"{title}\nAcc = {100*st['accuracy']:.1f}%", fontsize=9.8)

    ax_xyz = fig.add_subplot(1, 5, 5)
    e6 = metrics["exp6_xyz_deg3"]
    labels = ["1 copy\n(deg ≤ 1)", "2 copies\n(deg ≤ 2)", "3 copies\n(X⊗Y⊗Z)"]
    vals = [
        e6["span_deg1_1copy"]["test_mse"],
        e6["span_deg2_2copy"]["test_mse"],
        max(e6["circuit_3copy_XYZ_test_mse"], 1e-16),
    ]
    ax_xyz.bar(labels, vals, color=[ORANGE, SLATE, TEAL], width=0.58)
    ax_xyz.text(2, 0.00035, "2.1e-33", ha="center", va="bottom", fontsize=7.5, color=TEAL, fontweight="bold")
    ax_xyz.axhline(e6["exact_theoretical_var_1_over_105"], color=NAVY, linestyle="--", linewidth=1.2, label="1/105")
    ax_xyz.set_title("Degree-3 Target:\nxyz Test MSE", fontsize=9.8)
    ax_xyz.set_ylabel("Test MSE")
    ax_xyz.set_ylim(0, 0.0125)
    ax_xyz.tick_params(axis="x", labelsize=8)
    ax_xyz.grid(True, axis="y", alpha=0.7)
    ax_xyz.legend(fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig6_classification_and_xyz.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    fig1_sampling_and_target()
    fig2_model_comparison(metrics)
    fig3_symmetry_trap(metrics)
    fig4_readout_and_ansatz(metrics)
    fig5_shot_noise(metrics)
    fig6_classification_and_xyz(metrics)
    print("Generated 6 figures in results/")


if __name__ == "__main__":
    main()
