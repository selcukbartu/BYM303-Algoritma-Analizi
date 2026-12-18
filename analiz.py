import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ================== AYARLAR ==================
INPUT_CSV = "results.csv"
OUT_DIR = "figures"

THEORY_MAP = {
    "LogReg": "O(n·d)",
    "KNN": "Fit O(1) / Pred O(n·d)",
    "SVM": "O(n²·d) – O(n³)",
    "DT": "O(n·d·log n)",
    "RF": "O(T·n·d·log n)",
}

MARKERS = {"LogReg": "o", "KNN": "s", "SVM": "^", "DT": "D", "RF": "v"}
COLORS = {
    "LogReg": "#1f77b4",
    "KNN": "#ff7f0e",
    "SVM": "#d62728",
    "DT": "#2ca02c",
    "RF": "#9467bd",
}


def fit_scaling_exponent(x_vals, y_vals):
    """Log-log düzleminde T(n) = c * n^alpha modelinin üssünü ve R^2 değerini hesaplar."""
    mask = (x_vals > 0) & (y_vals > 0)
    if mask.sum() < 2:
        return np.nan, np.nan
    lx = np.log(x_vals[mask])
    ly = np.log(y_vals[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    y_pred = slope * lx + intercept
    ss_res = np.sum((ly - y_pred) ** 2)
    ss_tot = np.sum((ly - np.mean(ly)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(r2)


def draw_curve(
    ax,
    agg_df,
    col,
    ylabel,
    title,
    logy=False,
    legend_loc="best",
    legend_ncol=None,
    legend_bbox=None,
):
    """Belirtilen metrik için veri büyüklüğüne göre ortalama ± std ölçeklenme eğrisi çizer."""
    for model, grp in agg_df.groupby("model"):
        grp = grp.sort_values("n_train")
        x = grp["n_train"].values
        y = grp[(col, "mean")].values
        yerr = grp[(col, "std")].fillna(0).values

        # Log eksende (mean - std <= 0) olunca alt hata çubuğunun dibe vurmasını engelle
        if logy:
            lower_err = np.where(y - yerr <= 0, y * 0.75, yerr)
            plot_yerr = [lower_err, yerr]
        else:
            plot_yerr = yerr

        ax.errorbar(
            x,
            y,
            yerr=plot_yerr,
            marker=MARKERS.get(model, "o"),
            color=COLORS.get(model, None),
            capsize=3,
            linewidth=1.8,
            label=model,
        )
    if logy:
        ax.set_yscale("log")
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max * 2.2)
    ax.set_xlabel("Training Set Size (n)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend_ncol is None:
        legend_ncol = 2 if legend_loc == "upper left" else 1
    legend_kwargs = {"frameon": True, "fontsize": 8, "loc": legend_loc, "ncol": legend_ncol}
    if legend_bbox is not None:
        legend_kwargs["bbox_to_anchor"] = legend_bbox
    ax.legend(**legend_kwargs)


def main():
    """CSV verisini okur, özet/ölçeklenme tablolarını ve 6 grafiği üretir."""
    os.makedirs(OUT_DIR, exist_ok=True)

    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"Hata: '{INPUT_CSV}' dosyası bulunamadı. Önce run_experiments.py çalıştırın.")
        sys.exit(1)
    except Exception as exc:
        print(f"Hata: '{INPUT_CSV}' okunurken beklenmeyen sorun oluştu: {exc}")
        sys.exit(1)

    # CodeCarbon gürültüsüz değer ürettiyse onu, yoksa analitik P_avg * T enerji sütununu seç
    use_cc_fit = df["e_fit_cc_j"].notna().all() and (df["e_fit_cc_j"] > 0).mean() > 0.8
    use_cc_pred = df["e_pred_cc_j"].notna().all() and (df["e_pred_cc_j"] > 0).mean() > 0.8
    e_fit_col = "e_fit_cc_j" if use_cc_fit else "e_fit_est_j"
    e_pred_col = "e_pred_cc_j" if use_cc_pred else "e_pred_est_j"
    e_source = "CodeCarbon" if (use_cc_fit and use_cc_pred) else "P_avg × T"

    candidate_metrics = [
        "t_fit_s", "t_pred_s",
        "ram_fit_delta_mb", "ram_pred_delta_mb",
        "ram_fit_peak_mb", "ram_pred_peak_mb",
        "e_fit_est_j", "e_pred_est_j",
        "e_fit_cc_j", "e_pred_cc_j",
        "cpu_util_fit_pct", "cpu_util_pred_pct",
        "model_size_kb", "model_units",
        "accuracy", "precision", "recall", "f1", "roc_auc",
    ]
    metrics = [m for m in candidate_metrics if m in df.columns]

    agg = df.groupby(["model", "frac", "n_train"])[metrics].agg(["mean", "std"]).reset_index()

    # 1. Tam Veri (%100) Özet Tablosu (mean ± std)
    full_df = df[df["frac"] == df["frac"].max()].copy()
    full_df["e_total_j"] = full_df[e_fit_col] + full_df[e_pred_col]
    full_df["t_total_s"] = full_df["t_fit_s"] + full_df["t_pred_s"]

    summary_rows = []
    for model, grp in full_df.groupby("model"):
        row = {"Model": model}
        for m in metrics:
            row[m] = f"{grp[m].mean():.4f} ± {grp[m].std():.4f}"
        summary_rows.append(row)

    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv("summary_full_frac.csv", index=False)

    # 2. Ampirik Big-O Eğim Analizi: T(n) = c * n^alpha
    scaling_rows = []
    for model, grp in agg.groupby("model"):
        grp = grp.sort_values("n_train")
        x = grp["n_train"].values.astype(float)

        a_fit, r2_fit = fit_scaling_exponent(x, grp[("t_fit_s", "mean")].values.astype(float))
        a_pred, r2_pred = fit_scaling_exponent(x, grp[("t_pred_s", "mean")].values.astype(float))
        a_efit, _ = fit_scaling_exponent(x, grp[(e_fit_col, "mean")].values.astype(float))

        scaling_rows.append({
            "Model": model,
            "Theoretical": THEORY_MAP.get(model, "-"),
            "alpha_fit_time": round(a_fit, 3),
            "R2_fit_time": round(r2_fit, 3),
            "alpha_pred_time": round(a_pred, 3),
            "R2_pred_time": round(r2_pred, 3),
            "alpha_fit_energy": round(a_efit, 3),
        })

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_df.to_csv("empirical_scaling.csv", index=False)

    print(f"\n=== Tam Veri (%100) Özet Tablosu (Enerji kaynağı: {e_source}) ===")
    print(summary_table.to_string(index=False))
    print("\n=== Ampirik Ölçeklenme Üsleri (T(n) ∝ n^α) ===")
    print(scaling_df.to_string(index=False))

    # Genel Matplotlib stili
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 300,
    })

    # Fig 1: Time Scaling (Training & Inference)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    draw_curve(axes[0], agg, "t_fit_s", "Training Time (s)", "(a) Training Time Scaling", logy=True, legend_loc="upper left")
    draw_curve(axes[1], agg, "t_pred_s", "Inference Time (s)", "(b) Inference Time Scaling", logy=True, legend_loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_time_scaling.png"), dpi=300)
    plt.close()

    # Fig 2: Space/Memory Scaling (Training & Inference Peak RAM Delta)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    draw_curve(axes[0], agg, "ram_fit_delta_mb", "Peak RAM Delta (MB)", "(a) Training Memory Overhead", logy=False, legend_loc="upper left")
    draw_curve(
        axes[1],
        agg,
        "ram_pred_delta_mb",
        "Peak RAM Delta (MB)",
        "(b) Inference Memory Overhead",
        logy=False,
        legend_loc="center right",
        legend_ncol=2,
        legend_bbox=(0.98, 0.41),
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_memory_scaling.png"), dpi=300)
    plt.close()

    # Fig 3: Energy Scaling (Training & Inference)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    draw_curve(axes[0], agg, e_fit_col, f"Training Energy (J, {e_source})", "(a) Training Energy Scaling", logy=True, legend_loc="upper left")
    draw_curve(axes[1], agg, e_pred_col, f"Inference Energy (J, {e_source})", "(b) Inference Energy Scaling", logy=True, legend_loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_energy_scaling.png"), dpi=300)
    plt.close()

    # Fig 4: Performance Scaling (F1 & Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    draw_curve(axes[0], agg, "f1", "F1-Score", "(a) F1-Score vs. Training Size", logy=False, legend_loc="lower right")
    draw_curve(
        axes[1],
        agg,
        "accuracy",
        "Accuracy",
        "(b) Accuracy vs. Training Size",
        logy=False,
        legend_loc="center right",
        legend_ncol=2,
        legend_bbox=(0.98, 0.57),
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_performance_scaling.png"), dpi=300)
    plt.close()

    # Fig 5: 4D Trade-off (F1 vs Total Energy; Bubble Size = Model Size; Label = Total Time)
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    size_col = "model_size_kb" if "model_size_kb" in full_df.columns else "ram_fit_delta_mb"
    size_label = "Model Size (KB)" if size_col == "model_size_kb" else "Peak RAM Delta (MB)"
    unit_suffix = "KB" if size_col == "model_size_kb" else "MB"

    t_agg = full_df.groupby("model").agg(
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        e_mean=("e_total_j", "mean"),
        e_std=("e_total_j", "std"),
        t_mean=("t_total_s", "mean"),
        s_mean=(size_col, "mean"),
    ).reset_index()

    s_vals = t_agg["s_mean"].values
    s_norm = (s_vals - s_vals.min()) / (s_vals.max() - s_vals.min() + 1e-9)
    bubble_sizes = 120 + s_norm * 850

    # Balon boyutuna göre metin etiket konumlarını çakışmayacak şekilde ayarla
    label_offsets = {
        "RF": (20, 10),
        "SVM": (-34, 12),
        "LogReg": (10, 8),
        "DT": (10, 6),
        "KNN": (12, 10),
    }

    for i, r in t_agg.iterrows():
        m = r["model"]
        ax.scatter(
            r["e_mean"],
            r["f1_mean"],
            s=bubble_sizes[i],
            alpha=0.65,
            color=COLORS.get(m, None),
            edgecolors="black",
            linewidth=1.0,
            label=f"{m} (T={r['t_mean']:.2f}s, {r['s_mean']:.0f} {unit_suffix})",
        )
        ax.errorbar(
            r["e_mean"],
            r["f1_mean"],
            xerr=r["e_std"],
            yerr=r["f1_std"],
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=2.5,
        )
        dx, dy = label_offsets.get(m, (10, 6))
        ax.annotate(
            m,
            (r["e_mean"], r["f1_mean"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xscale("log")
    # Sağ ve üst kenarlarda etiketlerin sıkışmaması için hafif pay bırak
    x_min, x_max = ax.get_xlim()
    ax.set_xlim(x_min * 0.85, x_max * 1.25)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + 0.006)

    ax.set_xlabel(f"Total Energy: Training + Inference (J, {e_source}, log scale)")
    ax.set_ylabel("F1-Score")
    ax.set_title(f"4D Trade-off: Performance vs. Energy, Time & {size_label}")

    leg = ax.legend(
        frameon=True,
        fontsize=8,
        loc="lower right",
        title="Bubble Size ∝ Model Size",
        title_fontsize=8,
        labelspacing=0.6,
    )
    # Açıklama kutusundaki tüm daireleri sabit ve çakışmayan boyuta indirge
    handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
    for handle in handles:
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([55.0])

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_tradeoff_4d.png"), dpi=300)
    plt.close()

    # Fig 6: Log-Log Empirical Complexity Fit (Training Time)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for model, grp in agg.groupby("model"):
        grp = grp.sort_values("n_train")
        x = grp["n_train"].values.astype(float)
        y = grp[("t_fit_s", "mean")].values.astype(float)
        mask = (x > 0) & (y > 0)
        alpha = scaling_df.loc[scaling_df["Model"] == model, "alpha_fit_time"].values[0]
        ax.loglog(
            x[mask],
            y[mask],
            marker=MARKERS.get(model, "o"),
            color=COLORS.get(model, None),
            linewidth=1.8,
            label=f"{model} (α = {alpha:.2f})",
        )
    ax.set_xlabel("Training Set Size n (log scale)")
    ax.set_ylabel("Training Time T(n) [s] (log scale)")
    ax.set_title(r"Empirical Scaling Exponent Fit: $T(n) \propto n^{\alpha}$")
    # Üstte hafif pay bırakarak açıklama kutusunun RF çizgisine değmesini önle
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max * 2.5)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left", ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig6_empirical_big_o.png"), dpi=300)
    plt.close()

    print(f"\n6 adet grafik '{OUT_DIR}/' klasörüne başarıyla kaydedildi.")


if __name__ == "__main__":
    main()