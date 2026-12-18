import gc
import json
import pickle
import platform
import threading
import time
import tracemalloc
import warnings

import numpy as np
import openml
import pandas as pd
import psutil
import sklearn
from codecarbon import OfflineEmissionsTracker
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ================== AYARLAR ==================
QUICK_TEST = False         # Ortam doğrulandığı için doğrudan tam deney
DATASET_ID = 1590          # OpenML: adult (Census Income)
MAX_SAMPLES = 20000        # Tam deney için örnek sınırı
N_SEEDS = 5
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
CPU_TDP_WATTS = 55.0       # İşlemci TDP tahmini (Watt)
OUTPUT_CSV = "results.csv"

if QUICK_TEST:
    MAX_SAMPLES = 2000
    N_SEEDS = 1
    FRACTIONS = [0.25, 1.0]
    OUTPUT_CSV = "results_test.csv"


class PeakMemoryMonitor:
    """İşlem sırasında gerçek proses peak RSS değerini arka planda örnekler."""
    def __init__(self, interval=0.005):
        self.proc = psutil.Process()
        self.interval = interval
        self.running = False
        self.peak_rss = 0
        self.thread = None

    def _poll(self):
        while self.running:
            rss = self.proc.memory_info().rss
            if rss > self.peak_rss:
                self.peak_rss = rss
            time.sleep(self.interval)

    def start(self):
        self.peak_rss = self.proc.memory_info().rss
        self.running = True
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join()
        rss = self.proc.memory_info().rss
        if rss > self.peak_rss:
            self.peak_rss = rss
        return self.peak_rss


def save_system_info(dataset_meta):
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "processor": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "gpu_used": False,
        "gpu_note": "Tum deneyler adil karsilastirma icin yalnizca CPU uzerinde yurutulmustur.",
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "cpu_tdp_watts_assumed": CPU_TDP_WATTS,
        "dataset": dataset_meta,
    }
    with open("system_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print("Sistem ve veri seti bilgileri system_info.json dosyasına kaydedildi.")


def get_model_complexity(name, model, n_train):
    size_kb = len(pickle.dumps(model)) / 1024.0
    if name == "LogReg":
        units = int(model.coef_.size + model.intercept_.size)
        unit_type = "parameters (weights+bias)"
    elif name == "KNN":
        units = int(n_train)
        unit_type = "stored_training_instances"
    elif name == "SVM":
        units = int(model.support_vectors_.shape[0])
        unit_type = "support_vectors"
    elif name == "DT":
        units = int(model.tree_.node_count)
        unit_type = "tree_nodes"
    elif name == "RF":
        units = int(sum(est.tree_.node_count for est in model.estimators_))
        unit_type = "total_forest_nodes"
    else:
        units = 0
        unit_type = "unknown"
    return size_kb, units, unit_type


def measure(fn):
    gc.collect()
    proc = psutil.Process()
    n_logical = psutil.cpu_count(logical=True) or 1
    base_rss = proc.memory_info().rss

    monitor = PeakMemoryMonitor(interval=0.005)
    tracker = OfflineEmissionsTracker(
        country_iso_code="TUR",
        save_to_file=False,
        log_level="error",
        measure_power_secs=1,
        tracking_mode="process",
    )

    tracemalloc.start()
    cpu_before = proc.cpu_times()
    monitor.start()

    tracker_ok = True
    try:
        tracker.start()
    except Exception:
        tracker_ok = False

    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0

    energy_cc_j = np.nan
    co2_cc_g = np.nan
    if tracker_ok:
        try:
            emissions_kg = tracker.stop()
            if tracker.final_emissions_data is not None:
                energy_cc_j = tracker.final_emissions_data.energy_consumed * 3.6e6
                co2_cc_g = tracker.final_emissions_data.emissions * 1000.0
            elif emissions_kg is not None:
                co2_cc_g = float(emissions_kg) * 1000.0
        except Exception:
            energy_cc_j = np.nan
            co2_cc_g = np.nan

    peak_rss = monitor.stop()
    cpu_after = proc.cpu_times()
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    delta_rss_mb = max(0.0, (peak_rss - base_rss) / (1024 ** 2))
    peak_rss_mb = peak_rss / (1024 ** 2)
    peak_py_mb = peak_py_bytes / (1024 ** 2)

    cpu_time = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
    raw_cpu_util = min(1.0, (cpu_time / elapsed) / n_logical) if elapsed > 0 else 0.0
    p_avg_w = CPU_TDP_WATTS * max(raw_cpu_util, 1.0 / n_logical)
    energy_est_j = p_avg_w * elapsed

    return {
        "out": out,
        "time_s": elapsed,
        "cpu_time_s": cpu_time,
        "cpu_util_pct": raw_cpu_util * 100.0,
        "p_avg_w": p_avg_w,
        "delta_rss_mb": delta_rss_mb,
        "peak_rss_mb": peak_rss_mb,
        "peak_py_mb": peak_py_mb,
        "energy_cc_j": energy_cc_j,
        "co2_cc_g": co2_cc_g,
        "energy_est_j": energy_est_j,
    }


def load_dataset():
    print(f"OpenML veri seti (ID={DATASET_ID}) yükleniyor...")
    ds = openml.datasets.get_dataset(DATASET_ID)
    X_df, y_ser, _, _ = ds.get_data(target=ds.default_target_attribute)

    raw_rows, raw_features = X_df.shape
    X_enc = pd.get_dummies(X_df, drop_first=False).astype(np.float64).fillna(0.0)
    encoded_features = X_enc.shape[1]
    X = X_enc.to_numpy()
    y, uniques = pd.factorize(y_ser)

    if MAX_SAMPLES is not None and len(y) > MAX_SAMPLES:
        X, _, y, _ = train_test_split(
            X, y, train_size=MAX_SAMPLES, random_state=42, stratify=y
        )

    vals, cnts = np.unique(y, return_counts=True)
    meta = {
        "name": ds.name,
        "openml_id": DATASET_ID,
        "target_attribute": ds.default_target_attribute,
        "raw_samples": int(raw_rows),
        "samples_used": int(len(y)),
        "raw_features": int(raw_features),
        "encoded_features": int(encoded_features),
        "n_classes": int(len(vals)),
        "class_labels": [str(u) for u in uniques],
        "class_distribution": {str(uniques[int(v)]): int(c) for v, c in zip(vals, cnts)},
    }
    print(f"Veri hazır: X={X.shape}, sınıflar={meta['class_distribution']}")
    return X, y, meta


def get_models(seed):
    return {
        "LogReg": LogisticRegression(max_iter=1000, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
        "SVM": SVC(kernel="rbf", random_state=seed),
        "DT": DecisionTreeClassifier(random_state=seed),
        "RF": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
    }


def compute_roc_auc(model, Xte, yte):
    if len(np.unique(yte)) != 2:
        return np.nan
    try:
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(Xte)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(Xte)
        else:
            return np.nan
        return float(roc_auc_score(yte, scores))
    except Exception:
        return np.nan


def main():
    X, y, meta = load_dataset()
    save_system_info(meta)
    avg_mode = "binary" if len(np.unique(y)) == 2 else "weighted"

    results = []
    total_runs = N_SEEDS * len(FRACTIONS) * 5
    done = 0

    for seed in range(N_SEEDS):
        Xtr_full, Xte_raw, ytr_full, yte = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )

        for frac in FRACTIONS:
            if frac < 1.0:
                Xtr_raw, _, ytr_sub, _ = train_test_split(
                    Xtr_full, ytr_full, train_size=frac, random_state=seed, stratify=ytr_full
                )
            else:
                Xtr_raw, ytr_sub = Xtr_full, ytr_full

            scaler = StandardScaler()
            Xtr = scaler.fit_transform(Xtr_raw)
            Xte = scaler.transform(Xte_raw)
            n_train = len(ytr_sub)

            for name, model in get_models(seed).items():
                fit_m = measure(lambda: model.fit(Xtr, ytr_sub))
                pred_m = measure(lambda: model.predict(Xte))
                preds = pred_m["out"]

                size_kb, units, unit_type = get_model_complexity(name, model, n_train)
                auc = compute_roc_auc(model, Xte, yte)

                row = {
                    "seed": seed,
                    "frac": frac,
                    "n_train": n_train,
                    "n_test": len(yte),
                    "model": name,
                    "t_fit_s": fit_m["time_s"],
                    "t_pred_s": pred_m["time_s"],
                    "cpu_util_fit_pct": fit_m["cpu_util_pct"],
                    "cpu_util_pred_pct": pred_m["cpu_util_pct"],
                    "ram_fit_delta_mb": fit_m["delta_rss_mb"],
                    "ram_pred_delta_mb": pred_m["delta_rss_mb"],
                    "ram_fit_peak_mb": fit_m["peak_rss_mb"],
                    "ram_pred_peak_mb": pred_m["peak_rss_mb"],
                    "ram_fit_py_mb": fit_m["peak_py_mb"],
                    "ram_pred_py_mb": pred_m["peak_py_mb"],
                    "e_fit_cc_j": fit_m["energy_cc_j"],
                    "e_pred_cc_j": pred_m["energy_cc_j"],
                    "co2_fit_cc_g": fit_m["co2_cc_g"],
                    "co2_pred_cc_g": pred_m["co2_cc_g"],
                    "e_fit_est_j": fit_m["energy_est_j"],
                    "e_pred_est_j": pred_m["energy_est_j"],
                    "model_size_kb": size_kb,
                    "model_units": units,
                    "model_unit_type": unit_type,
                    "accuracy": accuracy_score(yte, preds),
                    "f1": f1_score(yte, preds, average=avg_mode, zero_division=0),
                    "precision": precision_score(yte, preds, average=avg_mode, zero_division=0),
                    "recall": recall_score(yte, preds, average=avg_mode, zero_division=0),
                    "roc_auc": auc,
                }
                results.append(row)
                done += 1
                print(
                    f"[{done}/{total_runs}] seed={seed} frac={frac:.2f} (n={n_train}) "
                    f"{name:6s} | fit={row['t_fit_s']:.3f}s pred={row['t_pred_s']:.3f}s "
                    f"| F1={row['f1']:.4f} AUC={row['roc_auc']:.4f} | Size={size_kb:.1f}KB"
                )

        pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
        print(f"--- Seed {seed} tamamlandı, {OUTPUT_CSV} güncellendi ---")

    print(f"Tüm deneyler tamamlandı: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()