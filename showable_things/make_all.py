"""Builds every dataset, figure and model in this folder.

ALL DATA IS SIMULATED. It is not a measurement from any real gearbox.
Run:  py -3.14 make_all.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parent
DIRS = {k: ROOT / v for k, v in {
    "obj": "01_objects", "data": "02_data", "sig": "03_signal_plots",
    "eda": "04_data_plots", "res": "05_model_results", "model": "06_model"}.items()}
for d in DIRS.values():
    d.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

# Gearbox and sampling set-up
FS, N = 10_000, 10_000          # sample rate (Hz), samples per record
RPM, Z_PINION, Z_GEAR = 1500, 20, 60
FR = RPM / 60                   # input shaft frequency: 25 Hz
GMF = FR * Z_PINION             # gear mesh frequency: 500 Hz
BPFO = 3.58 * FR                # bearing outer-race defect frequency

CLASSES = ["Healthy", "Tooth wear", "Tooth crack", "Bearing fault", "Misalignment"]
COLOR = dict(zip(CLASSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
INK, MUTED, GRID = "#0b0b0b", "#6b6a65", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#2a78d6", "#0d366b"])
DIVERGE = LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#e34948"])

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "text.color": INK, "legend.frameon": False,
})


def save(fig, folder, name):
    fig.text(0.995, 0.003, "SIMULATED DATA", ha="right", va="bottom",
             fontsize=8, color=MUTED)
    fig.savefig(DIRS[folder] / f"{name}.png", dpi=180, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- simulation
def vibration(label, sev):
    """One second of casing acceleration (g) for a fault class, severity 0..1."""
    t = np.arange(N) / FS
    ph = rng.uniform(0, 2 * np.pi, 6)
    load = rng.uniform(0.8, 1.2)
    x = load * (0.50 * np.sin(2 * np.pi * GMF * t + ph[0])
                + 0.18 * np.sin(2 * np.pi * 2 * GMF * t + ph[1])
                + 0.08 * np.sin(2 * np.pi * FR * t + ph[2]))
    x += rng.normal(0, rng.uniform(0.15, 0.28), N)

    if label == "Tooth wear":
        x += sev * (0.35 * np.sin(2 * np.pi * GMF * t + ph[0])
                    + 0.40 * np.sin(2 * np.pi * 2 * GMF * t + ph[1])
                    + 0.22 * np.sin(2 * np.pi * 3 * GMF * t + ph[3]))
    elif label == "Tooth crack":
        phase = (t * FR + ph[4] / (2 * np.pi)) % 1.0       # once per revolution
        dt = phase / FR
        x += (0.4 + 2.6 * sev) * np.exp(-dt * 900) * np.sin(2 * np.pi * 2200 * dt)
        x += sev * 0.20 * np.cos(2 * np.pi * FR * t) * np.sin(2 * np.pi * GMF * t)
    elif label == "Bearing fault":
        dt = ((t * BPFO + ph[4] / (2 * np.pi)) % 1.0) / BPFO
        x += (0.3 + 1.5 * sev) * np.exp(-dt * 1200) * np.sin(2 * np.pi * 3200 * dt)
    elif label == "Misalignment":
        x += sev * (0.30 * np.sin(2 * np.pi * FR * t + ph[2])
                    + 0.45 * np.sin(2 * np.pi * 2 * FR * t + ph[3])
                    + 0.20 * np.sin(2 * np.pi * 3 * FR * t + ph[5]))
    return x


def spectrum(x):
    return np.fft.rfftfreq(len(x), 1 / FS), np.abs(np.fft.rfft(x)) * 2 / len(x)


def envelope_spectrum(x, lo=1800, hi=4500):
    """Band-pass around the resonances, then take the spectrum of the envelope."""
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / FS)
    X[~((f >= lo) & (f <= hi))] = 0          # positive frequencies only
    env = np.abs(np.fft.ifft(2 * X))
    return spectrum(env - env.mean())


def features(x):
    f, a = spectrum(x)
    fe, ae = envelope_spectrum(x)
    band = lambda fr, am, c, w=2: am[(fr >= c - w) & (fr <= c + w)].max()
    rms = np.sqrt(np.mean(x ** 2))
    z = (x - x.mean()) / x.std()
    return {
        "rms_g": rms,
        "peak_g": np.abs(x).max(),
        "crest_factor": np.abs(x).max() / rms,
        "kurtosis": np.mean(z ** 4),
        "amp_1x_g": band(f, a, FR),
        "amp_2x_g": band(f, a, 2 * FR),
        "amp_gmf_g": band(f, a, GMF),
        "amp_2gmf_g": band(f, a, 2 * GMF),
        "sideband_g": band(f, a, GMF - FR) + band(f, a, GMF + FR),
        "env_bpfo_g": band(fe, ae, BPFO),
    }


def sensors(label, sev):
    temp = rng.normal(62, 3.5)
    debris = max(0, rng.normal(18, 6))
    if label == "Tooth wear":
        temp += 9 * sev
        debris += 55 * sev
    elif label == "Tooth crack":
        debris += 20 * sev
    elif label == "Bearing fault":
        temp += 12 * sev
        debris += 28 * sev
    elif label == "Misalignment":
        temp += 6 * sev
    return {"oil_temp_c": temp, "oil_debris_ppm": debris,
            "speed_rpm": rng.normal(RPM, 12)}


def make_dataset(per_class=400):
    rows = []
    for label in CLASSES:
        for _ in range(per_class):
            sev = 0.0 if label == "Healthy" else rng.uniform(0.05, 1.0)
            rows.append({**sensors(label, sev), **features(vibration(label, sev)),
                         "severity": sev, "condition": label})
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


# ------------------------------------------------------------------- objects
def gear(ax, cx, cy, r, teeth, color):
    th = np.linspace(0, 2 * np.pi, teeth * 4, endpoint=False)
    rad = np.tile([r - .16, r + .16, r + .16, r - .16], teeth)
    ax.add_patch(Polygon(np.c_[cx + rad * np.cos(th), cy + rad * np.sin(th)],
                         fc=color, ec=INK, lw=1, zorder=3))
    ax.add_patch(Circle((cx, cy), r * .22, fc="white", ec=INK, zorder=4))


def fig_gearbox():
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.add_patch(FancyBboxPatch((0, 0), 10, 6.4, boxstyle="round,pad=0.25",
                                fc="#f6f5f2", ec=MUTED, lw=2))
    gear(ax, 2.6, 3.2, 1.0, Z_PINION, "#a9c8ee")
    gear(ax, 6.6, 3.2, 3.0, Z_GEAR, "#cfdff4")
    for x, y in [(2.6, 0.35), (2.6, 6.05), (6.6, -0.05), (6.6, 6.45)]:
        ax.add_patch(Rectangle((x - .45, y - .22), .9, .44, fc=MUTED, zorder=5))
    notes = [
        ("Pinion, 20 teeth\ninput 1500 rpm", (2.6, 3.9), (-3.4, 5.4)),
        ("Gear, 60 teeth\noutput 500 rpm", (7.8, 3.8), (11.2, 5.4)),
        ("Accelerometer\n(vibration, 10 kHz)", (2.6, 6.2), (-3.4, 6.8)),
        ("Bearing", (6.6, 6.45), (11.2, 6.8)),
        ("Oil temperature\nsensor", (1.0, 0.5), (-3.4, 0.9)),
        ("Oil debris sensor", (8.8, 0.3), (11.2, 0.9)),
        ("Gear mesh\n500 Hz", (3.65, 3.2), (-3.4, 3.1)),
    ]
    for text, xy, xytext in notes:
        ax.annotate(text, xy, xytext, ha="center", va="center", fontsize=10,
                    zorder=8, arrowprops=dict(arrowstyle="-", color=INK, lw=.9),
                    bbox=dict(boxstyle="round", fc="white", ec=GRID))
    for x, y in [(2.6, 6.2), (1.0, 0.5), (8.8, 0.3)]:
        ax.add_patch(Circle((x, y), .17, fc="#eb6834", ec=INK, zorder=7))
    ax.set(xlim=(-5, 12.8), ylim=(-.8, 7.8), aspect="equal")
    ax.axis("off")
    ax.set_title("Single-stage gearbox and sensor locations (illustrative)")
    save(fig, "obj", "gearbox_schematic_with_sensors")


def fig_pipeline():
    steps = ["Sensors\nvibration, temp,\ndebris", "Feature\nextraction\nRMS, FFT, envelope",
             "ML model\nfault classifier", "Diagnosis\ncondition +\nprobability",
             "Maintenance\naction"]
    fig, ax = plt.subplots(figsize=(13, 2.6))
    for i, s in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i * 2.6, 0), 1.9, 1.2, boxstyle="round,pad=0.08",
                                    fc="#e8f1fc", ec="#2a78d6", lw=1.5))
        ax.text(i * 2.6 + .95, .6, s, ha="center", va="center", fontsize=10)
        if i < len(steps) - 1:
            ax.annotate("", (i * 2.6 + 2.5, .6), (i * 2.6 + 2.05, .6),
                        arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    ax.set(xlim=(-.2, 12.6), ylim=(-.2, 1.5))
    ax.axis("off")
    ax.set_title("Predictive maintenance pipeline")
    save(fig, "obj", "predictive_maintenance_pipeline")


# ------------------------------------------------------------------- signals
def fig_signals():
    sig = {c: vibration(c, 0.0 if c == "Healthy" else 0.85) for c in CLASSES}
    t_ms = np.arange(N) / FS * 1000
    pd.DataFrame({"time_s": np.arange(N) / FS, **sig}).to_csv(
        DIRS["data"] / "raw_vibration_examples.csv", index=False, float_format="%.5f")

    def stack(name, title, xlabel, ylabel, fn, xlim, marks=None):
        fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True, sharey=True)
        for ax, c in zip(axes, CLASSES):
            xv, yv = fn(sig[c])
            ax.plot(xv, yv, color=COLOR[c], lw=.9)
            ax.set_title(c, loc="left", fontsize=11)
            ax.set_ylabel(ylabel)
            for pos, lab in (marks or []):
                ax.axvline(pos, color=MUTED, ls=":", lw=1)
                if ax is axes[0]:
                    ax.text(pos, 1.02, lab, transform=ax.get_xaxis_transform(),
                            ha="center", fontsize=8, color=MUTED)
        axes[-1].set_xlabel(xlabel)
        axes[-1].set_xlim(*xlim)
        fig.suptitle(title, fontweight="bold")
        fig.tight_layout()
        save(fig, "sig", name)

    stack("vibration_waveforms_by_condition", "Vibration in the time domain",
          "Time (ms)", "g", lambda x: (t_ms, x), (0, 200))
    stack("frequency_spectrum_by_condition", "Frequency spectrum (FFT)",
          "Frequency (Hz)", "g", spectrum, (0, 1700),
          [(GMF, "GMF"), (2 * GMF, "2×GMF"), (3 * GMF, "3×GMF")])
    stack("envelope_spectrum_by_condition", "Envelope spectrum (1.8–4.5 kHz band)",
          "Frequency (Hz)", "g", envelope_spectrum, (0, 300),
          [(FR, "shaft"), (BPFO, "BPFO")])


def fig_run_to_failure():
    hours = np.arange(0, 1001, 5)
    sev = np.clip((hours - 350) / 650, 0, 1) ** 1.8
    rows = []
    for h, s in zip(hours, sev):
        rows.append({"hours": h, **sensors("Tooth wear", s),
                     **features(vibration("Tooth wear", s)), "severity": s})
    d = pd.DataFrame(rows)
    d.to_csv(DIRS["data"] / "run_to_failure_trend.csv", index=False,
             float_format="%.4f")
    base = d[d.hours <= 300]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, (col, name) in zip(axes, [("rms_g", "Vibration RMS (g)"),
                                      ("oil_temp_c", "Oil temperature (°C)"),
                                      ("oil_debris_ppm", "Oil debris (ppm)")]):
        limit = base[col].mean() + 3 * base[col].std()
        ax.plot(d.hours, d[col], color="#2a78d6", lw=1.5)
        ax.axhline(limit, color="#d03b3b", ls="--", lw=1.2)
        ax.text(0, limit, "alarm limit (healthy mean + 3σ)", va="bottom", fontsize=8)
        ax.set_title(name, loc="left", fontsize=11)
    axes[-1].set_xlabel("Operating hours")
    fig.suptitle("Run-to-failure trend: progressive tooth wear", fontweight="bold")
    fig.tight_layout()
    save(fig, "sig", "run_to_failure_degradation_trend")


# --------------------------------------------------------------- data plots
def fig_data(df, cols):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n = df.condition.value_counts().reindex(CLASSES)
    bars = ax.bar(CLASSES, n, color=[COLOR[c] for c in CLASSES], width=.6)
    ax.bar_label(bars, padding=3)
    ax.set_title("Records per condition")
    ax.grid(axis="x", visible=False)
    save(fig, "eda", "class_distribution")

    def grid(name, title, draw):
        fig, axes = plt.subplots(4, 3, figsize=(14, 13))
        for ax, col in zip(axes.flat, cols):
            draw(ax, col)
            ax.set_title(col, fontsize=11)
        for ax in axes.flat[len(cols):]:
            ax.axis("off")
        fig.suptitle(title, fontweight="bold", y=.995)
        fig.tight_layout()
        save(fig, "eda", name)

    def box(ax, col):
        bp = ax.boxplot([df.loc[df.condition == c, col] for c in CLASSES],
                        patch_artist=True, flierprops=dict(ms=2),
                        medianprops=dict(color=INK))
        for patch, c in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(COLOR[c])
        ax.set_xticklabels([c.replace(" ", "\n") for c in CLASSES], fontsize=8)

    def hist(ax, col):
        ax.hist(df[col], bins=40, color="#2a78d6", ec="white", lw=.4)

    grid("feature_boxplots_by_condition", "Features by condition", box)
    grid("feature_histograms", "Feature distributions", hist)

    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap=DIVERGE, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    ax.set_title("Feature correlation")
    fig.colorbar(im, shrink=.8)
    save(fig, "eda", "correlation_heatmap")

    pca = PCA(2)
    p = pca.fit_transform(StandardScaler().fit_transform(df[cols]))
    fig, ax = plt.subplots(figsize=(9, 7))
    for c, m in zip(CLASSES, ["o", "s", "^", "D", "v"]):
        k = (df.condition == c).to_numpy()
        ax.scatter(p[k, 0], p[k, 1], s=14, alpha=.65, color=COLOR[c], marker=m, label=c)
    ev = pca.explained_variance_ratio_ * 100
    ax.set(xlabel=f"PC1 ({ev[0]:.0f}% of variance)", ylabel=f"PC2 ({ev[1]:.0f}%)",
           title="Condition clusters (PCA)")
    ax.legend()
    save(fig, "eda", "pca_cluster_plot")


# -------------------------------------------------------------------- models
def heat_table(values, xl, yl, title, fmt, name, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(values, cmap=BLUES, vmin=0, vmax=values.max(), aspect="auto")
    ax.set_xticks(range(len(xl)), xl, rotation=30, ha="right")
    ax.set_yticks(range(len(yl)), yl)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, format(values[i, j], fmt), ha="center", va="center",
                    color="white" if values[i, j] > values.max() * .5 else INK)
    ax.grid(False)
    ax.set_title(title)
    return fig, ax


def models(df, cols):
    Xtr, Xte, ytr, yte = train_test_split(
        df[cols], df.condition, test_size=.25, stratify=df.condition, random_state=7)
    candidates = {
        "Logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=3000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=5)),
        "Decision tree": DecisionTreeClassifier(max_depth=7, random_state=0),
        "Random forest": RandomForestClassifier(300, random_state=0),
    }
    scores = []
    for name, m in candidates.items():
        pred = m.fit(Xtr, ytr).predict(Xte)
        scores.append({"model": name, "accuracy": accuracy_score(yte, pred),
                       "macro_f1": f1_score(yte, pred, average="macro")})
    scores = pd.DataFrame(scores).sort_values("accuracy")
    scores.to_csv(DIRS["res"] / "model_comparison.csv", index=False,
                  float_format="%.4f")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(scores.model, scores.accuracy * 100, color="#2a78d6", height=.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set(xlim=(0, 108), xlabel="Test accuracy (%)", title="Model comparison")
    ax.grid(axis="y", visible=False)
    save(fig, "res", "model_accuracy_comparison")

    rf = candidates["Random forest"]
    pred, proba = rf.predict(Xte), rf.predict_proba(Xte)

    cm = confusion_matrix(yte, pred, labels=CLASSES)
    fig, ax = heat_table(cm, CLASSES, CLASSES, "Random forest: confusion matrix",
                         "d", "", (7.5, 6.5))
    ax.set(xlabel="Predicted", ylabel="Actual")
    save(fig, "res", "confusion_matrix")

    rep = classification_report(yte, pred, labels=CLASSES, output_dict=True)
    pd.DataFrame(rep).T.to_csv(DIRS["res"] / "classification_report.csv",
                               float_format="%.4f")
    metr = ["precision", "recall", "f1-score"]
    vals = np.array([[rep[c][m] for m in metr] for c in CLASSES])
    fig, _ = heat_table(vals, metr, CLASSES, "Random forest: per-class scores",
                        ".2f", "", (7, 4.5))
    save(fig, "res", "classification_report")

    fig, ax = plt.subplots(figsize=(8, 7))
    for c, ls in zip(CLASSES, ["-", "--", "-.", ":", (0, (5, 1))]):
        i = list(rf.classes_).index(c)
        fpr, tpr, _ = roc_curve(yte == c, proba[:, i])
        ax.plot(fpr, tpr, color=COLOR[c], ls=ls, lw=2,
                label=f"{c} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="Random forest: ROC curves (one vs rest)")
    ax.legend(loc="lower right")
    save(fig, "res", "roc_curves")

    imp = pd.Series(rf.feature_importances_, index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(imp.index, imp, color="#2a78d6", height=.6)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set(title="Random forest: feature importance", xlim=(0, imp.max() * 1.12))
    ax.grid(axis="y", visible=False)
    save(fig, "res", "feature_importance")

    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(candidates["Decision tree"], max_depth=3, feature_names=cols,
              class_names=list(candidates["Decision tree"].classes_), filled=False,
              rounded=True, fontsize=8, ax=ax)
    ax.set_title("Decision tree (first 3 levels)")
    save(fig, "res", "decision_tree_diagram")

    out = Xte.copy()
    out["actual"], out["predicted"] = yte, pred
    out["confidence"] = proba.max(axis=1)
    out.to_csv(DIRS["res"] / "test_set_predictions.csv", index=False,
               float_format="%.4f")

    joblib.dump({"model": rf, "features": cols, "data": "SIMULATED"},
                DIRS["model"] / "gearbox_random_forest_simulated.pkl", compress=3)
    return scores


if __name__ == "__main__":
    fig_gearbox()
    fig_pipeline()
    df = make_dataset()
    df.to_csv(DIRS["data"] / "gearbox_features_simulated.csv", index=False,
              float_format="%.4f")
    cols = [c for c in df.columns if c not in ("severity", "condition", "speed_rpm")]
    df[cols].describe().T.to_csv(DIRS["data"] / "summary_statistics.csv",
                                 float_format="%.4f")
    fig_signals()
    fig_run_to_failure()
    fig_data(df, cols)
    print(models(df, cols).to_string(index=False))
