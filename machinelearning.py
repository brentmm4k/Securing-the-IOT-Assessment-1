"""
Exercises 5 & 6 - Simple ML model for Human Activity Recognition (HAR)
Model: Random Forest on hand-crafted features from sliding windows

Data (already cleaned and normalised - see README, Exercise 4), in the folder normalized_data/:
  public_data_normalized.zip    MotionSense public dataset (24 subjects, column "split" = train/test),
                                a zipped CSV read directly by pandas - no need to unzip
  private_data_normalized.zip   our own Sensor Logger recordings (members M1-M4, phones held in the hand)

Activities: downstairs, upstairs, walking, jogging, Stationary (sitting / standing / laying)

How to use:
  1. python -m pip install pandas numpy scipy scikit-learn matplotlib joblib
  2. python machinelearning.py
Results (confusion matrices, model, rf_results.json) are written to results/.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GroupKFold, cross_val_score

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "normalized_data")
OUT_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW = 128          # 128 samples = 2.56 s at 50 Hz
STEP = 64             # 50% overlap between windows
FS = 50               # sampling rate (Hz)
CLASSES = ["downstairs", "upstairs", "walking", "jogging", "Stationary"]
CHANNELS = [
    "userAcceleration.x", "userAcceleration.y", "userAcceleration.z",
    "gravity.x", "gravity.y", "gravity.z",
    "rotationRate.x", "rotationRate.y", "rotationRate.z",
]
# z-score parameters used when the data was normalised (fitted on the public training subjects).
# Needed only to convert back to physical units (g, rad/s) for the orientation-free features below.
NORM_MEAN = np.array([-0.00326, 0.04827, 0.04042, 0.03458, 0.73137, -0.12336, 0.00407, 0.01598, 0.01354])
NORM_STD = np.array([0.34425, 0.53488, 0.40520, 0.34967, 0.35339, 0.44890, 1.36204, 1.29488, 0.82898])


# ---------------------------------------------------------------------------
# 2. Load the data and split it into windows
# ---------------------------------------------------------------------------
def load_windows(df):
    """Cut every recording into overlapping windows -> (windows, labels, person)."""
    X, y, person = [], [], []
    for (subject, _), rec in df.groupby(["subject", "recording"], sort=False):
        signal = rec[CHANNELS].to_numpy(np.float32)
        for i in range(0, len(signal) - WINDOW + 1, STEP):
            X.append(signal[i:i + WINDOW])
            y.append(rec["activity"].iloc[0])
            person.append(str(subject))
    return np.stack(X), np.array(y), np.array(person)


# ---------------------------------------------------------------------------
# 3. Feature extraction (one row of numbers per window)
# ---------------------------------------------------------------------------
def orientation_free_signals(W):
    """Signals that do not depend on how the phone is held:
    |acceleration|, vertical acceleration (along gravity), horizontal acceleration, |rotation|."""
    P = W * NORM_STD + NORM_MEAN                          # back to g and rad/s
    acc, grav, rot = P[..., 0:3], P[..., 3:6], P[..., 6:9]
    up = grav / (np.linalg.norm(grav, axis=-1, keepdims=True) + 1e-8)
    vertical = (acc * up).sum(-1)
    magnitude = np.linalg.norm(acc, axis=-1)
    horizontal = np.sqrt(np.clip(magnitude ** 2 - vertical ** 2, 0, None))
    return np.stack([magnitude, vertical, horizontal, np.linalg.norm(rot, axis=-1)], axis=-1)


def extract_features(W):
    """W: (windows, 128, 9) -> (windows, 13 signals x 10 statistics)"""
    S = np.concatenate([W, orientation_free_signals(W)], axis=-1)
    q25, med, q75 = np.percentile(S, [25, 50, 75], axis=1)
    spectrum = np.abs(np.fft.rfft(S - S.mean(1, keepdims=True), axis=1)) ** 2
    freqs = np.fft.rfftfreq(WINDOW, 1 / FS)
    return np.concatenate([
        S.mean(1), S.std(1), S.min(1), S.max(1), med, q75 - q25,   # basic statistics + IQR
        (S ** 2).mean(1),                                          # energy
        np.abs(np.diff(S, axis=1)).mean(1),                        # jerkiness
        freqs[spectrum[:, 1:].argmax(1) + 1],                      # dominant frequency (step rate)
        spectrum[:, (freqs > 3) & (freqs <= 10)].sum(1),           # high-frequency energy
    ], axis=1)


# ---------------------------------------------------------------------------
# 4. Evaluation helper
# ---------------------------------------------------------------------------
results = {}


def report(name, y_true, y_pred, person=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    print(f"\n=== {name}: accuracy={acc:.3f}  macro-F1={f1:.3f}")
    print(classification_report(y_true, y_pred, labels=CLASSES, zero_division=0))
    results[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
    if person is not None:
        per = {str(p): round(accuracy_score(y_true[person == p], y_pred[person == p]), 4) for p in sorted(set(person))}
        print("accuracy per group member:", per)
        results[name]["per_member"] = per
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=CLASSES, cmap="Blues",
                                            xticks_rotation=45, normalize="true", values_format=".0%")
    plt.title(f"Random Forest - {name}\naccuracy {acc:.1%}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"cm_rf_{name}.png"), dpi=130)
    plt.close()


def new_forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  n_jobs=-1, random_state=42)


# ---------------------------------------------------------------------------
# 5. Train + evaluate
# ---------------------------------------------------------------------------
def main():
    public = pd.read_csv(os.path.join(DATA_DIR, "public_data_normalized.zip"))  # zipped CSV (GitHub 100 MB limit)
    group = pd.read_csv(os.path.join(DATA_DIR, "private_data_normalized.zip"))     # zipped CSV

    # Subject-wise split: subjects 3, 8, 13, 18, 23 never appear in training
    Xw_tr, y_tr, p_tr = load_windows(public[public.split == "train"])
    Xw_te, y_te, _ = load_windows(public[public.split == "test"])
    Xw_gr, y_gr, p_gr = load_windows(group)
    F_tr, F_te, F_gr = extract_features(Xw_tr), extract_features(Xw_te), extract_features(Xw_gr)
    print(f"Windows - train: {len(F_tr)}, public test: {len(F_te)}, group: {len(F_gr)}; "
          f"features per window: {F_tr.shape[1]}")

    # Exercise 5: train, with 5-fold cross-validation grouped by person
    model = new_forest()
    cv = cross_val_score(model, F_tr, y_tr, groups=p_tr, cv=GroupKFold(5), scoring="accuracy")
    print(f"Cross-validation accuracy (unseen people): {cv.mean():.3f} +/- {cv.std():.3f}")
    results["cross_validation"] = {"accuracy": round(cv.mean(), 4), "std": round(cv.std(), 4)}
    model.fit(F_tr, y_tr)
    joblib.dump(model, os.path.join(OUT_DIR, "har_rf_model.joblib"))

    # Exercise 6a: a portion of the public dataset (unseen subjects)
    report("public_test", y_te, model.predict(F_te))

    # Exercise 6b: our own group data
    report("group_data", y_gr, model.predict(F_gr), p_gr)

    # Exercise 6c (exploring more): add the other members' data to training, test on the held-out member
    pred = np.empty(len(F_gr), dtype=object)
    for member in sorted(set(p_gr)):
        held_out = p_gr == member
        m = new_forest()
        weights = np.r_[np.ones(len(F_tr)), np.full((~held_out).sum(), 10.0)]  # don't drown our ~630 windows
        m.fit(np.r_[F_tr, F_gr[~held_out]], np.r_[y_tr, y_gr[~held_out]], sample_weight=weights)
        pred[held_out] = m.predict(F_gr[held_out])
    report("group_data_leave_one_member_out", y_gr, pred.astype(str), p_gr)

    with open(os.path.join(OUT_DIR, "rf_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved confusion matrices, har_rf_model.joblib and rf_results.json to {OUT_DIR}")


if __name__ == "__main__":
    main()