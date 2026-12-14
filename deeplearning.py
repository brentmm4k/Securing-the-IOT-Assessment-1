"""
Exercise 7 - Deep Learning for Human Activity Recognition: 1D-CNN and RNN (LSTM)

Same normalised data and same split as machinelearning.py (normalized_data/ folder):
train on 19 MotionSense subjects, test on 5 unseen subjects, then on our own group data.
Unlike the Random Forest, the networks learn directly from the raw windows (128 time steps x 9 channels).

Models
  CNN_1D               3 convolution blocks -> global average pooling -> dense
  RNN_LSTM             2 stacked LSTM layers -> dense
  CNN_1D_rotation_aug  the same CNN, trained on randomly rotated windows so it does not
                       depend on how the phone is held (MotionSense: upright in trouser pocket;
                       our recordings: mostly held flat in the hand)

How to use:
  1. python -m pip install pandas numpy scikit-learn matplotlib tensorflow
  2. python machinelearning.py   (optional - adds the RF results to the comparison chart)
  3. python deeplearning.py      (about 10 min on a CPU)
Results are written to results/.
"""

import json
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "normalized_data")
OUT_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW = 128          # 2.56 s at 50 Hz
STEP = 64             # 50% overlap
EPOCHS = 40           # early stopping usually ends training well before this
CLASSES = ["downstairs", "upstairs", "walking", "jogging", "Stationary"]
CHANNELS = [
    "userAcceleration.x", "userAcceleration.y", "userAcceleration.z",
    "gravity.x", "gravity.y", "gravity.z",
    "rotationRate.x", "rotationRate.y", "rotationRate.z",
]
VALIDATION_SUBJECTS = ["1", "10", "20"]   # training subjects held back for early stopping
# z-score parameters used when the data was normalised (needed to rotate windows in physical units)
NORM_MEAN = np.array([-0.00326, 0.04827, 0.04042, 0.03458, 0.73137, -0.12336, 0.00407, 0.01598, 0.01354], np.float32)
NORM_STD = np.array([0.34425, 0.53488, 0.40520, 0.34967, 0.35339, 0.44890, 1.36204, 1.29488, 0.82898], np.float32)

keras.utils.set_random_seed(42)


# ---------------------------------------------------------------------------
# 2. Load the data and split it into windows
# ---------------------------------------------------------------------------
def load_windows(df):
    X, y, person = [], [], []
    for (subject, _), rec in df.groupby(["subject", "recording"], sort=False):
        signal = rec[CHANNELS].to_numpy(np.float32)
        for i in range(0, len(signal) - WINDOW + 1, STEP):
            X.append(signal[i:i + WINDOW])
            y.append(CLASSES.index(rec["activity"].iloc[0]))
            person.append(str(subject))
    return np.stack(X), np.array(y), np.array(person)


# ---------------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------------
def build_cnn(name="CNN_1D"):
    return keras.Sequential([
        layers.Input((WINDOW, len(CHANNELS))),
        layers.Conv1D(64, 7, padding="same"), layers.BatchNormalization(), layers.ReLU(),
        layers.Conv1D(64, 5, padding="same"), layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, padding="same"), layers.BatchNormalization(), layers.ReLU(),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dense(len(CLASSES), activation="softmax"),
    ], name=name)


def build_lstm(name="RNN_LSTM"):
    return keras.Sequential([
        layers.Input((WINDOW, len(CHANNELS))),
        layers.LSTM(64, return_sequences=True), layers.Dropout(0.3),
        layers.LSTM(64), layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(len(CLASSES), activation="softmax"),
    ], name=name)


class RandomRotation(keras.utils.PyDataset):
    """Feeds training batches in which every window is rotated by a random 3-D rotation
    (the same rotation for acceleration, gravity and gyroscope) = phone held any way round."""

    def __init__(self, X, y, batch_size=64, **kw):
        super().__init__(**kw)
        self.X, self.y, self.batch_size = X, y, batch_size
        self.rng = np.random.default_rng(42)
        self.order = self.rng.permutation(len(X))

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.X))

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        Xb = self.X[idx] * NORM_STD + NORM_MEAN                       # back to g / rad/s
        q, r = np.linalg.qr(self.rng.normal(size=(len(idx), 3, 3)))   # random rotation matrices
        R = (q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]).astype(np.float32)
        R[np.linalg.det(R) < 0, :, 0] *= -1
        for k in range(3):                                             # acc, gravity, gyro
            Xb[..., 3 * k:3 * k + 3] = np.einsum("nij,ntj->nti", R, Xb[..., 3 * k:3 * k + 3])
        return (Xb - NORM_MEAN) / NORM_STD, self.y[idx]


# ---------------------------------------------------------------------------
# 4. Evaluation helper
# ---------------------------------------------------------------------------
results = {}


def report(model_name, data_name, y_true, y_pred, person=None):
    t, p = np.array(CLASSES)[y_true], np.array(CLASSES)[y_pred]
    acc = accuracy_score(t, p)
    f1 = f1_score(t, p, labels=CLASSES, average="macro", zero_division=0)
    print(f"\n=== {model_name} | {data_name}: accuracy={acc:.3f}  macro-F1={f1:.3f}")
    print(classification_report(t, p, labels=CLASSES, zero_division=0))
    res = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
    if person is not None:
        res["per_member"] = {str(m): round(accuracy_score(t[person == m], p[person == m]), 4)
                             for m in sorted(set(person))}
        print("accuracy per group member:", res["per_member"])
    results.setdefault(model_name, {})[data_name] = res
    ConfusionMatrixDisplay.from_predictions(t, p, labels=CLASSES, cmap="Blues", xticks_rotation=45,
                                            normalize="true", values_format=".0%")
    plt.title(f"{model_name} - {data_name}\naccuracy {acc:.1%}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"cm_{model_name}_{data_name}.png"), dpi=130)
    plt.close()


# ---------------------------------------------------------------------------
# 5. Train + evaluate
# ---------------------------------------------------------------------------
def main():
    public = pd.read_csv(os.path.join(DATA_DIR, "public_data_normalized.zip"))  # zipped CSV (GitHub 100 MB limit)
    group = pd.read_csv(os.path.join(DATA_DIR, "private_data_normalized.zip"))     # zipped CSV
    X_all, y_all, p_all = load_windows(public[public.split == "train"])
    X_test, y_test, _ = load_windows(public[public.split == "test"])
    X_group, y_group, p_group = load_windows(group)

    val = np.isin(p_all, VALIDATION_SUBJECTS)
    X_tr, y_tr, X_val, y_val = X_all[~val], y_all[~val], X_all[val], y_all[val]
    counts = np.bincount(y_tr, minlength=len(CLASSES))
    class_weight = {i: len(y_tr) / (len(CLASSES) * c) for i, c in enumerate(counts)}
    print(f"train {X_tr.shape}, validation {X_val.shape}, public test {X_test.shape}, group {X_group.shape}")

    histories = {}
    for model, augment in ((build_cnn(), False), (build_lstm(), False), (build_cnn("CNN_1D_rotation_aug"), True)):
        print(f"\n######## Training {model.name}")
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
                     keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
        train_data = RandomRotation(X_tr, y_tr) if augment else X_tr
        h = model.fit(train_data, None if augment else y_tr, batch_size=None if augment else 64,
                      validation_data=(X_val, y_val), epochs=EPOCHS, class_weight=class_weight,
                      callbacks=callbacks, verbose=2)
        histories[model.name] = h.history
        model.save(os.path.join(OUT_DIR, f"{model.name}.keras"))

        report(model.name, "public_test", y_test, model.predict(X_test, verbose=0).argmax(1))
        report(model.name, "group_data", y_group, model.predict(X_group, verbose=0).argmax(1), p_group)

    with open(os.path.join(OUT_DIR, "dl_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        axes[0].plot(h["loss"], label=f"{name} train"); axes[0].plot(h["val_loss"], "--", label=f"{name} val")
        axes[1].plot(h["accuracy"], label=f"{name} train"); axes[1].plot(h["val_accuracy"], "--", label=f"{name} val")
    for ax, t in zip(axes, ("loss", "accuracy")):
        ax.set_title(t); ax.set_xlabel("epoch"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "dl_training_curves.png"), dpi=130); plt.close(fig)

    # Comparison with the Random Forest (Exercise 7: "compare results")
    rows = {}
    rf_file = os.path.join(OUT_DIR, "rf_results.json")
    if os.path.exists(rf_file):
        rf = json.load(open(rf_file))
        rows["RandomForest"] = {"public_test": rf["public_test"], "group_data": rf["group_data"]}
        rows["RandomForest\n+ group data"] = {"group_data": rf["group_data_leave_one_member_out"]}
    rows.update(results)
    names = list(rows)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for k, (split, label) in enumerate((("public_test", "unseen public subjects"), ("group_data", "our group data"))):
        vals = [rows[n].get(split, {}).get("accuracy", np.nan) for n in names]
        bars = ax.bar(x + (k - .5) * .38, vals, .38, label=label)
        ax.bar_label(bars, ["" if np.isnan(v) else f"{v:.0%}" for v in vals], fontsize=8)
    ax.set_xticks(x, names, fontsize=8); ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy"); ax.legend()
    ax.set_title("Random Forest vs deep learning")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=130); plt.close(fig)
    print(f"\nSaved models, confusion matrices, dl_results.json and model_comparison.png to {OUT_DIR}")


if __name__ == "__main__":
    main()
