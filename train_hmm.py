"""Evaluate with leave-one-person-out, compare numbers of states, then train on all clips."""
import os
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import config
import hmm_core


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=config.CLASSES,
                                                 average="macro", zero_division=0)
    return accuracy_score(y_true, y_pred), p, r, f


def save_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=config.CLASSES)
    os.makedirs(os.path.dirname(config.CONFUSION_IMAGE), exist_ok=True)
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xticks(range(3), config.CLASSES)
    plt.yticks(range(3), config.CLASSES)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(f"Leave-one-person-out, {config.N_STATES} states")
    plt.tight_layout()
    plt.savefig(config.CONFUSION_IMAGE, dpi=150)
    plt.close()


data = hmm_core.load_data()
if not data:
    raise SystemExit("No data found. Run record_gestures.py first.")
people = sorted({p for p, _, _ in data})
print(f"{len(data)} clips from {len(people)} people: {people}")

# ---- evaluation (never tests on a person that is in the training data) ----
if len(people) < 3:
    print("\nEVALUATION SKIPPED: leave-one-person-out needs at least 3 people.")
else:
    rows = []
    for n in config.STATE_OPTIONS:
        y_true, y_pred = hmm_core.leave_one_person_out(data, n)
        rows.append((n, *scores(y_true, y_pred)))
        if n == config.N_STATES:
            main = (y_true, y_pred)
    print("\nHidden states | accuracy | precision | recall |   F1   (macro averages)")
    for n, a, p, r, f in rows:
        print(f"{n:13d} | {a:8.3f} | {p:9.3f} | {r:6.3f} | {f:6.3f}")
    os.makedirs(os.path.dirname(config.STATES_TABLE), exist_ok=True)
    with open(config.STATES_TABLE, "w") as fh:
        fh.write("states,accuracy,precision,recall,f1\n")
        fh.writelines(",".join(f"{v:.4f}" if i else str(v) for i, v in enumerate(r)) + "\n" for r in rows)

    y_true, y_pred = main
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=config.CLASSES, average=None, zero_division=0)
    print(f"\nPer class with {config.N_STATES} states (config.N_STATES):")
    for i, c in enumerate(config.CLASSES):
        print(f"  {c:6s} precision {p[i]:.3f}  recall {r[i]:.3f}  F1 {f[i]:.3f}")
    print("Confusion matrix (rows = true, columns = predicted):", config.CLASSES)
    print(confusion_matrix(y_true, y_pred, labels=config.CLASSES))
    save_confusion(y_true, y_pred)
    print(f"Saved {config.CONFUSION_IMAGE} and {config.STATES_TABLE}")
    print("Note: if you change N_STATES in config.py after reading this table, the score is slightly optimistic.")

# ---- final training on all clips ----
models, scaler = hmm_core.train_all(data, config.N_STATES)
os.makedirs(os.path.dirname(config.MODEL_FILE), exist_ok=True)
with open(config.MODEL_FILE, "wb") as fh:
    pickle.dump({"models": models, "scaler": scaler}, fh)
print(f"\nTrained {len(models)} HMMs on all clips and saved {config.MODEL_FILE}")
