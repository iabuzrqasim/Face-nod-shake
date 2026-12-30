"""HMM code shared by training, evaluation, live demo and tests."""
import glob
import logging
import os
import numpy as np
from hmmlearn.hmm import GaussianHMM
import config

logging.getLogger("hmmlearn").setLevel(logging.ERROR)


def load_data():
    """Returns a list of (person, label, sequence[N_STEPS, 2])."""
    data = []
    for path in sorted(glob.glob(os.path.join(config.DATA_DIR, "*", "*.npy"))):
        person = os.path.basename(os.path.dirname(path))
        label = os.path.basename(path).split("_")[0]
        if label in config.CLASSES:
            data.append((person, label, np.load(path)))
    return data


def fit_scaler(seqs):
    """Mean and std per feature, from training sequences only."""
    x = np.vstack(seqs)
    return x.mean(axis=0), x.std(axis=0) + 1e-8


def apply_scaler(seq, scaler):
    return (seq - scaler[0]) / scaler[1]


def train_one(seqs, n_states):
    """Baum-Welch (EM) from several random starts; keep the best log-likelihood."""
    x, lengths = np.vstack(seqs), [len(s) for s in seqs]
    best, best_score = None, -np.inf
    for seed in range(config.N_STARTS):
        model = GaussianHMM(n_components=n_states, covariance_type="diag",
                            n_iter=config.N_ITER, min_covar=config.MIN_COVAR, random_state=seed)
        model.fit(x, lengths)
        score = model.score(x, lengths)
        if score > best_score:
            best, best_score = model, score
    return best


def train_all(data, n_states):
    """data: list of (person, label, seq). Returns (models per class, scaler)."""
    scaler = fit_scaler([s for _, _, s in data])
    models = {}
    for c in config.CLASSES:
        seqs = [apply_scaler(s, scaler) for _, label, s in data if label == c]
        models[c] = train_one(seqs, n_states)
    return models, scaler


def classify(models, scaler, seq):
    """Forward algorithm (model.score = log P(sequence | HMM)); highest wins."""
    x = apply_scaler(seq, scaler)
    scores = {c: models[c].score(x) for c in config.CLASSES}
    return max(scores, key=scores.get), scores


def split_by_person(data, test_person):
    train = [d for d in data if d[0] != test_person]
    test = [d for d in data if d[0] == test_person]
    return train, test


def leave_one_person_out(data, n_states):
    """Returns (y_true, y_pred) pooled over all held-out people, or None if < 3 people."""
    people = sorted({p for p, _, _ in data})
    if len(people) < 3:
        return None
    y_true, y_pred = [], []
    for person in people:
        train, test = split_by_person(data, person)
        models, scaler = train_all(train, n_states)       # scaler also from training people only
        for _, label, seq in test:
            y_true.append(label)
            y_pred.append(classify(models, scaler, seq)[0])
    return y_true, y_pred


class Debouncer:
    """Show a gesture only after AGREE equal predictions in a row."""

    def __init__(self):
        self.recent, self.shown = [], None

    def add(self, label):
        self.recent = (self.recent + [label])[-config.AGREE:]
        if len(self.recent) == config.AGREE and len(set(self.recent)) == 1:
            self.shown = label
        return self.shown
