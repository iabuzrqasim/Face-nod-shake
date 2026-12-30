"""Tests with SIMULATED data. They check that the code works.
The accuracy printed here is NOT real accuracy: real accuracy comes from train_hmm.py on recorded clips.
Run: python test_project.py"""
import cv2
import numpy as np
import config
import flow
import hmm_core

config.N_STARTS = 3                       # faster tests


def simulate(kind, rng, amp, freq):
    t = np.arange(config.N_STEPS) / config.FPS
    wave = amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28))
    seq = rng.normal(0, 0.05, (config.N_STEPS, 2))
    if kind == "nod":
        seq[:, 1] += wave                 # up-down
    elif kind == "shake":
        seq[:, 0] += wave                 # left-right
    return seq


def simulated_data(n_people=3, per_class=8):
    rng = np.random.default_rng(0)
    data = []
    for p in range(n_people):
        amp, freq = rng.uniform(0.5, 1.0), rng.uniform(1.5, 2.5)
        for c in config.CLASSES:
            for _ in range(per_class):
                data.append((f"p{p}", c, simulate(c, rng, amp, freq)))
    return data


def test_resample():
    t = np.linspace(0, 2.3, 47)                       # irregular-rate camera times
    v = np.stack([t, 2 * t], axis=1)                  # straight lines
    out = flow.resample(t, v)
    assert out.shape == (config.N_STEPS, 2)
    assert np.allclose(out[:, 0], np.arange(config.N_STEPS) / config.FPS)


def test_flow_measures_shift():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (0, 0), 2)
    moved = np.roll(img, 4, axis=1)                   # whole picture moves 4 px right
    bgr = lambda g: cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    meter = flow.FlowMeter()
    meter.update(bgr(img), 0.0)
    _, dx, dy = meter.update(bgr(moved), 0.1)
    box_w = flow.box_pixels(img.shape)[2]
    assert abs(dx - 4 / box_w / 0.1) < 0.1 * abs(4 / box_w / 0.1), dx
    assert abs(dy) < 0.05


def test_scaler_uses_training_only():
    train = [np.ones((5, 2)) * 2]
    mean, _ = hmm_core.fit_scaler(train)
    assert np.allclose(mean, 2)


def test_split_has_no_test_person_in_training():
    data = simulated_data()
    train, test = hmm_core.split_by_person(data, "p1")
    assert all(p != "p1" for p, _, _ in train) and all(p == "p1" for p, _, _ in test)


def test_train_and_classify():
    data = simulated_data()
    models, scaler = hmm_core.train_all(data, config.N_STATES)
    rng = np.random.default_rng(5)
    for c in config.CLASSES:
        guess, _ = hmm_core.classify(models, scaler, simulate(c, rng, 0.8, 2.0))
        assert guess == c, (c, guess)


def test_leave_one_person_out():
    result = hmm_core.leave_one_person_out(simulated_data(3), config.N_STATES)
    y_true, y_pred = result
    acc = np.mean(np.array(y_true) == np.array(y_pred))
    print(f"   (simulated LOPO accuracy {acc:.2f} - NOT real accuracy)")
    assert len(y_true) == 3 * 3 * 8 and acc > 0.8


def test_evaluation_skipped_with_two_people():
    assert hmm_core.leave_one_person_out(simulated_data(2), config.N_STATES) is None


def test_three_in_a_row():
    d = hmm_core.Debouncer()
    assert [d.add(x) for x in ["nod", "nod", "shake", "shake", "shake", "nod"]] == \
           [None, None, None, None, "shake", "shake"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("All tests passed (simulated data only; webcam not tested).")
