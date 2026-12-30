"""Live demo: sliding 2-second window, HMM forward-algorithm scores, 3-in-a-row rule."""
import pickle
import time
import cv2
import numpy as np
import config
import flow
import hmm_core

with open(config.MODEL_FILE, "rb") as fh:
    saved = pickle.load(fh)
models, scaler = saved["models"], saved["scaler"]

cap, meter, deb = flow.open_camera(), flow.FlowMeter(), hmm_core.Debouncer()
samples, last_step, scores, first = [], 0.0, {}, None
while True:
    frame = flow.read_frame(cap)
    if frame is None:
        break
    now = time.perf_counter()
    m = meter.update(frame, now)
    if m:
        first = first or now
        samples.append(m)
        samples = [s for s in samples if s[0] >= now - config.CLIP_SECONDS - 0.2]
    if first and now - first >= config.CLIP_SECONDS and now - last_step >= config.STEP_SECONDS:
        last_step = now
        s = np.array([x for x in samples if x[0] >= now - config.CLIP_SECONDS])
        seq = flow.resample(s[:, 0] - (now - config.CLIP_SECONDS), s[:, 1:])
        guess, scores = hmm_core.classify(models, scaler, seq)
        deb.add(guess)
    flow.draw_box(frame)
    label = {"nod": "YES (nod)", "shake": "NO (shake)", "none": "no gesture"}.get(deb.shown, "...")
    cv2.putText(frame, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    for i, (c, v) in enumerate(scores.items()):
        cv2.putText(frame, f"{c}: {v:.1f}", (10, 65 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imshow("live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
