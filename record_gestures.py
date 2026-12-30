"""Record gesture clips. Only dx/dy numbers are saved, never video.
Usage: python record_gestures.py <person> --count 10   (count = clips per gesture)"""
import argparse
import glob
import os
import time
import cv2
import numpy as np
import config
import flow

parser = argparse.ArgumentParser()
parser.add_argument("person")
parser.add_argument("--count", type=int, default=10, help="clips per gesture")
args = parser.parse_args()

print("CONSENT: the webcam will be used to measure head movement. No video or images are saved,")
print("only movement numbers. Record only yourself, or someone who has agreed.")
if input("Type yes to continue: ").strip().lower() != "yes":
    raise SystemExit("Stopped.")

folder = os.path.join(config.DATA_DIR, args.person)
os.makedirs(folder, exist_ok=True)
plan = [c for _ in range(args.count) for c in config.CLASSES]       # nod, shake, none, nod, ...
RECORD_SECONDS = config.CLIP_SECONDS + config.SKIP_SECONDS

cap, meter = flow.open_camera(), flow.FlowMeter()
index, recording, samples, start, message = 0, False, [], 0.0, ""
while index < len(plan):
    frame = flow.read_frame(cap)
    if frame is None:
        break
    now = time.perf_counter()
    m = meter.update(frame, now)                      # keep measuring so the first frame pair is ready
    if recording and m:
        samples.append((m[0] - start, m[1], m[2]))
    if recording and now - start >= RECORD_SECONDS:
        recording = False
        s = np.array([x for x in samples if x[0] >= config.SKIP_SECONDS])   # ignore the first 0.5 s
        if len(s) < 10:
            message = "Clip too short, repeat (SPACE)"
        else:
            seq = flow.resample(s[:, 0] - config.SKIP_SECONDS, s[:, 1:])
            n = len(glob.glob(os.path.join(folder, plan[index] + "_*.npy")))
            np.save(os.path.join(folder, f"{plan[index]}_{n}.npy"), seq)
            index += 1
            message = "Saved"
    flow.draw_box(frame, (0, 0, 255) if recording else (0, 255, 0))
    if index < len(plan):
        text = "RECORDING..." if recording else f"Next: {plan[index].upper()}  ({index + 1}/{len(plan)})  SPACE=start  Q=quit"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, message, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("record", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and not recording:
        recording, samples, start, message = True, [], now, ""
cap.release()
cv2.destroyAllWindows()
print(f"Done. {index} clips saved in {folder}")
