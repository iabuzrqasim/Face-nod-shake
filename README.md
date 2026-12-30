# Head nod / head shake recognition with Hidden Markov Models

Recognises **NOD (yes)**, **SHAKE (no)** and **NO GESTURE** from a webcam.
**HMM is the only machine learning algorithm.** There is no neural network, no pretrained model, no face detector
and no rule-based classifier. Optical flow is only a measurement (like a ruler), not a classifier.

## Setup (Windows, PowerShell)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python test_project.py
```

## Run
```
python record_gestures.py alice --count 10     # SPACE = start a clip, Q = quit
python record_gestures.py bob   --count 10     # at least 3 different people for evaluation
python record_gestures.py carol --count 10
python train_hmm.py                            # evaluate, then train on all clips
python live_demo.py                            # Q = quit
```
`--count 10` means 10 clips **per gesture** (30 clips). The script alternates nod, shake, none, nod, ...
Keep your face inside the green box. Each clip is recorded for 2.5 s; the first 0.5 s is ignored
(time to react), leaving 2 s. Do the gesture straight away after pressing SPACE, nod or shake about 2-3 times.
Record "none" by sitting still (small natural movement is fine).

Files: `config.py` (all settings), `flow.py` (optical flow + resampling), `hmm_core.py` (HMM code),
`record_gestures.py`, `train_hmm.py`, `live_demo.py`, `test_project.py`.

## How it works
1. **Measure.** In a fixed box, `goodFeaturesToTrack` finds corner points and `calcOpticalFlowPyrLK` tracks them
   to the next frame. For each frame pair, take the **median** dx and dy of the points, divide by box size
   (width for dx, height for dy) and by the time between frames. Median ignores a few wrongly tracked points.
2. **Resample** each 2-second clip to 20 FPS by linear interpolation: 40 observations of `[dx, dy]`.
3. **Scale** each feature with mean/std computed from the training clips only.
4. **Train** one `GaussianHMM` (3 hidden states, diagonal covariance) per gesture with Baum-Welch (EM).
   Training is repeated from 10 random starts and the model with the best log-likelihood is kept.
5. **Classify** a clip: compute log P(clip | HMM) for each of the 3 HMMs with the forward algorithm
   (`model.score`). The highest log-likelihood wins.
6. **Live:** every 0.25 s the last 2 s are classified. A label is shown only after 3 equal predictions in a row.

## Evaluation
`train_hmm.py` uses **leave-one-person-out**: each person is the test set once, and the scaler and HMMs are
trained on the other people only. Predictions are pooled to give accuracy, macro precision/recall/F1, per-class
scores and a confusion matrix image (`results/confusion_matrix.png`). It also compares 2, 3, 4, 5 hidden states
(`results/states_comparison.csv`). With fewer than 3 people evaluation is skipped with a message, but the models
are still trained.

The number of states is fixed in `config.py` (3). If you pick a different number **because** it scored best in the
table, the reported score for that choice is **slightly optimistic**, because the test people helped choose it.

`test_project.py` uses **simulated** sine-wave data only to check the code. Its numbers are **not** real accuracy.
Real accuracy is only what `train_hmm.py` prints on clips recorded from real people.

## Limitations
- The box is fixed: the face must stay in it, and the camera must not move.
- Optical flow measures all movement in the box, so body sway or camera shake looks like a gesture.
- Needs texture and light: poor light or very plain faces give noisy flow.
- Speed and size of gestures differ between people; few people in training means a weak result.
- Window-based: a gesture that straddles the 2 s window is harder; there is about 1 s delay (3 agreeing steps).
- The "none" class only knows the "none" movements you recorded.

## Consent for recording
Record only yourself or people who agreed. `record_gestures.py` asks you to confirm and saves **only dx/dy numbers**,
never video or images. Tell participants what is stored and delete `data/<person>` if they ask.

## Viva answers
**What is an HMM?** A model of a sequence where a hidden (not observed) state changes over time and each state
produces the observation we can see. Here the observation is [dx, dy] per frame; the hidden state is
something like "moving down", "moving up", "still" that we never measure directly.

**Hidden states.** The N internal phases of a movement. We choose N (3); Baum-Welch learns what each one means.

**Transition probabilities (A).** A[i][j] = P(next state = j | current state = i). It captures the order and
timing of the phases, e.g. "down" then "up" then "down" for a nod.

**Emission probabilities (B).** P(observation | state). Here each state has a Gaussian over [dx, dy] with a mean
and diagonal variance, so a "down" state has a high mean dy and dx near 0.

**Start probabilities (pi).** P(first state).

**Forward algorithm.** Computes P(sequence | model) by dynamic programming: alpha_t(j) = [sum_i alpha_{t-1}(i) A[i][j]] * B_j(x_t).
It sums over all possible hidden state paths efficiently (O(T N^2) instead of N^T). We use its log (`model.score`) to
compare the three models.

**Baum-Welch.** The EM algorithm for training an HMM without knowing the state labels. E-step: forward-backward
gives the probability of each state at each time. M-step: re-estimate pi, A and the Gaussian means/variances
from those. Repeat until the likelihood stops improving. It only finds a local maximum, so we use several random
starts and keep the best.

**Viterbi.** Finds the single most likely hidden state path (max instead of sum). **It is not used here**: we only
need the likelihood of the whole clip, not the state path. (hmmlearn's `predict` would use Viterbi.)

**Why one HMM per gesture?** Each HMM learns what its own gesture looks like. A new clip is scored by every HMM
and we pick the one that explains it best (maximum likelihood). This is the standard way to use HMMs for
classification, and a new gesture can be added by training one more HMM without retraining the others.

**Why is optical flow allowed?** It is a measurement of movement, like a thermometer. It has no learned
parameters and does not decide the gesture. The only learned model is the HMM.

**Scaling from training data only.** If the test person's data were used for the mean/std, information would leak
from test to training and the score would be too good.
