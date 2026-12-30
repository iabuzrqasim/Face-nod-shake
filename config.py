"""All settings for the HMM head-gesture project."""

# --- gestures -------------------------------------------------------------
CLASSES = ["nod", "shake", "none"]      # nod = yes, shake = no, none = no gesture

# --- camera and guide box -------------------------------------------------
CAMERA_INDEX = 0
BOX_FRAC = (0.30, 0.15, 0.40, 0.70)     # guide box (x, y, w, h) as fractions of the frame

# --- optical flow ---------------------------------------------------------
MAX_CORNERS = 100                       # goodFeaturesToTrack
MIN_POINTS = 5                          # need at least this many tracked points

# --- clips ----------------------------------------------------------------
FPS = 20                                # every clip is resampled to 20 frames per second
CLIP_SECONDS = 2.0                      # length used by the HMM
SKIP_SECONDS = 0.5                      # first 0.5 s of a recording is ignored
N_STEPS = int(FPS * CLIP_SECONDS)       # 40 observations per clip

# --- HMM ------------------------------------------------------------------
N_STATES = 3                            # hidden states
STATE_OPTIONS = [2, 3, 4, 5]            # compared in train_hmm.py
N_STARTS = 10                           # random starts for Baum-Welch (best kept)
N_ITER = 100                            # max Baum-Welch iterations
MIN_COVAR = 1e-3                        # floor for the diagonal variances

# --- live demo ------------------------------------------------------------
STEP_SECONDS = 0.25                     # classify the window this often
AGREE = 3                               # equal predictions in a row before showing

# --- files ----------------------------------------------------------------
DATA_DIR = "data"                       # data/<person>/<class>_<n>.npy
MODEL_FILE = "models/hmm_models.pkl"
CONFUSION_IMAGE = "results/confusion_matrix.png"
STATES_TABLE = "results/states_comparison.csv"
