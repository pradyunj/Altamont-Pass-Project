FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
DEFAULT_FPS = 30.0

MODEL_PATH = "models/raptors.pt"
DETECTOR_PATH = "models/bird_detector.pt"
CLASSIFIER_PATH = "models/species_classifier.pt"
DETECTOR_CONFIDENCE = 0.25
DETECTOR_SIZE = 960
SPECIES_MIN_CONFIDENCE = 0.5
MIN_IDENTIFY_PX = 32
CLASSIFIER_FOLDERS = {"eagle": 0, "vulture": 1, "raven_hawk": 2, "other_bird": 3}
CONFIDENCE_THRESHOLD = 0.35
INFERENCE_SIZE = 640
CLASS_CONFIDENCE = {0: 0.28, 1: 0.71, 2: 0.47, 3: 0.65}
IOU_MATCH_THRESHOLD = 0.30
COCO_BIRD_CLASS = 14

TAXONOMY = {
    0: ("Eagle", True),
    1: ("Vulture", False),
    2: ("Raven / Hawk", False),
    3: ("Other bird", False),
}
UNCLASSIFIED_BIRD = ("Bird (unclassified)", True)
# A bird too small or unclear to identify. True = treat it as a possible eagle (safer, more slowdowns).
UNIDENTIFIED_BIRD = ("Unidentified bird", True)
LOOKALIKES = ("Vulture", "Raven / Hawk")
LABEL_SETTLE_CHECKS = 3
CONFIRM_CHECKS = 2

# Motion check: a bird must be moving to count. Share of its box (plus a margin) that must show motion.
MOTION_CHECK = True
# Tuned on 40 held-back FBD-SV training videos (training/tune_motion.py), never on the test videos.
MOTION_MIN_SHARE = 0.001
MOTION_WARMUP_FRAMES = 5
MOTION_VAR_THRESHOLD = 32

# Parts of the picture to ignore, set once per camera at install: the on-screen clock or logo overlay,
# a nacelle or mast that is always in view. (x, y, width, height) in the 1280x720 frame. A detection
# whose centre falls inside one is dropped.
IGNORE_REGIONS = []

TURBINE_CENTER = (640, 360)
ROTOR_RADIUS_PX = 250

TTC_CRITICAL_S = 15.0
TTC_WARNING_S = 30.0
TORTUOSITY_WINDOW = 30
TORTUOSITY_MIN_POINTS = 5
TORTUOSITY_THRESHOLD = 0.45
CURTAIL_HOLD_S = 5.0
LOST_TARGET_S = 0.5

PITCH_OPERATING_DEG = 0.0
PITCH_FEATHERED_DEG = 90.0
PITCH_RATE_MAX_DEG_S = 8.0
PITCH_TIME_CONSTANT_S = 1.5
ROTOR_TIME_CONSTANT_S = 3.0
NOMINAL_RPM = 18.0
FEATHERED_RPM = 0.5

SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_BAUDRATE = 115200
