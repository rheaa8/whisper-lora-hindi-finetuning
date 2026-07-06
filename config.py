"""
===========================================================
Configuration File
Whisper Large V3 Turbo Fine-Tuning
===========================================================
"""

# =========================================================
# MODEL
# =========================================================

MODEL_NAME = "openai/whisper-large-v3-turbo"

# =========================================================
# DATASET
# =========================================================

DATASET_NAME = "ai4bharat/indicvoices_r"

LANGUAGE = "Hindi"

TARGET_HOURS = 100

RANDOM_SEED = 42

# =========================================================
# AUDIO
# =========================================================

SAMPLING_RATE = 16000

# =========================================================
# TRAINING
# =========================================================

NUM_EPOCHS = 5

LEARNING_RATE = 1e-5

BATCH_SIZE = 16

GRADIENT_ACCUMULATION_STEPS = 2

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.05

MAX_GRAD_NORM = 1.0

# =========================================================
# LoRA
# =========================================================

LORA_R = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

TARGET_MODULES = [
    "q_proj",
    "v_proj"
]

# =========================================================
# OUTPUT
# =========================================================

OUTPUT_DIR = "./outputs"

CHECKPOINT_DIR = "./outputs/checkpoints"

LOG_DIR = "./outputs/logs"

FINAL_MODEL_DIR = "./outputs/final_model"

# =========================================================
# EVALUATION
# =========================================================

SAVE_STRATEGY = "epoch"

EVAL_STRATEGY = "epoch"

LOAD_BEST_MODEL = True