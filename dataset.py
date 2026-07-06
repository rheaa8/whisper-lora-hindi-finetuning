"""
=========================================================
Dataset Loader
IndicVoices-R (Hindi)
=========================================================

Responsibilities
----------------
1. Load IndicVoices-R Hindi dataset
2. Shuffle dataset
3. Select approximately 100 hours of speech
4. Split into Train / Validation / Test

No preprocessing is performed here.
No WhisperProcessor is used here.
"""

from datasets import load_dataset
from sklearn.model_selection import train_test_split

import random

from config import (
    DATASET_NAME,
    LANGUAGE,
    TARGET_HOURS,
    RANDOM_SEED
)