"""
=========================================================
infer.py

Inference using Whisper Large V3 Turbo + LoRA

Author: Rhea Ahuja
=========================================================
"""

# ==========================================================
# Imports
# ==========================================================

import argparse
import time
import torch
import librosa

from peft import PeftModel

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)

from config import *

# ==========================================================
# Device
# ==========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\nUsing Device : {DEVICE}\n")

# ==========================================================
# Command Line Argument
# ==========================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "audio_file",
    type=str,
    help="Path to audio file",
)

args = parser.parse_args()

audio_path = args.audio_file

# ==========================================================
# Load Processor
# ==========================================================

processor = WhisperProcessor.from_pretrained(
    FINAL_MODEL_DIR
)

# ==========================================================
# Load Base Model
# ==========================================================

base_model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_NAME
)

# ==========================================================
# Load LoRA Adapter
# ==========================================================

model = PeftModel.from_pretrained(
    base_model,
    FINAL_MODEL_DIR,
)

model.to(DEVICE)

model.eval()

print("✓ Model Loaded\n")
# ==========================================================
# Load Audio
# ==========================================================

print("Loading Audio...\n")

audio, sampling_rate = librosa.load(
    audio_path,
    sr=SAMPLING_RATE,
)

print("✓ Audio Loaded\n")

# ==========================================================
# Extract Whisper Features
# ==========================================================

input_features = processor.feature_extractor(
    audio,
    sampling_rate=SAMPLING_RATE,
    return_tensors="pt",
).input_features.to(DEVICE)

# ==========================================================
# Start Inference Timer
# ==========================================================

start_time = time.time()

# ==========================================================
# Generate Prediction
# ==========================================================

with torch.no_grad():

    predicted_ids = model.generate(

        input_features,

        language="hindi",

        task="transcribe",
    )

# ==========================================================
# Stop Timer
# ==========================================================

end_time = time.time()

# ==========================================================
# Decode Prediction
# ==========================================================

transcription = processor.batch_decode(

    predicted_ids,

    skip_special_tokens=True,

)[0]
# ==========================================================
# Display Results
# ==========================================================

print("\n" + "=" * 70)
print("Inference Result")
print("=" * 70)

print(f"\nAudio File : {audio_path}")

print(f"\nLanguage : {LANGUAGE}")

print("\nTranscript")
print("-" * 70)

print(transcription)

print("-" * 70)

print(f"\nInference Time : {end_time - start_time:.2f} seconds")

print("=" * 70)
