"""
=========================================================
train.py

Whisper Large V3 Turbo + LoRA Fine-Tuning
Author: Rhea Ahuja
=========================================================
"""

# ==========================================================
# Imports
# ==========================================================

import os
import numpy as np
import evaluate
import torch

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

from config import *
from dataset import get_dataset

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 70)
print("Loading IndicVoices-R Dataset...")
print("=" * 70)

dataset = get_dataset()

print(dataset)

# ==========================================================
# Load Whisper Processor
# ==========================================================

print("\nLoading Whisper Processor...\n")

processor = WhisperProcessor.from_pretrained(
    MODEL_NAME,
    language="Hindi",
    task="transcribe",
)

print("✓ Whisper Processor Loaded\n")

# ==========================================================
# Dataset Preprocessing
# ==========================================================

def prepare_dataset(batch):
    """
    Converts raw audio into Whisper input features
    and transcripts into tokenized labels.
    """

    audio = batch["audio"]

    # --------------------------------------------------
    # Audio → Log-Mel Spectrogram
    # --------------------------------------------------

    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]

    # --------------------------------------------------
    # Transcript → Token IDs
    # --------------------------------------------------

    batch["labels"] = processor.tokenizer(
        batch["text"],
    ).input_ids

    return batch


print("\nPreparing Dataset...\n")

dataset = dataset.map(
    prepare_dataset,
    remove_columns=dataset["train"].column_names,
    num_proc=1,
)

print(dataset)

print("\n✓ Dataset Ready\n")
# ==========================================================
# Load Whisper Large V3 Turbo
# ==========================================================

print("=" * 70)
print("Loading Whisper Large V3 Turbo...")
print("=" * 70)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_NAME
)

# ----------------------------------------------------------
# Whisper Generation Configuration
# ----------------------------------------------------------

model.generation_config.language = "hindi"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

# Disable forced decoder IDs during training
model.config.forced_decoder_ids = None
model.config.suppress_tokens = []

# ----------------------------------------------------------
# Enable Gradient Checkpointing
# ----------------------------------------------------------

if GRADIENT_CHECKPOINTING:
    model.gradient_checkpointing_enable()

# Required for PEFT training
model.enable_input_require_grads()

print("✓ Whisper Model Loaded\n")

# ==========================================================
# Configure LoRA
# ==========================================================

print("=" * 70)
print("Configuring LoRA...")
print("=" * 70)

lora_config = LoraConfig(

    task_type=TaskType.SEQ_2_SEQ_LM,

    inference_mode=False,

    r=LORA_R,

    lora_alpha=LORA_ALPHA,

    lora_dropout=LORA_DROPOUT,

    target_modules=TARGET_MODULES,
)

# ==========================================================
# Apply LoRA
# ==========================================================

model = get_peft_model(
    model,
    lora_config,
)

print("✓ LoRA Applied Successfully\n")

print("=" * 70)
model.print_trainable_parameters()
print("=" * 70)

# ==========================================================
# Data Collator
# ==========================================================

class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Dynamically pads Whisper input features and labels.
    """

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):

        # --------------------------------------------------
        # Audio Features
        # --------------------------------------------------

        input_features = [
            {
                "input_features": feature["input_features"]
            }
            for feature in features
        ]

        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt",
        )

        # --------------------------------------------------
        # Labels
        # --------------------------------------------------

        label_features = [
            {
                "input_ids": feature["labels"]
            }
            for feature in features
        ]

        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1),
            -100,
        )

        # Remove BOS token if present
        if (
            labels[:, 0]
            == self.processor.tokenizer.bos_token_id
        ).all():

            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


# ==========================================================
# Initialize Data Collator
# ==========================================================

data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor
)

print("✓ Data Collator Ready\n")
# ==========================================================
# Load Evaluation Metric
# ==========================================================

print("=" * 70)
print("Loading Evaluation Metric...")
print("=" * 70)

wer_metric = evaluate.load("wer")

print("✓ WER Metric Loaded\n")

# ==========================================================
# Compute Metrics
# ==========================================================

def compute_metrics(pred):
    """
    Computes Word Error Rate (WER) during evaluation.
    """

    pred_ids = pred.predictions

    # Some Trainer versions return a tuple
    if isinstance(pred_ids, tuple):
        pred_ids = pred_ids[0]

    label_ids = np.copy(pred.label_ids)

    # Replace ignored tokens with padding token
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    # Decode predictions
    pred_str = processor.batch_decode(
        pred_ids,
        skip_special_tokens=True,
    )

    # Decode labels
    label_str = processor.batch_decode(
        label_ids,
        skip_special_tokens=True,
    )

    wer = wer_metric.compute(
        predictions=pred_str,
        references=label_str,
    )

    return {
        "wer": wer
    }


# ==========================================================
# Training Arguments
# ==========================================================

print("=" * 70)
print("Creating Training Arguments...")
print("=" * 70)

training_args = Seq2SeqTrainingArguments(

    # ------------------------------------------------------
    # Output
    # ------------------------------------------------------

    output_dir=CHECKPOINT_DIR,

    overwrite_output_dir=True,

    # ------------------------------------------------------
    # Training
    # ------------------------------------------------------

    per_device_train_batch_size=BATCH_SIZE,

    per_device_eval_batch_size=EVAL_BATCH_SIZE,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

    learning_rate=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY,

    warmup_ratio=WARMUP_RATIO,

    max_grad_norm=MAX_GRAD_NORM,

    num_train_epochs=NUM_EPOCHS,
    seed=RANDOM_SEED,

    # ------------------------------------------------------
    # Mixed Precision
    # ------------------------------------------------------

    bf16=BF16,

    fp16=FP16,

    # ------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------

    eval_strategy=EVAL_STRATEGY,

    predict_with_generate=PREDICT_WITH_GENERATE,

    generation_max_length=GENERATION_MAX_LENGTH,

    # ------------------------------------------------------
    # Saving
    # ------------------------------------------------------

    save_strategy=SAVE_STRATEGY,

    save_total_limit=SAVE_TOTAL_LIMIT,

    load_best_model_at_end=LOAD_BEST_MODEL,

    metric_for_best_model="wer",

    greater_is_better=False,

    # ------------------------------------------------------
    # Logging
    # ------------------------------------------------------

    logging_dir=LOG_DIR,

    logging_steps=LOGGING_STEPS,
    group_by_length=True,

    save_safetensors=True,

    report_to="none",

    # ------------------------------------------------------
    # Performance
    # ------------------------------------------------------

    dataloader_num_workers=DATALOADER_NUM_WORKERS,

    remove_unused_columns=False,

    gradient_checkpointing=GRADIENT_CHECKPOINTING,
    torch_compile=False,
)

print("✓ Training Arguments Ready\n")

# ==========================================================
# Trainer
# ==========================================================

print("=" * 70)
print("Initializing Trainer...")
print("=" * 70)

trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=dataset["train"],

    eval_dataset=dataset["validation"],

    data_collator=data_collator,

    tokenizer=processor,

    compute_metrics=compute_metrics,
)

print("✓ Trainer Initialized Successfully\n")
# ==========================================================
# Start Training
# ==========================================================

print("=" * 70)
print("Starting Fine-Tuning...")
print("=" * 70)

train_result = trainer.train()

print("\n✓ Training Completed Successfully\n")

# ==========================================================
# Save Final LoRA Adapter
# ==========================================================

print("=" * 70)
print("Saving Final LoRA Adapter...")
print("=" * 70)

trainer.model.save_pretrained(FINAL_MODEL_DIR)

print("✓ LoRA Adapter Saved")

# ==========================================================
# Save Whisper Processor
# ==========================================================

processor.save_pretrained(FINAL_MODEL_DIR)

print("✓ Whisper Processor Saved")

# ==========================================================
# Save Training Metrics
# ==========================================================

metrics = train_result.metrics

trainer.log_metrics("train", metrics)
trainer.save_metrics("train", metrics)
trainer.save_state()

print("✓ Training Metrics Saved")

# ==========================================================
# Final Message
# ==========================================================

print("\n" + "=" * 70)
print("Whisper Large V3 Turbo + LoRA Fine-Tuning Completed")
print("=" * 70)

print(f"\nFinal Model Directory : {FINAL_MODEL_DIR}")
print(f"Checkpoint Directory  : {CHECKPOINT_DIR}")
print(f"Log Directory         : {LOG_DIR}")

print("\nRepository execution completed successfully.\n")
