# Whisper Large V3 Turbo Fine-Tuning using LoRA for Hindi Automatic Speech Recognition (ASR)

## Overview

This repository provides a complete training pipeline for fine-tuning **OpenAI Whisper Large V3 Turbo** on the **IndicVoices-R Hindi** dataset using **Parameter-Efficient Fine-Tuning (LoRA)**.

The project is built using the Hugging Face ecosystem and includes scripts for dataset preparation, model fine-tuning, evaluation, and inference. It is designed for GPU-based training and optimized for NVIDIA A100 GPUs.

---

# Quick Start

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the Model

```bash
python train.py
```

## 3. Evaluate the Model

```bash
python evaluate.py
```

## 4. Run Inference

```bash
python infer.py path/to/audio.wav
```

Example:

```bash
python infer.py sample.wav
```

---

# Project Structure

```
Whisper-finetuning/
│
├── outputs/
│   ├── checkpoints/
│   ├── evaluation/
│   ├── final_model/
│   └── logs/
│
├── config.py
├── dataset.py
├── train.py
├── evaluate.py
├── infer.py
├── requirements.txt
└── README.md
```

---

# Model

**Base Model**

- OpenAI Whisper Large V3 Turbo

Hugging Face Model:

```
openai/whisper-large-v3-turbo
```

Fine-tuning Method:

- LoRA (Low-Rank Adaptation)
- Hugging Face PEFT

---

# Dataset

**Dataset**

```
ai4bharat/indicvoices_r
```

**Language**

- Hindi

**Training Subset**

- Approximately 100 hours

**Sampling Rate**

- 16 kHz

**Dataset Split**

| Split | Percentage |
|--------|------------|
| Train | 80% |
| Validation | 10% |
| Test | 10% |

---

# Features

- Whisper Large V3 Turbo Fine-Tuning
- LoRA (PEFT)
- Gradient Checkpointing
- Mixed Precision Training (BF16 / FP16)
- Automatic Checkpoint Saving
- Word Error Rate (WER) Evaluation
- Character Error Rate (CER) Evaluation
- Single Audio File Inference
- Prediction Export (CSV)
- Evaluation Report (JSON)

---

# Configuration

All training parameters can be modified from:

```
config.py
```

Configurable parameters include:

- Model Name
- Dataset Name
- Target Training Hours
- Batch Size
- Learning Rate
- Number of Epochs
- LoRA Configuration
- Output Directories
- Evaluation Settings

---

# Training Pipeline

```
IndicVoices-R Dataset
          │
          ▼
Dataset Preparation
          │
          ▼
Audio Resampling (16 kHz)
          │
          ▼
Whisper Feature Extraction
          │
          ▼
Whisper Large V3 Turbo
          │
          ▼
LoRA Fine-Tuning
          │
          ▼
Checkpoint Saving
          │
          ▼
Final LoRA Adapter
```

---

# Evaluation

Run:

```bash
python evaluate.py
```

The evaluation pipeline:

- Loads the trained LoRA adapter
- Evaluates on the test dataset
- Computes Word Error Rate (WER)
- Computes Character Error Rate (CER)
- Saves predictions and evaluation metrics

Evaluation outputs are stored in:

```
outputs/evaluation/
```

Generated files:

```
predictions.csv

evaluation_results.json
```

---

# Inference

Run inference on any audio file:

```bash
python infer.py path/to/audio.wav
```

The inference script performs:

- Audio Loading
- Feature Extraction
- Whisper Inference
- Transcript Generation
- Inference Time Measurement

---

# Output Structure

```
outputs/

├── checkpoints/
│
├── final_model/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── preprocessor_config.json
│   └── special_tokens_map.json
│
├── logs/
│
└── evaluation/
    ├── predictions.csv
    └── evaluation_results.json
```

---

# LoRA Configuration

| Parameter | Value |
|-----------|-------|
| Rank (r) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target Modules | q_proj, v_proj |

---

# Default Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 5 |
| Learning Rate | 1e-5 |
| Batch Size | 16 |
| Gradient Accumulation Steps | 2 |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.05 |

---

# Hardware Recommendation

Recommended Hardware:

- NVIDIA A100 (40 GB / 80 GB)

Supported Features:

- CUDA
- BF16 Mixed Precision
- FP16 Mixed Precision
- Gradient Checkpointing

---

# Future Improvements

Potential extensions include:

- Multi-language fine-tuning
- Streaming ASR
- ONNX Export
- TensorRT Optimization
- Quantized Inference
- Distributed Multi-GPU Training
- Batch Inference Optimization

---

# Notes

- This repository is designed for research and development on Whisper Large V3 Turbo using LoRA.
- The implementation follows a modular structure, making it easy to extend to additional Indic languages.
- Training, evaluation, and inference are separated into independent scripts for better maintainability.
- The project is optimized for GPU-based training and large-scale speech datasets.