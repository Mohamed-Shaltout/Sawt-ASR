<div align="center">
  <img src="https://raw.githubusercontent.com/gradio-app/gradio/main/guides/assets/logo.png" alt="Sawt-ASR Logo" width="100"/>
  <h1>🎙️ Sawt-ASR</h1>
  <p><strong>State-of-the-art Arabic Speech Recognition powered by Whisper, XLS-R, and HuBERT</strong></p>
  <p>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white" alt="PyTorch"></a>
  </p>
</div>

<hr>

## 📖 Overview

**Sawt-ASR** (*Sawt* meaning "voice/sound" in Arabic) is a comprehensive, open-source deep learning framework designed specifically for training, evaluating, and deploying Automatic Speech Recognition (ASR) models for the Arabic language.

This repository provides a unified pipeline comparing three cutting-edge architectures:
1. **Whisper-style Transformer** (Sequence-to-Sequence with Cross-Attention)
2. **XLS-R (Wav2Vec2)** (TCN Feature Encoder with CTC Loss)
3. **HuBERT** (Hidden-Unit BERT with CTC Loss)

## 📁 Repository Structure

The framework is highly modular, avoiding "spaghetti code" or scattered labs:

- `models/`: Neural network architecture implementations (Whisper, XLS-R, HuBERT) and components (Attention, Convolutions, Feed-Forward).
- `data/`: Dataset handling, audio utilities, feature extraction (Log-Mel vs. Raw Waveform), and tokenizers (BPE vs. Char).
- `training/`: Unified training loops, learning rate schedulers, and loss functions (CTC & Cross-Entropy).
- `inference/`: Efficient transcribers and decoders (Greedy & Beam Search).
- `evaluation/`: Metrics computation (WER, CER) utilizing `jiwer`.
- `app.py`: A vibrant, professional **Gradio Web Demo** that dynamically loads state-of-the-art pre-trained Arabic models from HuggingFace.

## 🚀 Quick Start

### Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/Mohamed-Shaltout/Sawt-ASR.git
cd Sawt-ASR
pip install -r requirements.txt
```

### Running the Web Demo

We provide a beautiful Gradio interface to transcribe audio instantly. The application dynamically pulls state-of-the-art pre-trained Arabic models from HuggingFace, ensuring highly accurate transcriptions right out of the box!

```bash
python app.py
```

*The UI lazy-loads models (Whisper, XLS-R, and HuBERT) to save VRAM and allows uploading audio or recording directly from your microphone!*

### Training a Model

You can train a model from scratch using the unified CLI:

```bash
python train.py --model hubert --epochs 50 --batch_size 16 --lr 1e-3
```

*(Options for `--model`: `whisper`, `xlsr`, `hubert`)*

### Evaluating a Checkpoint

```bash
python evaluate.py --model whisper --checkpoint checkpoints/best_whisper_model.pt
```

## 🧪 Architecture Comparison (Training Setup)

While the web demo pulls pre-trained HuggingFace models for instant results, you can train our custom architectures from scratch. Here is a breakdown of the included custom models:

| Model | Audio Input | Tokenizer | Decoder | Strengths |
| :--- | :--- | :--- | :--- | :--- |
| **Whisper** | Log-Mel Spectrogram | BPE | Autoregressive (Seq2Seq) | Context-aware, powerful language modeling. |
| **XLS-R** | Raw Waveform | Char-level | CTC | Fast inference, robust cross-lingual transfer. |
| **HuBERT**| Raw Waveform | Char-level | CTC | Disentangles acoustic units from raw speech for robust representations. |

## 🤝 Contributing
Contributions are always welcome! Feel free to open an issue or submit a Pull Request if you'd like to improve the models or add new features.

## 📜 License
This project is licensed under the [MIT License](LICENSE).

