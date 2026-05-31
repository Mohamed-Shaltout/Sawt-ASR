"""Evaluation CLI for ASR models."""

import argparse
import torch

from config import DataConfig, WhisperConfig, XLSRConfig, ConformerConfig
from data.tokenizer import CharTokenizer, BPETokenizer
from data.dataset import get_dataloaders
from models.whisper_model import WhisperModel
from models.xlsr_model import XLSRModel
from models.conformer_model import ConformerModel
from inference.transcriber import Transcriber
from data.features import LogMelFeatureExtractor, RawWaveformExtractor
from evaluation.metrics import ASRMetrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate Arabic ASR Models")
    parser.add_argument("--model", type=str, required=True, choices=["whisper", "xlsr", "conformer"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beam_search", action="store_true")
    parser.add_argument("--beam_width", type=int, default=5)
    args = parser.parse_args()

    data_config = DataConfig()
    data_config.batch_size = 1

    print(f"Loading {args.model.upper()} evaluation pipeline...")

    if args.model == "whisper":
        tokenizer = BPETokenizer(vocab_size=data_config.bpe_vocab_size)
        model_config = WhisperConfig()
        model_config.vocab_size = tokenizer.get_vocab_size()
        model = WhisperModel(model_config)
        feature_extractor = LogMelFeatureExtractor(
            sample_rate=data_config.sample_rate,
            n_mels=data_config.n_mels, n_fft=data_config.n_fft, hop_length=data_config.hop_length
        )
    elif args.model == "xlsr":
        tokenizer = CharTokenizer()
        model_config = XLSRConfig()
        model_config.vocab_size = tokenizer.get_vocab_size()
        model = XLSRModel(model_config)
        feature_extractor = RawWaveformExtractor(sample_rate=data_config.sample_rate)
    else: # conformer
        tokenizer = CharTokenizer()
        model_config = ConformerConfig()
        model_config.vocab_size = tokenizer.get_vocab_size()
        model = ConformerModel(model_config)
        feature_extractor = LogMelFeatureExtractor(
            sample_rate=data_config.sample_rate,
            n_mels=data_config.n_mels, n_fft=data_config.n_fft, hop_length=data_config.hop_length
        )

    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device))
    model.eval()

    transcriber = Transcriber(
        model=model,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        device=args.device,
        model_type=args.model,
        use_beam_search=args.beam_search,
        beam_width=args.beam_width
    )

    print("Loading validation dataset...")
    _, val_loader = get_dataloaders(data_config, tokenizer, args.model)
    dataset = val_loader.dataset

    metrics = ASRMetrics()
    references = []
    predictions = []

    print("Starting evaluation...")
    for idx in range(len(dataset)):
        item = dataset.dataset[idx]
        reference = item["sentence"]
        
        waveform = torch.from_numpy(item["audio"]["array"]).float()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            
        features = feature_extractor(waveform)
        if features.dim() == 2:
            features = features.unsqueeze(0)
            
        if args.model == "whisper":
            prediction = transcriber._transcribe_whisper(features)
        else:
            prediction = transcriber._transcribe_ctc(features)
            
        references.append(reference)
        predictions.append(prediction)
        
        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(dataset)} samples...")

    wer = metrics.compute_wer(references, predictions)
    cer = metrics.compute_cer(references, predictions)
    
    print("\n" + "="*40)
    print("EVALUATION RESULTS")
    print("="*40)
    print(f"Model: {args.model.upper()}")
    print(f"Test Samples: {len(dataset)}")
    print(f"WER: {wer * 100:.2f}%")
    print(f"CER: {cer * 100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    main()
