import torch
import traceback
from config import WhisperConfig, XLSRConfig, ConformerConfig
from models.whisper_model import WhisperModel
from models.xlsr_model import XLSRModel
from models.conformer_model import ConformerModel

def run_test(name, test_fn):
    print(f"[{name}] Starting test...")
    try:
        test_fn()
        print(f"[{name}] ✅ Test passed!\n")
    except Exception as e:
        print(f"[{name}] ❌ Test failed!")
        traceback.print_exc()
        print("\n")

def test_whisper():
    config = WhisperConfig()
    model = WhisperModel(config)
    
    batch_size = 2
    n_mels = config.n_mels
    seq_len = 100
    
    # Random spectrogram
    features = torch.randn(batch_size, n_mels, seq_len)
    
    # Decoder tokens
    tokens = torch.randint(0, config.vocab_size, (batch_size, 20))
    lengths = torch.tensor([seq_len, seq_len // 2])
    
    logits = model(features, tokens, lengths)
    assert logits.shape == (batch_size, 20, config.vocab_size), f"Expected shape {(batch_size, 20, config.vocab_size)}, got {logits.shape}"

def test_xlsr():
    config = XLSRConfig()
    model = XLSRModel(config)
    
    batch_size = 2
    seq_len = 16000 # 1 second audio at 16kHz
    
    # Raw waveform
    features = torch.randn(batch_size, seq_len)
    lengths = torch.tensor([seq_len, seq_len // 2])
    
    logits, out_lengths = model(features, lengths)
    expected_dim = config.vocab_size
    assert logits.dim() == 3, f"Expected 3D tensor, got {logits.dim()}D"
    assert logits.shape[0] == batch_size, "Batch size mismatch"
    assert logits.shape[2] == expected_dim, f"Vocab size mismatch, expected {expected_dim}, got {logits.shape[2]}"
    assert out_lengths[0] > out_lengths[1], "Output lengths order mismatch"

def test_conformer():
    config = ConformerConfig()
    model = ConformerModel(config)
    
    batch_size = 2
    n_mels = config.n_mels
    seq_len = 100
    
    # Random spectrogram
    features = torch.randn(batch_size, n_mels, seq_len)
    lengths = torch.tensor([seq_len, seq_len // 2])
    
    logits, out_lengths = model(features, lengths)
    expected_dim = config.vocab_size
    assert logits.dim() == 3, f"Expected 3D tensor, got {logits.dim()}D"
    assert logits.shape[0] == batch_size, "Batch size mismatch"
    assert logits.shape[2] == expected_dim, f"Vocab size mismatch, expected {expected_dim}, got {logits.shape[2]}"
    assert out_lengths[0] > out_lengths[1], "Output lengths order mismatch"

if __name__ == "__main__":
    print("="*40)
    print("Running Architecture Tests")
    print("="*40)
    run_test("WhisperModel", test_whisper)
    run_test("XLSRModel", test_xlsr)
    run_test("ConformerModel", test_conformer)
    print("All tests completed.")
