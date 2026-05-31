"""Text tokenization for Arabic ASR models."""

import re
from typing import List, Optional
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

class ArabicTextNormalizer:
    """
    Normalizes Arabic text to reduce character sparsity and handle orthographic variations.
    Critical for fair WER/CER evaluation.
    """
    def __call__(self, text: str) -> str:
        # Remove diacritics (Tashkeel)
        text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
        
        # Unify variations of Hamza on Alef to bare Alef
        text = re.sub(r'[أإآ]', 'ا', text)
        
        # Unify Taa Marbutah to Haa
        text = re.sub(r'ة', 'ه', text)
        
        # Unify Alif Maqsura to Yaa
        text = re.sub(r'ى', 'ي', text)
        
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

class CharTokenizer:
    """
    Character-level tokenizer for CTC models (XLS-R, Conformer).
    Index 0 is explicitly reserved for <blank> token for PyTorch CTCLoss.
    """
    def __init__(self, vocab: Optional[List[str]] = None):
        self.normalizer = ArabicTextNormalizer()
        self.blank_token = "<blank>"
        self.unk_token = "<unk>"
        self.pad_token = "<pad>"
        
        # Standard Arabic alphabet + space + special tokens
        default_vocab = [
            self.blank_token, self.unk_token, self.pad_token, " ",
            "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض",
            "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
            "ء", "ئ", "ؤ" # Note: أإآ, ة, ى are normalized away
        ]
        
        self.vocab = vocab if vocab is not None else default_vocab
        self.char2idx = {char: idx for idx, char in enumerate(self.vocab)}
        self.idx2char = {idx: char for char, idx in self.char2idx.items()}
        
        self.blank_token_id = self.char2idx[self.blank_token]
        self.unk_token_id = self.char2idx[self.unk_token]
        self.pad_token_id = self.char2idx[self.pad_token]

    def encode(self, text: str, normalize: bool = True) -> List[int]:
        if normalize:
            text = self.normalizer(text)
        return [self.char2idx.get(c, self.unk_token_id) for c in text]

    def decode(self, token_ids: List[int], remove_special: bool = True) -> str:
        chars = []
        for idx in token_ids:
            if remove_special and idx in [self.blank_token_id, self.pad_token_id, self.unk_token_id]:
                continue
            chars.append(self.idx2char.get(idx, ""))
        return "".join(chars)

    def get_vocab_size(self) -> int:
        return len(self.vocab)


class BPETokenizer:
    """
    BPE tokenizer for Whisper-style Seq2Seq model.
    """
    def __init__(self, vocab_size: int = 1500):
        self.normalizer = ArabicTextNormalizer()
        self.vocab_size = vocab_size
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
        self.tokenizer = Tokenizer(BPE(unk_token=self.unk_token))
        self.tokenizer.pre_tokenizer = Whitespace()

    def train_from_iterator(self, text_iterator):
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens
        )
        
        def normalized_iterator():
            for text in text_iterator:
                yield self.normalizer(text)
                
        self.tokenizer.train_from_iterator(normalized_iterator(), trainer=trainer)
        
        self.pad_token_id = self.tokenizer.token_to_id(self.pad_token)
        self.bos_token_id = self.tokenizer.token_to_id(self.bos_token)
        self.eos_token_id = self.tokenizer.token_to_id(self.eos_token)

    def encode(self, text: str, normalize: bool = True, add_special_tokens: bool = True) -> List[int]:
        if normalize:
            text = self.normalizer(text)
        
        encoding = self.tokenizer.encode(text)
        ids = encoding.ids
        
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
            
        return ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def save(self, path: str):
        self.tokenizer.save(path)

    def load(self, path: str):
        self.tokenizer = Tokenizer.from_file(path)
        self.pad_token_id = self.tokenizer.token_to_id(self.pad_token)
        self.bos_token_id = self.tokenizer.token_to_id(self.bos_token)
        self.eos_token_id = self.tokenizer.token_to_id(self.eos_token)

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()
