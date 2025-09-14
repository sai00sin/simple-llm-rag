# llm/tokenizer_word.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import json, re
from typing import List, Dict

SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]

class WordTokenizer:
    """
    文字単位の最小Tokenizer。
    - 日本語でもUNKをほぼ出さない
    - Q/A/記号のbanが効きやすい
    """
    def __init__(self):
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3

    @staticmethod
    def _simple_wakati(text: str) -> List[str]:
        # 空白は1つに正規化して残す（句読点や記号も残す）
        text = re.sub(r"\s+", " ", text.strip())
        return list(text)

    def build(self, corpus_text: str, vocab_size: int = 8000):
        freqs = {}
        for tok in self._simple_wakati(corpus_text):
            freqs[tok] = freqs.get(tok, 0) + 1

        vocab = SPECIALS + [w for w, _ in sorted(freqs.items(), key=lambda kv: (-kv[1], kv[0]))]
        if len(vocab) > vocab_size:
            vocab = vocab[:vocab_size]

        self.stoi = {w: i for i, w in enumerate(vocab)}
        self.itos = {i: w for w, i in self.stoi.items()}

    def encode(self, text: str, add_specials: bool = True) -> List[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in self._simple_wakati(text)]
        return ([self.bos_id] + ids + [self.eos_id]) if add_specials else ids

    def decode(self, ids: List[int]) -> str:
        toks = [self.itos.get(int(i), "") for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return "".join(toks)

    def save(self, path: str):
        obj = {
            "stoi": self.stoi,
            "itos": {int(k): v for k, v in self.itos.items()},
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "WordTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        tok = cls()
        tok.stoi = {k: int(v) if isinstance(v, bool) else v for k, v in obj["stoi"].items()}
        tok.itos = {int(k): v for k, v in obj["itos"].items()}
        tok.pad_id = obj["pad_id"]; tok.bos_id = obj["bos_id"]; tok.eos_id = obj["eos_id"]; tok.unk_id = obj["unk_id"]
        return tok
