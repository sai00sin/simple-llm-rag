# -*- coding: utf-8 -*-
from __future__ import annotations
import json, torch, random
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from .tokenizer_word import WordTokenizer
from .model import MiniGPT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "faq_pairs.txt"
CKPTS = ROOT / "ckpts"
CKPTS.mkdir(exist_ok=True)

# ハイパーパラメータ（CPUでも動く極小値）
block_size = 64
batch_size = 16
n_layer = 2
n_head  = 2
n_embd  = 128
dropout = 0.1
epochs  = 8
lr      = 3e-3
device  = "cuda" if torch.cuda.is_available() else "cpu"

def build_corpus() -> str:
    # QとAをテキストLM学習しやすい形式に整形
    text = (DATA.read_text(encoding="utf-8")
            .replace("\\r\\n", "\\n").replace("\\r", "\\n"))
    # 1問1答を素直に連結（最小実装）
    return text

class LMDataset(Dataset):
    def __init__(self, ids, block_size: int):
        self.ids = ids
        self.block = block_size
    def __len__(self):
        return max(1, len(self.ids) - self.block)
    def __getitem__(self, i):
        x = self.ids[i:i+self.block]
        y = self.ids[i+1:i+self.block+1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def main():
    print(f"[info] reading {DATA}")
    corpus = build_corpus()

    tok = WordTokenizer()
    tok.build(corpus, vocab_size=4000)

    ids = tok.encode(corpus, add_specials=False)
    if len(ids) < block_size + 1:
        # データが極端に少ない場合は水増し
        ids = (ids * ((block_size + 1) // max(1, len(ids)) + 1))[: (block_size + 1) * 4]

    ds = LMDataset(ids, block_size)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = MiniGPT(vocab_size=len(tok.stoi), block_size=block_size,
                    n_layer=n_layer, n_head=n_head, n_embd=n_embd, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    print(f"[info] tokens={len(tok.stoi)} samples={len(ds)} batch_size={batch_size} device={device}")
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            _, loss = model(xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch={epoch} loss={total/len(dl):.4f}")

    # 保存
    tok.save(str(CKPTS / "tokenizer.json"))
    torch.save({
        "state_dict": model.state_dict(),
        "vocab_size": len(tok.stoi),
        "block_size": block_size,
        "cfg": {"n_layer": n_layer, "n_head": n_head, "n_embd": n_embd, "dropout": dropout}
    }, CKPTS / "llm.pt")
    print(f"[ok] saved -> {CKPTS / 'tokenizer.json'} , {CKPTS / 'llm.pt'}")

if __name__ == "__main__":
    main()
