# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, torch, json
from pathlib import Path
from .tokenizer_word import WordTokenizer
from .model import MiniGPT

ROOT = Path(__file__).resolve().parents[1]
CKPTS = ROOT / "ckpts"

def load_model():
    ckpt = torch.load(CKPTS / "llm.pt", map_location="cpu")
    tok = WordTokenizer.load(str(CKPTS / "tokenizer.json"))
    model = MiniGPT(vocab_size=ckpt["vocab_size"], block_size=ckpt["block_size"], **ckpt.get("cfg", {}))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return tok, model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=50)
    args = ap.parse_args()

    tok, model = load_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    ids = tok.encode(args.prompt, add_specials=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    out = tok.decode(y[0].tolist())
    print(out)

if __name__ == "__main__":
    main()
