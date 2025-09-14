# rag/vectorizer.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
import joblib, json
from typing import Tuple, List
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
CKPTS = ROOT / "ckpts"

def _load_docs() -> Tuple[list[str], list[str]]:
    docs_dir = ROOT / "data" / "faq_docs"
    paths = sorted([p for p in docs_dir.glob("*.md")])
    titles, texts = [], []
    for p in paths:
        t = p.stem
        body = p.read_text(encoding="utf-8")
        titles.append(t)
        texts.append(body)
    return titles, texts

def build_and_save():
    titles, texts = _load_docs()
    # 日本語向けに 文字 N-gram を使用
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=8000
    )
    X = vec.fit_transform(texts)  # csr_matrix
    CKPTS.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "X": X}, CKPTS / "tfidf.pkl")
    with open(CKPTS / "docs.json", "w", encoding="utf-8") as f:
        json.dump({"titles": titles, "texts": texts}, f, ensure_ascii=False, indent=2)

def load_index():
    obj = joblib.load(CKPTS / "tfidf.pkl")
    vec, X = obj["vectorizer"], obj["X"]
    with open(CKPTS / "docs.json", "r", encoding="utf-8") as f:
        docs = json.load(f)
    return vec, X, docs
