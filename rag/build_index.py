# -*- coding: utf-8 -*-
from __future__ import annotations
from .vectorizer import build_and_save

if __name__ == "__main__":
    build_and_save()
    print("[ok] built TF-IDF index -> ckpts/tfidf.pkl, ckpts/docs.json")
