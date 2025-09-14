# rag/retrieve.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
from .vectorizer import load_index

class Retriever:
    def __init__(self):
        self.vec, self.X, self.docs = load_index()

    def topk(self, query: str, k: int = 3):
        # 同義語を少しだけ展開して検索を安定化
        expansions = {
            "送料": ["配送料", "配送費", "運賃", "無料"],
            "返品": ["返金", "交換", "キャンセル"],
            "支払い": ["決済", "クレジットカード", "銀行振込", "代金引換", "代引"],
            "発送": ["出荷", "到着", "納期"]
        }
        q = query
        for key, words in expansions.items():
            if key in query:
                q += " " + " ".join(words)

        q_vec = self.vec.transform([q])
        sims = (self.X @ q_vec.T).toarray().ravel()  # shape (N,)
        idx = np.argsort(-sims)[:k]
        titles = [self.docs["titles"][i] for i in idx]
        texts  = [self.docs["texts"][i] for i in idx]
        scores = [float(sims[i]) for i in idx]
        return list(zip(titles, texts, scores))
