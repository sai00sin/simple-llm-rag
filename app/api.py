# app/api.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import re
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from llm.generate import load_model
from rag.retrieve import Retriever

class AskReq(BaseModel):
    query: str
    max_new_tokens: int | None = 80
    force_mode: str | None = None  # "extractive" | "generative" | None

app = FastAPI(title="simple-llm-rag")

# lazy globals
_tokenizer = None
_model = None
_retriever = None

@app.on_event("startup")
def _load_all():
    global _tokenizer, _model, _retriever
    _tokenizer, _model = load_model()
    _retriever = Retriever()

@app.get("/health")
def health():
    return {"status": "ok"}

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
_PUNCT = "。！？!？"

def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def _strip_md(s: str) -> str:
    # Markdown見出し/箇条書き/コードフェンスを除去（軽め）
    s = re.sub(r"^#{1,6}\s*", "", s)     # 見出し記号
    s = re.sub(r"^[-*]\s*", "", s)       # 箇条書き
    s = re.sub(r"`{1,3}.*?`{1,3}", "", s)
    return s.strip()

def _sentences(text: str) -> list[str]:
    text = _normalize(text)
    parts = re.split(r"(?<=[。！？!?])", text)
    parts = [ _strip_md(p) for p in parts ]
    return [s.strip() for s in parts if s.strip()]

def _ends(s: str) -> str:
    s = s.strip()
    return s if s and s[-1] in _PUNCT else (s + "。")

def _clean_answer(s: str) -> str:
    s = _normalize(s)
    m = re.search(r"(?:^|\s)(?:Q|A|質問[:：]|回答[:：])", s)
    if m:
        s = s[:m.start()].strip()
    s = re.sub(r"^(?:A|回答)[:：]\s*", "", s)
    s = _strip_md(s)
    s = re.sub(r"^[ぁ-んァ-ン一-龥a-zA-Z0-9]\。?$", "", s).strip()
    return s

def _detect_category(q: str) -> str:
    q = _normalize(q)
    def has(*keys): return any(k in q for k in keys)
    if has("送料","配送料","配送費","運賃"): return "shipping"
    if has("返品","返金","交換","キャンセル"): return "returns"
    if has("支払い","決済","クレジット","振込","代引","代金引換"): return "payment"
    if has("発送","出荷","いつ届く","到着","納期"): return "fulfillment"
    if has("営業時間","受付時間","サポート","問い合わせ","窓口"): return "support"
    return "unknown"

def _extract_answer(category: str, ctx_items: list[tuple[str,str,float]]) -> str:
    joined = " ".join(txt for (_t, txt, _sc) in ctx_items)
    sents = _sentences(joined)

    def pick(keywords: list[str], must: list[str] | None = None, max_sents: int = 2) -> str:
        scored = []
        for s in sents:
            score = sum(1 for kw in keywords if re.search(kw, s))
            if score == 0:
                continue
            if must and not any(re.search(m, s) for m in must):
                continue
            scored.append((score, s))
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        if not scored:
            return ""
        top = [s for _, s in scored[:max_sents]]
        out = " ".join(_ends(_strip_md(t)) for t in top)
        return _normalize(out)

    if category == "shipping":
        return pick([r"送料", r"全国一律", r"無料", r"[0-9,]+円"], max_sents=2) or pick([r"送料"], max_sents=1)
    if category == "returns":
        s = pick([r"返品", r"未開封", r"未使用", r"日以内", r"お客様負担", r"初期不良", r"交換"], max_sents=2)
        if s: return s
        return pick([r"返品"], must=[r"日以内|未開封|未使用|負担|初期不良|交換"], max_sents=2)
    if category == "payment":
        return pick([r"クレジットカード", r"銀行振込", r"代金引換|代引"], max_sents=1)
    if category == "fulfillment":
        return pick([r"2営業日以内", r"発送", r"出荷"], max_sents=1)
    if category == "support":
        return pick([r"平日.*?10[:：]?00.*?17[:：]?00", r"受付時間", r"土日祝"], max_sents=1)
    return ""

# 妥当性チェック
def _ok_shipping(s: str) -> bool:
    return ("送料" in s) and (("円" in s) or ("無料" in s))
def _ok_returns(s: str) -> bool:
    return ("返品" in s) or (("未開封" in s) and ("未使用" in s)) or ("日以内" in s)
def _ok_payment(s: str) -> bool:
    return any(k in s for k in ["クレジットカード","銀行振込","代金引換","代引"])
def _ok_fulfillment(s: str) -> bool:
    return ("発送" in s or "出荷" in s) and ("営業日" in s or "日以内" in s)
def _ok_support(s: str) -> bool:
    return ("平日" in s and "10" in s and "17" in s) or ("受付時間" in s)

OK_MAP = {
    "shipping": _ok_shipping,
    "returns": _ok_returns,
    "payment": _ok_payment,
    "fulfillment": _ok_fulfillment,
    "support": _ok_support,
}

# ------------------------------------------------------------
# Main endpoint
# ------------------------------------------------------------
@app.post("/ask")
def ask(req: AskReq):
    # 1) 検索
    ctx_items = _retriever.topk(req.query, k=5)
    max_sim = max((sc for (_t,_x,sc) in ctx_items), default=0.0)

    # 2) 抽出 first（ただし条件を厳格化）
    category = _detect_category(req.query)
    extractive = _extract_answer(category, ctx_items)
    extractive_clean = _clean_answer(extractive)

    # --- 強制モード -----------------------------------------
    if req.force_mode == "extractive":
        answer = extractive_clean or "不明です。"
        return {"answer": answer, "context_titles": [t for (t,_,_) in ctx_items], "mode": "extractive-forced"}

    # 抽出を採用する条件：
    # - カテゴリが unknown ではない
    # - 類似度が十分高い（閾値は経験則、char-ngrams TF-IDFなら 0.06〜0.12 付近）
    # - かつカテゴリ妥当性チェックを満たす
    EXTRACT_OK = (
        category != "unknown" and
        max_sim >= 0.08 and
        extractive_clean and
        OK_MAP.get(category, lambda s: False)(extractive_clean)
    )

    if req.force_mode == "generative":
        EXTRACT_OK = False  # 強制で生成へ

    if EXTRACT_OK:
        return {
            "answer": extractive_clean,
            "context_titles": [t for (t,_,_) in ctx_items],
            "mode": "extractive",
            "max_sim": max_sim
        }

    # 3) 生成 second（必要時のみ）
    ctx_text = ""
    for i, (_title, txt, score) in enumerate(ctx_items, 1):
        ctx_text += f"[{i}] {_normalize(txt)}\n"

    prompt = (
        "あなたはFAQ回答アシスタントです。"
        "以下の『参考情報』に基づいて、ユーザーの『質問』に日本語で一文か二文で簡潔に答えてください。"
        "参考情報に無い内容は『不明です』と述べてください。\n\n"
        f"質問: {req.query}\n\n"
        f"参考情報:\n{ctx_text}\n"
        "回答:"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _model.to(device)

    prompt_ids = _tokenizer.encode(prompt, add_specials=True)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    ban_chars = ["Q","A",":","：","？","?"]
    ban_ids = [idx for ch in ban_chars if (idx := _tokenizer.stoi.get(ch)) is not None]
    if hasattr(_tokenizer, "unk_id"):
        ban_ids.append(_tokenizer.unk_id)

    with torch.no_grad():
        y = _model.generate(
            x,
            max_new_tokens=int(req.max_new_tokens or 60),
            temperature=0.0,
            top_k=None,
            eos_id=_tokenizer.eos_id if hasattr(_tokenizer, "eos_id") else None,
            ban_ids=ban_ids,
            repetition_penalty=1.1
        )

    full = y[0].tolist()
    gen_only = full[len(prompt_ids):]
    out = _tokenizer.decode(gen_only).strip()
    out = _clean_answer(out)
    sents = _sentences(out)
    answer = " ".join(_ends(s) for s in sents[:2]) if sents else out

    # 4) 最終バリデーション＆フォールバック
    gen_ok = True
    if category != "unknown":
        gen_ok = OK_MAP.get(category, lambda s: False)(answer)

    if (not answer) or len(answer) < 8 or ("？" in answer or "?" in answer) or (category != "unknown" and not gen_ok):
        # 類似度も低いなら不明で返す
        if max_sim < 0.05:
            answer = "不明です。"
        else:
            # それでも返せる文があれば抽出へ戻す
            answer = extractive_clean or "不明です。"
        mode = "generative-fallback"
    else:
        mode = "generative"

    return {
        "answer": answer,
        "context_titles": [t for (t,_,_) in ctx_items],
        "mode": mode,
        "max_sim": max_sim
    }
