# simple-llm-rag (最小サンプル)

GPT風の**超小型ミニ言語モデル**(PyTorch)で学習・推論し、**RAG(TF‑IDF)**でFAQ文書から関連コンテンツを取って回答を生成する最小構成です。  
学習データは `data/faq_pairs.txt`、検索用FAQは `data/faq_docs/*.md` に置きます。

> ※あくまで学習・RAGの流れを学ぶための**最小実装**です。実運用品質ではなく、CPUでも短時間で試せるサイズ・精度です。

---

## 1) セットアップ

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate

pip install -r requirements.txt
```

## 2) データを用意

- 学習(言語モデリング)用: `data/faq_pairs.txt`  
  「Q: ...\nA: ...」形式を1問1答で並べます（例は既に同梱）。
- 検索(RAG)用: `data/faq_docs/*.md`  
  FAQ本文を1ファイル1トピックで入れます（例は既に同梱）。

## 3) RAGのインデックス作成

```bash
python -m rag.build_index
```
- 生成物: `ckpts/tfidf.pkl`（TF‑IDFベクトライザ＋行列）と `ckpts/docs.json`（文書本文）

## 4) LLMの学習（超小型）

```bash
python -m llm.train
```
- 生成物:
  - `ckpts/tokenizer.json`（語彙）
  - `ckpts/llm.pt`（学習済みパラメータ: state_dict, vocab_size, block_size など）

> CPUでも数十秒〜数分で終わる想定（データ・PCによる）。

## 5) 生成の単体テスト（任意）

```bash
python -m llm.generate --prompt "質問: 送料は？\n参考情報: [1] 送料は全国一律..." --max_new_tokens 60
```

## 6) APIを起動（RAG + LLMで回答）

```bash
uvicorn app.api:app --reload
```

### 呼び出し例
```bash
curl -X POST "http://127.0.0.1:8000/ask"   -H "Content-Type: application/json"   -d '{"query": "返品できますか？"}'
```

---

## ディレクトリ構成

```
simple-llm-rag/
  ├─ app/
  │   └─ api.py               # FastAPI: /ask で RAG → LLM 生成
  ├─ llm/
  │   ├─ model.py             # 超小型 GPT (Decoderのみ)
  │   ├─ tokenizer_word.py    # 簡易Tokenizer
  │   ├─ train.py             # 学習スクリプト
  │   └─ generate.py          # 推論スクリプト
  ├─ rag/
  │   ├─ vectorizer.py        # TF‑IDFのfit/save/load
  │   ├─ build_index.py       # data/faq_docs からインデックス作成
  │   └─ retrieve.py          # 検索ユーティリティ
  ├─ data/
  │   ├─ faq_pairs.txt        # 学習用Q&Aテキスト
  │   └─ faq_docs/            # 検索用ドキュメント群
  ├─ ckpts/                   # 学習・インデックスの生成物
  └─ requirements.txt
```

---

## 設計の超要約

- **学習(LLM):** Q&Aを「次トークン予測」のLM学習に変換して軽く学習（超小型Transformer）。
- **RAG:** ユーザーの質問からTF‑IDFで類似FAQを上位k件取得して**参考情報**に。
- **生成:** 「質問＋参考情報」をプロンプト化 → ミニGPTで数十トークン生成。  
  参考情報にない内容は**“不明です”**と返す指示を埋め込み、暴走を抑制。

---

## よくある質問

- **精度が低い/言い回しが変:**  
  LLMサイズ・学習エポック・データ量が極小のためです。`n_layer/n_head/n_embd/epochs` を増やす、データを増やすと改善します。
- **学習が遅い:**  
  `block_size/batch_size` を下げる。CPUのみの場合は特に小さく。
- **日本語分かち:**  
  最小実装として空白ベースの疑似分かち。将来はMeCab等に差し替え可（Tokenizer内にフックを定義）。

---

## ライセンス

Public Domain / MIT相当（自由に改変・商用可、無保証）。

## テストパターン

### 通常：条件を満たせば抽出、満たさなければ生成
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"query":"返品できますか？"}'

### 強制的に生成ルートへ
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"query":"返品できますか？", "force_mode":"generative"}'

### 強制的に抽出ルートへ（デバッグ用）
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"query":"返品できますか？", "force_mode":"extractive"}'

