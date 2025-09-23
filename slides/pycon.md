---
marp: true
paginate: true
size: 16:9
style: |
  section { padding: 36px; }
  h1 { font-size: 1.6rem; }
  h2 { font-size: 1.35rem; }
  h3 { font-size: 1.05rem; margin: 8px 0; }
  .two-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }  /* 半分半分 */
  .small code { font-size: .82rem; line-height: 1.3; }
  .scroll code { max-height: 320px; overflow-y: auto; display: block; }
  pre code { white-space: pre-wrap; word-break: break-word; }
---

# ゼロから作る自作LLM  
ゼロから作る自作LLM：PyTorch実装とRAG連携入門

---

# 自己紹介

**井上 幸信** / フロントエンジニア

- 趣味: 格闘技（アマレス・柔術・MMA）🥋 いま1勝を目指してます  
- 音楽: 黒夢が大好き。最近の復活ライブに行きました 🎤

---

# 想定対象 / 前提

- Python経験あり、AIは初めて  
- toyサイズで内部の流れを掴む  
- 外部APIに依存しない最小構成

---

# ゴール

- 最小構成の **LLM** と **RAG** を理解  
- **手元で再現**できる状態になる  
- 合言葉：テンソルの形 **(B, T, d)**

---

# アジェンダ

1. プロジェクト構成と実行ステップ  
2. **PyTorch基礎（デモ込み）**  
3. LLMの仕組み  
4. RAGの仕組み  
5. まとめ

---

# プロジェクト構成（フォルダと役割）

```

data/        # 学習テキスト・FAQ文書
llm/         # LLM本体 (tokenizer, model, train, generate)
rag/         # RAG (vectorizer, retrieve, build\_index)
app/         # FastAPIアプリ (api.py)
ckpts/       # 学習済みや索引の保存先

````

---

# ステップ 1: データを用意

- 学習用: `data/faq_pairs.txt`（Q:... / A:... を1問1答で）  
- 検索用: `data/faq_docs/*.md`（1ファイル1トピック）

---

# ステップ 2: RAG のインデックス作成

```bash
python -m rag.build_index
````

生成物:

* `ckpts/tfidf.pkl`（TF-IDFベクトライザ＋行列）
* `ckpts/docs.json`（文書本文）

---

# ステップ 3: LLM の学習（toyサイズ）

```bash
python -m llm.train
```

生成物:

* `ckpts/tokenizer.json`（語彙）
* `ckpts/llm.pt`（学習済みモデル）

---

# ステップ 4: 生成の単体テスト（任意）

```bash
python -m llm.generate \
  --prompt "質問: 送料は？\n参考情報: [1] 送料は全国一律..." \
  --max_new_tokens 60
```

---

# ステップ 5: API起動（RAG + LLM）

```bash
uvicorn app.api:app --reload
```

---

# ステップ 6: API呼び出し例（curl）

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"query": "返品できますか？"}'
```

→ RAGで検索 → LLMで生成 → JSONで返る

---

# PyTorchとは？

* **Tensor**: NumPy配列のGPU版（shape, dtypeを持つ）
* **autograd**: 計算グラフを自動で構築し、逆伝播を計算
* **nn.Module**: モデルをクラスとして定義（forwardを実装）
* **Optimizer**: パラメータを更新（SGD, Adamなど）
* **DataLoader**: データをミニバッチに分割して供給

---

# PyTorch基礎①: Tensor

```python
import torch
x = torch.tensor([[1,2],[3,4]], dtype=torch.float32)
print(x.shape)   # torch.Size([2, 2])
print(x.dtype)   # torch.float32
print(x.device)  # cpu or cuda
```

* NumPyと似ているが、**GPU上で動く**
* shape と dtype が大事

---

# PyTorch基礎②: autograd

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)  # -> 4.0
```

* `requires_grad=True` で **自動微分**
* `.backward()` の戻り値は None（勾配は grad に保存）

---

# PyTorch基礎③: nn.Module

```python
import torch.nn as nn
class Twice(nn.Module):
    def forward(self, x): return 2*x

m = Twice()
print(m(torch.tensor([3.0])))  # -> tensor([6.])
```

* `nn.Module` を継承して **forward** を定義
* 呼び出しは `__call__` → `forward`

---

# PyTorch基礎④: Dataset & DataLoader

```python
from torch.utils.data import Dataset, DataLoader

class ToyDS(Dataset):
    def __getitem__(self, i): return torch.tensor([i]), torch.tensor([i+1])
    def __len__(self): return 10

dl = DataLoader(ToyDS(), batch_size=2, shuffle=True)
for xb, yb in dl:
    print(xb, yb)  # (B,T)
    break
```

* **Dataset**: 個別データを返す
* **DataLoader**: ミニバッチ供給

---

# PyTorch基礎⑤: Optimizer

```python
import torch, torch.nn as nn, torch.nn.functional as F
m = nn.Linear(4,2)
opt = torch.optim.Adam(m.parameters(), lr=1e-2)

x = torch.randn(3,4)
y = torch.tensor([0,1,1])
loss = F.cross_entropy(m(x), y)

opt.zero_grad()
loss.backward()
opt.step()
```

* **Forward → Loss → Backward → Step**
* これが学習ループの基本形

---

# PyTorch基礎: 学習ループ（図）

```mermaid
flowchart TB
  IN["入力 (B×T)"] --> FWD["Forward"]
  FWD --> LOSS["Loss (CrossEntropy)"]
  LOSS --> BWD["Backward (勾配計算)"]
  BWD --> STEP["Optimizer Step (更新)"]
  STEP --> FWD
```

---

# LLMとは？

- **Large Language Model**（大規模言語モデル）
- 大量のテキストから **次の単語を予測する** ことで学習
- Transformer 構造（Attention, MLP の積み重ね）
- 応用: 翻訳・要約・対話・コード生成

「**次の単語予測器**」と捉えればシンプル

---

# LLMとPyTorch関数の対応（学習）

* nn.Embedding → Tokenizer & Embedding
* nn.MultiheadAttention → Self-Attention（因果マスク）
* nn.Linear, nn.Sequential → MLP & 出力(Logits)
* F.cross\_entropy → Loss（誤差計算）
* optim.Adam / SGD → Optimizer（学習の更新）
* Dataset, DataLoader → 学習データの供給
* autograd (backward) → 勾配計算

---

# LLMとPyTorch関数の対応（推論）

* nn.Embedding → Tokenizer & Embedding
* nn.MultiheadAttention → Self-Attention
* nn.Linear → Logits 出力（B×T×V）
* F.softmax → 確率分布に変換（温度調整）
* torch.multinomial / top-k → 次トークンをサンプリング
* model.eval() / torch.no\_grad() → 推論モード

---

# Tokenizer & Embedding

<div class="two-cols small">
<div>

#### 利用例

```python
ids = tok.encode("こんにちは", add_specials=True)
idx = torch.tensor([ids], dtype=torch.long)
T = idx.size(1); pos = torch.arange(T)
x = model.tok_emb(idx) + model.pos_emb(pos)[None, :, :]
print(x.shape)  # (1,T,d)
```

</div>
<div class="scroll">

#### 定義抜粋（llm/tokenizer\_word.py）

```python
def encode(self, text: str, add_specials: bool = True) -> List[int]:
    ids = [self.stoi.get(t, self.unk_id) for t in self._simple_wakati(text)]
    return ([self.bos_id] + ids + [self.eos_id]) if add_specials else ids
```

#### 定義抜粋（llm/model.py）

```python
pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
```

</div>
</div>

---

# Self-Attention（概念）

* 単語同士の関連度を学習
* 因果マスクで未来を見ない
* softmaxで重み付け → 重み付き和

---

# Self-Attention（重みの中身を確認）

<div class="two-cols small">
<div>

#### 利用例

```python
h = model.blocks[0].attn
B, T, C = x.size(); dh = C // h.n_head

k = h.key(x).view(B, T, h.n_head, dh).transpose(1, 2)
q = h.query(x).view(B, T, h.n_head, dh).transpose(1, 2)
v = h.value(x).view(B, T, h.n_head, dh).transpose(1, 2)

att = torch.softmax(
    (q @ k.transpose(-2, -1)) / (dh ** 0.5)
      .masked_fill(h.mask[:, :, :T, :T] == 0, -float("inf")),
    dim=-1
)
print(att.shape)  # (B,h,T,T)
```

</div>
<div class="scroll">

#### 定義抜粋（llm/model.py）

```python
att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
att = F.softmax(att, dim=-1)
y   = att @ v
```

</div>
</div>

---

# Self-Attention（図）

```mermaid
flowchart TB
  X["入力埋め込み X（B×T×d）"] --> QKV["Q=XWq, K=XWk, V=XWv"]
  QKV --> SCO["スコア S=(Q·K^T)/√d_h + マスク"]
  SCO --> WGT["Softmax で重み W"]
  WGT --> Y["Y = W·V"]
  Y --> CONCAT["ヘッド結合 + 線形"]
  CONCAT --> OUT["次層へ"]
```

---

# Block（残差 + MLP）

### 利用例（デモで叩くコード）

```python
x2 = model.blocks[0](x)  # 1ブロック通す
print(x2.shape)          # (1,T,d)
```

### 定義元抜粋（`llm/model.py` / Block）

```python
def forward(self, x):
    x = x + self.attn(self.ln1(x))
    x = x + self.mlp(self.ln2(x))
    return x
```

---

# Logits & Loss（次トークン予測）

<div class="two-cols small">
<div>

#### 利用例

```python
inp = idx[:, :-1]
tgt = idx[:, 1:]

logits, loss = model(inp, targets=tgt)
print(logits.shape)         # (B,T-1,V)
print(float(loss.item()))
```

</div>
<div class="scroll">

#### 定義抜粋（llm/model.py）

```python
logits = self.head(x)  # (B,T,vocab)

loss = None
if targets is not None:
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1)
    )
return logits, loss
```

</div>
</div>

---

# Sampling（生成）

<div class="two-cols small">
<div>

#### 利用例

```python
seed = torch.tensor([tok.encode("返品できますか？", True)])
out  = model.generate(
    seed, max_new_tokens=60,
    temperature=0.9, top_k=40, eos_id=tok.eos_id
)
print(tok.decode(out[0].tolist()))
```

</div>
<div class="scroll">

#### 定義抜粋（llm/model.py）

```python
idx_cond = idx[:, -self.block_size:]
logits, _ = self(idx_cond)
logits = logits[:, -1, :] / max(temperature, 1e-6)

# (省略) ban_ids / repetition_penalty / top_k などの処理

probs = F.softmax(logits, dim=-1)
next_id = torch.multinomial(probs, num_samples=1)
idx = torch.cat([idx, next_id], dim=1)

if eos_id is not None and int(next_id.item()) == eos_id:
    break
```

</div>
</div>

---

# LLM の全体像（図）

```mermaid
flowchart TB
  TOK["Tokenizer"] --> EMB["Embedding (B×T×d)"]
  EMB --> ATT["Causal Self-Attention"]
  ATT --> MLP["MLP (FFN)"]
  MLP --> LOGITS["Logits (B×T×V)"]

  LOGITS -->|学習| LOSS["CrossEntropy Loss"]
  LOGITS -->|推論| SAMP["Softmax → Sampling"]
```

---

# ハイパーパラメータ（表）

| 項目       | 意味            | 例    |
| -------- | ------------- | ---- |
| B        | バッチサイズ        | 16   |
| T        | シーケンス長        | 64   |
| d        | 埋め込み次元        | 128  |
| n\_head  | Attentionヘッド数 | 2    |
| n\_layer | 層数            | 2    |
| epochs   | 学習周回数         | 8    |
| lr       | 学習率           | 3e-3 |
| dropout  | 正則化率          | 0.1  |

---

# ハイパーパラメータ（コード）

```python
block_size = 64
batch_size = 16
n_layer, n_head, n_embd = 2, 2, 128
dropout, epochs, lr = 0.1, 8, 3e-3
device = "cuda" if torch.cuda.is_available() else "cpu"
```

---

# RAGとは？

- **Retrieval-Augmented Generation**
- 外部知識を検索して、生成の前に前置する
- ハルシネーションを減らし、**最新・正確な情報**を反映できる

```mermaid
flowchart LR
  Q["質問"] --> RET["検索 (Retriever)"]
  RET --> PROMPT["プロンプトへ文脈を追加"]
  PROMPT --> GEN["生成 (LLM)"]
  GEN --> A["回答"]

---

# RAG の全体像（このリポジトリ準拠）

```mermaid
flowchart TB
  Q["質問 (query)"] --> RET["Retriever.topk()"]
  DOCS["docs.json (タイトル+本文)"] --> RET
  RET --> PROMPT["参考文書を前置してプロンプト化"]
  PROMPT --> LLM["toy LLM (llm.generate)"]
  LLM --> ANS["回答 JSON (api.py)"]
````

---

# 検索の工夫（Retriever）

<div class="two-cols small">
<div>

* **文字 n-gram TF-IDF**

  * 2〜4文字単位で分割
  * 日本語の表記ゆれに強い
* **同義語拡張**

  * クエリに関連語を追い足す
  * 「送料」→「配送料/運賃/無料」も含め検索
* **Top-k**

  * スコア順に上位 k 件を返す

</div>
<div class="scroll">

```python
# rag/retrieve.py
expansions = {
  "送料": ["配送料","配送費","運賃","無料"],
  "返品": ["返金","交換","キャンセル"],
  ...
}
q = query
for key, words in expansions.items():
    if key in query:
        q += " " + " ".join(words)

q_vec = self.vec.transform([q])
sims  = (self.X @ q_vec.T).toarray().ravel()
idx   = np.argsort(-sims)[:k]
```

</div>
</div>

---

# 類似度って何？（直感だけ）

* テキストをベクトルに変換し、**向きの近さ**を見る
* 似ているほど角度が小さく、cos 値が 1 に近づく

$$
\text{cosine}(q,d)=\frac{q\cdot d}{\lVert q\rVert\ \lVert d\rVert}
$$

---

# Prompt統合（シンプル版）

```mermaid
flowchart TB
  Q["質問"] --> JOIN["Retriever の doc1..k を整形"]
  DOCS["タイトル + 本文冒頭"] --> JOIN
  JOIN --> PROMPT["最終プロンプト\n\n[参考]\n1) ...\n2) ...\n---\n質問: ...\n回答:"]
  PROMPT --> LLM["LLM 生成"]
  LLM --> OUT["回答 (＋参考タイトル)"]
```

---

# しきい値 τ（ハルシ回避）


```mermaid
flowchart TB
  S["max_sim（Top-kの最大）」] --> D{"max_sim ≥ τ"}
  D -->|Yes| G["前置して生成"]
  D -->|No| N["不明で返す"]
````

* 例：τ=0.18（データで校正）
* **No** なら「資料不足。推測しない」

---

# まとめ

* PyTorchの基礎を押さえれば怖くない
* LLMは PyTorch で数十行
* RAGは「検索を前置」するだけ
* **printデバッグ**で中身を見れば理解が深まる
