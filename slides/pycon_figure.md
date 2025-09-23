いいね、この図たちめっちゃ良い！エラー原因はだいたい「ノードの形指定とラベル内の()や<br/>の組み合わせ」「`flowchart TB` の行の直後に改行が無い扱い」「1行に複数記述」の3つ。
安全策として **角括弧＋引用（`id["テキスト"]`）** を使い、() をやめて `B×T` 表記に統一、各行は1文ずつに分解しています。全部そのまま貼り替えられる修正版を置きます。

---

### LLMとPyTorch関数の対応（学習と推論）—修正版

```mermaid
flowchart TD
  %% ===== Data =====
  subgraph Data["データ供給"]
    DS["Dataset"] --> DL["DataLoader"]
  end

  %% ===== Forward =====
  DL -. "ミニバッチ" .-> A["入力 Token IDs<br/>shape: B×T / dtype: long"]
  A --> B["Embedding<br/>nn.Embedding<br/>shape: B×T×d"]
  B --> C["Causal Self-Attention<br/>nn.MultiheadAttention"]
  C --> D["MLP（残差 + LayerNorm を内包）<br/>nn.Sequential / nn.Linear"]
  D --> E["Logits 出力<br/>shape: B×T×V"]

  %% ===== Training =====
  subgraph Train["学習 (Training)"]
    E --> F["Loss 計算<br/>F.cross_entropy"]
    F --> G["Backward<br/>autograd: loss.backward()"]
    G --> H["Optimizer 更新<br/>optim.Adam / SGD: step()"]
  end

  %% ===== Inference =====
  subgraph Infer["推論 (Sampling)"]
    E --> S["Softmax（温度）<br/>F.softmax"]
    S --> K{"Top-k を使う？"}
    K -- "はい" --> K1["上位 k に絞る<br/>torch.topk"]
    K -- "いいえ" --> S2["そのまま確率分布"]
    K1 --> M["サンプリング<br/>torch.multinomial"]
    S2 --> M
    M --> U["次トークンを末尾に追加<br/>（EOS か上限で停止）"]
    U -->|ループ| A
  end
```

---

### PyTorch基礎⑧: 学習ループまとめ（横）

```mermaid
flowchart LR
  IN["入力（B×T）"] --> FWD["Forward"]
  FWD --> LOSS["Loss（CrossEntropy）"]
  LOSS --> BWD["Backward（勾配計算）"]
  BWD --> STEP["Optimizer Step（更新）"]
  STEP --> FWD
```

### PyTorch基礎⑧: 学習ループ（縦・簡易）

```mermaid
flowchart TB
  A["入力（B×T）"] --> FWD["Forward"]
  FWD --> LOSS["Loss"]
  LOSS --> BWD["Backward"]
  BWD --> STEP["Optimizer Step"]
  STEP --> FWD
```

---

### LLM の全体像

```mermaid
flowchart TB
  TOK["Tokenizer（テキスト→ID）」"] --> EMB["Embedding（B×T×d）"]
  EMB --> ATT["Causal Self-Attention"]
  ATT --> MLP["MLP（FFN）"]
  MLP --> LOGITS["Logits（B×T×V）"]

  LOGITS -->|学習| LOSS["CrossEntropy Loss"]
  LOGITS -->|推論| SAMP["Softmax → Sampling"]
```

---

### ハイパーパラメータ

```mermaid
flowchart TB
  B["B: バッチサイズ"] --> SHAPE["テンソル形状"]
  T["T: シーケンス長"] --> SHAPE
  D["d: 埋め込み次元"] --> MODEL["モデル規模"]
  H["n_head: ヘッド数"] --> ATT["Attention 分割（d_h = d / n_head）"]
  L["n_layer: 層数"] --> DEPTH["深さ"]
  EPOCH["epochs"] --> TRAIN["学習ループ"]
  LR["lr: 学習率"] --> TRAIN
  DROPOUT["dropout"] --> REG["正則化"]

  SHAPE --> FWD["Forward"]
  MODEL --> FWD
  ATT --> FWD
  DEPTH --> FWD
  FWD --> TRAIN
  REG --> TRAIN
```

---

### 学習の仕組み（最小）

```mermaid
flowchart TB
  IN["(xb, yb)  // shapes: B×T"] --> FWD["Forward: logits, loss"]
  FWD --> LOSS["loss = CrossEntropy(logits, yb)"]
  LOSS --> ZG["opt.zero_grad()"]
  ZG --> BWD["loss.backward()"]
  BWD --> STEP["opt.step()"]
  STEP --> FWD
```

---

### Self-Attention（Q/K/V）

```mermaid
flowchart TB
  X["入力埋め込み X（B×T×d）"] --> QKV["線形写像で分割<br/>Q=XWq, K=XWk, V=XWv"]
  QKV --> SCO["スコア S=(Q·K^T)/√d_h + 因果マスク"]
  SCO --> WGT["Softmax で重み W"]
  WGT --> Y["出力 Y = W·V"]
  Y --> CONCAT["ヘッド結合 + 線形"]
  CONCAT --> OUT["次層へ"]
```

---

### RAG の全体像

```mermaid
flowchart TB
  Q["クエリ（質問）"] --> VEC["ベクトル化（TF-IDF など）"]
  DOCS["文書索引 X"] --> SIM["類似度計算（X · q）"]
  VEC --> SIM
  SIM --> TOPK["Top-k 取得"]
  TOPK --> PROMPT["文脈を前置してプロンプト化"]
  PROMPT --> GEN["LLM Generate"]
  GEN --> ANS["回答 JSON"]
```

---

### Prompt 統合

```mermaid
flowchart TB
  Q["質問: query"] --> JOIN["コンテキスト整形"]
  K1["doc#1 要旨"] --> JOIN
  K2["doc#2 要旨"] --> JOIN
  K3["doc#3 要旨"] --> JOIN
  JOIN --> PROMPT["最終プロンプト\n\n[参考]\n1) ...\n2) ...\n---\n質問: ...\n回答:"]
  PROMPT --> LLM["LLM 生成"]
  LLM --> OUT["回答 + 参考タイトル"]
```

---

## どこがダメだった？（よくある罠）

* `flowchart TB`/`LR` の **直後は必ず改行**。同じ行に最初のエッジを書くとパース失敗しがち。
* ノード形を `A[( ... )]` など **括弧で指定しているときに、ラベルにさらに () を入れる**と、ネスト判定でコケやすい。→ **`id["..."]` に統一**すると安全。
* `<>` は OK だが、テーマや拡張によっては `<br/>` が効かないことがある。今回はそのまま使用可。
* **1行に1文**（`A --> B` を連結しない）。サブグラフの `end` の前後は空行が安定。

必要なら、図の「形（角丸・円・サブルーチン）」を戻す版も作るよ。貼り替えてまだエラー出る箇所があったら、どのブロックか教えて。すぐ直す！
