# 🖥️ 社内ITヘルプデスク RAGチャットボット

社内FAQ文書をもとに問い合わせに回答するRAGチャットボットのPoC（概念実証）です。

## デモ

チャット画面で質問を入力すると、社内FAQ文書を検索し、関連情報をもとに回答します。

- 知識ベースにある質問 → 出典つきで回答
- 知識ベースにない質問 → 「情報がありません」と断る（ハルシネーション防止）

## アーキテクチャ

```
[FAQ文書 30件] → セクション単位チャンク分割 → Embedding(MiniLM 384次元) → ベクトルインデックス
                                                                                  ↓
[ユーザー質問] → Embedding → コサイン類似度で検索 → 閾値フィルタ → 上位チャンク取得
                                                                                  ↓
                                         プロンプト組み立て(出典番号付き) → Claude Haiku 生成 → 回答
```

### 技術スタック

| 要素 | 技術 |
|------|------|
| 生成モデル | Claude Haiku 4.5 (Anthropic API) |
| Embedding | paraphrase-multilingual-MiniLM-L12-v2 (ローカル・無料) |
| ベクトル検索 | NumPy (コサイン類似度) |
| UI | Streamlit |
| 言語 | Python 3.10+ |

### 設計判断

- **Embeddingをローカルモデルにした理由**: PoC段階ではコスト0で検証を回せる。本番ではVoyage AI等のAPIモデルに切り替える想定
- **ベクトルDBを使わなかった理由**: FAQ 30件（チャンク数30程度）ならNumPy配列で十分。10万件〜規模ではPinecone/pgvector等に置き換える
- **フレームワーク(LangChain等)を使わなかった理由**: RAGの内部構造を理解するため手組み。チャンク分割・類似度計算・閾値フィルタを自前で実装

## ハルシネーション対策（三重防御）

1. **スコア閾値フィルタ**: コサイン類似度が0.3未満のチャンクは除外（検索段階で門前払い）
2. **プロンプト制約**: 「知識ベースの情報だけで回答」「ない場合は断る」を明示的に指示
3. **出典明示**: 回答に `[出典1]` 等の参照番号をつけ、人間が検証可能に

## 評価結果

テストセット30件（通常22件 + 範囲外8件）で評価:

| 指標 | 結果 |
|------|------|
| 通常質問の正解率 | 95.5%（21/22） |
| ハルシネーション率 | 0.0%（0/8） |
| 対象外の拒否率 | 100%（8/8） |
| 1件あたりコスト | 約0.20円 |
| 月間コスト（3,000件想定） | 約592円 |

## セットアップ

### 1. リポジトリをクローン

```bash
git clone https://github.com/your-username/helpdesk-rag-bot.git
cd helpdesk-rag-bot
```

### 2. 仮想環境を作成・ライブラリインストール

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. APIキーを設定

```bash
cp .env.example .env
# .env を編集して ANTHROPIC_API_KEY を入力
```

または、アプリ起動後にサイドバーで直接入力できます。

### 4. アプリを起動

```bash
streamlit run app.py
```

ブラウザが自動で開き、チャット画面が表示されます。

### 5. 評価を実行（オプション）

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python evaluate.py
```

## プロジェクト構成

```
helpdesk-rag-bot/
├── README.md              # このファイル
├── requirements.txt       # 必要ライブラリ
├── .env.example           # APIキーのテンプレート
├── .gitignore             # Git除外設定
├── data/
│   └── helpdesk_faq.txt   # 社内FAQ文書（サンプル 30件）
├── app.py                 # Streamlit チャットUI
├── rag_engine.py          # RAGエンジン（チャンク・検索・生成）
└── evaluate.py            # テストセット自動評価
```

## 本番化に向けた改善点

- [ ] Embeddingモデルを Voyage AI (voyage-3-large, 1024次元) に切り替え
- [ ] NumPy → ベクトルDB (Pinecone / pgvector) に置き換え
- [ ] Azure OpenAI / AWS Bedrock でデータを自社テナント内に閉じる
- [ ] PII（個人識別情報）のマスキング処理を追加
- [ ] プロンプトのバージョン管理（日付・正解率のセット記録）
- [ ] チャット履歴を活用した会話コンテキスト対応
- [ ] FAQ文書の自動更新パイプライン


