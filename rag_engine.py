"""
RAG Engine - 社内ITヘルプデスク チャットボット
チャンク分割 → Embedding → ベクトル検索 → Claude生成
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import anthropic


class RAGEngine:
    def __init__(self, api_key: str, model_name: str = "claude-haiku-4-5-20251001"):
        """RAGエンジンの初期化"""
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_name = model_name

        # Embeddingモデル（ローカル・無料）
        self.embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        # チャンクとベクトルの保存先
        self.chunks = []
        self.chunk_vectors = None

    # ==================================================
    # ① チャンク分割
    # ==================================================
    def load_and_chunk(self, file_path: str, chunk_size: int = 300, overlap: int = 50):
        """
        FAQ文書を読み込み、セクション単位でチャンク分割する。
        '### Q:' を区切りとして使い、各FAQ項目を1チャンクにする。
        長すぎるチャンクはオーバーラップ付きで再分割する。
        """
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # '### Q:' でFAQ項目ごとに分割
        sections = text.split("### Q:")
        raw_chunks = []
        for section in sections:
            section = section.strip()
            if not section:
                continue
            # '## ' で始まるカテゴリ見出し行を除去
            lines = section.split("\n")
            cleaned_lines = [l for l in lines if not l.startswith("## ") and not l.startswith("# ")]
            cleaned = "\n".join(cleaned_lines).strip()
            if cleaned:
                raw_chunks.append("Q: " + cleaned)

        # 長すぎるチャンクを再分割（オーバーラップ付き）
        self.chunks = []
        for chunk in raw_chunks:
            if len(chunk) <= chunk_size:
                self.chunks.append(chunk)
            else:
                start = 0
                while start < len(chunk):
                    end = start + chunk_size
                    self.chunks.append(chunk[start:end])
                    start += chunk_size - overlap

        return len(self.chunks)

    # ==================================================
    # ② Embedding（ベクトル化）
    # ==================================================
    def build_index(self):
        """全チャンクをベクトル化してインデックスを構築"""
        if not self.chunks:
            raise ValueError("チャンクがありません。先に load_and_chunk() を呼んでください。")
        self.chunk_vectors = self.embedder.encode(self.chunks)
        return self.chunk_vectors.shape

    # ==================================================
    # ③ ベクトル検索
    # ==================================================
    def search(self, query: str, top_k: int = 3, threshold: float = 0.3):
        """
        質問をベクトル化し、コサイン類似度で上位チャンクを検索。
        閾値未満のチャンクは除外（ハルシネーション対策）。
        """
        if self.chunk_vectors is None:
            raise ValueError("インデックスがありません。先に build_index() を呼んでください。")

        query_vec = self.embedder.encode([query])[0]

        # コサイン類似度を計算
        similarities = []
        for i, chunk_vec in enumerate(self.chunk_vectors):
            cos_sim = np.dot(query_vec, chunk_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
            )
            similarities.append((i, float(cos_sim)))

        # スコア降順でソート → 閾値フィルタ → top_k件
        similarities.sort(key=lambda x: x[1], reverse=True)
        filtered = [(i, s) for i, s in similarities if s >= threshold]
        results = filtered[:top_k]

        return [
            {"chunk_id": i, "score": s, "text": self.chunks[i]}
            for i, s in results
        ]

    # ==================================================
    # ④ 拡張生成（Claude呼び出し）
    # ==================================================
    def generate(self, query: str, search_results: list) -> dict:
        """
        検索結果をプロンプトに埋め込んでClaudeに回答させる。
        知識ベースにない場合は断る設計。出典番号つき。
        """
        # 検索結果がない場合（閾値で全て除外された場合）
        if not search_results:
            return {
                "answer": "申し訳ありませんが、この質問に関する情報は社内FAQ知識ベースにありません。\nIT部門（内線: 2001）に直接お問い合わせください。",
                "sources": [],
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }

        # 知識ベースを出典番号付きで組み立て
        context_parts = []
        for i, r in enumerate(search_results, 1):
            context_parts.append(f"[出典{i}] {r['text']}")
        context = "\n\n".join(context_parts)

        prompt = f"""あなたは社内ITヘルプデスクのAIアシスタントです。
以下のルールを厳守してください:

1. 【知識ベース】の情報だけを使って回答すること
2. 知識ベースに答えがない場合は「この情報は社内FAQ知識ベースにありません。IT部門（内線: 2001）に直接お問い合わせください。」とだけ答えること
3. 推測や一般知識で補わないこと
4. 回答の末尾に、参照した出典番号を [出典1] のように明記すること
5. 丁寧で簡潔に回答すること

【知識ベース】
{context}

【質問】
{query}"""

        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )

        return {
            "answer": message.content[0].text,
            "sources": search_results,
            "usage": {
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
            },
        }

    # ==================================================
    # 一発で質問 → 回答（検索＋生成）
    # ==================================================
    def ask(self, query: str, top_k: int = 3, threshold: float = 0.3) -> dict:
        """質問を受けて、検索→生成→回答を一気通貫で実行"""
        search_results = self.search(query, top_k=top_k, threshold=threshold)
        result = self.generate(query, search_results)
        result["query"] = query
        return result
