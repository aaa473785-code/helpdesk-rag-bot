"""
社内ITヘルプデスク RAGチャットボット - Streamlit UI
"""

import os
import streamlit as st
from rag_engine import RAGEngine

# ==================================================
# ページ設定
# ==================================================
st.set_page_config(
    page_title="社内ITヘルプデスク AI",
    page_icon="🖥️",
    layout="centered",
)

# ==================================================
# サイドバー
# ==================================================
with st.sidebar:
    st.title("⚙️ 設定")

    # APIキー入力
    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        help="sk-ant- で始まるAPIキーを入力してください",
    )

    st.divider()

    # 検索パラメータ
    st.subheader("検索パラメータ")
    top_k = st.slider("検索件数 (top_k)", 1, 5, 3)
    threshold = st.slider("類似度の閾値", 0.0, 1.0, 0.3, 0.05,
                          help="この値未満のチャンクは除外されます（ハルシネーション対策）")

    st.divider()

    # システム情報
    st.subheader("📊 システム情報")
    if "total_tokens" not in st.session_state:
        st.session_state.total_tokens = {"input": 0, "output": 0}

    total = st.session_state.total_tokens
    total_cost = (total["input"] / 1_000_000 * 1) + (total["output"] / 1_000_000 * 5)
    st.caption(f"累計入力: {total['input']} トークン")
    st.caption(f"累計出力: {total['output']} トークン")
    st.caption(f"累計コスト: ${total_cost:.4f}（約{total_cost * 150:.2f}円）")

    st.divider()
    st.caption("モデル: Claude Haiku 4.5")
    st.caption("Embedding: MiniLM-L12-v2 (384次元)")
    st.caption("FAQ: 30件の社内ITヘルプデスク文書")

# ==================================================
# RAGエンジン初期化（キャッシュ）
# ==================================================
@st.cache_resource
def init_engine(api_key: str):
    """RAGエンジンの初期化（FAQ読み込み・インデックス構築）をキャッシュ"""
    engine = RAGEngine(api_key=api_key)

    # FAQ文書の読み込みとチャンク分割
    faq_path = os.path.join(os.path.dirname(__file__), "data", "helpdesk_faq.txt")
    num_chunks = engine.load_and_chunk(faq_path)

    # インデックス構築（Embedding）
    shape = engine.build_index()

    return engine, num_chunks, shape

# ==================================================
# メイン画面
# ==================================================
st.title("🖥️ 社内ITヘルプデスク AI")
st.caption("社内FAQ文書をもとに回答します。知識ベースにない質問にはお答えできません。")

# チャット履歴の初期化
if "messages" not in st.session_state:
    st.session_state.messages = []

# 過去のチャット履歴を表示
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 参照した知識ベース"):
                for src in msg["sources"]:
                    st.caption(f"スコア: {src['score']:.3f}")
                    st.text(src["text"][:200] + "..." if len(src["text"]) > 200 else src["text"])
                    st.divider()

# ==================================================
# ユーザー入力
# ==================================================
if prompt := st.chat_input("質問を入力してください（例: VPNに繋がらない）"):

    # APIキーチェック
    if not api_key:
        st.error("サイドバーでAPIキーを入力してください。")
        st.stop()

    # ユーザーメッセージを表示・保存
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # RAGエンジン初期化
    try:
        engine, num_chunks, shape = init_engine(api_key)
    except Exception as e:
        st.error(f"初期化エラー: {e}")
        st.stop()

    # 質問 → 検索 → 生成
    with st.chat_message("assistant"):
        with st.spinner("知識ベースを検索中..."):
            result = engine.ask(prompt, top_k=top_k, threshold=threshold)

        # 回答を表示
        st.markdown(result["answer"])

        # 出典を表示
        if result["sources"]:
            with st.expander("📎 参照した知識ベース"):
                for src in result["sources"]:
                    st.caption(f"スコア: {src['score']:.3f}")
                    st.text(src["text"][:200] + "..." if len(src["text"]) > 200 else src["text"])
                    st.divider()

        # トークン使用量を表示
        usage = result["usage"]
        if usage["input_tokens"] > 0:
            cost = (usage["input_tokens"] / 1_000_000 * 1) + (usage["output_tokens"] / 1_000_000 * 5)
            st.caption(
                f"💰 入力: {usage['input_tokens']} / 出力: {usage['output_tokens']} トークン "
                f"（${cost:.4f} ≈ {cost * 150:.2f}円）"
            )

            # 累計更新
            st.session_state.total_tokens["input"] += usage["input_tokens"]
            st.session_state.total_tokens["output"] += usage["output_tokens"]

    # アシスタントメッセージを保存
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", []),
    })
