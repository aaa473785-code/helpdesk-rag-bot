"""
MMR (Maximal Marginal Relevance) デモ
- 追加ライブラリ不要。NumPyだけ。helpdesk-rag-bot のベクトル検索にそのまま差し込める。
- 「純粋な類似度なら2位だった文書が1位とそっくり」なとき、
  あえて別角度の文書を2位に繰り上げる挙動を確認する。
"""

import numpy as np


def cosine_sim_matrix(a, b):
    """a:(n,d) b:(m,d) -> (n,m) のコサイン類似度"""
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a_n @ b_n.T


def mmr(query_vec, doc_vecs, top_k=4, lambda_mult=0.5):
    """
    query_vec : (d,)        クエリのベクトル
    doc_vecs  : (N, d)      候補文書のベクトル（先にtop_kより広めに取っておく想定）
    lambda_mult : 1.0=関連度だけ / 0.0=多様性だけ / 0.5=半々
    戻り値    : 選ばれた文書インデックスの順序リスト
    """
    q = query_vec.reshape(1, -1)
    sim_to_query = cosine_sim_matrix(doc_vecs, q).ravel()   # (N,) クエリとの近さ
    sim_between = cosine_sim_matrix(doc_vecs, doc_vecs)      # (N,N) 文書同士の近さ

    selected = []
    candidates = list(range(len(doc_vecs)))

    # 1件目は素直に「クエリに一番近いもの」
    first = int(np.argmax(sim_to_query))
    selected.append(first)
    candidates.remove(first)

    # 2件目以降: 関連度 と「既に選んだものと似すぎてないか」を両天秤
    while candidates and len(selected) < top_k:
        best_idx, best_score = None, -np.inf
        for c in candidates:
            relevance = sim_to_query[c]
            redundancy = max(sim_between[c][s] for s in selected)  # 選択済みとの最大類似
            score = lambda_mult * relevance - (1 - lambda_mult) * redundancy
            if score > best_score:
                best_score, best_idx = score, c
        selected.append(best_idx)
        candidates.remove(best_idx)

    return selected


# ----------------------------------------------------------------------
# 動作確認用の合成データ
# 「料金」に関する文書を3つ(うち2つはほぼ同内容)、別トピックを2つ用意する。
# 純粋な類似度だと料金系が1位2位を独占するが、MMRなら2位に別角度が来るはず。
# ----------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(0)

    # クエリ「ヘルプデスクの利用料金と申請方法を知りたい」を想定したベクトル
    query = np.array([1.0, 1.0, 0.0, 0.0])

    docs = {
        0: ("料金体系の説明A（月額）",        np.array([1.0, 0.05, 0.0, 0.0])),  # 料金にドンピシャ
        1: ("料金体系の説明B（月額・ほぼ重複）", np.array([0.98, 0.06, 0.0, 0.0])),  # 0とそっくり
        2: ("申請方法・手続きの流れ",          np.array([0.55, 0.95, 0.0, 0.0])),  # 申請寄り(別角度)
        3: ("障害時の問い合わせ先",            np.array([0.0, 0.0, 1.0, 0.2])),   # 無関係寄り
        4: ("オフィス所在地",                 np.array([0.0, 0.1, 0.0, 1.0])),   # 無関係
    }
    names = {i: n for i, (n, _) in docs.items()}
    doc_vecs = np.array([v for _, v in docs.values()])

    sim = cosine_sim_matrix(doc_vecs, query.reshape(1, -1)).ravel()

    print("=== 純粋な類似度ランキング（top_kでそのまま上位を取る場合）===")
    for rank, i in enumerate(np.argsort(-sim), 1):
        print(f"  {rank}位: {names[i]:<22} 類似度={sim[i]:.3f}")

    print("\n=== MMR (lambda=0.5：関連度と多様性を半々) ===")
    order = mmr(query, doc_vecs, top_k=3, lambda_mult=0.5)
    for rank, i in enumerate(order, 1):
        print(f"  {rank}位: {names[i]:<22} 類似度={sim[i]:.3f}")

    print("\n=== MMR (lambda=1.0：関連度だけ＝多様性オフ。純粋類似度と一致するはず) ===")
    order = mmr(query, doc_vecs, top_k=3, lambda_mult=1.0)
    for rank, i in enumerate(order, 1):
        print(f"  {rank}位: {names[i]:<22} 類似度={sim[i]:.3f}")
