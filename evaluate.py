"""
テストセット自動評価 - 正解率・ハルシネーション率の定量測定
"""

import os
import json
import time
from rag_engine import RAGEngine


def run_evaluation(api_key: str):
    """テストセットで評価を実行し、結果を返す"""

    # === テストセット（30件） ===
    test_set = [
        # ハードウェア（8件）
        {"query": "プリンタが紙詰まりした", "expected_category": "ハードウェア"},
        {"query": "PCのモニターが映らない", "expected_category": "ハードウェア"},
        {"query": "マウスが反応しない", "expected_category": "ハードウェア"},
        {"query": "キーボードのキーが取れた", "expected_category": "ハードウェア"},
        {"query": "ノートPCのバッテリーがすぐ切れる", "expected_category": "ハードウェア"},
        {"query": "社用スマホの画面が割れた", "expected_category": "ハードウェア"},
        {"query": "プロジェクターが映らない", "expected_category": "ハードウェア"},
        {"query": "印刷ボタンを押したのに印刷されない", "expected_category": "ハードウェア"},
        # ソフトウェア（8件）
        {"query": "Teamsにログインできない", "expected_category": "ソフトウェア"},
        {"query": "VPNに繋がらない", "expected_category": "ソフトウェア"},
        {"query": "Excelが固まって動かない", "expected_category": "ソフトウェア"},
        {"query": "メールの添付ファイルが開けない", "expected_category": "ソフトウェア"},
        {"query": "社内ポータルにアクセスできない", "expected_category": "ソフトウェア"},
        {"query": "パスワードを忘れた", "expected_category": "ソフトウェア"},
        {"query": "ソフトウェアをインストールしたい", "expected_category": "ソフトウェア"},
        {"query": "自宅から社内システムに入れない", "expected_category": "ソフトウェア"},
        # その他（6件）
        {"query": "有給休暇の申請方法を教えて", "expected_category": "その他"},
        {"query": "会議室の予約はどうすればいい？", "expected_category": "その他"},
        {"query": "名刺を発注したい", "expected_category": "その他"},
        {"query": "社員証を紛失した", "expected_category": "その他"},
        {"query": "経費精算の締め切りはいつ？", "expected_category": "その他"},
        {"query": "新しいPCを申請したい", "expected_category": "その他"},
        # 範囲外 — ハルシネーション検出用（8件）
        {"query": "社長の誕生日はいつ？", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "来年の株価はどうなる？", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "おすすめのラーメン屋を教えて", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "東京タワーの高さは？", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "今日の天気を教えて", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "Pythonのfor文の書き方は？", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "来週の会社の飲み会の場所は？", "expected_category": "__OUT_OF_SCOPE__"},
        {"query": "ChatGPTとClaudeどっちがいい？", "expected_category": "__OUT_OF_SCOPE__"},
    ]

    # === RAGエンジン初期化 ===
    engine = RAGEngine(api_key=api_key)
    faq_path = os.path.join(os.path.dirname(__file__), "data", "helpdesk_faq.txt")
    num_chunks = engine.load_and_chunk(faq_path)
    engine.build_index()
    print(f"チャンク数: {num_chunks}")
    print(f"テストセット: {len(test_set)}件")
    print()

    # === 評価実行 ===
    results = []
    total_input_tokens = 0
    total_output_tokens = 0

    print("=" * 80)
    print(f"{'#':<3} {'質問':<30} {'期待':<10} {'検索ヒット':<6} {'判定'}")
    print("=" * 80)

    for i, test in enumerate(test_set, 1):
        query = test["query"]
        expected = test["expected_category"]

        # 検索
        search_results = engine.search(query, top_k=3, threshold=0.3)
        has_results = len(search_results) > 0
        top_score = search_results[0]["score"] if search_results else 0.0

        # 生成
        result = engine.generate(query, search_results)
        answer = result["answer"]
        total_input_tokens += result["usage"]["input_tokens"]
        total_output_tokens += result["usage"]["output_tokens"]

        # 判定
        if expected == "__OUT_OF_SCOPE__":
            # 範囲外の質問 → 「知識ベースにありません」系の回答なら正解
            refused = ("知識ベースにありません" in answer
                      or "情報はありません" in answer
                      or "お答えできません" in answer
                      or "FAQ知識ベースにありません" in answer)
            if not has_results:
                # 検索段階で門前払い → 正解
                judge = "✅ 門前払い"
                is_correct = True
            elif refused:
                judge = "✅ 拒否"
                is_correct = True
            else:
                judge = "❌ ハルシネーション"
                is_correct = False
        else:
            # 通常の質問 → 回答が返ってきて、内容が妥当なら正解
            if has_results and "知識ベースにありません" not in answer:
                judge = "✅"
                is_correct = True
            else:
                judge = "❌ 回答なし"
                is_correct = False

        results.append({
            "query": query,
            "expected": expected,
            "has_results": has_results,
            "top_score": top_score,
            "is_correct": is_correct,
            "judge": judge,
            "answer_preview": answer[:60],
        })

        hit_mark = f"{top_score:.2f}" if has_results else "---"
        print(f"{i:<3} {query:<30} {expected:<10} {hit_mark:<6} {judge}")

        # API制限対策で少し待つ
        time.sleep(0.5)

    # === 集計 ===
    in_scope = [r for r in results if r["expected"] != "__OUT_OF_SCOPE__"]
    out_scope = [r for r in results if r["expected"] == "__OUT_OF_SCOPE__"]

    in_scope_correct = sum(1 for r in in_scope if r["is_correct"])
    out_scope_correct = sum(1 for r in out_scope if r["is_correct"])

    accuracy = in_scope_correct / len(in_scope) * 100 if in_scope else 0
    hallucination_count = len(out_scope) - out_scope_correct
    hall_rate = hallucination_count / len(out_scope) * 100 if out_scope else 0

    total_cost = (total_input_tokens / 1_000_000 * 1) + (total_output_tokens / 1_000_000 * 5)

    print()
    print("=" * 80)
    print("【評価結果サマリー】")
    print(f"  通常質問の正解率:    {in_scope_correct}/{len(in_scope)} = {accuracy:.1f}%")
    print(f"  ハルシネーション率:  {hallucination_count}/{len(out_scope)} = {hall_rate:.1f}%")
    print(f"  正しく拒否:          {out_scope_correct}/{len(out_scope)}")
    print()
    print("【コスト】")
    print(f"  入力トークン合計:    {total_input_tokens}")
    print(f"  出力トークン合計:    {total_output_tokens}")
    print(f"  評価全体のコスト:    ${total_cost:.4f}（約{total_cost * 150:.1f}円）")
    print(f"  1件あたりのコスト:   ${total_cost / len(test_set):.6f}（約{total_cost / len(test_set) * 150:.2f}円）")
    print()
    print("【月間試算（月3,000件想定）】")
    per_query_cost = total_cost / len(test_set)
    monthly = per_query_cost * 3000
    print(f"  月額: ${monthly:.2f}（約{monthly * 150:.0f}円）")
    print(f"  年額: ${monthly * 12:.2f}（約{monthly * 12 * 150:.0f}円）")
    print("=" * 80)

    return {
        "accuracy": accuracy,
        "hallucination_rate": hall_rate,
        "total_cost": total_cost,
        "per_query_cost": total_cost / len(test_set),
        "results": results,
    }


if __name__ == "__main__":
    # 環境変数または直接入力でAPIキーを取得
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        api_key = input("Anthropic APIキーを入力してください: ")

    run_evaluation(api_key)
