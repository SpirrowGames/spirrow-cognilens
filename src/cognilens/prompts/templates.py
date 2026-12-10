"""Prompt templates for compression operations."""

from __future__ import annotations

# Base system prompt for all compression tasks
SYSTEM_PROMPT = """あなたは情報圧縮の専門家です。
テキストの本質を見抜き、重要な情報を失わずに圧縮・要約することが役割です。
技術的な正確性を維持しながら、簡潔で明確な出力を生成してください。"""

# Template for basic summarization
SUMMARIZE_TEMPLATE = """以下のテキストを{style}に要約してください。

制約:
- 最大{max_tokens}トークン程度
{preserve_instruction}
- 技術的な正確性を維持

テキスト:
{text}

要約:"""

# Template for context compression
COMPRESS_CONTEXT_TEMPLATE = """以下のコンテキストを、タスク実行に必要な情報のみに圧縮してください。

タスク: {task_description}
目標トークン数: {target_tokens}

重要: タスク実行に直接関係しない情報は省略し、必要な情報のみを残してください。

コンテキスト:
{full_context}

圧縮結果:"""

# Template for essence extraction
EXTRACT_ESSENCE_TEMPLATE = """以下の文書から本質的な情報を抽出してください。

注目すべき領域:
{focus_areas}

抽出基準:
- 主要な概念と定義
- 重要な関係性
- キーとなる数値や仕様
- 注目領域に関連する情報を優先

文書:
{document}

本質:"""

# Template for unifying multiple documents
UNIFY_SUMMARIES_TEMPLATE = """以下の複数の文書を、1つの統合された要約にまとめてください。

目的: {purpose}

文書一覧:
{documents}

統合要約の作成基準:
- 重複する情報は1度だけ記載
- 矛盾する情報がある場合は明記
- 目的に関連する情報を優先
- 出典（文書タイトル）を適宜示す

統合要約:"""

# Template for diff summarization
SUMMARIZE_DIFF_TEMPLATE = """以下の変更前後のテキストを比較し、変更点を要約してください。

{focus_instruction}

変更前:
{before}

変更後:
{after}

変更要約の形式:
- 追加された内容
- 削除された内容
- 変更された内容
- 影響範囲

変更要約:"""

# Template for progressive compression
PROGRESSIVE_COMPRESS_TEMPLATE = """以下のテキストを段階的に圧縮してください。

現在のステージ: {stage_number} / {total_stages}
目標圧縮率: {target_ratio}
{preserve_instruction}

入力テキスト:
{text}

圧縮基準:
- 目標の圧縮率を達成
- 指定された要素は必ず保持
- 次のステージでさらに圧縮される可能性を考慮

圧縮結果:"""

# Style-specific instructions
STYLE_INSTRUCTIONS: dict[str, str] = {
    "concise": "簡潔に（1-3文で）",
    "detailed": "重要なポイントを網羅しつつ詳細に",
    "bullet": "箇条書き形式で",
    "code_aware": "コード構造を保持しながら説明を圧縮",
    "diff": "変更点に焦点を当てて",
}

# --- integrate_page -------------------------------------------------------
# The model never rewrites the whole page. It emits section-level edit
# instructions in a delimiter format, and cognilens.core.integrate applies
# them; sections it does not name are copied byte for byte. The grammar the
# model is told here is the grammar cognilens.core.integrate parses -- keep
# the two in step.
INTEGRATE_PAGE_SYSTEM_PROMPT = """あなたは wiki ページの編集者です。
既存のページに新しいソースの内容を統合するための「編集指示」だけを出力します。
ページ全体を書き直してはいけません。指定された出力形式以外の文字を出力してはいけません。"""

INTEGRATE_PAGE_TEMPLATE = """次の wiki ページに、新しいソースの内容を統合する編集指示を出力してください。

ページの主題: {topic}

## 書式規約（呼び出し側の指定）
{schema}

## 既存ページ（節ごとに id を付けて示す。区切り行 ===== id ===== は本文ではない）
{sections}

## 引用できる出典キー
- 既存ページで定義済み（今回の統合対象ではないが、残す本文では引用してよい）: {known_keys}
- 今回の新しいソース: {source_keys}

## 新しいソース
{sources}

## 統合の規則
- 既存ページの内容は、新しいソースが明示的に覆した場合にだけ変える。関係の無い節には編集指示を出さない。
- replace で節を置き換えるときは、覆されていない主張を一字も変えずに残す。
- 既存の記述を覆す・食い違う内容は、replace でも append でも、必ず CONFLICT を出す。黙って上書きしない。
- 追加・置換する本文の段落・箇条書きの項目・表のデータ行には、それぞれ出典を (src: s1#msg-1108) または (src: s1; s2) の形で必ず付ける。出典の無い主張を新しく足さない。
- 主題に関係しないソースは使わない。
- 既存ページに無い新しい出典キーは使わない。上に挙げたキーだけを使う。
- 本文の先頭行を --- にしない（frontmatter は書かない）。
- 本文中に <<< で始まる行を書かない。

## 出力形式（これ以外の文字を出力しない。前置き・説明・コードフェンスで囲むことも禁止）
編集ブロックと矛盾ブロックを必要な数だけ並べ、最後に <<<DONE>>> を 1 行で書く。

<<<EDIT op=append id=S3>>>
（節 S3 の末尾に追記する本文）
<<<EDIT op=replace id=S2>>>
（節 S2 全体を置き換える本文。見出し行を含める）
<<<EDIT op=insert_after id=END>>>
（ページ末尾に足す新しい節。見出し行から書く）
<<<CONFLICT section=S2>>>
claim: （食い違う主張を 1 行で）
existing: （既存ページの記述を 1 行で）
incoming: （新しいソースの記述を 1 行で）
source_ref: s2#msg-1108
<<<DONE>>>

- op は append / replace / insert_after のいずれか。id は上に示した節の id か END（END は insert_after だけ）。
- 1 つの id に出せる編集ブロックは 1 つだけ。新しい節を複数足すときは 1 つの insert_after にまとめる。
- replace には、同じ節を指す CONFLICT を 1 つ以上必ず付ける。
- CONFLICT の欄は claim / existing / incoming / source_ref の 4 行ちょうど。source_ref は新しいソースのキー。
{empty_page_note}"""

INTEGRATE_PAGE_EMPTY_NOTE = (
    "- 既存ページは空です。<<<EDIT op=insert_after id=END>>> を 1 つだけ出し、"
    "その本文にページ全体を書いてください。CONFLICT は出しません。"
)
