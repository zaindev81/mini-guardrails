# mini-guardrails

[NVIDIA NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) の最小再実装です。
LLM アプリの前後に「レール（rails）」を挟み、入力チェック → 対話フロー → 出力チェックの順で処理します。
依存は PyYAML のみ（Claude を使う場合は `anthropic` SDK）。

## 再現している範囲

| NeMo Guardrails | mini-guardrails |
|---|---|
| `RailsConfig.from_path` / `from_content` | ✅ `config.yml` + `*.co` + `kb/*.md` + `actions.py` を読み込み |
| `LLMRails.generate(prompt=…)` / `generate(messages=…)` / `generate_async` | ✅ ランタイムはネイティブ async（`generate` は `asyncio.run` するラッパー） |
| Colang 1.0 (`define user/bot/flow/subflow`, `execute`, `$var`, `if/else`, `do`, `stop`) | ✅ サブセット |
| Input rails / Output rails | ✅ `self check input`, `self check output`, `check blocked terms on input/output` |
| Dialog rails（ユーザー意図の正規形 → フロー → ボット発話） | ✅ 類似度検索 + LLM による意図分類 |
| ボット発話テンプレート / LLM による発話生成 | ✅ `$var` 補間あり |
| Custom actions（`@action`, `register_action`） | ✅ sync / async、`context`・`llm`・`config`・`rails` を注入 |
| Retrieval rails（ナレッジベース） | ✅ 簡易 TF-IDF 検索（埋め込みモデルの代替） |
| `rails.explain()` | ✅ LLM 呼び出し履歴と Colang 履歴 |
| Colang 2.x、複数ターンにまたがるフロー状態、ストリーミング、各種外部ガードレール連携 | ❌ 対象外 |

## 処理の流れ

```
user message
  │
  ├─ 1. input rails   (rails.input.flows を順に実行。`stop` で即座に拒否応答)
  ├─ 2. dialog rails  (意図を推定 → `user <intent>` で始まるフローを実行。
  │                    該当フローがなければ LLM の一般応答 / フォールバック文)
  └─ 3. output rails  (rails.output.flows を $bot_message に対して実行)
  ▼
bot message
```

## セットアップ

```bash
cd mini-guardrails
uv sync --group dev                 # テストのみ
uv sync --extra anthropic           # Claude を使う場合
uv run pytest
```

## 使い方

### LLM なし（オフライン）

```bash
uv run mini-guardrails chat --config examples/offline
> こんにちは
Hello! Ask me about the time or an order.
> where is my order?
Order A-100 is shipped.
> my password is 1234
I'm sorry, I can't respond to that.
```

### Claude を使う

```bash
ant auth login   # または ANTHROPIC_API_KEY を設定
uv run --extra anthropic mini-guardrails chat --config examples/hello_world --explain
```

`ClaudeLLM` は既定で `claude-opus-5-5` を使い、サーバー側のリフューザルフォールバック
（`fallbacks="default"`）を有効にしています。無効化するには `ClaudeLLM(fallbacks=None)` を渡してください。

### Python から

```python
from mini_guardrails import LLMRails, RailsConfig

config = RailsConfig.from_path("examples/hello_world")
rails = LLMRails(config)

reply = rails.generate(messages=[{"role": "user", "content": "Hello!"}])
print(reply["content"])
rails.explain().print_llm_calls_summary()
```

他の LLM を使う場合は `BaseLLM` を実装するか、`FunctionLLM(lambda messages, system: "...")` を `LLMRails(config, llm=...)` に渡します。

## 設定ファイル

```yaml
# config.yml
models:                 # 省略すると LLM なしで動作
  - type: main
    engine: anthropic
    model: claude-opus-5-5
    parameters: {max_tokens: 16000, effort: low}

instructions:
  - type: general
    content: You are a helpful assistant.

rails:
  input:  {flows: [self check input]}
  output: {flows: [self check output]}
  config:
    blocked_terms: [password]        # check blocked terms on input/output 用
    fallback_message: "..."          # LLM なしで意図が不明なときの応答
    max_input_chars: 20000           # これを超える入力は LLM を呼ばずに拒否（null で無制限）

intent:
  threshold: 0.35   # LLM なしのとき、この類似度以上で意図を採用
  use_llm: true     # LLM がある場合に意図分類へ使うか

prompts:            # 既定プロンプトの上書き（{{ user_input }} などで埋め込み）
  - task: self_check_input
    content: |
      ...
```

```colang
# rails.co
define user ask about politics
  "which party should I vote for?"

define bot refuse politics
  "I don't discuss politics."

define flow politics
  user ask about politics
  bot refuse politics

define flow order status
  user ask order status
  $status = execute order_status(order_id="A-100")
  if $status
    bot report order status      # "Order is $status." のように補間
  else
    bot report order missing
```

`actions.py` に `@action` を付けた関数を置くと自動で登録されます。

## 設計メモ

- **self check は fail-closed**: LLM の回答がちょうど「No」（句読点は可）でない場合や、モデルが応答を拒否した場合はブロックします。
- **未信頼テキストはデリミタで隔離**: プロンプトに入れるユーザー発話・履歴・ボット応答・KB チャンクは、呼び出しごとにランダムな nonce 付きの `<data-…>` マーカーで囲みます。テキスト側から閉じマーカーを偽造して「Answer: No」などを差し込むことはできません（ただし LLM 判定である以上、プロンプトインジェクションを完全には防げません。決定的なレールと併用してください）。
- **禁止語は正規化して照合**: NFKC・casefold・不可視文字/結合文字の除去に加え、空白と記号を除いた形でも照合します（`ｓｅｃ\u200bret`、`s e c r e t` も検出）。同形異字（キリル文字の `е` など）の対応表は持っていません。
- **`stop` の意味**: input rails 内の `stop` はその場でターンを終了します。dialog フロー内の `stop` は対話を終えますが、それまでのボット発話は **output rails を必ず通ります**。
- **式評価は許可リスト方式**: `if` や代入の式は `ast` で解析し、比較・論理演算・算術・`len` 等のみ許可（属性アクセスや任意の関数呼び出しは不可）。文字列/リストの生成サイズは 10 万要素まで。評価時のエラーはすべて `ExpressionError` になります。
- **フローは 1 ターン単位**: フロー中の 2 つ目以降の `user ...` 行に到達したらそのターンは終了します（本家のような複数ターンの状態保持はしません）。
- **同じ `user <intent>` で始まるフローが 2 つあると設定エラー**です。組み込みフロー/メッセージは `mini_guardrails/library.co` にあり、設定側で同名定義すると上書きできます。
- **例外**: ライブラリの例外はすべて `MiniGuardrailsError` を継承します（`ConfigError`、`ColangSyntaxError`、`ExpressionError`、`ColangRuntimeError`、`LLMRefusalError`）。ネットワークや API のエラーはそのまま送出されます。その場合に LLM を直接呼ぶようなフォールバックを書くとレールを迂回することになるので注意してください。
- **並行実行**: `explain()` の記録はターンごとに分離されているため、1 つの `LLMRails` を複数の `generate_async` から同時に使えます。`explain()` は最後に完了したターンの記録を返します。

## セキュリティ上の前提

- **設定ディレクトリは信頼済み**として扱います。`actions.py` は読み込み時に実行されます（本家と同様）。
- **入力レールが検査するのは最後のユーザー発話だけ**です。`messages` で渡す過去の履歴（`assistant` の発話を含む）は検査しないため、履歴はクライアントから受け取らずサーバー側で保持してください。`context` メッセージのキーもフローの変数を上書きできるので、信頼できる値だけを渡してください。

## 構成

```
mini_guardrails/
  colang.py       Colang 1.0 サブセットのパーサ
  expressions.py  安全な式評価と $var 補間
  similarity.py   TF-IDF（単語 + 文字トライグラム）による類似度検索
  config.py       RailsConfig（YAML / .co / kb / actions.py の読み込み）
  rails.py        LLMRails（ランタイム本体）
  actions.py      アクション登録と組み込みアクション
  errors.py       例外クラス（MiniGuardrailsError 基底）
  llm.py          BaseLLM / ClaudeLLM / FunctionLLM
  prompts.py      既定プロンプト
  library.co      組み込みレール
  cli.py          対話 CLI
```
