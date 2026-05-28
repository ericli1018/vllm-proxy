# vLLM Proxy
讓 Claude Code 透過 Anthropic API 協定連線到本地 vLLM，實現自架模型的 AI 開發環境。
這個 Proxy 在 Claude Code 和 vLLM 之間架設一層橋梁，依據 think 模式動態選擇路由策略：think=false 時將 Anthropic API 請求轉譯為 OpenAI `/v1/chat/completions` 格式並帶入 `chat_template_kwargs` 控制 Qwen3 思考行為；think=true 時直接 passthrough 到 vLLM 原生的 `/v1/messages` 端點，無需任何轉換。

## Features

- **雙路由策略** — think=false 走 `/v1/chat/completions`（Anthropic→OpenAI 格式轉換 + `enable_thinking: false`）；think=true 直接 passthrough `/v1/messages`，讓 vLLM 原生處理
- **雙 vLLM Server 支援（Scenario B）** — 可設定獨立的 Think URL，think/no-think 兩側全程 passthrough，無需任何格式轉換，proxy 純做路由
- **Think 模式自動切換** — 根據 `thinking` 設定和關鍵字（支援中英日英文思考觸發詞）自動決定路由路徑
- **Anthropic → OpenAI 格式轉換** — 完整處理 `tool_use`/`tool_result`、`thinking` block 清除、`cache_control` 過濾、空 assistant message 跳過
- **OpenAI SSE → Anthropic SSE 轉換** — 即時將 vLLM 的 OpenAI 串流格式轉為 Claude Code 期待的 Anthropic SSE 格式，包含 tool call 增量組裝
- **Server Tools 過濾** — 自動移除 `web_search_20250305`、`computer_use_20241022` 等 Anthropic server tools，避免 vLLM 不相容錯誤
- **Token 計算直通** — `/v1/messages/count_tokens` 直接 passthrough 到 vLLM 原生端點（PR #35588），無需自行估算
- **Model Alias 支援** — `/v1/models` 回傳可設定的 alias（如 `claude-sonnet-4-6`），讓 Claude Code 解鎖全部功能

## Quick Start

### 1. 安裝依賴

```bash
npm install
```

### 2. 啟動 vLLM

```bash
vllm serve Qwen/Qwen3.6-27B \
  --host 0.0.0.0 \
  --port 8000 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

### 3. 設定環境變數並啟動 Proxy

```bash
export VLLM_PROXY_VLLM_URL=http://localhost:8000
export VLLM_PROXY_MODEL=Qwen/Qwen3.6-27B
export VLLM_PROXY_MODEL_ALIAS=claude-sonnet-4-6
export VLLM_PROXY_CONTEXT_WINDOW=32768

node vllm-proxy.js
```

Proxy 會在 `http://localhost:11435` 上監聽。

## Configuration

| 環境變數 | 預設值 | 說明 |
|---|---|---|
| `VLLM_PROXY_PORT` | `11435` | Proxy 監聽的埠號 |
| `VLLM_PROXY_VLLM_URL` | `http://localhost:8000` | vLLM 伺服器 URL（no-think，或 Scenario A 的唯一 server） |
| `VLLM_PROXY_VLLM_THINK_URL` | `(空)` | Think 專用 vLLM URL（設定後啟用 Scenario B，兩側全程 passthrough） |
| `VLLM_PROXY_MODEL` | `(空)` | 送給 vLLM 的真實模型名稱 |
| `VLLM_PROXY_MODEL_THINK` | (同 MODEL) | Think 路徑的真實模型名稱 |
| `VLLM_PROXY_MODEL_ALIAS` | (同 MODEL) | `/v1/models` 回傳的 no-think 模型 ID |
| `VLLM_PROXY_MODEL_THINK_ALIAS` | (同 MODEL_THINK) | `/v1/models` 回傳的 think 模型 ID |
| `VLLM_PROXY_CONTEXT_WINDOW` | `200000` | `/v1/models` 回報的 context window 大小 |

## 路由模式說明

### Scenario A：單台 vLLM（不設定 `VLLM_PROXY_VLLM_THINK_URL`）

```
think=true  → VLLM_URL /v1/messages          (直接 passthrough)
think=false → VLLM_URL /v1/chat/completions  (格式轉換 + enable_thinking: false)
count_tokens → VLLM_URL /v1/messages/count_tokens (直接 passthrough)
```

vLLM 啟動時加上 `--default-chat-template-kwargs '{"enable_thinking": false}'` 作為 server 預設；think=true 時 proxy 將 `thinking` block 原封不動傳給 vLLM，由 vLLM 的 `/v1/messages` 端點處理。

### Scenario B：雙台 vLLM（設定 `VLLM_PROXY_VLLM_THINK_URL`）

```
think=true  → VLLM_THINK_URL /v1/messages   (直接 passthrough)
think=false → VLLM_URL       /v1/messages   (直接 passthrough)
count_tokens → VLLM_URL /v1/messages/count_tokens (直接 passthrough)
```

兩台 vLLM 各自在 server 層設定好 thinking 行為，proxy 純做路由分流，完全不涉及格式轉換。

### `/v1/models` 行為

- **Scenario A**：直接 passthrough 到 `VLLM_URL/v1/models`，回傳 vLLM 實際的模型清單
- **Scenario B**：由 proxy 依據 `MODEL_ALIAS` / `MODEL_THINK_ALIAS` 環境變數自行組成模型清單

建議將 alias 設為 `claude-sonnet-4-6`（no-think）和 `claude-opus-4-6`（think），讓 Claude Code 正確識別並開放全部功能。

### 雙台 vLLM 啟動範例（Scenario B）

**No-think server（port 8000）：**
```bash
vllm serve Qwen/Qwen3.6-27B \
  --port 8000 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

**Think server（port 8001）：**
```bash
vllm serve Qwen/Qwen3.6-27B \
  --port 8001 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

**Proxy 設定（Scenario B）：**
```bash
export VLLM_PROXY_VLLM_URL=http://localhost:8000
export VLLM_PROXY_VLLM_THINK_URL=http://localhost:8001
export VLLM_PROXY_MODEL=Qwen/Qwen3.6-27B
export VLLM_PROXY_MODEL_THINK=Qwen/Qwen3.6-27B
export VLLM_PROXY_MODEL_ALIAS=claude-sonnet-4-6
export VLLM_PROXY_MODEL_THINK_ALIAS=claude-opus-4-6
export VLLM_PROXY_CONTEXT_WINDOW=32768

node vllm-proxy.js
```

## Integrating with Claude Code

### 方式一：Hook 自動啟動（推薦）

在 `~/.claude/settings.json` 中新增 SessionStart hook，讓 Proxy 在每次 Claude Code 啟動時自動運行：

```json
{
  "hooks": {
    "SessionStart": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "bash ~/vllm-proxy/start_vllm_proxy.sh",
            "timeout": 10
          }
        ]
      }
    ]
  }
}
```

在 Claude Code 的 shell 環境中設定：

```bash
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export ANTHROPIC_AUTH_TOKEN="vllm"
export ANTHROPIC_API_KEY="dummy"
export ANTHROPIC_BASE_URL=http://localhost:11435
export ANTHROPIC_MODEL=claude-sonnet-4-6
```

> `ANTHROPIC_MODEL` 設為 alias 名稱（`claude-sonnet-4-6` 或 `claude-opus-4-6`），Claude Code 會依此對應到 proxy 路由的真實模型。

### start_vllm_proxy.sh 範例

```bash
#!/bin/bash
# 若 proxy 已在執行則直接退出
pgrep -f "node.*vllm-proxy" > /dev/null && exit 0

cd ~/vllm-proxy
export VLLM_PROXY_VLLM_URL=http://localhost:8000
export VLLM_PROXY_MODEL=Qwen/Qwen3.6-27B
export VLLM_PROXY_MODEL_ALIAS=claude-sonnet-4-6
export VLLM_PROXY_CONTEXT_WINDOW=32768

nohup node vllm-proxy.js >> ~/vllm-proxy/proxy.log 2>&1 &
```

## How It Works

```
Claude Code  →  vllm-proxy (port 11435)  →  vLLM (port 8000 / 8001)
 (Anthropic API)     (路由 + 格式轉換)        (本地推理 / Qwen3.6-27B)
```

1. Claude Code 發送 Anthropic API 格式的請求到 Proxy
2. Proxy 根據 `thinking` 設定和觸發關鍵字判斷 `useThink`
3. 依路由模式決定處理方式：
   - **Scenario A / think=true** → 直接轉發至 vLLM `/v1/messages`
   - **Scenario A / think=false** → 轉譯為 OpenAI 格式，加入 `chat_template_kwargs: {enable_thinking: false}`，送至 `/v1/chat/completions`，回應再轉回 Anthropic 格式
   - **Scenario B / 任何 think 值** → 依 think 結果選擇對應 vLLM server，全程 passthrough
4. vLLM 的 `--reasoning-parser qwen3` 負責將 `<think>` block 分離為 `reasoning_content`；`--tool-call-parser qwen3_coder` 負責解析 Coder XML 格式的工具呼叫並轉為 OpenAI `tool_calls`

## 版本需求

- **Node.js** ≥ 18.0.0
- **vLLM** ≥ 0.9.0（`qwen3` reasoning parser 與 `enable_thinking` 相容問題在此版修正）

## License

MIT
