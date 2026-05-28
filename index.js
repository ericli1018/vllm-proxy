/**
 * vllm-proxy — Hybrid think-control proxy for Claude Code + vLLM
 * ==================================================================
 *
 * Scenario A  (VLLM_PROXY_VLLM_THINK_URL NOT set):
 *   think=true  → VLLM_URL /v1/messages          (passthrough)
 *   think=false → VLLM_URL /v1/chat/completions  (Anthropic→OpenAI conversion
 *                                                  + chat_template_kwargs:
 *                                                    {enable_thinking: false})
 *
 * Scenario B  (VLLM_PROXY_VLLM_THINK_URL set):
 *   think=true  → VLLM_THINK_URL /v1/messages    (passthrough)
 *   think=false → VLLM_URL       /v1/messages    (passthrough)
 *
 * /v1/messages/count_tokens → VLLM_URL passthrough (vLLM native, PR #35588)
 * /v1/models:
 *   Scenario B → composed list from alias ENV vars
 *   Scenario A → passthrough to VLLM_URL
 *
 * ENV:
 *   VLLM_PROXY_VLLM_URL              vLLM base URL            (default: http://localhost:8000)
 *   VLLM_PROXY_VLLM_THINK_URL        Separate think vLLM URL  (default: unset)
 *   VLLM_PROXY_PORT                  Proxy listen port         (default: 11435)
 *   VLLM_PROXY_MODEL                 Real model name for vLLM  (e.g. Qwen/Qwen3.6-27B)
 *   VLLM_PROXY_MODEL_THINK           Think model name          (default: same as MODEL)
 *   VLLM_PROXY_MODEL_ALIAS           Model ID shown in /v1/models (default: MODEL)
 *   VLLM_PROXY_MODEL_THINK_ALIAS     Think model ID in /v1/models (default: MODEL_THINK)
 *   VLLM_PROXY_CONTEXT_WINDOW        Context window for /v1/models (default: 200000)
 *
 * Recommended vLLM startup (Scenario A, single server):
 *   vllm serve Qwen/Qwen3.6-27B \
 *     --reasoning-parser qwen3 \
 *     --enable-auto-tool-choice \
 *     --tool-call-parser qwen3_coder \
 *     --default-chat-template-kwargs '{"enable_thinking": false}'
 *
 * Set ANTHROPIC_BASE_URL=http://<proxy-host>:11435 in Claude Code.
 */

"use strict";

const express = require("express");
const http    = require("http");
const https   = require("https");
const { URL } = require("url");

// ── Config ────────────────────────────────────────────────────────────────────
const VLLM_URL          = (process.env.VLLM_PROXY_VLLM_URL            || "http://localhost:8000").replace(/\/+$/, "");
const VLLM_THINK_URL    = (process.env.VLLM_PROXY_VLLM_THINK_URL      || "").replace(/\/+$/, "");
const PROXY_PORT        = parseInt(process.env.VLLM_PROXY_PORT         || "11435");
const FORCE_MODEL       =  process.env.VLLM_PROXY_MODEL                || "";
const FORCE_MODEL_THINK =  process.env.VLLM_PROXY_MODEL_THINK          || FORCE_MODEL;
const MODEL_ALIAS       =  process.env.VLLM_PROXY_MODEL_ALIAS          || FORCE_MODEL;
const MODEL_THINK_ALIAS =  process.env.VLLM_PROXY_MODEL_THINK_ALIAS    || FORCE_MODEL_THINK;
const CONTEXT_WINDOW    = parseInt(process.env.VLLM_PROXY_CONTEXT_WINDOW || "200000");
const KEEPALIVE_MS      = 15_000;

// Parsed URL objects for http(s).request
const VLLM_PARSED       = parseUrlParts(VLLM_URL);
const VLLM_THINK_PARSED = VLLM_THINK_URL ? parseUrlParts(VLLM_THINK_URL) : null;

function parseUrlParts(rawUrl) {
  try {
    const u = new URL(rawUrl);
    return {
      isHttps:  u.protocol === "https:",
      hostname: u.hostname,
      port:     parseInt(u.port || (u.protocol === "https:" ? "443" : "80")),
      basePath: u.pathname.replace(/\/+$/, ""),
    };
  } catch (e) {
    console.error(`[vllm-proxy] Invalid URL "${rawUrl}": ${e.message}`);
    process.exit(1);
  }
}

// ── Logging ───────────────────────────────────────────────────────────────────
function ts()   { return new Date().toISOString(); }
function log(connId, ...args) {
  const prefix = connId ? `[${ts()}][${connId}]` : `[${ts()}]`;
  console.log(prefix, ...args);
}
function newConnId() { return Math.random().toString(36).slice(2, 8).toUpperCase(); }

// ── App ───────────────────────────────────────────────────────────────────────
const app = express();
app.use(express.json({ limit: "50mb" }));

// ── Model / URL Resolution ────────────────────────────────────────────────────
function cleanModelName(model) {
  if (!model) return "";
  // Strip Claude Code's [1m] suffix (e.g. "claude-sonnet-4-6[1m]")
  return model.replace(/\[1m\]$/i, "").trim();
}

function resolveModel(requestModel, useThink) {
  if (useThink && FORCE_MODEL_THINK) return FORCE_MODEL_THINK;
  if (FORCE_MODEL) return FORCE_MODEL;
  return cleanModelName(requestModel);
}

function getTargetParsed(useThink) {
  return (useThink && VLLM_THINK_PARSED) ? VLLM_THINK_PARSED : VLLM_PARSED;
}

// Returns true when Anthropic→OpenAI format conversion is needed.
// Only in Scenario A (no THINK_URL) when think=false.
function needsConversion(useThink) {
  return !useThink && !VLLM_THINK_PARSED;
}

// ── Think Decision ────────────────────────────────────────────────────────────
function resolveThink(body) {
  const t = body.thinking;
  if (!t) return false;

  if (t.type === "enabled") return (t.budget_tokens ?? 0) > 0;

  if (t.type === "adaptive") {
    const lastUser = [...(body.messages ?? [])].reverse().find(m => m.role === "user");
    const text = typeof lastUser?.content === "string"
      ? lastUser.content
      : (lastUser?.content ?? []).filter(b => b.type === "text").map(b => b.text).join(" ");
    const lower = text.toLowerCase();

    const THINK_KEYWORDS = [
      // English
      "ultrathink", "think harder", "think very hard", "think really hard", "think super hard",
      "think intensely", "think longer", "megathink", "think hard", "think about it",
      "think a lot", "think deeply", "think more", "think carefully", "think step by step",
      // Traditional Chinese
      "深思", "深入思考", "深度思考", "仔細思考", "認真思考", "好好想想", "仔細分析",
      "深入分析", "全面分析", "徹底分析", "深入研究", "仔細研究", "用心思考", "審慎思考",
      "好好思考", "思考看看", "好好分析", "分析一下", "想清楚", "想仔細", "仔細想",
      "思考", "想想", "分析",
      // Simplified Chinese
      "仔细思考", "认真思考", "仔细分析", "深入分析", "全面分析", "彻底分析",
      "深入研究", "仔细研究", "用心思考", "慎重思考", "多想一会", "多想一想",
      "好好思考", "好好分析", "想清楚", "想仔细", "仔细想",
      // Japanese
      "じっくり考えて", "深く考えて", "よく考えて", "慎重に考えて",
    ];
    return THINK_KEYWORDS.some(kw => lower.includes(kw));
  }

  return false;
}

// ── Server Tool Detection ─────────────────────────────────────────────────────
// Anthropic-executed server tools — cannot run on vLLM, must be filtered
// Pattern: <category>_YYYYMMDD  e.g. web_search_20250305, computer_use_20241022
const SERVER_TOOL_TYPE_RE = /^(web_search|computer_use|code_execution|web_fetch|text_editor)_\d{8}$/;

function isServerTool(t) {
  if (!t?.type) return false;
  return SERVER_TOOL_TYPE_RE.test(t.type);
}

function filterServerTools(tools) {
  if (!tools?.length) return [];
  return tools.filter(t => !isServerTool(t));
}

// ── Tool Call Fix ─────────────────────────────────────────────────────────────
// Applied on the Scenario A think=false path (OpenAI→Anthropic conversion).
// vLLM's qwen3_coder parser correctly extracts name/arguments from XML, but the
// *model* may still emit wrong field names (e.g. "path" instead of "file_path").
// This mirrors ollama-proxy's fixToolCall() — same Claude Code tool schema fixes.

const KNOWN_TOOLS = new Set([
  "Agent","AskUserQuestion","Bash","CronCreate","CronDelete","CronList","Edit",
  "EnterPlanMode","EnterWorktree","ExitPlanMode","ExitWorktree",
  "ListMcpResourcesTool","LSP","NotebookEdit","Read","ReadMcpResourceTool",
  "ScheduleWakeup","Skill","TaskCreate","TaskGet","TaskList","TaskOutput",
  "TaskStop","TaskUpdate","WaitForMcpServers","WebFetch","WebSearch",
  "TodoWrite","Write",
]);
const SHELL_RE = /^(find|ls|cat|grep|echo|cd|mkdir|rm|mv|cp|touch|chmod|curl|wget|git|npm|node|python|pip|sed|awk|sort|head|tail|wc|ps|which|stat)\b/;

function fixToolCall(rawName, rawInput) {
  // Strip any stray HTML/XML tags vLLM may leave in the name field
  const clean = String(rawName).replace(/<\/?\w[^>]*>/g, "").trim();
  let name  = clean;
  let input = rawInput;

  // Bare shell command used as tool name → wrap in Bash
  if (
    !KNOWN_TOOLS.has(clean) &&
    !clean.startsWith("mcp__") &&
    (SHELL_RE.test(clean) || clean.includes(" "))
  ) {
    name  = "Bash";
    input = { command: clean.replace(/<\/parameter[\s\S]*$/, "").trim() };
  }

  if (typeof input !== "object" || input === null) return { name, input };

  switch (name) {
    case "Bash": {
      const cmd = input.command ?? input.code ?? input.cmd ?? input.script ?? input.shell;
      const out = { command: cmd ?? "" };
      if (input.timeout !== undefined) out.timeout = input.timeout;
      return { name, input: out };
    }
    case "Read": {
      const fp = input.file_path ?? input.path ?? input.file ?? input.filepath ?? input.filename;
      const out = { file_path: fp ?? "" };
      if (input.offset !== undefined) out.offset = input.offset;
      if (input.limit  !== undefined) out.limit  = input.limit;
      return { name, input: out };
    }
    case "Write": {
      const fp      = input.file_path ?? input.path ?? input.file ?? input.filepath;
      const content = input.content   ?? input.text ?? input.data ?? input.body;
      return { name, input: { file_path: fp ?? "", content: content ?? "" } };
    }
    case "Edit": {
      const fp  = input.file_path ?? input.path ?? input.file ?? input.filepath;
      const out = { ...input };
      if (fp && !out.file_path)      { out.file_path  = fp;            delete out.path; }
      if (!out.old_string && out.old_str) { out.old_string = out.old_str; delete out.old_str; }
      if (!out.new_string && out.new_str) { out.new_string = out.new_str; delete out.new_str; }
      return { name, input: out };
    }
    case "Glob": {
      const pattern = input.pattern ?? input.glob ?? input.file_pattern ?? "";
      if (!pattern) return { name, input };
      const out = { pattern };
      if (input.path !== undefined) out.path = input.path;
      return { name, input: out };
    }
    case "Grep": {
      const pattern = input.pattern ?? input.query ?? input.search ?? input.regex ?? "";
      if (!pattern) return { name, input };
      const GREP_KEYS = new Set(["pattern","path","output_mode","glob","type",
        "-i","-n","-A","-B","-C","multiline","head_limit"]);
      const out = { pattern };
      for (const [k, v] of Object.entries(input)) {
        if (k !== "pattern" && GREP_KEYS.has(k)) out[k] = v;
      }
      return { name, input: out };
    }
    case "WebFetch": {
      const url    = input.url    ?? input.link  ?? input.href  ?? "";
      const prompt = input.prompt ?? input.query ?? input.question ?? input.instruction ?? "Summarize the content";
      return { name, input: { url, prompt } };
    }
    case "AskUserQuestion": {
      const rawQuestions = input.questions ?? input.prompts ?? input.items ?? [];
      const normalized   = rawQuestions.map((q, i) => {
        const questionText = q.question ?? q.text ?? q.prompt ?? q.content ?? q.message ?? q.q ?? "";
        const header       = (q.header ?? q.title ?? q.label ?? q.tag ?? q.name ?? `Q${i + 1}`).slice(0, 12);
        const multiSelect  = q.multiSelect ?? q.multi_select ?? q.multiple ?? q.allowMultiple ?? false;
        const rawOptions   = q.options ?? q.choices ?? q.answers ?? [];
        const options      = rawOptions.map(opt => {
          if (typeof opt === "string") return { label: opt.slice(0, 30), description: opt };
          return {
            label:       (opt.label ?? opt.text ?? opt.value ?? opt.name ?? "").slice(0, 30),
            description:  opt.description ?? opt.desc ?? opt.detail ?? opt.label ?? opt.text ?? "",
          };
        });
        while (options.length < 2) options.push({ label: `Option ${options.length + 1}`, description: "" });
        return { question: questionText, header, multiSelect, options: options.slice(0, 4) };
      });
      return { name, input: { questions: normalized } };
    }
    case "ExitPlanMode": {
      const plan = input.plan ?? input.content ?? input.text ??
                   input.description ?? input.summary ?? input.response ?? "";
      return { name, input: { plan } };
    }
    case "TodoWrite": {
      const rawTodos    = input.todos ?? input.tasks ?? input.items ?? [];
      const VALID_STATUS = new Set(["pending", "in_progress", "completed"]);
      const STATUS_MAP   = {
        todo: "pending", not_started: "pending", open: "pending",
        doing: "in_progress", active: "in_progress", wip: "in_progress", working: "in_progress",
        done: "completed", complete: "completed", finished: "completed", closed: "completed",
      };
      const todos = rawTodos.map(t => {
        const content   = t.content ?? t.task ?? t.title ?? t.text ?? t.description ?? t.name ?? "";
        const rawStatus = (t.status ?? t.state ?? "pending").toLowerCase().replace(/[-\s]/g, "_");
        const status    = VALID_STATUS.has(rawStatus) ? rawStatus : (STATUS_MAP[rawStatus] ?? "pending");
        const activeForm = t.activeForm ?? t.active_form ?? t.active ??
          (content.replace(/\.$/, "").replace(/^(\w+)/, v => v.replace(/e$/, "") + "ing") || content);
        return { content, status, activeForm };
      });
      return { name, input: { todos } };
    }
    case "Agent": {
      const prompt       = input.prompt ?? input.task ?? input.instructions ?? input.content ?? input.message ?? "";
      const description  = input.description ?? input.title ?? input.summary ?? input.name ?? prompt.slice(0, 40);
      const subagent_type = input.subagent_type ?? input.agent_type ?? input.type ?? input.agent ?? input.mode ?? "general-purpose";
      return { name, input: { prompt, description, subagent_type } };
    }
    case "NotebookEdit": {
      const np  = input.notebook_path ?? input.path ?? input.file_path ?? "";
      const out = { ...input };
      if (np && !out.notebook_path) { out.notebook_path = np; delete out.path; delete out.file_path; }
      return { name, input: out };
    }
    default:
      return { name, input };
  }
}

// ── Anthropic → OpenAI Format Conversion ─────────────────────────────────────

// Extract plain text from Anthropic system field (string or content-block array)
function systemToString(system) {
  if (!system) return "";
  if (typeof system === "string") return system;
  if (Array.isArray(system)) {
    return system.filter(b => b.type === "text").map(b => b.text || "").join("\n");
  }
  return "";
}

/**
 * Convert Anthropic messages + system → OpenAI messages array.
 *
 * Handles:
 *   - text content blocks (joined)
 *   - tool_use  (assistant) → tool_calls
 *   - tool_result (user)   → role:tool messages
 *   - thinking / redacted_thinking → silently dropped
 *   - cache_control fields → not forwarded (OpenAI doesn't know them)
 *   - empty assistant messages → skipped (avoids breaking some model renderers)
 */
function toOpenAIMessages(messages, system) {
  const result = [];

  const sysText = systemToString(system);
  if (sysText.trim()) result.push({ role: "system", content: sysText });

  for (const msg of (messages || [])) {
    const role    = msg.role;
    const content = msg.content;

    // ── Plain string ──
    if (typeof content === "string") {
      if (content.trim()) result.push({ role, content });
      continue;
    }

    if (!Array.isArray(content)) continue;

    // ── assistant ──
    if (role === "assistant") {
      // Drop: thinking, redacted_thinking (multi-turn thinking history from Claude Code)
      const textBlocks    = content.filter(b => b.type === "text" && (b.text || "").trim());
      const toolUseBlocks = content.filter(b => b.type === "tool_use");

      // Skip entirely empty assistant turns (avoids "Invalid assistant message" errors)
      if (!textBlocks.length && !toolUseBlocks.length) continue;

      const text = textBlocks.map(b => b.text).join("");
      const aMsg = { role: "assistant", content: text || null };

      if (toolUseBlocks.length) {
        aMsg.tool_calls = toolUseBlocks.map(b => ({
          id:   b.id || `toolu_${Math.random().toString(36).slice(2, 14)}`,
          type: "function",
          function: {
            name:      b.name || "",
            arguments: JSON.stringify(b.input ?? {}),
          },
        }));
      }

      result.push(aMsg);
      continue;
    }

    // ── user ──
    if (role === "user") {
      const textBlocks       = content.filter(b => b.type === "text");
      const toolResultBlocks = content.filter(b => b.type === "tool_result");

      // Text → user message
      if (textBlocks.length) {
        const text = textBlocks.map(b => b.text || "").join("");
        if (text.trim()) result.push({ role: "user", content: text });
      }

      // Tool results → role:tool messages (one per result block)
      for (const tr of toolResultBlocks) {
        let toolContent = "";
        if (typeof tr.content === "string") {
          toolContent = tr.content;
        } else if (Array.isArray(tr.content)) {
          toolContent = tr.content
            .filter(c => c.type === "text")
            .map(c => c.text || "")
            .join("\n");
        }
        result.push({
          role:         "tool",
          tool_call_id: tr.tool_use_id || "",
          content:      toolContent,
        });
      }

      // Completely empty user block — push placeholder to keep turn structure intact
      if (!textBlocks.length && !toolResultBlocks.length) {
        result.push({ role: "user", content: "" });
      }
      continue;
    }

    // ── fallback for other roles ──
    const text = content.filter(b => b.type === "text").map(b => b.text || "").join("");
    if (text) result.push({ role, content: text });
  }

  return result;
}

/**
 * Convert Anthropic tool definitions → OpenAI function definitions.
 * Renames input_schema → parameters; filters server tools.
 */
function toOpenAITools(tools) {
  return filterServerTools(tools).map(t => ({
    type: "function",
    function: {
      name:        t.name        || "",
      description: t.description || "",
      parameters:  t.input_schema || { type: "object", properties: {} },
    },
  }));
}

// ── OpenAI Response → Anthropic Response ─────────────────────────────────────
function oaiToAnthropic(oaiBody, model) {
  const choice  = oaiBody.choices?.[0] || {};
  const message = choice.message       || {};
  const content = [];

  if (message.content) {
    content.push({ type: "text", text: message.content });
  }

  for (const tc of (message.tool_calls || [])) {
    let rawInput = {};
    try { rawInput = JSON.parse(tc.function?.arguments || "{}"); } catch {}

    const { name, input } = fixToolCall(tc.function?.name || "", rawInput);

    content.push({
      type:  "tool_use",
      id:    tc.id || `toolu_${Math.random().toString(36).slice(2, 14)}`,
      name,
      input,
    });
  }

  const stopReason = choice.finish_reason === "tool_calls" ? "tool_use" : "end_turn";

  return {
    id:            `msg_${Math.random().toString(36).slice(2, 18)}`,
    type:          "message",
    role:          "assistant",
    model,
    content,
    stop_reason:   stopReason,
    stop_sequence: null,
    usage: {
      input_tokens:  oaiBody.usage?.prompt_tokens    || 0,
      output_tokens: oaiBody.usage?.completion_tokens || 0,
    },
  };
}

// ── OpenAI SSE Stream → Anthropic SSE Stream ─────────────────────────────────
// Text deltas are forwarded immediately.
// Tool call chunks are BUFFERED — name + accumulated argument string — and only
// emitted at stream end after fixToolCall() has had a chance to reshape them.
// This mirrors ollama-proxy's approach: tool calls are always sent as complete
// blocks, never as incremental deltas, because fixToolCall() may change both
// the tool name (sent in content_block_start) and argument field names.
function oaiStreamToAnthropic(oaiStream, res, model, connId, startTime) {
  const msgId = `msg_${Math.random().toString(36).slice(2, 18)}`;

  res.setHeader("Content-Type",      "text/event-stream");
  res.setHeader("Cache-Control",     "no-cache");
  res.setHeader("Connection",        "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");

  const sse = (event, data) => {
    if (!res.writableEnded) res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  };

  sse("message_start", {
    type: "message_start",
    message: {
      id: msgId, type: "message", role: "assistant", model,
      content: [], stop_reason: null,
      usage: { input_tokens: 0, output_tokens: 0 },
    },
  });

  const ka   = setInterval(() => { if (!res.writableEnded) res.write(": keep-alive\n\n"); }, KEEPALIVE_MS);
  const done = () => { clearInterval(ka); if (!res.writableEnded) res.end(); };

  let buf         = "";
  let textIdx     = -1;
  let textStarted = false;

  // Tool calls: Map<oaiIndex, { id, name, argsBuf }>
  // Keyed by OpenAI's tool_calls[].index (stable across chunks).
  const toolBuf = new Map();

  let inputTokens  = 0;
  let outputTokens = 0;
  let stopReason   = "end_turn";

  oaiStream.on("data", chunk => {
    buf += chunk.toString();
    const lines = buf.split("\n");
    buf = lines.pop() || "";

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const raw = line.slice(6).trim();
      if (raw === "[DONE]") continue;

      let p;
      try { p = JSON.parse(raw); } catch { continue; }

      const choice = p.choices?.[0];
      if (!choice) continue;
      const delta = choice.delta || {};

      // ── Text delta — emit immediately ──
      if (typeof delta.content === "string" && delta.content) {
        if (!textStarted) {
          textIdx = 0;           // text block is always index 0 when present
          sse("content_block_start", {
            type: "content_block_start", index: textIdx,
            content_block: { type: "text", text: "" },
          });
          textStarted = true;
        }
        sse("content_block_delta", {
          type: "content_block_delta", index: textIdx,
          delta: { type: "text_delta", text: delta.content },
        });
      }

      // ── Tool call deltas — buffer only, no SSE yet ──
      for (const tc of (delta.tool_calls || [])) {
        const oaiIdx = tc.index ?? 0;
        if (!toolBuf.has(oaiIdx)) {
          toolBuf.set(oaiIdx, {
            id:      tc.id || `toolu_${Math.random().toString(36).slice(2, 14)}`,
            name:    tc.function?.name || "",
            argsBuf: "",
          });
        }
        const entry = toolBuf.get(oaiIdx);
        // id / name only arrive in the first chunk; later chunks may refine name
        if (tc.id)               entry.id   = tc.id;
        if (tc.function?.name)   entry.name = tc.function.name;
        if (tc.function?.arguments) entry.argsBuf += tc.function.arguments;
      }

      // ── Finish reason ──
      if (choice.finish_reason) {
        stopReason = choice.finish_reason === "tool_calls" ? "tool_use" : "end_turn";
      }

      // ── Usage (last chunk, only when stream_options.include_usage=true) ──
      if (p.usage) {
        inputTokens  = p.usage.prompt_tokens    || 0;
        outputTokens = p.usage.completion_tokens || 0;
      }
    }
  });

  oaiStream.on("end", () => {
    // Close text block if we opened one
    if (textStarted) {
      sse("content_block_stop", { type: "content_block_stop", index: textIdx });
    }

    // Emit all buffered tool calls — after fixToolCall() — as complete blocks.
    // Block index continues from where text left off.
    let nextIdx = textStarted ? 1 : 0;

    for (const [, entry] of toolBuf) {
      let rawInput = {};
      try { rawInput = JSON.parse(entry.argsBuf || "{}"); } catch {}

      const { name, input } = fixToolCall(entry.name, rawInput);
      const toolId          = entry.id;
      const aIdx            = nextIdx++;

      sse("content_block_start", {
        type: "content_block_start", index: aIdx,
        content_block: { type: "tool_use", id: toolId, name, input: {} },
      });
      sse("content_block_delta", {
        type: "content_block_delta", index: aIdx,
        delta: { type: "input_json_delta", partial_json: JSON.stringify(input) },
      });
      sse("content_block_stop", { type: "content_block_stop", index: aIdx });
    }

    sse("message_delta", {
      type: "message_delta",
      delta: { stop_reason: stopReason, stop_sequence: null },
      usage: { output_tokens: outputTokens },
    });
    sse("message_stop", { type: "message_stop" });

    const elapsed = Date.now() - startTime;
    log(connId, `◀ END    reason=${stopReason}  elapsed=${elapsed}ms`);
    log(connId, `  tokens  in=${inputTokens}  out=${outputTokens}`);
    done();
  });

  oaiStream.on("error", e => {
    log(connId, "[STREAM ERROR]", e.message);
    done();
  });
}

// ── HTTP Request Helper ───────────────────────────────────────────────────────
function makeRequest(parsed, path, method, headers, onResponse) {
  const lib      = parsed.isHttps ? https : http;
  const fullPath = parsed.basePath + path;
  const req      = lib.request(
    { hostname: parsed.hostname, port: parsed.port, path: fullPath, method, headers },
    onResponse
  );
  req.setTimeout(600_000, () => req.destroy());
  return req;
}

// ── Passthrough Body Cleaner ──────────────────────────────────────────────────
// Claude Code attaches several Anthropic-proprietary structures to every request
// that vLLM cannot handle. This cleaner is applied to the body on ALL passthrough
// paths (/v1/messages → vLLM /v1/messages) before forwarding.
//
// 1. redacted_thinking content blocks
//    Enabled by the `redact-thinking-2026-02-12` beta header. In multi-turn
//    thinking sessions, Claude Code sends back previous reasoning as encrypted
//    opaque tokens (signed with Anthropic's private key). vLLM cannot decrypt
//    them and will error. They must be dropped from assistant message history.
//    The redacted block is simply omitted; any accompanying text blocks are kept.
//
// 2. cache_control fields
//    Claude Code's prompt-caching beta attaches `cache_control: {type:"ephemeral"}`
//    to system and message content blocks. vLLM's /v1/messages endpoint may reject
//    or mishandle these. Strip them from every content block and the system field.
//
// 3. anthropic-beta header (handled at the HTTP layer)
//    Our proxy builds fresh headers for every vLLM request (Content-Type +
//    Content-Length only), so Claude Code's experimental beta flags never reach
//    vLLM. This is intentional — no body-level fix needed here.

function stripCacheControl(obj) {
  if (!obj || typeof obj !== "object") return obj;
  const out = { ...obj };
  delete out.cache_control;
  return out;
}

function cleanContentBlocks(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return content;
  return content
    // Drop encrypted thinking tokens — vLLM has no key to decrypt them
    .filter(b => b.type !== "redacted_thinking")
    // Strip cache_control from every surviving block
    .map(b => stripCacheControl(b));
}

function cleanBodyForPassthrough(body) {
  const out = { ...body };

  // Clean system field (may be string or content-block array)
  if (out.system) {
    if (typeof out.system === "string") {
      // no-op, strings can't carry cache_control
    } else if (Array.isArray(out.system)) {
      out.system = out.system.map(b => stripCacheControl(b));
    }
  }

  // Clean each message's content
  if (Array.isArray(out.messages)) {
    out.messages = out.messages.map(msg => {
      if (!Array.isArray(msg.content)) return msg;
      const cleaned = cleanContentBlocks(msg.content);
      // If an assistant message becomes empty after dropping redacted_thinking,
      // keep a minimal placeholder so the turn structure stays valid
      if (msg.role === "assistant" && cleaned.length === 0) {
        return { ...msg, content: [{ type: "text", text: "" }] };
      }
      return { ...msg, content: cleaned };
    });
  }

  return out;
}

// ── Passthrough (body forwarded as-is, response streamed back) ────────────────
function passthroughRequest(parsed, path, body, res, isStream, connId) {
  const payload = JSON.stringify(body);
  const req     = makeRequest(
    parsed, path, "POST",
    { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) },
    r => {
      res.status(r.statusCode);
      for (const [k, v] of Object.entries(r.headers)) {
        if (!["transfer-encoding", "connection"].includes(k.toLowerCase())) res.setHeader(k, v);
      }

      if (isStream) {
        res.setHeader("Content-Type",      "text/event-stream");
        res.setHeader("Cache-Control",     "no-cache");
        res.setHeader("X-Accel-Buffering", "no");
        const ka = setInterval(() => { if (!res.writableEnded) res.write(": keep-alive\n\n"); }, KEEPALIVE_MS);
        r.on("data", c => { if (!res.writableEnded) res.write(c); });
        r.on("end",  () => { clearInterval(ka); if (!res.writableEnded) res.end(); });
      } else {
        let d = "";
        r.on("data", c => { d += c; });
        r.on("end",  () => { res.send(d); });
      }
    }
  );
  req.on("error", err => {
    if (connId) log(connId, "[ERROR]", err.message);
    if (!res.headersSent) res.status(502).json({ error: { type: "proxy_error", message: err.message } });
  });
  req.write(payload);
  req.end();
}

// ── Format Conversion Path (Scenario A, think=false) ─────────────────────────
// Converts Anthropic /v1/messages → OpenAI /v1/chat/completions,
// then converts the OpenAI response back to Anthropic format.
function noThinkConvert(body, res, connId, startTime) {
  const model    = resolveModel(body.model, false);
  const isStream = body.stream ?? false;

  const clientTools = filterServerTools(body.tools || []);

  const oaiBody = {
    model,
    messages:             toOpenAIMessages(body.messages, body.system),
    stream:               isStream,
    max_tokens:           body.max_tokens ?? 8192,
    // Key vLLM parameter: per-request thinking disable for Qwen3 series
    chat_template_kwargs: { enable_thinking: false },
    // Ask vLLM to include usage stats in the final streaming chunk
    ...(isStream ? { stream_options: { include_usage: true } } : {}),
    ...(clientTools.length ? { tools: toOpenAITools(clientTools) } : {}),
    ...(body.temperature != null ? { temperature: body.temperature } : {}),
    ...(body.top_p       != null ? { top_p:       body.top_p       } : {}),
  };

  log(connId, `→ /v1/chat/completions  model=${model}  stream=${isStream}`);

  const payload = JSON.stringify(oaiBody);
  const req     = makeRequest(
    VLLM_PARSED, "/v1/chat/completions", "POST",
    { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) },
    oaiRes => {
      // Forward non-200 errors back to Claude Code unchanged
      if (oaiRes.statusCode !== 200) {
        res.status(oaiRes.statusCode);
        let d = "";
        oaiRes.on("data", c => { d += c; });
        oaiRes.on("end",  () => {
          log(connId, `◀ ERROR  status=${oaiRes.statusCode}  body=${d.slice(0, 300)}`);
          res.send(d);
        });
        return;
      }

      if (isStream) {
        oaiStreamToAnthropic(oaiRes, res, model, connId, startTime);
      } else {
        let d = "";
        oaiRes.on("data", c => { d += c; });
        oaiRes.on("end",  () => {
          try {
            const anthropicResp = oaiToAnthropic(JSON.parse(d), model);
            const elapsed = Date.now() - startTime;
            log(connId, `◀ END    reason=${anthropicResp.stop_reason}  elapsed=${elapsed}ms`);
            log(connId, `  tokens  in=${anthropicResp.usage.input_tokens}  out=${anthropicResp.usage.output_tokens}`);
            res.json(anthropicResp);
          } catch (err) {
            log(connId, "[PARSE ERROR]", err.message, d.slice(0, 300));
            if (!res.headersSent) res.status(500).json({ error: "Failed to parse vLLM response" });
          }
        });
      }
    }
  );
  req.on("error", err => {
    log(connId, "[ERROR]", err.message);
    if (!res.headersSent) res.status(502).json({ error: { type: "proxy_error", message: err.message } });
  });
  req.write(payload);
  req.end();
}

// ── Routes ────────────────────────────────────────────────────────────────────

// Primary Claude Code endpoint — all LLM requests arrive here
app.post("/v1/messages", (req, res) => {
  const body      = req.body;
  const connId    = newConnId();
  const startTime = Date.now();

  if (body.model) body.model = cleanModelName(body.model);

  const useThink = resolveThink(body);
  const model    = resolveModel(body.model, useThink);

  log(connId, `▶ START  model=${model}  think=${useThink}  stream=${body.stream ?? false}`);

  if (needsConversion(useThink)) {
    // Scenario A, think=false → Anthropic→OpenAI conversion path
    noThinkConvert(body, res, connId, startTime);
    return;
  }

  // All other cases → passthrough to /v1/messages
  // (Scenario A think=true) or (Scenario B either side)
  const target     = getTargetParsed(useThink);
  const targetName = (useThink && VLLM_THINK_PARSED) ? "THINK_URL" : "VLLM_URL";

  const rawForward = {
    ...body,
    model,
    // Always filter server tools — vLLM may not know web_search_20250305 etc.
    ...(body.tools?.length ? { tools: filterServerTools(body.tools) } : {}),
  };

  // Scenario B no-think server: remove thinking block so vLLM uses server default
  if (!useThink) delete rawForward.thinking;

  // Strip redacted_thinking blocks and cache_control fields before forwarding.
  // Claude Code's beta features (redact-thinking-2026-02-12, prompt-caching-scope-*)
  // produce these structures, which vLLM cannot process.
  const forwardBody = cleanBodyForPassthrough(rawForward);

  log(connId, `→ /v1/messages  target=${targetName}`);
  passthroughRequest(target, "/v1/messages", forwardBody, res, body.stream ?? false, connId);
});

// Token counting — native vLLM Anthropic endpoint (PR #35588), direct passthrough
app.post("/v1/messages/count_tokens", (req, res) => {
  const body = req.body;
  if (body.model) body.model = cleanModelName(body.model);
  log("--CTX-", `count_tokens  model=${body.model || "(unset)"}`);
  passthroughRequest(VLLM_PARSED, "/v1/messages/count_tokens", cleanBodyForPassthrough(body), res, false, null);
});

// Models list
app.get("/v1/models", (_req, res) => {
  if (VLLM_THINK_PARSED) {
    // Scenario B: compose list from alias ENV vars so Claude Code sees both endpoints
    const now  = Math.floor(Date.now() / 1000);
    const data = [];

    if (MODEL_ALIAS) {
      data.push({
        id: MODEL_ALIAS, object: "model", created: now,
        owned_by: "vllm-proxy", context_window: CONTEXT_WINDOW,
      });
    }
    if (MODEL_THINK_ALIAS && MODEL_THINK_ALIAS !== MODEL_ALIAS) {
      data.push({
        id: MODEL_THINK_ALIAS, object: "model", created: now,
        owned_by: "vllm-proxy", context_window: CONTEXT_WINDOW,
      });
    }

    return res.json({ object: "list", data });
  }

  // Scenario A: passthrough to vLLM — it returns its own model list
  const lib = VLLM_PARSED.isHttps ? https : http;
  lib.get(`${VLLM_URL}/v1/models`, r => {
    let d = "";
    r.on("data", c => { d += c; });
    r.on("end",  () => {
      try   { res.json(JSON.parse(d)); }
      catch { res.json({ object: "list", data: [] }); }
    });
  }).on("error", () => res.json({ object: "list", data: [] }));
});

// All other paths → passthrough to VLLM_URL unchanged
app.all("*", (req, res) => {
  const chunks = [];
  req.on("data", c => chunks.push(c));
  req.on("end",  () => {
    const raw  = Buffer.concat(chunks);
    const lib  = VLLM_PARSED.isHttps ? https : http;
    const opts = {
      hostname: VLLM_PARSED.hostname,
      port:     VLLM_PARSED.port,
      path:     VLLM_PARSED.basePath + req.url,
      method:   req.method,
      headers:  { ...req.headers, host: `${VLLM_PARSED.hostname}:${VLLM_PARSED.port}` },
    };
    delete opts.headers["transfer-encoding"];
    delete opts.headers["connection"];

    const p = lib.request(opts, r => {
      res.status(r.statusCode);
      for (const [k, v] of Object.entries(r.headers)) res.setHeader(k, v);
      r.pipe(res);
    });
    p.on("error", err => {
      if (!res.headersSent) res.status(502).json({ error: err.message });
    });
    if (raw.length) p.write(raw);
    p.end();
  });
});

// ── Start ──────────────────────────────────────────────────────────────────────
app.listen(PROXY_PORT, "0.0.0.0", () => {
  const B = "═".repeat(46);
  console.log(`[${ts()}] ╔${B}╗`);
  console.log(`[${ts()}] ║${"       vllm-proxy  starting up         "}      ║`);
  console.log(`[${ts()}] ╚${B}╝`);
  console.log(`[${ts()}] [ENV] VLLM_URL               = ${VLLM_URL}`);
  console.log(`[${ts()}] [ENV] VLLM_THINK_URL         = ${VLLM_THINK_URL || "(none)"}`);
  console.log(`[${ts()}] [ENV] PROXY_PORT             = ${PROXY_PORT}`);
  console.log(`[${ts()}] [ENV] FORCE_MODEL            = ${FORCE_MODEL || "(none — use request model)"}`);
  console.log(`[${ts()}] [ENV] FORCE_MODEL_THINK      = ${FORCE_MODEL_THINK || "(none)"}`);
  console.log(`[${ts()}] [ENV] MODEL_ALIAS            = ${MODEL_ALIAS || "(none)"}`);
  console.log(`[${ts()}] [ENV] MODEL_THINK_ALIAS      = ${MODEL_THINK_ALIAS || "(none)"}`);
  console.log(`[${ts()}] [ENV] CONTEXT_WINDOW         = ${CONTEXT_WINDOW}`);
  if (VLLM_THINK_PARSED) {
    console.log(`[${ts()}] [MODE] Scenario B — dual-URL passthrough`);
    console.log(`[${ts()}]        think=true  → VLLM_THINK_URL /v1/messages`);
    console.log(`[${ts()}]        think=false → VLLM_URL       /v1/messages`);
  } else {
    console.log(`[${ts()}] [MODE] Scenario A — single URL`);
    console.log(`[${ts()}]        think=true  → VLLM_URL /v1/messages`);
    console.log(`[${ts()}]        think=false → VLLM_URL /v1/chat/completions + conversion`);
  }
  console.log(`[${ts()}] vLLM Proxy started on port ${PROXY_PORT}`);
});
