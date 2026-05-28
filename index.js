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
    let input = {};
    try { input = JSON.parse(tc.function?.arguments || "{}"); } catch {}
    content.push({
      type:  "tool_use",
      id:    tc.id || `toolu_${Math.random().toString(36).slice(2, 14)}`,
      name:  tc.function?.name || "",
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

  let buf          = "";
  let textIdx      = -1;
  let nextBlockIdx = 0;
  let textStarted  = false;

  // Map: OpenAI tool_calls[].index → { aIdx, toolId, name }
  // OpenAI streaming sends tool call fields across multiple chunks by index.
  const toolMap = new Map();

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

      // ── Text delta ──
      if (typeof delta.content === "string" && delta.content) {
        if (!textStarted) {
          textIdx = nextBlockIdx++;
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

      // ── Tool call deltas ──
      // Each tool call has a stable index; id/name only appear in the first chunk.
      for (const tc of (delta.tool_calls || [])) {
        const oaiIdx = tc.index ?? 0;

        if (!toolMap.has(oaiIdx)) {
          const aIdx   = nextBlockIdx++;
          const toolId = tc.id || `toolu_${Math.random().toString(36).slice(2, 14)}`;
          const name   = tc.function?.name || "";
          toolMap.set(oaiIdx, { aIdx, toolId, name });
          sse("content_block_start", {
            type: "content_block_start", index: aIdx,
            content_block: { type: "tool_use", id: toolId, name, input: {} },
          });
        }

        if (tc.function?.arguments) {
          const { aIdx } = toolMap.get(oaiIdx);
          sse("content_block_delta", {
            type: "content_block_delta", index: aIdx,
            delta: { type: "input_json_delta", partial_json: tc.function.arguments },
          });
        }
      }

      // ── Finish reason ──
      if (choice.finish_reason) {
        stopReason = choice.finish_reason === "tool_calls" ? "tool_use" : "end_turn";
      }

      // ── Usage (appears in last chunk when stream_options.include_usage=true) ──
      if (p.usage) {
        inputTokens  = p.usage.prompt_tokens    || 0;
        outputTokens = p.usage.completion_tokens || 0;
      }
    }
  });

  oaiStream.on("end", () => {
    // Close text block
    if (textStarted) {
      sse("content_block_stop", { type: "content_block_stop", index: textIdx });
    }
    // Close all tool blocks
    for (const [, { aIdx }] of toolMap) {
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

  const forwardBody = {
    ...body,
    model,
    // Always filter server tools — vLLM may not know web_search_20250305 etc.
    ...(body.tools?.length ? { tools: filterServerTools(body.tools) } : {}),
  };

  // Scenario B no-think server: remove thinking block so vLLM uses server default
  if (!useThink) delete forwardBody.thinking;

  log(connId, `→ /v1/messages  target=${targetName}`);
  passthroughRequest(target, "/v1/messages", forwardBody, res, body.stream ?? false, connId);
});

// Token counting — native vLLM Anthropic endpoint (PR #35588), direct passthrough
app.post("/v1/messages/count_tokens", (req, res) => {
  const body = req.body;
  if (body.model) body.model = cleanModelName(body.model);
  log("--CTX-", `count_tokens  model=${body.model || "(unset)"}`);
  passthroughRequest(VLLM_PARSED, "/v1/messages/count_tokens", body, res, false, null);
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
