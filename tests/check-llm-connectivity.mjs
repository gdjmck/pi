#!/usr/bin/env node
// Connectivity check for OpenRouter (including :free + tools models) and custom relays configured in .env.

import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ENV_PATH = resolve(REPO_ROOT, ".env");
const REQUEST_TIMEOUT_MS = 25_000;

function loadDotEnv(filePath) {
	if (!existsSync(filePath)) return {};
	const content = readFileSync(filePath, "utf8");
	const parsed = {};
	for (const rawLine of content.split(/\r?\n/)) {
		const line = rawLine.trim();
		if (!line || line.startsWith("#")) continue;
		const eqIndex = line.indexOf("=");
		if (eqIndex <= 0) continue;
		const key = line.slice(0, eqIndex).trim();
		let value = line.slice(eqIndex + 1).trim();
		if (
			(value.startsWith('"') && value.endsWith('"')) ||
			(value.startsWith("'") && value.endsWith("'"))
		) {
			value = value.slice(1, -1);
		}
		parsed[key] = value;
	}
	return parsed;
}

function getEnv(dotEnv, key, fallback = "") {
	const fromProcess = process.env[key];
	if (fromProcess !== undefined && fromProcess !== "") return fromProcess;
	const fromFile = dotEnv[key];
	if (fromFile !== undefined && fromFile !== "") return fromFile;
	return fallback;
}

function maskSecret(secret) {
	if (!secret) return "(empty)";
	if (secret.length <= 10) return "***";
	return `${secret.slice(0, 6)}...${secret.slice(-4)}`;
}

function trimTrailingSlashes(url) {
	return url.replace(/\/+$/, "");
}

function parseJsonHeaders(raw) {
	if (!raw) return {};
	try {
		const obj = JSON.parse(raw);
		if (obj && typeof obj === "object" && !Array.isArray(obj)) {
			const out = {};
			for (const [k, v] of Object.entries(obj)) {
				if (typeof v === "string") out[k] = v;
			}
			return out;
		}
	} catch (error) {
		console.warn(`Warning: failed to parse JSON headers (${error.message})`);
	}
	return {};
}

async function fetchJsonOrText(url, options) {
	const startedAt = Date.now();
	try {
		const res = await fetch(url, {
			...options,
			signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
		});
		const text = await res.text();
		let json = null;
		try {
			json = JSON.parse(text);
		} catch {
			// non-JSON response (e.g., SSE or plain error text)
		}
		return { ok: res.ok, status: res.status, latencyMs: Date.now() - startedAt, text, json };
	} catch (error) {
		return {
			ok: false,
			status: 0,
			latencyMs: Date.now() - startedAt,
			text: "",
			json: null,
			error: error instanceof Error ? error.message : String(error),
		};
	}
}

function extractSseResponseText(rawSse) {
	const chunks = [];
	for (const line of rawSse.split(/\r?\n/)) {
		if (!line.startsWith("data:")) continue;
		const payload = line.slice(5).trim();
		if (!payload || payload === "[DONE]") continue;
		try {
			const event = JSON.parse(payload);
			if (event.type === "response.output_text.delta" && typeof event.delta === "string") {
				chunks.push(event.delta);
			} else if (typeof event.choices?.[0]?.delta?.content === "string") {
				chunks.push(event.choices[0].delta.content);
			} else if (
				event.type === "response.completed" &&
				Array.isArray(event.response?.output) &&
				chunks.length === 0
			) {
				for (const item of event.response.output) {
					for (const part of item.content ?? []) {
						if (typeof part.text === "string") chunks.push(part.text);
					}
				}
			}
		} catch {
			// ignore partial/non-JSON SSE lines
		}
	}
	return chunks.join("").trim();
}

function extractResponsesJsonText(json) {
	if (!json || typeof json !== "object") return "";
	if (typeof json.output_text === "string") return json.output_text.trim();
	if (Array.isArray(json.output)) {
		const parts = [];
		for (const item of json.output) {
			for (const block of item.content ?? []) {
				if (typeof block.text === "string") parts.push(block.text);
			}
		}
		return parts.join("").trim();
	}
	return "";
}

function snippet(text, maxLen = 140) {
	const singleLine = String(text ?? "").replace(/\s+/g, " ").trim();
	return singleLine.length > maxLen ? `${singleLine.slice(0, maxLen)}...` : singleLine;
}

function discoverRelays(dotEnv) {
	const indices = new Set();
	for (const key of [...Object.keys(dotEnv), ...Object.keys(process.env)]) {
		const match = /^RELAY_(\d+)_/.exec(key);
		if (match) indices.add(Number(match[1]));
	}
	const sorted = [...indices].sort((a, b) => a - b);
	return sorted.map((n) => {
		const prefix = `RELAY_${n}_`;
		const modelsRaw = getEnv(dotEnv, `${prefix}MODELS`);
		return {
			index: n,
			id: getEnv(dotEnv, `${prefix}ID`, `relay-${n}`),
			name: getEnv(dotEnv, `${prefix}NAME`, `Custom Relay ${n}`),
			api: getEnv(dotEnv, `${prefix}API`, "openai-completions"),
			baseUrl: trimTrailingSlashes(getEnv(dotEnv, `${prefix}BASE_URL`)),
			apiKey: getEnv(dotEnv, `${prefix}API_KEY`),
			models: modelsRaw
				.split(",")
				.map((m) => m.trim())
				.filter(Boolean),
			headers: parseJsonHeaders(getEnv(dotEnv, `${prefix}HEADERS`)),
			catalogUrl: getEnv(dotEnv, `${prefix}MODEL_CATALOG_URL`),
		};
	});
}

async function testOpenRouter(dotEnv, summary) {
	console.log("=== [1] OpenRouter Connectivity ===");
	const apiKey = getEnv(dotEnv, "OPENROUTER_API_KEY");
	const baseUrl = trimTrailingSlashes(getEnv(dotEnv, "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"));

	if (!apiKey) {
		console.log("SKIP: OPENROUTER_API_KEY is empty.");
		summary.push({ target: "openrouter", ok: false, detail: "OPENROUTER_API_KEY missing" });
		return;
	}
	console.log(`Base URL: ${baseUrl}`);
	console.log(`API Key : ${maskSecret(apiKey)}`);

	// 1) Key check via /key
	const keyRes = await fetchJsonOrText(`${baseUrl}/key`, {
		method: "GET",
		headers: { Authorization: `Bearer ${apiKey}`, Accept: "application/json" },
	});
	if (keyRes.ok) {
		const label = keyRes.json?.data?.label ?? "(no label)";
		const isFreeTier = keyRes.json?.data?.is_free_tier;
		console.log(`[PASS] GET /key (${keyRes.status}, ${keyRes.latencyMs}ms) label=${label}, free_tier=${isFreeTier}`);
	} else {
		console.log(
			`[FAIL] GET /key (status=${keyRes.status}, ${keyRes.latencyMs}ms): ${keyRes.error ?? snippet(keyRes.text)}`,
		);
		summary.push({
			target: "openrouter/key",
			ok: false,
			detail: keyRes.error ?? `HTTP ${keyRes.status}: ${snippet(keyRes.text, 80)}`,
		});
		return;
	}

	// 2) Fetch /models and filter :free + tools
	const modelsRes = await fetchJsonOrText(`${baseUrl}/models`, {
		method: "GET",
		headers: { Authorization: `Bearer ${apiKey}`, Accept: "application/json" },
	});
	if (!modelsRes.ok || !Array.isArray(modelsRes.json?.data)) {
		console.log(
			`[FAIL] GET /models (status=${modelsRes.status}, ${modelsRes.latencyMs}ms): ${modelsRes.error ?? snippet(modelsRes.text)}`,
		);
		summary.push({
			target: "openrouter/models",
			ok: false,
			detail: modelsRes.error ?? `HTTP ${modelsRes.status}`,
		});
		return;
	}

	const allModels = modelsRes.json.data;
	const freeModels = allModels.filter((m) => typeof m.id === "string" && m.id.endsWith(":free"));
	const freeToolModels = freeModels.filter(
		(m) => Array.isArray(m.supported_parameters) && m.supported_parameters.includes("tools"),
	);
	console.log(
		`[PASS] GET /models (${modelsRes.status}, ${modelsRes.latencyMs}ms): total=${allModels.length}, :free=${freeModels.length}, :free+tools=${freeToolModels.length}`,
	);
	if (freeToolModels.length > 0) {
		console.log("Sample :free + tools models:");
		for (const m of freeToolModels.slice(0, 8)) {
			console.log(`  - ${m.id} (ctx=${m.context_length ?? "?"})`);
		}
	}

	// 3) Live chat completion smoke test against up to 3 :free+tools models (in case first is rate-limited)
	const candidates = freeToolModels.slice(0, 3);
	if (candidates.length === 0) {
		console.log("[WARN] No :free + tools models found to smoke test.");
		summary.push({ target: "openrouter/chat", ok: false, detail: "No :free + tools models available" });
		return;
	}

	let chatPassed = false;
	let lastDetail = "";
	for (const candidate of candidates) {
		const chatRes = await fetchJsonOrText(`${baseUrl}/chat/completions`, {
			method: "POST",
			headers: {
				Authorization: `Bearer ${apiKey}`,
				"Content-Type": "application/json",
				Accept: "application/json",
			},
			body: JSON.stringify({
				model: candidate.id,
				messages: [{ role: "user", content: "Reply with exactly: OK" }],
				max_tokens: 16,
				temperature: 0,
			}),
		});
		if (chatRes.ok) {
			const msg = chatRes.json?.choices?.[0]?.message;
			const reply = snippet(msg?.content || msg?.reasoning || "(empty content)");
			console.log(`[PASS] POST /chat/completions [${candidate.id}] (${chatRes.status}, ${chatRes.latencyMs}ms): ${reply}`);
			summary.push({ target: `openrouter/${candidate.id}`, ok: true, detail: `${chatRes.latencyMs}ms: ${reply}` });
			chatPassed = true;
			break;
		}
		lastDetail = chatRes.error ?? `HTTP ${chatRes.status}: ${snippet(chatRes.text, 100)}`;
		console.log(`[WARN] POST /chat/completions [${candidate.id}] failed (${chatRes.latencyMs}ms): ${lastDetail}`);
	}

	if (!chatPassed) {
		summary.push({ target: "openrouter/chat", ok: false, detail: lastDetail });
	}
}

async function testRelayModel(relay, modelId) {
	const baseHeaders = {
		"Content-Type": "application/json",
		...relay.headers,
	};

	if (relay.api === "openai-responses") {
		const url = `${relay.baseUrl}/responses`;
		const headers = { Authorization: `Bearer ${relay.apiKey}`, ...baseHeaders };

		// Try non-streaming first; if proxy requires stream=true, retry with streaming.
		let res = await fetchJsonOrText(url, {
			method: "POST",
			headers,
			body: JSON.stringify({
				model: modelId,
				input: "Reply with exactly: OK",
				max_output_tokens: 16,
			}),
		});

		if (res.ok) {
			const reply = res.json ? extractResponsesJsonText(res.json) : extractSseResponseText(res.text);
			return { ok: true, status: res.status, latencyMs: res.latencyMs, reply: snippet(reply || "(ok)") };
		}

		// Retry with stream=true + instructions (common requirement for Codex/Responses relays)
		const streamRes = await fetchJsonOrText(url, {
			method: "POST",
			headers: { ...headers, Accept: "text/event-stream" },
			body: JSON.stringify({
				model: modelId,
				instructions: "You are a helpful assistant.",
				input: [{ role: "user", content: [{ type: "input_text", text: "Reply with exactly: OK" }] }],
				stream: true,
			}),
		});
		if (streamRes.ok) {
			const reply = streamRes.json
				? extractResponsesJsonText(streamRes.json)
				: extractSseResponseText(streamRes.text);
			return {
				ok: true,
				status: streamRes.status,
				latencyMs: streamRes.latencyMs,
				reply: snippet(reply || "(stream ok)"),
			};
		}

		return {
			ok: false,
			status: streamRes.status || res.status,
			latencyMs: streamRes.latencyMs,
			error:
				streamRes.error ??
				`non-stream HTTP ${res.status}: ${snippet(res.text, 100)} | stream HTTP ${streamRes.status}: ${snippet(streamRes.text, 100)}`,
		};
	}

	if (relay.api === "openai-completions") {
		const res = await fetchJsonOrText(`${relay.baseUrl}/chat/completions`, {
			method: "POST",
			headers: { Authorization: `Bearer ${relay.apiKey}`, ...baseHeaders },
			body: JSON.stringify({
				model: modelId,
				messages: [{ role: "user", content: "Reply with exactly: OK" }],
				max_tokens: 16,
				temperature: 0,
			}),
		});
		if (res.ok) {
			const reply = snippet(res.json?.choices?.[0]?.message?.content || "(ok)");
			return { ok: true, status: res.status, latencyMs: res.latencyMs, reply };
		}
		return {
			ok: false,
			status: res.status,
			latencyMs: res.latencyMs,
			error: res.error ?? `HTTP ${res.status}: ${snippet(res.text, 120)}`,
		};
	}

	if (relay.api === "anthropic-messages") {
		const url = relay.baseUrl.endsWith("/v1") ? `${relay.baseUrl}/messages` : `${relay.baseUrl}/v1/messages`;
		const res = await fetchJsonOrText(url, {
			method: "POST",
			headers: {
				"x-api-key": relay.apiKey,
				"anthropic-version": "2023-06-01",
				...baseHeaders,
			},
			body: JSON.stringify({
				model: modelId,
				max_tokens: 16,
				messages: [{ role: "user", content: "Reply with exactly: OK" }],
			}),
		});
		if (res.ok) {
			const reply = snippet(res.json?.content?.[0]?.text || "(ok)");
			return { ok: true, status: res.status, latencyMs: res.latencyMs, reply };
		}
		return {
			ok: false,
			status: res.status,
			latencyMs: res.latencyMs,
			error: res.error ?? `HTTP ${res.status}: ${snippet(res.text, 120)}`,
		};
	}

	if (relay.api === "google-generative-ai") {
		const url = `${relay.baseUrl}/models/${encodeURIComponent(modelId)}:generateContent?key=${encodeURIComponent(relay.apiKey)}`;
		const res = await fetchJsonOrText(url, {
			method: "POST",
			headers: baseHeaders,
			body: JSON.stringify({
				contents: [{ role: "user", parts: [{ text: "Reply with exactly: OK" }] }],
				generationConfig: { maxOutputTokens: 16 },
			}),
		});
		if (res.ok) {
			const reply = snippet(res.json?.candidates?.[0]?.content?.parts?.[0]?.text || "(ok)");
			return { ok: true, status: res.status, latencyMs: res.latencyMs, reply };
		}
		return {
			ok: false,
			status: res.status,
			latencyMs: res.latencyMs,
			error: res.error ?? `HTTP ${res.status}: ${snippet(res.text, 120)}`,
		};
	}

	return { ok: false, status: 0, latencyMs: 0, error: `Unsupported RELAY_${relay.index}_API: ${relay.api}` };
}

async function testRelays(dotEnv, summary) {
	console.log("\n=== [2] Custom Relays Connectivity ===");
	const relays = discoverRelays(dotEnv);
	const activeRelays = relays.filter((r) => r.baseUrl && r.apiKey);

	if (activeRelays.length === 0) {
		console.log("SKIP: No active RELAY_N_* configured (missing BASE_URL or API_KEY).");
		return;
	}

	for (const relay of activeRelays) {
		console.log(`\n--- Relay #${relay.index}: ${relay.id} (${relay.name}) ---`);
		console.log(`API     : ${relay.api}`);
		console.log(`Base URL: ${relay.baseUrl}`);
		console.log(`API Key : ${maskSecret(relay.apiKey)}`);

		// Optional catalog check
		const catalogUrl = relay.catalogUrl || `${relay.baseUrl}/models`;
		const catRes = await fetchJsonOrText(catalogUrl, {
			method: "GET",
			headers: {
				Authorization: `Bearer ${relay.apiKey}`,
				Accept: "application/json",
				...relay.headers,
			},
		});
		if (catRes.ok) {
			const list = Array.isArray(catRes.json?.data)
				? catRes.json.data
				: Array.isArray(catRes.json?.models)
					? catRes.json.models
					: [];
			const ids = list.map((item) => item.id ?? item.slug ?? item.name).filter(Boolean);
			console.log(`[PASS] GET ${catalogUrl} (${catRes.status}, ${catRes.latencyMs}ms): ${ids.length} models`);
			if (ids.length > 0) {
				console.log(`  Sample models: ${ids.slice(0, 8).join(", ")}`);
			}
		} else {
			console.log(
				`[INFO] GET ${catalogUrl} returned status=${catRes.status} (${catRes.latencyMs}ms): ${catRes.error ?? snippet(catRes.text, 100)}`,
			);
		}

		if (relay.models.length === 0) {
			console.log(`[WARN] RELAY_${relay.index}_MODELS is empty; skipping inference test.`);
			summary.push({ target: `${relay.id}`, ok: false, detail: "No models listed" });
			continue;
		}

		for (const modelId of relay.models) {
			const result = await testRelayModel(relay, modelId);
			if (result.ok) {
				console.log(`[PASS] ${relay.id}/${modelId} (${result.status}, ${result.latencyMs}ms): ${result.reply}`);
				summary.push({ target: `${relay.id}/${modelId}`, ok: true, detail: `${result.latencyMs}ms: ${result.reply}` });
			} else {
				console.log(`[FAIL] ${relay.id}/${modelId} (status=${result.status}, ${result.latencyMs}ms): ${result.error}`);
				summary.push({ target: `${relay.id}/${modelId}`, ok: false, detail: result.error });
			}
		}
	}
}

async function main() {
	console.log(`Loading config from: ${ENV_PATH}`);
	const dotEnv = loadDotEnv(ENV_PATH);
	const summary = [];

	await testOpenRouter(dotEnv, summary);
	await testRelays(dotEnv, summary);

	console.log("\n=== Summary ===");
	for (const row of summary) {
		console.log(`${row.ok ? "[PASS]" : "[FAIL]"} ${row.target} -> ${row.detail}`);
	}

	const allOk = summary.length > 0 && summary.every((row) => row.ok);
	process.exit(allOk ? 0 : 1);
}

main();
