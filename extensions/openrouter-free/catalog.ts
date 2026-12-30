import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import type { ProviderModelConfig } from "@earendil-works/pi-coding-agent";

export type OpenRouterFreeModelConfig = Extract<ProviderModelConfig, { type?: "chat" }>;

export const OPENROUTER_FREE_PROVIDER_ID = "openrouter-free";
export const DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1";
export const DEFAULT_REFRESH_INTERVAL_MS = 60 * 60 * 1000;
const MIN_REFRESH_INTERVAL_MS = 60 * 1000;
const OPENROUTER_FETCH_TIMEOUT_MS = 15_000;
const DEFAULT_CONTEXT_WINDOW = 128_000;
const DEFAULT_MAX_TOKENS = 16_384;

export interface OpenRouterFreeCache {
	updatedAt: number;
	baseUrl: string;
	models: OpenRouterFreeModelConfig[];
}

export interface FetchOpenRouterFreeModelsOptions {
	baseUrl?: string;
	apiKey?: string;
	fetchFn?: typeof globalThis.fetch;
	signal?: AbortSignal;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function positiveNumber(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) && value > 0 ? Math.floor(value) : undefined;
}

function stringList(value: unknown): string[] {
	if (!Array.isArray(value)) return [];
	return value.filter((item): item is string => typeof item === "string");
}

function trimTrailingSlashes(url: string): string {
	return url.replace(/\/+$/, "");
}

/**
 * Parse OpenRouter's `GET /models` response payload and keep only models with the `:free` tag
 * that also advertise tool calling (`supported_parameters` contains `"tools"`).
 */
export function parseOpenRouterFreeModels(payload: unknown): OpenRouterFreeModelConfig[] {
	if (!isRecord(payload) || !Array.isArray(payload.data)) {
		throw new Error("Invalid OpenRouter /models payload: expected { data: [...] }");
	}

	const models: OpenRouterFreeModelConfig[] = [];
	const seen = new Set<string>();

	for (const raw of payload.data) {
		if (!isRecord(raw) || typeof raw.id !== "string") continue;
		const id = raw.id.trim();
		if (!id.endsWith(":free") || seen.has(id)) continue;

		const supportedParameters = stringList(raw.supported_parameters);
		if (!supportedParameters.includes("tools")) continue;

		const topProvider = isRecord(raw.top_provider) ? raw.top_provider : undefined;
		const architecture = isRecord(raw.architecture) ? raw.architecture : undefined;
		const inputModalities = stringList(architecture?.input_modalities);

		const contextWindow =
			positiveNumber(topProvider?.context_length) ?? positiveNumber(raw.context_length) ?? DEFAULT_CONTEXT_WINDOW;
		const maxTokens =
			positiveNumber(topProvider?.max_completion_tokens) ?? Math.min(contextWindow, DEFAULT_MAX_TOKENS);
		const reasoning = supportedParameters.includes("reasoning") || supportedParameters.includes("include_reasoning");
		const input: ("text" | "image")[] = inputModalities.includes("image") ? ["text", "image"] : ["text"];
		const name = typeof raw.name === "string" && raw.name.trim() ? raw.name.trim() : id;

		seen.add(id);
		models.push({
			type: "chat",
			id,
			name,
			reasoning,
			input,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow,
			maxTokens,
		});
	}

	return models;
}

/** Fetch live OpenRouter `:free` models that support tool calling. */
export async function fetchOpenRouterFreeModels(
	options: FetchOpenRouterFreeModelsOptions = {},
): Promise<OpenRouterFreeModelConfig[]> {
	const baseUrl = trimTrailingSlashes(options.baseUrl?.trim() || DEFAULT_OPENROUTER_BASE_URL);
	const fetchFn = options.fetchFn ?? globalThis.fetch;
	const headers: Record<string, string> = { accept: "application/json" };
	if (options.apiKey) headers.authorization = `Bearer ${options.apiKey}`;

	const timeoutSignal = AbortSignal.timeout(OPENROUTER_FETCH_TIMEOUT_MS);
	const signal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;

	const response = await fetchFn(`${baseUrl}/models`, {
		method: "GET",
		headers,
		signal,
	});
	if (!response.ok) {
		throw new Error(`OpenRouter /models request failed with HTTP ${response.status}`);
	}
	const payload: unknown = await response.json();
	return parseOpenRouterFreeModels(payload);
}

/** Read the persisted OpenRouter `:free` cache if present and structurally valid. */
export function readFreeModelsCache(cachePath: string): OpenRouterFreeCache | undefined {
	if (!existsSync(cachePath)) return undefined;
	try {
		const raw: unknown = JSON.parse(readFileSync(cachePath, "utf8"));
		if (!isRecord(raw) || typeof raw.updatedAt !== "number" || !Array.isArray(raw.models)) return undefined;
		const models: OpenRouterFreeModelConfig[] = [];
		for (const item of raw.models) {
			if (!isRecord(item) || typeof item.id !== "string" || typeof item.name !== "string") continue;
			models.push({
				type: "chat",
				id: item.id,
				name: item.name,
				reasoning: Boolean(item.reasoning),
				input: Array.isArray(item.input) && item.input.includes("image") ? ["text", "image"] : ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: positiveNumber(item.contextWindow) ?? DEFAULT_CONTEXT_WINDOW,
				maxTokens: positiveNumber(item.maxTokens) ?? DEFAULT_MAX_TOKENS,
			});
		}
		return {
			updatedAt: raw.updatedAt,
			baseUrl: typeof raw.baseUrl === "string" && raw.baseUrl ? raw.baseUrl : DEFAULT_OPENROUTER_BASE_URL,
			models,
		};
	} catch {
		return undefined;
	}
}

/** Persist the OpenRouter `:free` cache to disk for offline fallback and hourly TTL tracking. */
export function writeFreeModelsCache(cachePath: string, cache: OpenRouterFreeCache): void {
	mkdirSync(dirname(cachePath), { recursive: true });
	writeFileSync(cachePath, `${JSON.stringify(cache, null, "\t")}\n`, "utf8");
}

/** Whether the cache is missing or older than `intervalMs`. */
export function isCacheStale(cache: OpenRouterFreeCache | undefined, nowMs: number, intervalMs: number): boolean {
	if (!cache) return true;
	return nowMs - cache.updatedAt >= intervalMs;
}

/** Resolve refresh interval from `OPENROUTER_FREE_REFRESH_MINUTES` (defaults to 60 minutes). */
export function resolveRefreshIntervalMs(env: Record<string, string | undefined> = process.env): number {
	const raw = env.OPENROUTER_FREE_REFRESH_MINUTES?.trim();
	if (!raw) return DEFAULT_REFRESH_INTERVAL_MS;
	const minutes = Number.parseFloat(raw);
	if (!Number.isFinite(minutes) || minutes <= 0) return DEFAULT_REFRESH_INTERVAL_MS;
	return Math.max(MIN_REFRESH_INTERVAL_MS, Math.round(minutes * 60 * 1000));
}
