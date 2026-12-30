import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { ModelThinkingLevel } from "@earendil-works/pi-ai";
import { getAgentDir } from "@earendil-works/pi-coding-agent";

export const DEFAULT_FALLBACK_PROVIDER = "fallback";
export const DEFAULT_FALLBACK_ID = "auto";
export const DEFAULT_FALLBACK_NAME = "Auto Fallback";
export const DEFAULT_TRANSIENT_COOLDOWN_MS = 2 * 60 * 1000;
export const DEFAULT_PERMANENT_COOLDOWN_MS = 30 * 60 * 1000;

const VALID_THINKING_LEVELS = new Set<ModelThinkingLevel>(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);

export interface FallbackSourceSpec {
	provider: string;
	/** Exact model id, or `"*"` to dynamically expand all available models of `provider`. */
	model: string;
	thinkingLevel?: ModelThinkingLevel;
}

export interface FallbackConfig {
	virtualModel: {
		provider: string;
		id: string;
		name: string;
	};
	sources: FallbackSourceSpec[];
	cooldownMs: {
		transient: number;
		permanent: number;
	};
	preferPrimaryOnUserTurn: boolean;
}

export interface LoadedFallbackConfig {
	config: FallbackConfig;
	sourceLabel: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseThinkingLevel(value: unknown): ModelThinkingLevel | undefined {
	if (typeof value !== "string") return undefined;
	return VALID_THINKING_LEVELS.has(value as ModelThinkingLevel) ? (value as ModelThinkingLevel) : undefined;
}

function nonNegativeMs(value: unknown, fallback: number): number {
	return typeof value === "number" && Number.isFinite(value) && value >= 0 ? Math.floor(value) : fallback;
}

/**
 * Parse comma-separated `provider/model` entries from `LLM_FALLBACK_MODELS`.
 * Splits on the first `/` only so model ids with slashes or `:free` suffixes stay intact
 * (for example `openrouter-free/nvidia/nemotron-3.5-super-vl:free` or `openrouter-free/*`).
 */
export function parseFallbackModelsEnv(raw: string | undefined): FallbackSourceSpec[] {
	if (!raw) return [];
	const specs: FallbackSourceSpec[] = [];
	for (const item of raw.split(",")) {
		const trimmed = item.trim();
		if (!trimmed) continue;
		const slash = trimmed.indexOf("/");
		if (slash <= 0 || slash === trimmed.length - 1) continue;
		const provider = trimmed.slice(0, slash).trim();
		const model = trimmed.slice(slash + 1).trim();
		if (!provider || !model) continue;
		specs.push({ provider, model });
	}
	return specs;
}

function parseFallbackJson(raw: unknown): FallbackConfig | undefined {
	if (!isRecord(raw)) return undefined;

	const vm = isRecord(raw.virtualModel) ? raw.virtualModel : undefined;
	const virtualModel = {
		provider: typeof vm?.provider === "string" && vm.provider.trim() ? vm.provider.trim() : DEFAULT_FALLBACK_PROVIDER,
		id: typeof vm?.id === "string" && vm.id.trim() ? vm.id.trim() : DEFAULT_FALLBACK_ID,
		name: typeof vm?.name === "string" && vm.name.trim() ? vm.name.trim() : DEFAULT_FALLBACK_NAME,
	};

	const sources: FallbackSourceSpec[] = [];
	if (Array.isArray(raw.sources)) {
		for (const entry of raw.sources) {
			if (typeof entry === "string") {
				sources.push(...parseFallbackModelsEnv(entry));
				continue;
			}
			if (!isRecord(entry)) continue;
			const provider = typeof entry.provider === "string" ? entry.provider.trim() : "";
			const model = typeof entry.model === "string" ? entry.model.trim() : "";
			if (!provider || !model) continue;
			sources.push({
				provider,
				model,
				thinkingLevel: parseThinkingLevel(entry.thinkingLevel),
			});
		}
	}

	const cooldown = isRecord(raw.cooldownMs) ? raw.cooldownMs : undefined;
	const cooldownMs = {
		transient: nonNegativeMs(cooldown?.transient, DEFAULT_TRANSIENT_COOLDOWN_MS),
		permanent: nonNegativeMs(cooldown?.permanent, DEFAULT_PERMANENT_COOLDOWN_MS),
	};
	const preferPrimaryOnUserTurn =
		typeof raw.preferPrimaryOnUserTurn === "boolean" ? raw.preferPrimaryOnUserTurn : true;

	return { virtualModel, sources, cooldownMs, preferPrimaryOnUserTurn };
}

/**
 * Load fallback configuration with precedence:
 * 1. `<agentDir>/fallback.json` (or explicit `configPath`)
 * 2. `LLM_FALLBACK_MODELS` environment variable
 * 3. Default `openrouter-free/*`
 */
export function loadFallbackConfig(options?: {
	configPath?: string;
	env?: Record<string, string | undefined>;
}): LoadedFallbackConfig {
	const configPath = options?.configPath ?? join(getAgentDir(), "fallback.json");
	const env = options?.env ?? process.env;

	if (existsSync(configPath)) {
		try {
			const parsed = parseFallbackJson(JSON.parse(readFileSync(configPath, "utf8")));
			if (parsed && parsed.sources.length > 0) {
				return { config: parsed, sourceLabel: configPath };
			}
		} catch {
			// Fall through to env/default if fallback.json is unreadable or invalid.
		}
	}

	const envSources = parseFallbackModelsEnv(env.LLM_FALLBACK_MODELS);
	const sources: FallbackSourceSpec[] =
		envSources.length > 0 ? envSources : [{ provider: "openrouter-free", model: "*" }];

	return {
		config: {
			virtualModel: {
				provider: DEFAULT_FALLBACK_PROVIDER,
				id: DEFAULT_FALLBACK_ID,
				name: DEFAULT_FALLBACK_NAME,
			},
			sources,
			cooldownMs: {
				transient: DEFAULT_TRANSIENT_COOLDOWN_MS,
				permanent: DEFAULT_PERMANENT_COOLDOWN_MS,
			},
			preferPrimaryOnUserTurn: true,
		},
		sourceLabel: envSources.length > 0 ? "env:LLM_FALLBACK_MODELS" : "default(openrouter-free/*)",
	};
}
