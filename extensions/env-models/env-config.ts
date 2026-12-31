import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { Api } from "@earendil-works/pi-ai";
import { getAgentDir, type ProviderConfig, type ProviderModelConfig } from "@earendil-works/pi-coding-agent";

const DEFAULT_REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");

export interface LoadedDotEnv {
	path: string;
	found: boolean;
	loadedKeys: string[];
}

export interface EnvRelayConfig {
	index: number;
	id: string;
	name: string;
	api: Api;
	baseUrl: string;
	apiKeyEnvVar: string;
	apiKey: string;
	models: string[];
	headers?: Record<string, string>;
	contextWindow: number;
	maxTokens: number;
	reasoning: boolean;
	input: ("text" | "image")[];
}

const DEFAULT_CONTEXT_WINDOW = 128_000;
const DEFAULT_MAX_TOKENS = 16_384;

/** Parse a `.env` file payload into key-value pairs. */
export function parseDotEnv(content: string): Record<string, string> {
	const result: Record<string, string> = {};
	for (const rawLine of content.split(/\r?\n/)) {
		const trimmed = rawLine.trim();
		if (!trimmed || trimmed.startsWith("#")) continue;
		const line = trimmed.startsWith("export ") ? trimmed.slice(7).trim() : trimmed;
		const eqIndex = line.indexOf("=");
		if (eqIndex <= 0) continue;
		const key = line.slice(0, eqIndex).trim();
		if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) continue;
		let value = line.slice(eqIndex + 1).trim();
		if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
			value = value.slice(1, -1);
		}
		result[key] = value;
	}
	return result;
}

/**
 * Load `<cwd>/.env` into `targetEnv` without overwriting non-empty variables already present.
 * External environment variables always take precedence over `.env`.
 */
export function loadProjectDotEnv(
	cwd: string,
	targetEnv: Record<string, string | undefined> = process.env,
): LoadedDotEnv {
	const filePath = resolve(cwd, ".env");
	if (!existsSync(filePath)) {
		return { path: filePath, found: false, loadedKeys: [] };
	}
	const parsed = parseDotEnv(readFileSync(filePath, "utf8"));
	const loadedKeys: string[] = [];
	for (const [key, value] of Object.entries(parsed)) {
		if (!value) continue;
		const existing = targetEnv[key];
		if (existing !== undefined && existing !== "") continue;
		targetEnv[key] = value;
		loadedKeys.push(key);
	}
	return { path: filePath, found: true, loadedKeys };
}

/**
 * Load `.env` files in priority order without overwriting already-populated keys:
 * external process env > `<cwd>/.env` > `<agentDir>/.env` > `<repoRoot>/.env`.
 */
export function loadDotEnvCascade(options: {
	cwd: string;
	agentDir?: string;
	repoRoot?: string;
	targetEnv?: Record<string, string | undefined>;
}): LoadedDotEnv[] {
	const targetEnv = options.targetEnv ?? process.env;
	const agentDir = options.agentDir ?? getAgentDir();
	const repoRoot = options.repoRoot ?? DEFAULT_REPO_ROOT;
	const candidateDirs = [options.cwd, agentDir, repoRoot].filter((dir): dir is string => Boolean(dir?.trim()));

	const seenPaths = new Set<string>();
	const results: LoadedDotEnv[] = [];
	for (const dir of candidateDirs) {
		const envPath = resolve(dir, ".env");
		if (seenPaths.has(envPath)) continue;
		seenPaths.add(envPath);
		results.push(loadProjectDotEnv(dir, targetEnv));
	}
	return results;
}

function trimTrailingSlashes(value: string): string {
	return value.replace(/\/+$/, "");
}

function parsePositiveInt(raw: string | undefined, fallback: number): number {
	if (!raw) return fallback;
	const parsed = Number.parseInt(raw, 10);
	return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function parseJsonHeaders(raw: string | undefined): Record<string, string> | undefined {
	if (!raw) return undefined;
	try {
		const parsed: unknown = JSON.parse(raw);
		if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return undefined;
		const headers: Record<string, string> = {};
		for (const [key, value] of Object.entries(parsed)) {
			if (typeof value === "string") headers[key] = value;
		}
		return Object.keys(headers).length > 0 ? headers : undefined;
	} catch {
		return undefined;
	}
}

function parseInputModalities(raw: string | undefined): ("text" | "image")[] {
	if (!raw) return ["text", "image"];
	const tokens = raw
		.split(",")
		.map((part) => part.trim().toLowerCase())
		.filter((part): part is "text" | "image" => part === "text" || part === "image");
	return tokens.length > 0 ? Array.from(new Set(tokens)) : ["text", "image"];
}

/** Discover active `RELAY_<N>_*` provider definitions from environment variables. */
export function discoverEnvRelays(env: Record<string, string | undefined>): EnvRelayConfig[] {
	const indices = new Set<number>();
	for (const key of Object.keys(env)) {
		const match = /^RELAY_(\d+)_/.exec(key);
		if (match) indices.add(Number.parseInt(match[1], 10));
	}

	const relays: EnvRelayConfig[] = [];
	for (const index of Array.from(indices).sort((a, b) => a - b)) {
		const prefix = `RELAY_${index}_`;
		const baseUrl = trimTrailingSlashes((env[`${prefix}BASE_URL`] ?? "").trim());
		const apiKeyEnvVar = `${prefix}API_KEY`;
		const apiKey = (env[apiKeyEnvVar] ?? "").trim();
		const models = (env[`${prefix}MODELS`] ?? "")
			.split(",")
			.map((id) => id.trim())
			.filter(Boolean);

		if (!baseUrl || !apiKey || models.length === 0) continue;

		const id = (env[`${prefix}ID`] ?? "").trim() || `relay-${index}`;
		const name = (env[`${prefix}NAME`] ?? "").trim() || `Custom Relay ${index}`;
		const api = ((env[`${prefix}API`] ?? "").trim() || "openai-completions") as Api;
		const headers = parseJsonHeaders(env[`${prefix}HEADERS`]?.trim());
		const contextWindow = parsePositiveInt(env[`${prefix}CONTEXT_WINDOW`]?.trim(), DEFAULT_CONTEXT_WINDOW);
		const maxTokens = parsePositiveInt(env[`${prefix}MAX_TOKENS`]?.trim(), DEFAULT_MAX_TOKENS);
		const reasoning = (env[`${prefix}REASONING`] ?? "").trim().toLowerCase() === "true";
		const input = parseInputModalities(env[`${prefix}INPUT`]?.trim());

		relays.push({
			index,
			id,
			name,
			api,
			baseUrl,
			apiKeyEnvVar,
			apiKey,
			models,
			headers,
			contextWindow,
			maxTokens,
			reasoning,
			input,
		});
	}

	return relays;
}

/** Build a Pi `ProviderConfig` from a parsed `RELAY_<N>_*` definition. */
export function buildRelayProviderConfig(relay: EnvRelayConfig): ProviderConfig {
	const models: ProviderModelConfig[] = relay.models.map((id) => ({
		type: "chat",
		id,
		name: `${id} (${relay.name})`,
		reasoning: relay.reasoning,
		input: relay.input,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: relay.contextWindow,
		maxTokens: relay.maxTokens,
	}));

	return {
		name: relay.name,
		baseUrl: relay.baseUrl,
		api: relay.api,
		apiKey: `$${relay.apiKeyEnvVar}`,
		headers: relay.headers,
		models,
	};
}

/** Redact a secret for status output. */
export function maskSecret(secret: string | undefined): string {
	if (!secret) return "(unset)";
	if (secret.length <= 10) return "***";
	return `${secret.slice(0, 6)}...${secret.slice(-4)}`;
}
