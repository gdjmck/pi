import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { type FallbackSourceSpec, parseFallbackModelsEnv } from "../llm-fallback/config.ts";

export const MEMORY_LAYERS = ["user", "memory", "episode"] as const;
export type MemoryLayer = (typeof MEMORY_LAYERS)[number];

export type MemorySource = "explicit" | "auto" | "consolidated";

export interface MemoryEntry {
	id: string;
	layer: MemoryLayer;
	category: string;
	content: string;
	tags: string[];
	createdAt: string;
	updatedAt: string;
	source: MemorySource;
}

export type MemoryAction =
	| {
			action: "add";
			layer: MemoryLayer;
			category: string;
			content: string;
			tags: string[];
	  }
	| {
			action: "update";
			id: string;
			layer?: MemoryLayer;
			category?: string;
			content: string;
			tags?: string[];
	  }
	| {
			action: "delete";
			id: string;
	  };

export interface MemoryConfig {
	storageDir: string;
	knowledgeGapsDir: string;
	extractorModels: FallbackSourceSpec[];
	consolidatorModels: FallbackSourceSpec[];
	maxMemoryEntries: number;
	maxRecalledItems: number;
	maxSoulChars: number;
	maxUserChars: number;
	maxMemoryChars: number;
	maxExtractionCandidates: number;
	extractionTimeoutMs: number;
}

const DEFAULT_EXTRACTOR_SPECS: FallbackSourceSpec[] = [{ provider: "openrouter-free", model: "*" }];
const DEFAULT_MAX_MEMORY_ENTRIES = 40;
const DEFAULT_MAX_RECALLED_ITEMS = 5;
const DEFAULT_MAX_SOUL_CHARS = 1_500;
const DEFAULT_MAX_USER_CHARS = 3_000;
const DEFAULT_MAX_MEMORY_CHARS = 5_000;
const DEFAULT_MAX_EXTRACTION_CANDIDATES = 4;
const DEFAULT_EXTRACTION_TIMEOUT_MS = 25_000;

function expandTilde(pathValue: string): string {
	if (pathValue === "~") return homedir();
	if (pathValue.startsWith("~/")) return join(homedir(), pathValue.slice(2));
	return pathValue;
}

/** Resolve cross-session memory configuration from environment variables and defaults. */
export function loadMemoryConfig(options?: {
	cwd?: string;
	env?: Record<string, string | undefined>;
	storageDir?: string;
	knowledgeGapsDir?: string;
	extractorModels?: FallbackSourceSpec[];
	consolidatorModels?: FallbackSourceSpec[];
	maxMemoryEntries?: number;
}): MemoryConfig {
	const env = options?.env ?? process.env;
	const cwd = options?.cwd ?? process.cwd();

	const rawMemoryDir = options?.storageDir ?? env.PERSONAL_MEMORY_DIR?.trim();
	const storageDir = rawMemoryDir ? resolve(cwd, expandTilde(rawMemoryDir)) : join(getAgentDir(), "memory");

	const rawGapsDir = options?.knowledgeGapsDir ?? env.KNOWLEDGE_GAPS_DIR?.trim();
	const knowledgeGapsDir = rawGapsDir ? resolve(cwd, expandTilde(rawGapsDir)) : join(getAgentDir(), "knowledge-gaps");

	const envExtractors = parseFallbackModelsEnv(env.MEMORY_EXTRACTOR_MODELS);
	const extractorModels =
		options?.extractorModels ?? (envExtractors.length > 0 ? envExtractors : DEFAULT_EXTRACTOR_SPECS);

	const envConsolidators = parseFallbackModelsEnv(env.MEMORY_CONSOLIDATOR_MODEL);
	const consolidatorModels = options?.consolidatorModels ?? envConsolidators;

	return {
		storageDir,
		knowledgeGapsDir,
		extractorModels,
		consolidatorModels,
		maxMemoryEntries: options?.maxMemoryEntries ?? DEFAULT_MAX_MEMORY_ENTRIES,
		maxRecalledItems: DEFAULT_MAX_RECALLED_ITEMS,
		maxSoulChars: DEFAULT_MAX_SOUL_CHARS,
		maxUserChars: DEFAULT_MAX_USER_CHARS,
		maxMemoryChars: DEFAULT_MAX_MEMORY_CHARS,
		maxExtractionCandidates: DEFAULT_MAX_EXTRACTION_CANDIDATES,
		extractionTimeoutMs: DEFAULT_EXTRACTION_TIMEOUT_MS,
	};
}

/** Normalize an untrusted string into a valid `MemoryLayer`. */
export function normalizeMemoryLayer(raw: unknown): MemoryLayer {
	if (typeof raw !== "string") return "memory";
	const lower = raw.trim().toLowerCase();
	if (lower === "user" || lower === "profile" || lower === "preference") return "user";
	if (lower === "episode" || lower === "episodic" || lower === "event" || lower === "archive") return "episode";
	return "memory";
}
