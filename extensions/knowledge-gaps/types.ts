import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { type FallbackSourceSpec, parseFallbackModelsEnv } from "../llm-fallback/config.ts";

export const GAP_TYPES = ["概念不清", "操作不会", "排错卡壳", "业务规则疑问"] as const;
export type GapType = (typeof GAP_TYPES)[number];

export interface ExtractedGap {
	topic: string;
	gap: string;
	questionSummary: string;
	tags: string[];
	gapType: GapType;
}

export interface KnowledgeGapEntry {
	id: string;
	topic: string;
	gap: string;
	gapType: GapType;
	tags: string[];
	count: number;
	firstSeen: string;
	lastSeen: string;
	sessionIds: string[];
	questionSummaries: string[];
}

export interface TopicDocument {
	topic: string;
	slug: string;
	filePath: string;
	updatedAt: string;
	entries: KnowledgeGapEntry[];
}

export interface KnowledgeGapsConfig {
	storageDir: string;
	extractorModels: FallbackSourceSpec[];
	analystModels: FallbackSourceSpec[];
	maxExtractionCandidates: number;
	extractionTimeoutMs: number;
}

const DEFAULT_EXTRACTOR_SPECS: FallbackSourceSpec[] = [{ provider: "openrouter-free", model: "*" }];
const DEFAULT_MAX_EXTRACTION_CANDIDATES = 4;
const DEFAULT_EXTRACTION_TIMEOUT_MS = 25_000;

function expandTilde(pathValue: string): string {
	if (pathValue === "~") return homedir();
	if (pathValue.startsWith("~/")) return join(homedir(), pathValue.slice(2));
	return pathValue;
}

/** Resolve knowledge-gaps configuration from environment variables and defaults. */
export function loadKnowledgeGapsConfig(options?: {
	cwd?: string;
	env?: Record<string, string | undefined>;
	storageDir?: string;
	extractorModels?: FallbackSourceSpec[];
	analystModels?: FallbackSourceSpec[];
}): KnowledgeGapsConfig {
	const env = options?.env ?? process.env;
	const cwd = options?.cwd ?? process.cwd();

	const rawDir = options?.storageDir ?? env.KNOWLEDGE_GAPS_DIR?.trim();
	const storageDir = rawDir ? resolve(cwd, expandTilde(rawDir)) : join(getAgentDir(), "knowledge-gaps");

	const envExtractors = parseFallbackModelsEnv(env.KNOWLEDGE_GAPS_EXTRACTOR_MODELS);
	const extractorModels =
		options?.extractorModels ?? (envExtractors.length > 0 ? envExtractors : DEFAULT_EXTRACTOR_SPECS);

	const envAnalysts = parseFallbackModelsEnv(env.KNOWLEDGE_GAPS_ANALYST_MODEL);
	const analystModels = options?.analystModels ?? envAnalysts;

	return {
		storageDir,
		extractorModels,
		analystModels,
		maxExtractionCandidates: DEFAULT_MAX_EXTRACTION_CANDIDATES,
		extractionTimeoutMs: DEFAULT_EXTRACTION_TIMEOUT_MS,
	};
}

/** Normalize a raw string into one of the four decided gap types. */
export function normalizeGapType(raw: unknown): GapType {
	if (typeof raw !== "string") return "概念不清";
	const trimmed = raw.trim();
	for (const candidate of GAP_TYPES) {
		if (trimmed === candidate) return candidate;
	}
	const lower = trimmed.toLowerCase();
	if (lower.includes("操作") || lower.includes("how") || lower.includes("usage")) return "操作不会";
	if (lower.includes("排错") || lower.includes("debug") || lower.includes("error") || lower.includes("卡壳")) {
		return "排错卡壳";
	}
	if (lower.includes("业务") || lower.includes("规则") || lower.includes("rule") || lower.includes("business")) {
		return "业务规则疑问";
	}
	return "概念不清";
}
