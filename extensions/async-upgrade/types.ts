import { type FallbackSourceSpec, parseFallbackModelsEnv } from "../llm-fallback/config.ts";

export interface AsyncUpgradeConfig {
	enabled: boolean;
	judgeModels: FallbackSourceSpec[];
	strongModels: FallbackSourceSpec[];
	maxJudgeCandidates: number;
	judgeTimeoutMs: number;
	upgradeTimeoutMs: number;
	minUserChars: number;
}

export interface UpgradeVerdict {
	needsUpgrade: boolean;
	reason: string;
	focusPoints: string[];
}

export interface PendingUpgrade {
	questionSummary: string;
	weakModelKey: string;
	strongModelKey: string;
	reason: string;
	content: string;
	createdAt: string;
}

const DEFAULT_JUDGE_SPECS: FallbackSourceSpec[] = [{ provider: "openrouter-free", model: "*" }];
const DEFAULT_MAX_JUDGE_CANDIDATES = 4;
const DEFAULT_JUDGE_TIMEOUT_MS = 25_000;
const DEFAULT_UPGRADE_TIMEOUT_MS = 90_000;
const DEFAULT_MIN_USER_CHARS = 6;

/** Load async post-turn quality judge & GPT-6 upgrade configuration from environment variables. */
export function loadAsyncUpgradeConfig(options?: {
	env?: Record<string, string | undefined>;
	enabled?: boolean;
	judgeModels?: FallbackSourceSpec[];
	strongModels?: FallbackSourceSpec[];
	minUserChars?: number;
}): AsyncUpgradeConfig {
	const env = options?.env ?? process.env;
	const rawEnabled = env.ASYNC_UPGRADE_ENABLED?.trim().toLowerCase();
	const enabled =
		options?.enabled ??
		(rawEnabled === undefined || rawEnabled === "" ? true : rawEnabled !== "false" && rawEnabled !== "0");

	const envJudges = parseFallbackModelsEnv(env.ASYNC_UPGRADE_JUDGE_MODELS);
	const judgeModels = options?.judgeModels ?? (envJudges.length > 0 ? envJudges : DEFAULT_JUDGE_SPECS);

	const envStrong = parseFallbackModelsEnv(env.ASYNC_UPGRADE_STRONG_MODEL || env.LLM_STRONG_MODELS);
	const strongModels = options?.strongModels ?? envStrong;

	return {
		enabled,
		judgeModels,
		strongModels,
		maxJudgeCandidates: DEFAULT_MAX_JUDGE_CANDIDATES,
		judgeTimeoutMs: DEFAULT_JUDGE_TIMEOUT_MS,
		upgradeTimeoutMs: DEFAULT_UPGRADE_TIMEOUT_MS,
		minUserChars: options?.minUserChars ?? DEFAULT_MIN_USER_CHARS,
	};
}
