import type { Api, Message, Model, ModelThinkingLevel } from "@earendil-works/pi-ai";
import type { ModelRouteRequest } from "@earendil-works/pi-coding-agent";
import type { FallbackConfig, FallbackSourceSpec } from "./config.ts";

export type FallbackErrorKind = "permanent" | "transient";
export type FallbackTier = "simple" | "strong";

export interface ResolvedFallbackCandidate {
	key: string;
	model: Model<Api>;
	thinkingLevel?: ModelThinkingLevel;
}

export interface CooldownEntry {
	untilMs: number;
	kind: FallbackErrorKind;
	error: string;
}

export interface CandidateStatus {
	key: string;
	status: "ready" | "cooldown";
	cooldownRemainingMs: number;
	cooldownKind?: FallbackErrorKind;
	lastError?: string;
}

const PERMANENT_ERROR_PATTERN = new RegExp(
	[
		"\\b401\\b",
		"\\b402\\b",
		"\\b403\\b",
		"\\b404\\b",
		"invalid[_\\s-]?api[_\\s-]?key",
		"unauthorized",
		"forbidden",
		"insufficient[_\\s-]?quota",
		"quota exceeded",
		"out of budget",
		"billing",
		"model[_\\s-]?not[_\\s-]?found",
		"does not exist",
		"not available on",
	].join("|"),
	"i",
);

export function modelKey(provider: string, id: string): string {
	return `${provider}/${id}`;
}

/** Classify an upstream error to choose between short transient cooldown and longer permanent cooldown. */
export function classifyFallbackError(errorMessage: string | undefined): FallbackErrorKind {
	if (!errorMessage) return "transient";
	return PERMANENT_ERROR_PATTERN.test(errorMessage) ? "permanent" : "transient";
}

/** Shorten a provider error message for concise UI notifications. */
export function summarizeError(errorMessage: string | undefined, maxLen = 100): string {
	const cleaned = (errorMessage ?? "unknown error").replace(/\s+/g, " ").trim();
	return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen)}...` : cleaned;
}

function lastUserPromptText(messages: readonly Message[]): string {
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if (message.role !== "user") continue;
		if (typeof message.content === "string") return message.content.trim();
		return message.content
			.flatMap((block) => (block.type === "text" ? [block.text] : []))
			.join("\n")
			.trim();
	}
	return "";
}

/** Decide whether a tiered user turn explicitly requests the strong model tier (`high|xhigh|max` or `#deep`). */
export function selectTierForRequest(request: ModelRouteRequest): FallbackTier {
	if (request.thinkingLevel === "high" || request.thinkingLevel === "xhigh" || request.thinkingLevel === "max") {
		return "strong";
	}
	const prompt = lastUserPromptText(request.messages);
	if (/^(?:#deep|\/deep)(?:\s|$)/i.test(prompt)) {
		return "strong";
	}
	return "simple";
}

/** Stateful candidate selector and cooldown tracker for ordered or tiered multi-source LLM fallback. */
export class FallbackRouter {
	private config: FallbackConfig;
	private readonly now: () => number;
	private readonly cooldowns = new Map<string, CooldownEntry>();
	private readonly turnFailedKeys = new Set<string>();
	private activeTurnTier: FallbackTier = "simple";

	constructor(config: FallbackConfig, now: () => number = () => Date.now()) {
		this.config = config;
		this.now = now;
	}

	updateConfig(config: FallbackConfig): void {
		this.config = config;
	}

	getConfig(): FallbackConfig {
		return this.config;
	}

	resetCooldowns(): void {
		this.cooldowns.clear();
		this.turnFailedKeys.clear();
	}

	private specsForTier(tier?: FallbackTier): readonly FallbackSourceSpec[] {
		const routing = this.config.routing;
		if (!routing || routing.mode !== "tiered") return this.config.sources;
		const effectiveTier = tier ?? this.activeTurnTier;
		return effectiveTier === "strong"
			? [...routing.strongSources, ...routing.simpleSources]
			: [...routing.simpleSources, ...routing.strongSources];
	}

	/** Expand configured specs (including `provider/*` wildcards) against currently available physical models. */
	expandCandidates(availableModels: readonly Model<Api>[], tier?: FallbackTier): ResolvedFallbackCandidate[] {
		const byProvider = new Map<string, Model<Api>[]>();
		const byKey = new Map<string, Model<Api>>();

		for (const model of availableModels) {
			if (model.api === "pi-virtual") continue;
			const key = modelKey(model.provider, model.id);
			byKey.set(key, model);
			const list = byProvider.get(model.provider);
			if (list) list.push(model);
			else byProvider.set(model.provider, [model]);
		}

		const resolved: ResolvedFallbackCandidate[] = [];
		const seen = new Set<string>();

		for (const spec of this.specsForTier(tier)) {
			if (spec.model === "*") {
				for (const model of byProvider.get(spec.provider) ?? []) {
					const key = modelKey(model.provider, model.id);
					if (seen.has(key)) continue;
					seen.add(key);
					resolved.push({ key, model, thinkingLevel: spec.thinkingLevel });
				}
				continue;
			}
			const key = modelKey(spec.provider, spec.model);
			if (seen.has(key)) continue;
			const model = byKey.get(key);
			if (!model) continue;
			seen.add(key);
			resolved.push({ key, model, thinkingLevel: spec.thinkingLevel });
		}

		return resolved;
	}

	private activeCooldown(key: string, nowMs: number): CooldownEntry | undefined {
		const entry = this.cooldowns.get(key);
		if (!entry) return undefined;
		if (entry.untilMs <= nowMs) {
			this.cooldowns.delete(key);
			return undefined;
		}
		return entry;
	}

	/** Record a physical model failure for the current turn and apply cooldown. */
	recordFailure(
		failed: { provider: string; id: string },
		errorMessage: string | undefined,
		availableModels: readonly Model<Api>[],
	): { kind: FallbackErrorKind; cooldownMs: number; nextCandidate?: ResolvedFallbackCandidate } {
		const nowMs = this.now();
		const key = modelKey(failed.provider, failed.id);
		const kind = classifyFallbackError(errorMessage);
		const duration = kind === "permanent" ? this.config.cooldownMs.permanent : this.config.cooldownMs.transient;

		this.turnFailedKeys.add(key);
		if (duration > 0) {
			this.cooldowns.set(key, {
				untilMs: nowMs + duration,
				kind,
				error: summarizeError(errorMessage),
			});
		}

		const candidates = this.expandCandidates(availableModels);
		const nextCandidate = candidates.find(
			(candidate) => !this.turnFailedKeys.has(candidate.key) && !this.activeCooldown(candidate.key, nowMs),
		);
		return { kind, cooldownMs: duration, nextCandidate };
	}

	/** Clear per-turn failure state and cooldown for a model that succeeded. */
	recordSuccess(model: { provider: string; id: string }): void {
		this.turnFailedKeys.clear();
		this.cooldowns.delete(modelKey(model.provider, model.id));
	}

	/** Pick the physical model for the current route request. */
	selectForRequest(request: ModelRouteRequest, availableModels: readonly Model<Api>[]): ResolvedFallbackCandidate {
		const nowMs = this.now();
		if (request.reason === "user") {
			this.turnFailedKeys.clear();
			this.activeTurnTier = selectTierForRequest(request);
		}

		const candidates = this.expandCandidates(availableModels);
		if (candidates.length === 0) {
			const configured = this.specsForTier()
				.map((s) => `${s.provider}/${s.model}`)
				.join(", ");
			throw new Error(
				`No available fallback models match configured sources (${configured || "empty"}). Check credentials and /free-models.`,
			);
		}

		if (request.reason === "continuation") {
			this.turnFailedKeys.clear();
			if (request.previous) {
				const prevKey = modelKey(request.previous.model.provider, request.previous.model.id);
				const sticky = candidates.find(
					(candidate) => candidate.key === prevKey && !this.activeCooldown(candidate.key, nowMs),
				);
				if (sticky) return sticky;
			}
		} else if (request.reason === "retry" && request.failed) {
			this.turnFailedKeys.add(modelKey(request.failed.model.provider, request.failed.model.id));
		}

		// When not preferring primary on each user turn, stay on the previous healthy candidate.
		if (request.reason === "user" && !this.config.preferPrimaryOnUserTurn && request.previous) {
			const prevKey = modelKey(request.previous.model.provider, request.previous.model.id);
			const sticky = candidates.find(
				(candidate) => candidate.key === prevKey && !this.activeCooldown(candidate.key, nowMs),
			);
			if (sticky) return sticky;
		}

		const healthy = candidates.find(
			(candidate) => !this.turnFailedKeys.has(candidate.key) && !this.activeCooldown(candidate.key, nowMs),
		);
		if (healthy) return healthy;

		// On retry, never re-enter cooled-down or already-failed candidates.
		if (request.reason === "retry") {
			throw new Error("All configured fallback models failed or are in cooldown.");
		}

		// On fresh user/direct requests when every source is cooled down, probe the earliest-expiring one.
		let best = candidates[0];
		let earliestUntil = this.cooldowns.get(best.key)?.untilMs ?? 0;
		for (const candidate of candidates.slice(1)) {
			const until = this.cooldowns.get(candidate.key)?.untilMs ?? 0;
			if (until < earliestUntil) {
				best = candidate;
				earliestUntil = until;
			}
		}
		return best;
	}

	/** Report ordered candidate readiness and cooldown state for `/fallback status`. */
	getStatus(availableModels: readonly Model<Api>[]): CandidateStatus[] {
		const nowMs = this.now();
		return this.expandCandidates(availableModels).map((candidate) => {
			const cooldown = this.activeCooldown(candidate.key, nowMs);
			if (!cooldown) {
				return { key: candidate.key, status: "ready", cooldownRemainingMs: 0 };
			}
			return {
				key: candidate.key,
				status: "cooldown",
				cooldownRemainingMs: Math.max(0, cooldown.untilMs - nowMs),
				cooldownKind: cooldown.kind,
				lastError: cooldown.error,
			};
		});
	}
}
