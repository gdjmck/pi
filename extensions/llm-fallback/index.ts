import type { ModelThinkingLevel } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { type FallbackConfig, loadFallbackConfig } from "./config.ts";
import { FallbackRouter, modelKey, summarizeError } from "./router.ts";

export interface LlmFallbackExtensionOptions {
	configPath?: string;
	config?: FallbackConfig;
	env?: Record<string, string | undefined>;
	now?: () => number;
}

const VIRTUAL_THINKING_LEVELS: readonly ModelThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh"];

function formatDurationSeconds(ms: number): string {
	const seconds = Math.ceil(ms / 1000);
	if (seconds < 60) return `${seconds}s`;
	const minutes = Math.floor(seconds / 60);
	const rem = seconds % 60;
	return rem > 0 ? `${minutes}m${rem}s` : `${minutes}m`;
}

/**
 * Create the multi-source LLM fallback extension.
 * Registers a Pi `VirtualModel` (default `fallback/auto`) that routes across an ordered list of
 * custom relays and OpenRouter models (including dynamic `openrouter-free/*`), switching
 * immediately when a physical model fails.
 */
export function createLlmFallbackExtension(options: LlmFallbackExtensionOptions = {}): ExtensionFactory {
	return function llmFallbackExtension(pi: ExtensionAPI): void {
		let loaded = options.config
			? { config: options.config, sourceLabel: "inline" }
			: loadFallbackConfig({ configPath: options.configPath, env: options.env });
		const router = new FallbackRouter(loaded.config, options.now);
		let registeredVirtual: { provider: string; id: string } | undefined;

		const registerVirtualModel = (): void => {
			const next = router.getConfig().virtualModel;
			if (registeredVirtual && (registeredVirtual.provider !== next.provider || registeredVirtual.id !== next.id)) {
				pi.unregisterVirtualModel(registeredVirtual.provider, registeredVirtual.id);
			}
			pi.registerVirtualModel({
				provider: next.provider,
				id: next.id,
				name: next.name,
				thinkingLevels: VIRTUAL_THINKING_LEVELS,
				route(request, ctx) {
					const available = ctx.modelRegistry.getAvailable();
					const chosen = router.selectForRequest(request, available);
					return {
						model: chosen.model,
						thinkingLevel: chosen.thinkingLevel ?? request.thinkingLevel,
					};
				},
				onRouteError(request, ctx) {
					const available = ctx.modelRegistry.getAvailable();
					const failedKey = modelKey(request.failed.model.provider, request.failed.model.id);
					const outcome = router.recordFailure(
						request.failed.model,
						request.failed.message.errorMessage,
						available,
					);
					const shortError = summarizeError(request.failed.message.errorMessage);
					if (outcome.nextCandidate) {
						ctx.ui.notify(
							`Fallback: ${failedKey} failed (${shortError}) -> switching to ${outcome.nextCandidate.key}`,
							"warning",
						);
						return { action: "fallback", delayMs: 0, reason: shortError };
					}
					ctx.ui.notify(
						`Fallback exhausted: ${failedKey} failed (${shortError}); no healthy models left.`,
						"error",
					);
					return { action: "stop" };
				},
			});
			registeredVirtual = { provider: next.provider, id: next.id };
		};

		registerVirtualModel();

		pi.on("session_start", () => {
			if (options.config) return;
			const refreshed = loadFallbackConfig({ configPath: options.configPath, env: options.env });
			if (refreshed.sourceLabel !== loaded.sourceLabel) {
				loaded = refreshed;
				router.updateConfig(loaded.config);
				registerVirtualModel();
			}
		});

		pi.on("message_end", (event) => {
			if (
				event.message.role === "assistant" &&
				event.message.stopReason !== "error" &&
				event.message.stopReason !== "aborted"
			) {
				router.recordSuccess({ provider: event.message.provider, id: event.message.model });
			}
		});

		pi.registerCommand("fallback", {
			description: "Inspect or control multi-source LLM fallback routing (status | reset | reload)",
			handler: async (args, ctx) => {
				const sub = args.trim().toLowerCase();
				if (sub === "reset") {
					router.resetCooldowns();
					ctx.ui.notify("Fallback cooldowns cleared.", "info");
					return;
				}
				if (sub === "reload") {
					if (!options.config) {
						loaded = loadFallbackConfig({ configPath: options.configPath, env: options.env });
						router.updateConfig(loaded.config);
						registerVirtualModel();
					}
					router.resetCooldowns();
					ctx.ui.notify(`Reloaded fallback config from ${loaded.sourceLabel}.`, "info");
					return;
				}

				const cfg = router.getConfig();
				const statuses = router.getStatus(ctx.modelRegistry.getAvailable());
				const lines = [
					`Virtual model: ${cfg.virtualModel.provider}/${cfg.virtualModel.id} (config: ${loaded.sourceLabel}, mode: ${cfg.routing?.mode ?? "ordered"})`,
				];
				if (cfg.routing?.mode === "tiered") {
					lines.push(
						`Simple pool (default): ${cfg.routing.simpleSources.map((s) => `${s.provider}/${s.model}`).join(" -> ")}`,
					);
					lines.push(
						`Strong pool (/thinking high or #deep): ${cfg.routing.strongSources.map((s) => `${s.provider}/${s.model}`).join(" -> ")}`,
					);
				} else {
					lines.push(`Configured specs: ${cfg.sources.map((s) => `${s.provider}/${s.model}`).join(" -> ")}`);
				}
				lines.push(`Resolved candidates (${statuses.length}):`);
				if (statuses.length === 0) {
					lines.push("  (none currently available - check credentials or run /free-models refresh)");
				} else {
					for (const item of statuses) {
						if (item.status === "ready") {
							lines.push(`  - [ready] ${item.key}`);
						} else {
							lines.push(
								`  - [cooldown ${formatDurationSeconds(item.cooldownRemainingMs)}, ${item.cooldownKind}] ${item.key} (${item.lastError ?? ""})`,
							);
						}
					}
				}
				ctx.ui.notify(lines.join("\n"), "info");
			},
		});
	};
}

export default createLlmFallbackExtension();
