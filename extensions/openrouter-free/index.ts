import { join } from "node:path";
import {
	type ExtensionAPI,
	type ExtensionContext,
	type ExtensionFactory,
	getAgentDir,
} from "@earendil-works/pi-coding-agent";
import {
	DEFAULT_OPENROUTER_BASE_URL,
	fetchOpenRouterFreeModels,
	isCacheStale,
	OPENROUTER_FREE_PROVIDER_ID,
	type OpenRouterFreeCache,
	type OpenRouterFreeModelConfig,
	readFreeModelsCache,
	resolveRefreshIntervalMs,
	writeFreeModelsCache,
} from "./catalog.ts";

export interface OpenRouterFreeExtensionOptions {
	cachePath?: string;
	baseUrl?: string;
	refreshIntervalMs?: number;
	fetchFn?: typeof globalThis.fetch;
	now?: () => number;
}

function resolveBaseUrl(override?: string): string {
	return (override?.trim() || process.env.OPENROUTER_BASE_URL?.trim() || DEFAULT_OPENROUTER_BASE_URL).replace(
		/\/+$/,
		"",
	);
}

/**
 * Create the OpenRouter `:free` dynamic model provider extension.
 * Keeps models that end with `:free` and support `tools`, persists them locally for offline
 * startup, and checks for updates every hour (or `OPENROUTER_FREE_REFRESH_MINUTES`).
 */
export function createOpenRouterFreeExtension(options: OpenRouterFreeExtensionOptions = {}): ExtensionFactory {
	return function openrouterFreeExtension(pi: ExtensionAPI): void {
		const cachePath = options.cachePath ?? join(getAgentDir(), "openrouter-free-cache.json");
		const refreshIntervalMs = options.refreshIntervalMs ?? resolveRefreshIntervalMs();
		const now = options.now ?? (() => Date.now());

		let cache: OpenRouterFreeCache | undefined = readFreeModelsCache(cachePath);
		let activeModels: OpenRouterFreeModelConfig[] = cache?.models ?? [];
		let resolvedApiKey: string | undefined;
		let lastError: string | undefined;
		let refreshTimer: ReturnType<typeof setInterval> | undefined;
		let refreshInFlight = false;

		const registerCurrentProvider = (): void => {
			const baseUrl = resolveBaseUrl(options.baseUrl);
			pi.registerProvider(OPENROUTER_FREE_PROVIDER_ID, {
				name: "OpenRouter Free (Tools)",
				baseUrl,
				api: "openai-completions",
				apiKey: resolvedApiKey ?? "$OPENROUTER_API_KEY",
				models: activeModels,
				refreshModels: async (context) => {
					const credKey =
						context.credential?.type === "oauth" ? context.credential.access : context.credential?.key;
					const apiKey = credKey || resolvedApiKey || process.env.OPENROUTER_API_KEY?.trim() || undefined;
					try {
						const fetched = await fetchOpenRouterFreeModels({
							baseUrl: resolveBaseUrl(options.baseUrl),
							apiKey,
							fetchFn: options.fetchFn,
							signal: context.signal,
						});
						activeModels = fetched;
						lastError = undefined;
						cache = {
							updatedAt: now(),
							baseUrl: resolveBaseUrl(options.baseUrl),
							models: fetched,
						};
						try {
							writeFreeModelsCache(cachePath, cache);
						} catch {
							// Keep in-memory catalog even if disk cache write fails.
						}
						return fetched;
					} catch (error) {
						lastError = error instanceof Error ? error.message : String(error);
						// Preserve cached catalog on transient offline/network failures.
						if (activeModels.length > 0) return activeModels;
						throw error;
					}
				},
			});
		};

		const syncAuthFromOpenRouter = async (ctx: ExtensionContext): Promise<void> => {
			if (process.env.OPENROUTER_API_KEY?.trim()) {
				if (resolvedApiKey !== undefined) {
					resolvedApiKey = undefined;
					registerCurrentProvider();
				}
				return;
			}
			// Reuse `openrouter` credentials configured in models.json or auth.json when env var is unset.
			const inherited = await ctx.modelRegistry.getApiKeyForProvider("openrouter");
			if (inherited && inherited !== resolvedApiKey) {
				resolvedApiKey = inherited;
				registerCurrentProvider();
			}
		};

		const triggerRefresh = async (ctx: ExtensionContext, force: boolean): Promise<boolean> => {
			if (refreshInFlight) return false;
			if (!force && !isCacheStale(cache, now(), refreshIntervalMs)) return false;
			refreshInFlight = true;
			try {
				await syncAuthFromOpenRouter(ctx);
				const result = await ctx.modelRegistry.refresh({
					providers: [OPENROUTER_FREE_PROVIDER_ID],
					allowNetwork: true,
				});
				const err = result.errors.get(OPENROUTER_FREE_PROVIDER_ID);
				if (err) {
					lastError = err.message;
					return false;
				}
				return true;
			} finally {
				refreshInFlight = false;
			}
		};

		registerCurrentProvider();

		pi.on("session_start", (_event, ctx) => {
			void syncAuthFromOpenRouter(ctx).then(() => {
				if (process.env.PI_OFFLINE === "1") return;
				if (isCacheStale(cache, now(), refreshIntervalMs)) {
					void triggerRefresh(ctx, false);
				}
			});

			if (refreshTimer) clearInterval(refreshTimer);
			refreshTimer = setInterval(() => {
				if (process.env.PI_OFFLINE === "1") return;
				void triggerRefresh(ctx, false);
			}, refreshIntervalMs);
			refreshTimer.unref();
		});

		pi.on("session_shutdown", () => {
			if (refreshTimer) {
				clearInterval(refreshTimer);
				refreshTimer = undefined;
			}
		});

		pi.registerCommand("free-models", {
			description: "Inspect or refresh OpenRouter :free tool-capable models",
			handler: async (args, ctx) => {
				const sub = args.trim().toLowerCase();
				if (sub === "refresh") {
					const ok = await triggerRefresh(ctx, true);
					if (ok) {
						ctx.ui.notify(
							`Refreshed ${OPENROUTER_FREE_PROVIDER_ID}: ${activeModels.length} :free + tools model(s).`,
							"info",
						);
					} else {
						ctx.ui.notify(
							`Failed to refresh ${OPENROUTER_FREE_PROVIDER_ID}: ${lastError ?? "unknown error"} (cached: ${activeModels.length})`,
							"warning",
						);
					}
					return;
				}

				const updatedText = cache ? new Date(cache.updatedAt).toISOString() : "never";
				const intervalMinutes = Math.round(refreshIntervalMs / 60_000);
				const lines = [
					`Provider: ${OPENROUTER_FREE_PROVIDER_ID} (models=${activeModels.length}, refresh=${intervalMinutes}m, updated=${updatedText})`,
					`Cache: ${cachePath}`,
				];
				if (lastError) lines.push(`Last error: ${lastError}`);
				if (activeModels.length > 0) {
					lines.push("Models:");
					for (const model of activeModels) {
						lines.push(`  - ${model.id} (ctx=${model.contextWindow})`);
					}
				}
				ctx.ui.notify(lines.join("\n"), "info");
			},
		});
	};
}

export default createOpenRouterFreeExtension();
