import { Lottery, Ruleset, Draw, CsvSchemaProfile } from '../types/lottery';
import {
  INITIAL_LOTTERIES,
  INITIAL_RULESETS,
  parseHistoricalCsv,
  parseEjemplo6Csv,
  parse5Plus2Csv,
  parsePrimitivaCsv,
  parseEuromillonesCsv,
  sampleCsvRaw,
  sampleEjemplo6Csv,
  sample5Plus2Csv,
  samplePrimitivaCsv,
  sampleEuromillonesCsv,
} from '../data/initialData';

const STORE_KEY = 'lotto_analyzer_store_v2';
const META_KEY = 'lotto_analyzer_meta_v2';

// Legacy keys (migrated once and cleared so quota isn't wasted)
const LEGACY_LOTTERIES_KEY = 'lotto_analyzer_lotteries';
const LEGACY_RULESETS_KEY = 'lotto_analyzer_rulesets';
const LEGACY_DRAWS_KEY = 'lotto_analyzer_draws';
const LEGACY_PROFILES_KEY = 'lotto_analyzer_csv_profiles';

export interface PersistedStoreState {
  version: number;
  seeded: boolean;
  deletedLotteryIds: string[];
  selectedLotteryId: string | null;
  lotteries: Lottery[];
  rulesets: Ruleset[];
  draws: Record<string, Draw[]>;
  profiles: Record<string, CsvSchemaProfile>;
  updatedAt: string;
}

function buildInitialSeedState(): PersistedStoreState {
  const sample5Draws = parseHistoricalCsv(sampleCsvRaw, 'power_lotto_5_50');
  const sample6Draws = parseEjemplo6Csv(sampleEjemplo6Csv, 'ejemplo');
  const sample5Plus2Draws = parse5Plus2Csv(sample5Plus2Csv, 'demo-5-de-50');
  const samplePrimitivaDraws = parsePrimitivaCsv(samplePrimitivaCsv, 'la_primitiva');
  const sampleEuromillonesDraws = parseEuromillonesCsv(sampleEuromillonesCsv, 'euromillones');

  return {
    version: 2,
    seeded: true,
    deletedLotteryIds: [],
    selectedLotteryId: INITIAL_LOTTERIES[0]?.lottery_id || null,
    lotteries: INITIAL_LOTTERIES.map((l) => ({ ...l })),
    rulesets: INITIAL_RULESETS.map((r) => ({ ...r, pools: r.pools.map((p) => ({ ...p })) })),
    draws: {
      power_lotto_5_50: sample5Draws,
      ejemplo: sample6Draws,
      'demo-5-de-50': sample5Plus2Draws,
      'test-lottery': parse5Plus2Csv(sample5Plus2Csv, 'test-lottery'),
      la_primitiva: samplePrimitivaDraws,
      euromillones: sampleEuromillonesDraws,
    },
    profiles: {},
    updatedAt: new Date().toISOString(),
  };
}

export class LottoStorage {
  private static lotteries: Lottery[] = [];
  private static rulesets: Ruleset[] = [];
  private static draws: Record<string, Draw[]> = {};
  private static profiles: Record<string, CsvSchemaProfile> = {};
  private static deletedLotteryIds: string[] = [];
  private static selectedLotteryId: string | null = null;
  private static updatedAt: string = new Date(0).toISOString();
  private static initialized = false;
  private static hydrated = false;

  private static syncInFlight = false;
  private static syncQueued = false;
  private static pendingFlush = false;
  private static syncPromise: Promise<void> = Promise.resolve();
  private static unloadListenerRegistered = false;

  private static registerUnloadFlush(): void {
    if (this.unloadListenerRegistered || typeof window === 'undefined') return;
    this.unloadListenerRegistered = true;
    window.addEventListener('pagehide', () => {
      if (this.pendingFlush && typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
        try {
          const snapshot = JSON.stringify(this.getSnapshot());
          const blob = new Blob([snapshot], { type: 'application/json' });
          navigator.sendBeacon('/api/state', blob);
        } catch {
          // ignore unload beacon errors
        }
      }
    });
  }

  private static getSnapshot(): PersistedStoreState {
    return {
      version: 2,
      seeded: true,
      deletedLotteryIds: [...this.deletedLotteryIds],
      selectedLotteryId: this.selectedLotteryId,
      lotteries: [...this.lotteries],
      rulesets: [...this.rulesets],
      draws: { ...this.draws },
      profiles: { ...this.profiles },
      updatedAt: this.updatedAt,
    };
  }

  private static applySnapshot(state: PersistedStoreState): void {
    const deletedSet = new Set(Array.isArray(state.deletedLotteryIds) ? state.deletedLotteryIds : []);
    this.deletedLotteryIds = Array.from(deletedSet);

    this.lotteries = Array.isArray(state.lotteries)
      ? state.lotteries.filter((l) => l && l.lottery_id && !deletedSet.has(l.lottery_id))
      : [];

    const activeIds = new Set(this.lotteries.map((l) => l.lottery_id));
    this.rulesets = Array.isArray(state.rulesets)
      ? state.rulesets.filter((r) => r && r.lottery_id && activeIds.has(r.lottery_id))
      : [];

    const cleanDraws: Record<string, Draw[]> = {};
    if (state.draws && typeof state.draws === 'object') {
      for (const [lid, list] of Object.entries(state.draws)) {
        if (activeIds.has(lid) && Array.isArray(list)) {
          cleanDraws[lid] = list;
        }
      }
    }
    this.draws = cleanDraws;

    const cleanProfiles: Record<string, CsvSchemaProfile> = {};
    if (state.profiles && typeof state.profiles === 'object') {
      for (const [key, prof] of Object.entries(state.profiles)) {
        const lid = key.split(':')[0];
        if (activeIds.has(lid) && prof) {
          cleanProfiles[key] = prof;
        }
      }
    }
    this.profiles = cleanProfiles;

    this.selectedLotteryId =
      state.selectedLotteryId && activeIds.has(state.selectedLotteryId)
        ? state.selectedLotteryId
        : this.lotteries[0]?.lottery_id || null;

    this.updatedAt = state.updatedAt || new Date().toISOString();
    this.initialized = true;
  }

  private static readLocalSnapshot(): PersistedStoreState | null {
    if (typeof localStorage === 'undefined') return null;
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as PersistedStoreState;
        if (parsed && Array.isArray(parsed.lotteries) && Array.isArray(parsed.rulesets)) {
          return parsed;
        }
      }

      // Check slim metadata fallback if full draws exceeded localStorage quota earlier
      const metaRaw = localStorage.getItem(META_KEY);
      if (metaRaw) {
        const parsedMeta = JSON.parse(metaRaw) as PersistedStoreState;
        if (parsedMeta && Array.isArray(parsedMeta.lotteries) && Array.isArray(parsedMeta.rulesets)) {
          return {
            ...parsedMeta,
            draws: parsedMeta.draws || {},
          };
        }
      }

      // One-time migration from legacy split keys (without resurrecting deleted lotteries!)
      const legacyLotteriesRaw = localStorage.getItem(LEGACY_LOTTERIES_KEY);
      const legacyRulesetsRaw = localStorage.getItem(LEGACY_RULESETS_KEY);
      const legacyDrawsRaw = localStorage.getItem(LEGACY_DRAWS_KEY);
      const legacyProfilesRaw = localStorage.getItem(LEGACY_PROFILES_KEY);

      if (legacyLotteriesRaw || legacyRulesetsRaw || legacyDrawsRaw) {
        const lotteries: Lottery[] = legacyLotteriesRaw ? JSON.parse(legacyLotteriesRaw) : [];
        const rulesets: Ruleset[] = legacyRulesetsRaw ? JSON.parse(legacyRulesetsRaw) : [];
        const draws: Record<string, Draw[]> = legacyDrawsRaw ? JSON.parse(legacyDrawsRaw) : {};
        const profiles: Record<string, CsvSchemaProfile> = legacyProfilesRaw ? JSON.parse(legacyProfilesRaw) : {};
        const existingIds = new Set(lotteries.map((l) => l.lottery_id));
        const deletedLotteryIds = INITIAL_LOTTERIES
          .filter((il) => !existingIds.has(il.lottery_id))
          .map((il) => il.lottery_id);

        return {
          version: 2,
          seeded: true,
          deletedLotteryIds,
          selectedLotteryId: lotteries[0]?.lottery_id || null,
          lotteries,
          rulesets,
          draws,
          profiles,
          updatedAt: new Date().toISOString(),
        };
      }
    } catch (e) {
      console.warn('Error reading local storage state:', e);
    }
    return null;
  }

  private static saveToLocalStorage(): void {
    if (typeof localStorage === 'undefined') return;
    const snapshot = this.getSnapshot();

    // Clean legacy keys to free quota
    try {
      localStorage.removeItem(LEGACY_LOTTERIES_KEY);
      localStorage.removeItem(LEGACY_RULESETS_KEY);
      localStorage.removeItem(LEGACY_DRAWS_KEY);
      localStorage.removeItem(LEGACY_PROFILES_KEY);
    } catch {
      // ignore
    }

    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(snapshot));
      localStorage.removeItem(META_KEY);
    } catch (e) {
      // Quota exceeded for full draws: still preserve lotteries, rulesets, deletions & profiles locally
      console.warn('localStorage quota exceeded for full draws; storing compact metadata locally + full data on server', e);
      try {
        localStorage.removeItem(STORE_KEY);
        const metaOnly: PersistedStoreState = {
          ...snapshot,
          draws: {},
        };
        localStorage.setItem(META_KEY, JSON.stringify(metaOnly));
      } catch (metaErr) {
        console.error('Could not save metadata to localStorage:', metaErr);
      }
    }
  }

  private static enqueueServerSync(): Promise<void> {
    if (typeof fetch === 'undefined') return Promise.resolve();
    this.pendingFlush = true;

    if (this.syncInFlight) {
      this.syncQueued = true;
      return this.syncPromise;
    }

    this.syncInFlight = true;
    this.syncPromise = (async () => {
      try {
        do {
          this.syncQueued = false;
          const payload = this.getSnapshot();
          const res = await fetch('/api/state', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            keepalive: JSON.stringify(payload).length < 60_000,
          });
          if (!res.ok) {
            console.warn('Server state sync returned HTTP', res.status);
          }
        } while (this.syncQueued);
        this.pendingFlush = false;
      } catch (err) {
        console.warn('Could not sync state to server:', err);
      } finally {
        this.syncInFlight = false;
      }
    })();

    return this.syncPromise;
  }

  private static persistChange(): void {
    this.updatedAt = new Date().toISOString();
    this.saveToLocalStorage();
    void this.enqueueServerSync();
  }

  public static async flushPendingSync(): Promise<void> {
    if (this.syncInFlight || this.syncQueued) {
      await this.syncPromise;
    } else if (this.pendingFlush) {
      await this.enqueueServerSync();
    }
  }

  public static initialize(): void {
    if (this.initialized) return;
    this.registerUnloadFlush();

    const localSnapshot = this.readLocalSnapshot();
    if (localSnapshot) {
      this.applySnapshot(localSnapshot);
      this.saveToLocalStorage();
    } else {
      const seed = buildInitialSeedState();
      this.applySnapshot(seed);
      this.saveToLocalStorage();
    }
  }

  public static async hydrateFromServer(): Promise<void> {
    this.registerUnloadFlush();
    if (this.hydrated) return;

    const localSnapshot = this.readLocalSnapshot();

    try {
      const res = await fetch('/api/state', {
        method: 'GET',
        headers: { Accept: 'application/json' },
        cache: 'no-store',
      });

      if (res.ok) {
        const data = (await res.json()) as {
          ok: boolean;
          exists: boolean;
          state: PersistedStoreState | null;
        };

        if (data?.ok && data.exists && data.state) {
          const serverTime = Date.parse(data.state.updatedAt || '') || 0;
          const localTime = Date.parse(localSnapshot?.updatedAt || '') || 0;

          if (localSnapshot && localTime > serverTime) {
            // Local snapshot is strictly newer (e.g. unsent edit just before page reload)
            this.applySnapshot(localSnapshot);
            this.saveToLocalStorage();
            await this.enqueueServerSync();
          } else {
            this.applySnapshot(data.state);
            this.saveToLocalStorage();
          }
          this.hydrated = true;
          return;
        }

        // Server does not have lotto_store.json yet: bootstrap from localSnapshot or initial seed, then persist to disk
        if (localSnapshot) {
          this.applySnapshot(localSnapshot);
        } else {
          this.applySnapshot(buildInitialSeedState());
        }
        this.saveToLocalStorage();
        await this.enqueueServerSync();
        this.hydrated = true;
        return;
      }
    } catch (err) {
      console.warn('Could not fetch /api/state, falling back to local storage:', err);
    }

    this.initialize();
    this.hydrated = true;
  }

  public static getSelectedLotteryId(): string {
    this.initialize();
    if (this.selectedLotteryId && this.lotteries.some((l) => l.lottery_id === this.selectedLotteryId)) {
      return this.selectedLotteryId;
    }
    return this.lotteries[0]?.lottery_id || '';
  }

  public static setSelectedLotteryId(lotteryId: string): void {
    this.initialize();
    if (this.selectedLotteryId === lotteryId) return;
    this.selectedLotteryId = lotteryId || null;
    this.persistChange();
  }

  public static hasLottery(lotteryId: string): boolean {
    this.initialize();
    return this.lotteries.some((l) => l.lottery_id === lotteryId);
  }

  public static getLotteries(): Lottery[] {
    this.initialize();
    return [...this.lotteries];
  }

  public static saveLottery(name: string, editingId?: string | null): Lottery {
    this.initialize();
    if (editingId) {
      const idx = this.lotteries.findIndex((l) => l.lottery_id === editingId);
      if (idx !== -1) {
        this.lotteries[idx] = {
          ...this.lotteries[idx],
          name: name.trim(),
        };
        this.persistChange();
        return this.lotteries[idx];
      }
    }

    const cleanId =
      'lottery_' +
      name
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')
        .replace(/^_+|_+$/g, '') +
      '_' +
      Date.now().toString().slice(-4);

    const newLottery: Lottery = {
      lottery_id: cleanId,
      name: name.trim(),
      created_at: new Date().toISOString(),
    };

    this.lotteries.push(newLottery);
    this.deletedLotteryIds = this.deletedLotteryIds.filter((id) => id !== cleanId);
    this.selectedLotteryId = cleanId;
    this.persistChange();
    return newLottery;
  }

  public static deleteLottery(lotteryId: string): void {
    this.initialize();
    this.lotteries = this.lotteries.filter((l) => l.lottery_id !== lotteryId);
    this.rulesets = this.rulesets.filter((r) => r.lottery_id !== lotteryId);
    delete this.draws[lotteryId];

    for (const key of Object.keys(this.profiles)) {
      if (key.startsWith(`${lotteryId}:`)) {
        delete this.profiles[key];
      }
    }

    if (!this.deletedLotteryIds.includes(lotteryId)) {
      this.deletedLotteryIds.push(lotteryId);
    }

    if (this.selectedLotteryId === lotteryId) {
      this.selectedLotteryId = this.lotteries[0]?.lottery_id || null;
    }

    this.persistChange();
  }

  public static async resetToDefaults(): Promise<void> {
    const seed = buildInitialSeedState();
    this.applySnapshot(seed);
    this.saveToLocalStorage();
    await this.enqueueServerSync();
  }

  public static getRulesets(lotteryId: string): Ruleset[] {
    this.initialize();
    const list = this.rulesets.filter((r) => r.lottery_id === lotteryId);
    return list.sort((a, b) => {
      const vA = parseInt(a.version.replace(/\D/g, ''), 10) || 0;
      const vB = parseInt(b.version.replace(/\D/g, ''), 10) || 0;
      return vB - vA;
    });
  }

  public static saveRuleset(ruleset: Ruleset): Ruleset {
    this.initialize();
    const existingIdx = this.rulesets.findIndex(
      (r) => r.lottery_id === ruleset.lottery_id && r.version === ruleset.version
    );
    if (existingIdx !== -1) {
      this.rulesets[existingIdx] = ruleset;
    } else {
      this.rulesets.push(ruleset);
    }
    this.persistChange();
    return ruleset;
  }

  public static getDraws(lotteryId: string): Draw[] {
    this.initialize();
    return this.draws[lotteryId] || [];
  }

  public static addDraws(lotteryId: string, newDraws: Draw[]): number {
    this.initialize();
    if (!this.hasLottery(lotteryId)) {
      return 0;
    }
    const existing = this.draws[lotteryId] || [];
    const existingIds = new Set(existing.map((d) => d.event_id || String(d.draw_id)));
    const existingDates = new Set(existing.map((d) => d.draw_date).filter(Boolean));
    const filteredNew = newDraws.filter((d) => {
      const idKey = d.event_id || String(d.draw_id);
      if (d.draw_date && existingDates.has(d.draw_date)) return false;
      if (existingIds.has(idKey)) return false;
      existingIds.add(idKey);
      if (d.draw_date) existingDates.add(d.draw_date);
      return true;
    });
    if (filteredNew.length > 0) {
      const merged = [...existing, ...filteredNew].sort((a, b) =>
        (a.draw_date || '').localeCompare(b.draw_date || '')
      );
      this.draws[lotteryId] = merged;
      this.persistChange();
    }
    return filteredNew.length;
  }

  public static saveCsvProfile(profile: CsvSchemaProfile): void {
    this.initialize();
    if (!this.hasLottery(profile.lottery_id)) return;
    this.profiles[`${profile.lottery_id}:${profile.ruleset_version}`] = profile;
    this.persistChange();
  }
}
