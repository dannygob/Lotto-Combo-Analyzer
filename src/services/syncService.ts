import { Draw } from '../types/lottery';
import { LottoStorage } from './storage';

export interface EuromillonesSyncResponse {
  ok: boolean;
  source: string;
  totalDraws: number;
  latestDraw: {
    draw_date: string;
    main: number[];
    bonus: number[];
  } | null;
  draws: Array<{
    draw_date: string;
    main: number[];
    bonus: number[];
  }>;
  csvContent: string;
  syncedAt: string;
  addedCount: number;
  error?: string;
}

export async function syncEuromillonesLive(options?: {
  skipIfDeleted?: boolean;
}): Promise<EuromillonesSyncResponse> {
  if (options?.skipIfDeleted !== false && !LottoStorage.hasLottery('euromillones')) {
    return {
      ok: true,
      source: 'skipped',
      totalDraws: 0,
      latestDraw: null,
      draws: [],
      csvContent: '',
      syncedAt: new Date().toISOString(),
      addedCount: 0,
    };
  }

  const res = await fetch('/api/sync/euromillones', {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  const payload = await res.json();
  if (!res.ok || !payload.ok) {
    throw new Error(payload?.error || `Error HTTP ${res.status}`);
  }

  if (!LottoStorage.hasLottery('euromillones')) {
    return {
      ...payload,
      addedCount: 0,
    };
  }

  const existingDraws = LottoStorage.getDraws('euromillones');
  const baseIndex = existingDraws.length;

  // Sort chronological ascending when assigning sequential event IDs for newly added draws
  const sortedAsc = [...payload.draws].sort((a, b) => a.draw_date.localeCompare(b.draw_date));

  const convertedDraws: Draw[] = sortedAsc.map((d, idx) => {
    const seqId = String(idx + 1);
    return {
      draw_id: `euromillones_sync_${d.draw_date}`,
      lottery_id: 'euromillones',
      ruleset_version: 'v1',
      draw_date: d.draw_date,
      event_id: idx >= baseIndex ? seqId : `sync_${d.draw_date}`,
      pool_numbers: {
        main: [...d.main].sort((a, b) => a - b),
        bonus: [...d.bonus].sort((a, b) => a - b),
        estrellas: [...d.bonus].sort((a, b) => a - b),
        stars: [...d.bonus].sort((a, b) => a - b),
      },
    };
  });

  const addedCount = LottoStorage.addDraws('euromillones', convertedDraws);

  try {
    localStorage.setItem('lotto_euromillones_last_sync', payload.syncedAt);
    localStorage.setItem('lotto_euromillones_last_source', payload.source);
  } catch {
    // ignore storage quota
  }

  return {
    ...payload,
    addedCount,
  };
}

export async function fetchRemoteCustomCsv(url: string): Promise<{
  csvContent: string;
  linesCount: number;
  syncedAt: string;
}> {
  const res = await fetch('/api/sync/custom-csv', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
  });
  const payload = await res.json();
  if (!res.ok || !payload.ok) {
    throw new Error(payload?.error || `Error HTTP ${res.status}`);
  }
  return payload;
}

export function getLastEuromillonesSyncInfo(): { syncedAt: string | null; source: string | null } {
  try {
    return {
      syncedAt: localStorage.getItem('lotto_euromillones_last_sync'),
      source: localStorage.getItem('lotto_euromillones_last_source'),
    };
  } catch {
    return { syncedAt: null, source: null };
  }
}
