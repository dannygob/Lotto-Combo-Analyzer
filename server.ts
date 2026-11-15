import express from 'express';
import type { Request, Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const SYNC_CSV_PATH = path.join(__dirname, 'data', 'euromillones_synced.csv');
const STORE_JSON_PATH = path.join(__dirname, 'data', 'lotto_store.json');

interface PersistedStorePayload {
  version: number;
  seeded: boolean;
  deletedLotteryIds: string[];
  selectedLotteryId: string | null;
  lotteries: unknown[];
  rulesets: unknown[];
  draws: Record<string, unknown[]>;
  profiles: Record<string, unknown>;
  updatedAt: string;
}

function readPersistedStore(): PersistedStorePayload | null {
  try {
    if (!fs.existsSync(STORE_JSON_PATH)) return null;
    const raw = fs.readFileSync(STORE_JSON_PATH, 'utf8');
    if (!raw.trim()) return null;
    const parsed = JSON.parse(raw) as PersistedStorePayload;
    if (!parsed || !Array.isArray(parsed.lotteries) || !Array.isArray(parsed.rulesets)) {
      return null;
    }
    return parsed;
  } catch (err) {
    console.warn('Could not read persisted store:', err);
    return null;
  }
}

function writePersistedStore(payload: PersistedStorePayload): void {
  fs.mkdirSync(path.dirname(STORE_JSON_PATH), { recursive: true });
  const tmpPath = `${STORE_JSON_PATH}.${process.pid}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(payload), 'utf8');
  fs.renameSync(tmpPath, STORE_JSON_PATH);
}

interface NormalizedEuromillonesDraw {
  draw_date: string; // YYYY-MM-DD
  main: number[];
  bonus: number[];
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : String(n);
}

function formatDateEs(isoDate: string): string {
  const parts = isoDate.split('-');
  if (parts.length !== 3) return isoDate;
  const [y, m, d] = parts;
  return `${Number(d)}/${m}/${y}`;
}

function buildEuromillonesCsv(drawsDesc: NormalizedEuromillonesDraw[]): string {
  const header = 'Fecha,Bola 1,Bola 2,Bola 3,Bola 4,Bola 5,Estrella 1,Estrella 2';
  const rows = drawsDesc.map((d) => {
    const main = d.main.map(pad2);
    const bonus = d.bonus.map(pad2);
    return `${formatDateEs(d.draw_date)},${main.join(',')},${bonus.join(',')}`;
  });
  return [header, ...rows].join('\n');
}

function parseMonthNameToNum(mon: string): string {
  const map: Record<string, string> = {
    jan: '01',
    feb: '02',
    mar: '03',
    apr: '04',
    may: '05',
    jun: '06',
    jul: '07',
    aug: '08',
    sep: '09',
    oct: '10',
    nov: '11',
    dec: '12',
  };
  return map[mon.toLowerCase().slice(0, 3)] || '01';
}

async function fetchEuromillonesFromPrimary(): Promise<{
  source: string;
  draws: NormalizedEuromillonesDraw[];
}> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 9000);
  try {
    const res = await fetch('https://nunofcguerreiro.com/api-euromillions-json?result=all', {
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as {
      drawns?: Array<{
        date: string;
        number_1: number | string;
        number_2: number | string;
        number_3: number | string;
        number_4: number | string;
        number_5: number | string;
        star_1: number | string;
        star_2: number | string;
      }>;
    };
    if (!data?.drawns || !Array.isArray(data.drawns) || data.drawns.length === 0) {
      throw new Error('Empty drawns array');
    }

    const draws: NormalizedEuromillonesDraw[] = [];
    for (const item of data.drawns) {
      const main = [
        Number(item.number_1),
        Number(item.number_2),
        Number(item.number_3),
        Number(item.number_4),
        Number(item.number_5),
      ]
        .filter((n) => Number.isFinite(n))
        .sort((a, b) => a - b);

      const bonus = [Number(item.star_1), Number(item.star_2)]
        .filter((n) => Number.isFinite(n))
        .sort((a, b) => a - b);

      if (item.date && main.length === 5 && bonus.length === 2) {
        draws.push({
          draw_date: String(item.date).slice(0, 10),
          main,
          bonus,
        });
      }
    }

    draws.sort((a, b) => b.draw_date.localeCompare(a.draw_date));
    return { source: 'nunofcguerreiro.com/api-euromillions-json', draws };
  } finally {
    clearTimeout(timeout);
  }
}

async function fetchEuromillonesFromFallback(): Promise<{
  source: string;
  draws: NormalizedEuromillonesDraw[];
}> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 9000);
  try {
    const res = await fetch('https://www.national-lottery.co.uk/results/euromillions/draw-history/csv', {
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const text = await res.text();
    const lines = text.trim().split(/\r?\n/);
    const draws: NormalizedEuromillonesDraw[] = [];
    for (let i = 1; i < lines.length; i++) {
      const parts = lines[i].split(',').map((s) => s.trim());
      if (parts.length < 8) continue;
      // UK CSV: DrawDate (e.g., 13-Nov-2026), Ball 1..5, Lucky Star 1..2
      const dParts = parts[0].split('-');
      if (dParts.length !== 3) continue;
      const isoDate = `${dParts[2]}-${parseMonthNameToNum(dParts[1])}-${dParts[0].padStart(2, '0')}`;
      const main = parts.slice(1, 6).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
      const bonus = parts.slice(6, 8).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
      if (main.length === 5 && bonus.length === 2) {
        draws.push({ draw_date: isoDate, main, bonus });
      }
    }
    draws.sort((a, b) => b.draw_date.localeCompare(a.draw_date));
    return { source: 'national-lottery.co.uk/draw-history/csv', draws };
  } finally {
    clearTimeout(timeout);
  }
}

async function syncEuromillonesData() {
  let result: { source: string; draws: NormalizedEuromillonesDraw[] };
  try {
    result = await fetchEuromillonesFromPrimary();
  } catch {
    result = await fetchEuromillonesFromFallback();
  }

  const csvContent = buildEuromillonesCsv(result.draws);
  try {
    fs.mkdirSync(path.dirname(SYNC_CSV_PATH), { recursive: true });
    fs.writeFileSync(SYNC_CSV_PATH, csvContent, 'utf8');
  } catch (err) {
    console.warn('Could not persist synced CSV cache:', err);
  }

  return {
    source: result.source,
    draws: result.draws,
    csvContent,
    syncedAt: new Date().toISOString(),
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '50mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true, timestamp: new Date().toISOString() });
  });

  app.get('/api/state', (_req: Request, res: Response) => {
    const state = readPersistedStore();
    res.json({
      ok: true,
      exists: Boolean(state),
      state,
    });
  });

  const handleSaveState = (req: Request, res: Response) => {
    try {
      const body = req.body as Partial<PersistedStorePayload> | undefined;
      if (!body || !Array.isArray(body.lotteries) || !Array.isArray(body.rulesets)) {
        res.status(400).json({ ok: false, error: 'Payload de estado inválido' });
        return;
      }
      const normalized: PersistedStorePayload = {
        version: typeof body.version === 'number' ? body.version : 2,
        seeded: true,
        deletedLotteryIds: Array.isArray(body.deletedLotteryIds)
          ? body.deletedLotteryIds.filter((id): id is string => typeof id === 'string')
          : [],
        selectedLotteryId: typeof body.selectedLotteryId === 'string' ? body.selectedLotteryId : null,
        lotteries: body.lotteries,
        rulesets: body.rulesets,
        draws: body.draws && typeof body.draws === 'object' ? body.draws : {},
        profiles: body.profiles && typeof body.profiles === 'object' ? body.profiles : {},
        updatedAt: typeof body.updatedAt === 'string' ? body.updatedAt : new Date().toISOString(),
      };
      writePersistedStore(normalized);
      res.json({ ok: true, updatedAt: normalized.updatedAt });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Error guardando estado';
      res.status(500).json({ ok: false, error: message });
    }
  };

  app.put('/api/state', handleSaveState);
  app.post('/api/state', handleSaveState);

  app.delete('/api/state', (_req: Request, res: Response) => {
    try {
      if (fs.existsSync(STORE_JSON_PATH)) {
        fs.unlinkSync(STORE_JSON_PATH);
      }
      res.json({ ok: true });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Error eliminando estado';
      res.status(500).json({ ok: false, error: message });
    }
  });

  app.get('/api/sync/euromillones', async (_req: Request, res: Response) => {
    try {
      const synced = await syncEuromillonesData();
      res.json({
        ok: true,
        source: synced.source,
        totalDraws: synced.draws.length,
        latestDraw: synced.draws[0] || null,
        draws: synced.draws,
        csvContent: synced.csvContent,
        syncedAt: synced.syncedAt,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Error syncing Euromillones';
      res.status(502).json({ ok: false, error: message });
    }
  });

  app.get('/api/sync/euromillones/download', async (_req: Request, res: Response) => {
    try {
      let csvContent: string;
      if (fs.existsSync(SYNC_CSV_PATH)) {
        const stats = fs.statSync(SYNC_CSV_PATH);
        const ageMs = Date.now() - stats.mtimeMs;
        if (ageMs < 15 * 60 * 1000) {
          csvContent = fs.readFileSync(SYNC_CSV_PATH, 'utf8');
        } else {
          csvContent = (await syncEuromillonesData()).csvContent;
        }
      } else {
        csvContent = (await syncEuromillonesData()).csvContent;
      }
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="euromillones_actualizado.csv"');
      res.send(csvContent);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Error generating CSV';
      res.status(500).json({ ok: false, error: message });
    }
  });

  app.post('/api/sync/custom-csv', async (req: Request, res: Response) => {
    try {
      const url = typeof req.body?.url === 'string' ? req.body.url.trim() : '';
      if (!url || (!url.startsWith('https://') && !url.startsWith('http://'))) {
        res.status(400).json({ ok: false, error: 'URL inválida. Debe iniciar con https:// o http://' });
        return;
      }
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 10000);
      try {
        const remote = await fetch(url, { signal: controller.signal });
        if (!remote.ok) {
          res.status(502).json({ ok: false, error: `El origen devolvió HTTP ${remote.status}` });
          return;
        }
        const csvContent = await remote.text();
        res.json({
          ok: true,
          csvContent,
          linesCount: csvContent.trim().split(/\r?\n/).length,
          syncedAt: new Date().toISOString(),
        });
      } finally {
        clearTimeout(timeout);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'No se pudo descargar el CSV remoto';
      res.status(502).json({ ok: false, error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        allowedHosts: true,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*path}', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
