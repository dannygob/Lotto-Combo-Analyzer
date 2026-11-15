import { Lottery, Ruleset, Draw } from '../types/lottery';
import { samplePrimitivaCsv } from './primitivaData';
import { sampleEuromillonesCsv } from './euromillonesData';

export { samplePrimitivaCsv, sampleEuromillonesCsv };

// Deterministic pseudo-random generator for 1,580 historical draws (5/50 format)
export function generateDefault5_50Csv(): string {
  const header = 'Sorteo,numero 1,numero 2,numero 3,numero 4,numero 5';
  const rows: string[] = [];

  // Seeded Linear Congruential Generator for reproducible 1,580 draws
  let seed = 123456789;
  function lcg(): number {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  }

  for (let s = 1; s <= 1580; s++) {
    const nums: number[] = [];
    while (nums.length < 5) {
      const n = 1 + Math.floor(lcg() * 50);
      if (!nums.includes(n)) {
        nums.push(n);
      }
    }
    nums.sort((a, b) => a - b);
    rows.push(`${s},${nums.join(',')}`);
  }

  return [header, ...rows].join('\n');
}

export const sampleCsvRaw = generateDefault5_50Csv();

// Synthesize 6-number CSV template based on the "ejemplo" lottery from lotto_registry.db
export function generateEjemplo6Csv(): string {
  const header = 'Sorteo,Fecha,numero 1,numero 2,numero 3,numero 4,numero 5,numero 6';
  const rows: string[] = [];
  const baseDate = new Date('2023-01-01');

  for (let i = 1; i <= 200; i++) {
    const d = new Date(baseDate.getTime() + (i - 1) * 3.5 * 86400000);
    const dateStr = d.toISOString().split('T')[0];
    const nums: number[] = [];
    while (nums.length < 6) {
      const n = 1 + Math.floor(((i * 7 + nums.length * 13 + i * i) % 50));
      if (!nums.includes(n)) nums.push(n);
      else {
        const nextN = (n % 50) + 1;
        if (!nums.includes(nextN)) nums.push(nextN);
        else {
          for (let candidate = 1; candidate <= 50; candidate++) {
            if (!nums.includes(candidate)) {
              nums.push(candidate);
              break;
            }
          }
        }
      }
    }
    nums.sort((a, b) => a - b);
    rows.push([i, dateStr, ...nums].join(','));
  }

  return [header, ...rows].join('\n');
}

export const sampleEjemplo6Csv = generateEjemplo6Csv();

// Synthesize 5+2 CSV template (5 main balls from 1-50 + 2 bonus/stars from 1-10)
export function generate5Plus2Csv(): string {
  const header = 'Sorteo,Fecha,Bola 1,Bola 2,Bola 3,Bola 4,Bola 5,Estrella 1,Estrella 2';
  const rows: string[] = [];
  const baseDate = new Date('2023-01-01');

  for (let i = 1; i <= 250; i++) {
    const d = new Date(baseDate.getTime() + (i - 1) * 3.5 * 86400000);
    const dateStr = d.toISOString().split('T')[0];
    
    // 5 main numbers (1-50)
    const mainNums: number[] = [];
    while (mainNums.length < 5) {
      const n = 1 + Math.floor(((i * 11 + mainNums.length * 17 + i * i) % 50));
      if (!mainNums.includes(n)) mainNums.push(n);
      else {
        for (let candidate = 1; candidate <= 50; candidate++) {
          if (!mainNums.includes(candidate)) {
            mainNums.push(candidate);
            break;
          }
        }
      }
    }
    mainNums.sort((a, b) => a - b);

    // 2 bonus numbers (1-10)
    const b1 = 1 + ((i * 3 + 2) % 10);
    let b2 = 1 + ((i * 7 + 5) % 10);
    if (b2 === b1) b2 = (b1 % 10) + 1;
    const bonusNums = [b1, b2].sort((a, b) => a - b);

    rows.push([i, dateStr, ...mainNums, ...bonusNums].join(','));
  }

  return [header, ...rows].join('\n');
}

export const sample5Plus2Csv = generate5Plus2Csv();

export const INITIAL_LOTTERIES: Lottery[] = [
  {
    lottery_id: 'power_lotto_5_50',
    name: 'Power Lotto National (5/50)',
    created_at: '2026-01-10T12:00:00Z',
  },
  {
    lottery_id: 'ejemplo',
    name: 'Lotería Ejemplo (6/50)',
    created_at: '2026-01-12T10:00:00Z',
  },
  {
    lottery_id: 'test-lottery',
    name: 'Test Lottery (5/52 + 2/10)',
    created_at: '2026-01-15T14:30:00Z',
  },
  {
    lottery_id: 'demo-5-de-50',
    name: 'Demo 5 de 50 (5/50 + 2/10)',
    created_at: '2026-01-20T08:00:00Z',
  },
  {
    lottery_id: 'clasico_6_49',
    name: 'Lotto Clásico (6/49)',
    created_at: '2026-02-01T09:00:00Z',
  },
  {
    lottery_id: 'la_primitiva',
    name: 'La Primitiva (6/49 + C + R)',
    created_at: '2026-02-15T10:00:00Z',
  },
  {
    lottery_id: 'euromillones',
    name: 'Euromillones (5/50 + 2/12 Estrellas)',
    created_at: '2026-02-20T10:00:00Z',
  },
];

export const INITIAL_RULESETS: Ruleset[] = [
  {
    lottery_id: 'power_lotto_5_50',
    version: 'v1',
    effective_from: '2020-01-01',
    pools: [
      {
        pool_id: 'main',
        kind: 'primary',
        minimum: 1,
        maximum: 50,
        numbers_drawn: 5,
        allow_replacement: false,
      },
    ],
  },
  {
    lottery_id: 'ejemplo',
    version: 'v1',
    effective_from: '2010-01-31',
    pools: [
      {
        pool_id: 'main',
        kind: 'primary',
        minimum: 1,
        maximum: 50,
        numbers_drawn: 6,
        allow_replacement: false,
      },
    ],
  },
  {
    lottery_id: 'test-lottery',
    version: 'v1',
    effective_from: '2020-01-01',
    pools: [
      {
        pool_id: 'principal',
        kind: 'primary',
        minimum: 1,
        maximum: 52,
        numbers_drawn: 5,
        allow_replacement: false,
      },
      {
        pool_id: 'suplementario',
        kind: 'primary',
        minimum: 1,
        maximum: 10,
        numbers_drawn: 2,
        allow_replacement: false,
      },
    ],
  },
  {
    lottery_id: 'demo-5-de-50',
    version: 'v1',
    effective_from: '2020-01-01',
    pools: [
      {
        pool_id: 'principal',
        kind: 'primary',
        minimum: 1,
        maximum: 50,
        numbers_drawn: 5,
        allow_replacement: false,
      },
      {
        pool_id: 'suplementario',
        kind: 'primary',
        minimum: 1,
        maximum: 10,
        numbers_drawn: 2,
        allow_replacement: false,
      },
    ],
  },
  {
    lottery_id: 'clasico_6_49',
    version: 'v1',
    effective_from: '2020-01-01',
    pools: [
      {
        pool_id: 'main',
        kind: 'primary',
        minimum: 1,
        maximum: 49,
        numbers_drawn: 6,
        allow_replacement: false,
      },
    ],
  },
  {
    lottery_id: 'la_primitiva',
    version: 'v1',
    effective_from: '2013-01-01',
    pools: [
      {
        pool_id: 'main',
        kind: 'primary',
        minimum: 1,
        maximum: 49,
        numbers_drawn: 6,
        allow_replacement: false,
      },
      {
        pool_id: 'complementario',
        kind: 'supplementary',
        minimum: 1,
        maximum: 49,
        numbers_drawn: 1,
        allow_replacement: false,
      },
      {
        pool_id: 'reintegro',
        kind: 'reintegro',
        minimum: 0,
        maximum: 9,
        numbers_drawn: 1,
        allow_replacement: false,
      },
    ],
  },
  {
    lottery_id: 'euromillones',
    version: 'v1',
    effective_from: '2004-02-13',
    pools: [
      {
        pool_id: 'main',
        kind: 'primary',
        minimum: 1,
        maximum: 50,
        numbers_drawn: 5,
        allow_replacement: false,
      },
      {
        pool_id: 'bonus',
        kind: 'bonus',
        minimum: 1,
        maximum: 12,
        numbers_drawn: 2,
        allow_replacement: false,
      },
    ],
  },
];

export function parseHistoricalCsv(csvText: string, lotteryId: string = 'power_lotto_5_50'): Draw[] {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];

  const draws: Draw[] = [];
  const baseDate = new Date('2022-01-05');

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const parts = line.split(',').map((p) => p.trim());
    if (parts.length >= 6) {
      const eventId = parts[0];
      const nums = parts.slice(1, 6).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      if (nums.length === 5) {
        const drawDateObj = new Date(baseDate.getTime() + (i - 1) * 3.5 * 24 * 3600 * 1000);
        const drawDate = drawDateObj.toISOString().split('T')[0];

        draws.push({
          draw_id: `${lotteryId}_draw_${eventId}`,
          lottery_id: lotteryId,
          ruleset_version: 'v1',
          draw_date: drawDate,
          event_id: eventId,
          pool_numbers: {
            main: nums.sort((a, b) => a - b),
          },
        });
      }
    }
  }

  return draws;
}

export function parseEjemplo6Csv(csvText: string, lotteryId: string = 'ejemplo'): Draw[] {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];

  const draws: Draw[] = [];

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const parts = line.split(',').map((p) => p.trim());
    if (parts.length >= 8) {
      const eventId = parts[0];
      const dateStr = parts[1];
      const nums = parts.slice(2, 8).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      if (nums.length === 6) {
        draws.push({
          draw_id: `${lotteryId}_draw_${eventId}`,
          lottery_id: lotteryId,
          ruleset_version: 'v1',
          draw_date: dateStr,
          event_id: eventId,
          pool_numbers: {
            main: nums.sort((a, b) => a - b),
          },
        });
      }
    }
  }

  return draws;
}

export function parse5Plus2Csv(csvText: string, lotteryId: string = 'demo-5-de-50'): Draw[] {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];

  const draws: Draw[] = [];

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const parts = line.split(',').map((p) => p.trim());
    if (parts.length >= 9) {
      const eventId = parts[0];
      const dateStr = parts[1];
      const mainNums = parts.slice(2, 7).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      const bonusNums = parts.slice(7, 9).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      if (mainNums.length === 5 && bonusNums.length === 2) {
        draws.push({
          draw_id: `${lotteryId}_draw_${eventId}`,
          lottery_id: lotteryId,
          ruleset_version: 'v1',
          draw_date: dateStr,
          event_id: eventId,
          pool_numbers: {
            main: mainNums.sort((a, b) => a - b),
            bonus: bonusNums.sort((a, b) => a - b),
          },
        });
      }
    }
  }

  return draws;
}

function parseSlashDateToIso(rawDate: string): string {
  if (rawDate.includes('/')) {
    const dParts = rawDate.split('/');
    if (dParts.length === 3) {
      const d = dParts[0].padStart(2, '0');
      const m = dParts[1].padStart(2, '0');
      const y = dParts[2];
      return `${y}-${m}-${d}`;
    }
  }
  return rawDate;
}

export function parsePrimitivaCsv(csvText: string, lotteryId: string = 'la_primitiva'): Draw[] {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];

  const draws: Draw[] = [];

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const parts = line.split(',').map((p) => p.trim());
    if (parts.length >= 8) {
      const isoDate = parseSlashDateToIso(parts[0]);

      const mainNums = parts.slice(1, 7).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      const compNum = parseInt(parts[7], 10);
      const reintegroNum = parts.length > 8 ? parseInt(parts[8], 10) : undefined;
      const jokerVal = parts.length > 9 ? parts[9] : undefined;

      if (mainNums.length === 6) {
        const poolNumbers: Record<string, number[]> = {
          main: mainNums.sort((a, b) => a - b),
        };
        if (!isNaN(compNum)) {
          poolNumbers['complementario'] = [compNum];
          poolNumbers['supplementary'] = [compNum];
        }
        if (reintegroNum !== undefined && !isNaN(reintegroNum)) {
          poolNumbers['reintegro'] = [reintegroNum];
          poolNumbers['bonus'] = [reintegroNum];
        }

        const eventId = String(lines.length - i);

        draws.push({
          draw_id: `${lotteryId}_draw_${eventId}`,
          lottery_id: lotteryId,
          ruleset_version: 'v1',
          draw_date: isoDate,
          event_id: eventId,
          pool_numbers: poolNumbers,
          attributes: jokerVal ? { joker: jokerVal } : undefined,
        });
      }
    }
  }

  return draws;
}

export function parseEuromillonesCsv(csvText: string, lotteryId: string = 'euromillones'): Draw[] {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];

  const draws: Draw[] = [];

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const parts = line.split(',').map((p) => p.trim());
    if (parts.length >= 8) {
      const isoDate = parseSlashDateToIso(parts[0]);

      let mainNums: number[] = [];
      let starNums: number[] = [];

      // If parts has 9 items and parts[6] is empty or non-numeric (from raw Spanish export FECHA, COMB GANADORA,,,,, ESTRELLAS,)
      if (parts.length >= 9 && (parts[6] === '' || isNaN(parseInt(parts[6], 10)))) {
        mainNums = parts.slice(1, 6).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
        starNums = parts.slice(7, 9).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      } else {
        mainNums = parts.slice(1, 6).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
        starNums = parts.slice(6, 8).map((n) => parseInt(n, 10)).filter((n) => !isNaN(n));
      }

      if (mainNums.length === 5 && starNums.length === 2) {
        const eventId = String(lines.length - i);
        draws.push({
          draw_id: `${lotteryId}_draw_${eventId}`,
          lottery_id: lotteryId,
          ruleset_version: 'v1',
          draw_date: isoDate,
          event_id: eventId,
          pool_numbers: {
            main: mainNums.sort((a, b) => a - b),
            bonus: starNums.sort((a, b) => a - b),
            estrellas: starNums.sort((a, b) => a - b),
            stars: starNums.sort((a, b) => a - b),
          },
        });
      }
    }
  }

  return draws;
}

