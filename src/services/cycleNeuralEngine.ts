import type {
  BallCycleDiagnostic,
  BallGapBucketComparison,
  CycleAnalysisSnapshot,
  CycleNetBallPrediction,
  CycleNetCandidateCombo,
  CycleNetConfig,
  CycleNetEpochMetric,
  CycleNetOosTicketBacktest,
  CycleNetTrainingResult,
  CycleRegime,
  Draw,
  DrawSumDistributionBin,
  DrawSumDistributionStats,
  Pool,
  SynchronizedNumberPair,
} from '../types/lottery';
import {
  getCachedTimeline,
  getCachedTrainedMlSuite,
  peekCachedTrainedMlSuite,
  META_MODEL_ORDER,
  normalizeBallProbabilities,
  sigmoid,
  logit,
} from './realMlModels';

export const DEFAULT_CYCLENET_CONFIG: CycleNetConfig = {
  lookbackDraws: 0,
  gapSeqLen: 8,
  hiddenDim: 16,
  attentionHeads: 2,
  epochs: 24,
  learningRate: 0.008,
  l2Decay: 0.001,
  noiseSnrThreshold: 1.65,
  sumSigmaBand: 1.5,
  maxConsecutives: 2,
  earlyStoppingPatience: 5,
  applyStructuralFilters: true,
};

interface CycleNetSessionEntry {
  config: CycleNetConfig;
  result: CycleNetTrainingResult;
}

const SESSION_CACHE = new Map<string, CycleNetSessionEntry>();

export function getCachedCycleNetSession(lotteryId: string, poolId: string): CycleNetSessionEntry | null {
  return SESSION_CACHE.get(`${lotteryId}::${poolId}`) || null;
}

export function setCachedCycleNetSession(
  lotteryId: string,
  poolId: string,
  config: CycleNetConfig,
  result: CycleNetTrainingResult
): void {
  SESSION_CACHE.set(`${lotteryId}::${poolId}`, { config, result });
}

function nChooseK(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let res = 1;
  for (let i = 1; i <= k; i++) res = (res * (n - (k - i))) / i;
  return res;
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalizeDateKey(raw: string): string {
  const s = (raw || '').trim();
  const slash = s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})$/);
  if (slash) {
    return `${slash[3]}-${slash[2].padStart(2, '0')}-${slash[1].padStart(2, '0')}`;
  }
  return s;
}

export function getSortedPoolDraws(
  draws: Draw[],
  pool: Pool,
  lookbackDraws: number = 0
): { sortedDraws: Draw[]; numbersByDraw: number[][] } {
  const valid = draws
    .filter((d) => {
      const nums = d.pool_numbers?.[pool.pool_id];
      return Array.isArray(nums) && nums.length > 0;
    })
    .slice()
    .sort((a, b) => {
      const da = normalizeDateKey(a.draw_date);
      const db = normalizeDateKey(b.draw_date);
      if (da && db && da !== db) return da.localeCompare(db);
      return String(a.draw_id).localeCompare(String(b.draw_id));
    });

  const sliced = lookbackDraws > 0 && valid.length > lookbackDraws ? valid.slice(-lookbackDraws) : valid;
  const numbersByDraw = sliced.map((d) =>
    (d.pool_numbers[pool.pool_id] || []).filter((n) => n >= pool.minimum && n <= pool.maximum)
  );
  return { sortedDraws: sliced, numbersByDraw };
}

interface GapBucketDef {
  label: string;
  minGap: number;
  maxGap: number;
}

function buildDynamicGapBuckets(theoreticalMeanGap: number): GapBucketDef[] {
  const m = Math.max(3, Math.round(theoreticalMeanGap));
  const b1 = Math.max(2, Math.round(m * 0.35));
  const b2 = Math.max(b1 + 2, Math.round(m * 0.7));
  const b3 = Math.max(b2 + 2, Math.round(m * 1.15));
  const b4 = Math.max(b3 + 3, Math.round(m * 1.75));
  const b5 = Math.max(b4 + 4, Math.round(m * 2.5));
  return [
    { label: `1-${b1}`, minGap: 1, maxGap: b1 },
    { label: `${b1 + 1}-${b2}`, minGap: b1 + 1, maxGap: b2 },
    { label: `${b2 + 1}-${b3}`, minGap: b2 + 1, maxGap: b3 },
    { label: `${b3 + 1}-${b4}`, minGap: b3 + 1, maxGap: b4 },
    { label: `${b4 + 1}-${b5}`, minGap: b4 + 1, maxGap: b5 },
    { label: `${b5 + 1}+`, minGap: b5 + 1, maxGap: 1_000_000 },
  ];
}

function geometricBucketProbability(p0: number, minGap: number, maxGap: number): number {
  const q = Math.max(1e-6, Math.min(1 - 1e-6, 1 - p0));
  const cdfBefore = 1 - Math.pow(q, minGap - 1);
  const cdfAfter = maxGap >= 999_999 ? 1 : 1 - Math.pow(q, maxGap);
  return Math.max(1e-9, cdfAfter - cdfBefore);
}

function trimmedMean(values: number[]): number {
  if (values.length === 0) return 0;
  if (values.length < 6) return values.reduce((a, b) => a + b, 0) / values.length;
  const sorted = values.slice().sort((a, b) => a - b);
  const cut = Math.floor(sorted.length * 0.1);
  const slice = sorted.slice(cut, sorted.length - cut);
  return slice.reduce((a, b) => a + b, 0) / Math.max(1, slice.length);
}

function bceLoss(prob: number, y: number): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, prob));
  return -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
}

function computeDrawSumDistribution(
  numbersByDraw: number[][],
  minNum: number,
  maxNum: number,
  K: number,
  sigmaBand: number = 1.5
): DrawSumDistributionStats {
  const D = Math.max(2, maxNum - minNum + 1);
  const theoreticalMeanSum = K * ((minNum + maxNum) / 2);
  const popVar = ((D * D - 1) / 12) * Math.max(0.05, (D - K) / Math.max(1, D - 1));
  const theoreticalStdSum = Math.max(1, Math.sqrt(K * popVar));

  const sums = numbersByDraw.map((nums) => nums.reduce((a, b) => a + b, 0));
  const drawsCount = sums.length;
  const meanSum =
    drawsCount > 0 ? sums.reduce((a, b) => a + b, 0) / drawsCount : theoreticalMeanSum;
  const stdSum =
    drawsCount > 2
      ? Math.max(
          1,
          Math.sqrt(sums.reduce((acc, s) => acc + (s - meanSum) * (s - meanSum), 0) / (drawsCount - 1))
        )
      : theoreticalStdSum;

  const sorted = sums.slice().sort((a, b) => a - b);
  const quantile = (q: number) => {
    if (sorted.length === 0) return theoreticalMeanSum;
    const pos = Math.max(0, Math.min(sorted.length - 1, q * (sorted.length - 1)));
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  };

  const minObservedSum = sorted.length > 0 ? sorted[0] : Math.round(theoreticalMeanSum - 2.5 * theoreticalStdSum);
  const maxObservedSum =
    sorted.length > 0 ? sorted[sorted.length - 1] : Math.round(theoreticalMeanSum + 2.5 * theoreticalStdSum);
  const medianSum = quantile(0.5);
  const q10Sum = quantile(0.1);
  const q25Sum = quantile(0.25);
  const q75Sum = quantile(0.75);
  const q90Sum = quantile(0.9);

  const clampedSigma = Math.max(0.75, Math.min(3.0, sigmaBand));
  const rangeMin = Math.round(meanSum - clampedSigma * stdSum);
  const rangeMax = Math.round(meanSum + clampedSigma * stdSum);
  const inBandCount = sums.filter((s) => s >= rangeMin && s <= rangeMax).length;
  const inBandPct = drawsCount > 0 ? (inBandCount / drawsCount) * 100 : 0;

  const lastDrawSum = drawsCount > 0 ? sums[drawsCount - 1] : null;
  const lastDrawSumZ = lastDrawSum !== null ? (lastDrawSum - meanSum) / Math.max(1, stdSum) : null;

  const numBins = 14;
  const loBound = Math.min(minObservedSum, Math.floor(meanSum - 3 * stdSum));
  const hiBound = Math.max(maxObservedSum, Math.ceil(meanSum + 3 * stdSum));
  const binWidth = Math.max(1, Math.ceil((hiBound - loBound + 1) / numBins));
  const bins: DrawSumDistributionBin[] = [];

  for (let b = 0; b < numBins; b++) {
    const bMin = loBound + b * binWidth;
    const bMax = bMin + binWidth - 1;
    if (b > 0 && bMin > hiBound) break;
    const midSum = (bMin + bMax) / 2;
    const count = sums.filter((s) => s >= bMin && s <= bMax).length;
    const observedPct = drawsCount > 0 ? (count / drawsCount) * 100 : 0;
    const z = (midSum - meanSum) / stdSum;
    const gaussianPdf = (1 / (stdSum * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * z * z);
    const gaussianPct = gaussianPdf * binWidth * 100;
    const inRange = bMax >= rangeMin && bMin <= rangeMax;

    bins.push({
      label: `${bMin}-${bMax}`,
      minSum: bMin,
      maxSum: bMax,
      midSum,
      count,
      observedPct,
      gaussianPct,
      inRange,
    });
  }

  return {
    drawsCount,
    meanSum,
    stdSum,
    theoreticalMeanSum,
    theoreticalStdSum,
    medianSum,
    minObservedSum,
    maxObservedSum,
    q10Sum,
    q25Sum,
    q75Sum,
    q90Sum,
    sigmaBand: clampedSigma,
    rangeMin,
    rangeMax,
    inBandPct,
    lastDrawSum,
    lastDrawSumZ,
    bins,
  };
}

/**
 * Computes rigorous per-number periodicity, cycle stability vs Geometric(p0) white noise,
 * spectral permutation SNR/p-value, draw sum distribution, and cross-number cycle repetition matrix.
 */
export function computeCycleNoiseDiagnostics(
  draws: Draw[],
  lotteryId: string,
  pool: Pool,
  lookbackDraws: number = 0,
  noiseSnrThreshold: number = 1.65,
  sumSigmaBand: number = 1.5
): CycleAnalysisSnapshot {
  const { numbersByDraw } = getSortedPoolDraws(draws, pool, lookbackDraws);
  const T = numbersByDraw.length;
  const minNum = pool.minimum;
  const maxNum = pool.maximum;
  const D = Math.max(1, maxNum - minNum + 1);
  const K = Math.max(1, pool.numbers_drawn);
  const p0 = Math.min(0.95, Math.max(0.01, K / D));
  const theoreticalMeanGap = 1 / p0;
  const theoreticalCv = Math.sqrt(Math.max(0.01, 1 - p0));

  const hitIndicesByBall: number[][] = Array.from({ length: D }, () => []);
  const binarySeries: Uint8Array[] = Array.from({ length: D }, () => new Uint8Array(T));

  for (let t = 0; t < T; t++) {
    const nums = numbersByDraw[t];
    for (let i = 0; i < nums.length; i++) {
      const b = nums[i] - minNum;
      if (b >= 0 && b < D) {
        hitIndicesByBall[b].push(t);
        binarySeries[b][t] = 1;
      }
    }
  }

  // Fourier frequencies matching realistic cycle periods [2 .. min(48, floor(T/3))]
  const maxPeriodCand = Math.max(6, Math.min(48, Math.floor(T / 3)));
  const minK = T >= 12 ? Math.max(1, Math.floor(T / maxPeriodCand)) : 1;
  const maxK = T >= 12 ? Math.max(minK + 1, Math.floor(T / 2)) : 2;
  const fourierKs: number[] = [];
  const stepK = maxK - minK > 36 ? Math.ceil((maxK - minK) / 36) : 1;
  for (let k = minK; k <= maxK; k += stepK) {
    fourierKs.push(k);
  }
  const omegas = fourierKs.map((k) => (2 * Math.PI * k) / Math.max(1, T));
  const cosTable = omegas.map((w) => {
    const arr = new Float64Array(T);
    for (let t = 0; t < T; t++) arr[t] = Math.cos(w * t);
    return arr;
  });
  const sinTable = omegas.map((w) => {
    const arr = new Float64Array(T);
    for (let t = 0; t < T; t++) arr[t] = Math.sin(w * t);
    return arr;
  });

  const buckets = buildDynamicGapBuckets(theoreticalMeanGap);
  const geoBucketProbs = buckets.map((b) => geometricBucketProbability(p0, b.minGap, b.maxGap));
  let geoEntropy = 0;
  for (const gp of geoBucketProbs) {
    geoEntropy -= gp * Math.log2(gp);
  }
  geoEntropy = Math.max(1e-6, geoEntropy);

  const rng = createRng(20261115 + D * 31 + T);
  const numPermutations = T >= 30 ? 32 : 12;
  const ballDiagnostics: BallCycleDiagnostic[] = [];
  const bucketProbsMatrix: number[][] = [];
  const phaseWaveMatrix: Float64Array[] = [];

  const midT = Math.floor(T / 2);

  for (let b = 0; b < D; b++) {
    const hits = hitIndicesByBall[b];
    const hitsCount = hits.length;
    const gaps: number[] = [];
    const gapsH1: number[] = [];
    const gapsH2: number[] = [];
    for (let i = 1; i < hitsCount; i++) {
      const g = hits[i] - hits[i - 1];
      gaps.push(g);
      if (hits[i] < midT) gapsH1.push(g);
      else gapsH2.push(g);
    }
    const lastHitIdx = hitsCount > 0 ? hits[hitsCount - 1] : -1;
    const currentLag = lastHitIdx >= 0 ? Math.max(1, T - lastHitIdx) : T + 1;

    const half1Period =
      gapsH1.length > 0 ? gapsH1.reduce((acc, g) => acc + g, 0) / gapsH1.length : theoreticalMeanGap;
    const half2Period =
      gapsH2.length > 0 ? gapsH2.reduce((acc, g) => acc + g, 0) / gapsH2.length : theoreticalMeanGap;
    const splitHalfStability =
      gapsH1.length >= 2 && gapsH2.length >= 2
        ? Math.max(0, 1 - Math.abs(half1Period - half2Period) / Math.max(half1Period, half2Period, 1))
        : 0.5;

    const empiricalRate = T > 0 ? hitsCount / T : p0;
    const meanGap =
      gaps.length > 0 ? gaps.reduce((acc, g) => acc + g, 0) / gaps.length : theoreticalMeanGap;
    const varianceGap =
      gaps.length > 1
        ? gaps.reduce((acc, g) => acc + (g - meanGap) * (g - meanGap), 0) / (gaps.length - 1)
        : meanGap * meanGap * (1 - p0);
    const stdGap = Math.sqrt(Math.max(0, varianceGap));
    const empCv = meanGap > 1e-6 ? stdGap / meanGap : theoreticalCv;
    const cvRatio = empCv / theoreticalCv;

    // Gap bucket comparison & entropy
    const bucketCounts = new Array<number>(buckets.length).fill(0);
    for (const g of gaps) {
      for (let bi = 0; bi < buckets.length; bi++) {
        if (g >= buckets[bi].minGap && g <= buckets[bi].maxGap) {
          bucketCounts[bi]++;
          break;
        }
      }
    }
    const totalG = Math.max(1, gaps.length);
    const empBucketProbs = bucketCounts.map((c) => c / totalG);
    const residualBucketProbs = empBucketProbs.map((p, bi) => p - geoBucketProbs[bi]);
    bucketProbsMatrix.push(residualBucketProbs);

    let empEntropy = 0;
    for (let bi = 0; bi < empBucketProbs.length; bi++) {
      const p = empBucketProbs[bi];
      if (p > 0) empEntropy -= p * Math.log2(p);
    }
    const gapEntropyRatio = gaps.length >= 4 ? empEntropy / geoEntropy : 1.0;

    const histogramComparison: BallGapBucketComparison[] = buckets.map((bk, bi) => ({
      gapBucket: bk.label,
      minGap: bk.minGap,
      maxGap: bk.maxGap,
      observedCount: bucketCounts[bi],
      observedPct: parseFloat((empBucketProbs[bi] * 100).toFixed(2)),
      geometricPct: parseFloat((geoBucketProbs[bi] * 100).toFixed(2)),
    }));

    // Spectral periodogram over hit indices (exact for Fourier frequencies)
    let peakPower = 0;
    let peakFreqIdx = 0;
    if (T >= 20 && hitsCount >= 4 && omegas.length > 0) {
      for (let fi = 0; fi < omegas.length; fi++) {
        let re = 0;
        let im = 0;
        const cArr = cosTable[fi];
        const sArr = sinTable[fi];
        for (let hi = 0; hi < hitsCount; hi++) {
          const idx = hits[hi];
          re += cArr[idx];
          im -= sArr[idx];
        }
        const power = (re * re + im * im) / T;
        if (power > peakPower) {
          peakPower = power;
          peakFreqIdx = fi;
        }
      }
    }

    const dominantSpectralPeriod =
      fourierKs.length > 0 && T >= 20 ? T / Math.max(1, fourierKs[peakFreqIdx]) : meanGap;

    // Permutation noise floor on exact hit count in length T
    let spectralSnr = 1.0;
    let permutationPValue = 0.5;
    if (T >= 20 && hitsCount >= 4 && omegas.length > 0) {
      let nullSumMax = 0;
      let geCount = 0;
      const permIndices = new Int32Array(hitsCount);
      const used = new Uint8Array(T);
      for (let pIdx = 0; pIdx < numPermutations; pIdx++) {
        used.fill(0);
        let filled = 0;
        while (filled < hitsCount) {
          const cand = Math.floor(rng() * T);
          if (used[cand] === 0) {
            used[cand] = 1;
            permIndices[filled++] = cand;
          }
        }
        let pMax = 0;
        for (let fi = 0; fi < omegas.length; fi++) {
          let re = 0;
          let im = 0;
          const cArr = cosTable[fi];
          const sArr = sinTable[fi];
          for (let hi = 0; hi < hitsCount; hi++) {
            const idx = permIndices[hi];
            re += cArr[idx];
            im -= sArr[idx];
          }
          const pw = (re * re + im * im) / T;
          if (pw > pMax) pMax = pw;
        }
        nullSumMax += pMax;
        if (pMax >= peakPower) geCount++;
      }
      const nullMeanMax = Math.max(1e-6, nullSumMax / numPermutations);
      spectralSnr = peakPower / nullMeanMax;
      permutationPValue = (geCount + 1) / (numPermutations + 1);
    }

    // Estimated robust cycle period: blend trimmed empirical mean gap with spectral period only when SNR supports it
    const robustGapMean = gaps.length >= 6 ? trimmedMean(gaps) : meanGap;
    const shrinkage = Math.min(1, gaps.length / 18);
    const shrunkMean = shrinkage * robustGapMean + (1 - shrinkage) * theoreticalMeanGap;
    const spectralBlendWeight = spectralSnr > 1.35 ? Math.min(0.45, (spectralSnr - 1.1) * 0.25) : 0;
    const boundedSpectral = Math.max(2, Math.min(theoreticalMeanGap * 2.5, dominantSpectralPeriod));
    const estimatedPeriod = Math.max(
      2,
      (1 - spectralBlendWeight) * shrunkMean + spectralBlendWeight * boundedSpectral
    );
    const phase = currentLag / estimatedPeriod;

    // Build causal phase wave on recent window for cross-number synchrony inspection
    const waveLen = Math.min(T, 180);
    const waveStart = T - waveLen;
    const wave = new Float64Array(waveLen);
    let lastSeen = -1;
    for (let t = 0; t < T; t++) {
      if (binarySeries[b][t] === 1) lastSeen = t;
      if (t >= waveStart) {
        const lagAtT = lastSeen >= 0 ? Math.max(1, t - lastSeen + 1) : t + 1;
        wave[t - waveStart] = Math.cos((2 * Math.PI * lagAtT) / estimatedPeriod);
      }
    }
    phaseWaveMatrix.push(wave);

    let regime: CycleRegime = 'noise';
    if ((spectralSnr >= noiseSnrThreshold && permutationPValue <= 0.12) || (cvRatio <= 0.82 && gaps.length >= 12)) {
      regime = 'signal';
    } else if (spectralSnr >= 1.2 || cvRatio <= 0.9 || cvRatio >= 1.15) {
      regime = 'mixed';
    }

    ballDiagnostics.push({
      number: minNum + b,
      hitsCount,
      empiricalRate,
      theoreticalRate: p0,
      recentGaps: gaps.slice(-10),
      allGapsCount: gaps.length,
      meanGap,
      theoreticalMeanGap,
      stdGap,
      estimatedPeriod,
      dominantSpectralPeriod,
      currentLag,
      phase,
      cvRatio,
      gapEntropyRatio,
      spectralSnr,
      permutationPValue,
      half1Period,
      half2Period,
      splitHalfStability,
      regime,
      histogramComparison,
    });
  }

  // Empirical smoothed Pair Lift Matrix (D x D)
  const pairLiftMatrix: number[][] = Array.from({ length: D }, () => new Array<number>(D).fill(1));
  const coCounts = Array.from({ length: D }, () => new Int32Array(D));
  for (let t = 0; t < T; t++) {
    const nums = numbersByDraw[t];
    for (let a = 0; a < nums.length; a++) {
      const ia = nums[a] - minNum;
      if (ia < 0 || ia >= D) continue;
      for (let c = a + 1; c < nums.length; c++) {
        const ic = nums[c] - minNum;
        if (ic < 0 || ic >= D) continue;
        coCounts[ia][ic]++;
        coCounts[ic][ia]++;
      }
    }
  }
  const expPairNull = T > 0 ? T * p0 * ((K - 1) / Math.max(1, D - 1)) : 1;
  for (let i = 0; i < D; i++) {
    for (let j = i + 1; j < D; j++) {
      const pi = Math.max(1e-4, ballDiagnostics[i].hitsCount / Math.max(1, T));
      const pj = Math.max(1e-4, ballDiagnostics[j].hitsCount / Math.max(1, T));
      const expectedCo = T * pi * pj * ((K - 1) / Math.max(1e-4, K * (D - 1) / D));
      const priorWeight = 4;
      const lift =
        (coCounts[i][j] + priorWeight * Math.max(0.5, expPairNull * 0.1)) /
        (Math.max(0.5, expectedCo) + priorWeight * Math.max(0.5, expPairNull * 0.1));
      pairLiftMatrix[i][j] = lift;
      pairLiftMatrix[j][i] = lift;
    }
  }

  // Compute Cross-Number Cycle Synchrony Matrix (D x D)
  const cycleSimilarityMatrix: number[][] = Array.from({ length: D }, () => new Array<number>(D).fill(0));
  const pairs: SynchronizedNumberPair[] = [];
  let sumAbsOffDiag = 0;
  let offDiagCount = 0;
  let strongSyncPairs = 0;

  for (let i = 0; i < D; i++) {
    cycleSimilarityMatrix[i][i] = 1;
    const wi = phaseWaveMatrix[i];
    const bi = bucketProbsMatrix[i];
    const pi = ballDiagnostics[i].estimatedPeriod;

    for (let j = i + 1; j < D; j++) {
      const wj = phaseWaveMatrix[j];
      const bj = bucketProbsMatrix[j];
      const pj = ballDiagnostics[j].estimatedPeriod;

      // 1) Phase wave correlation over recent draws
      let mi = 0;
      let mj = 0;
      const wLen = wi.length;
      for (let k = 0; k < wLen; k++) {
        mi += wi[k];
        mj += wj[k];
      }
      mi /= Math.max(1, wLen);
      mj /= Math.max(1, wLen);
      let cov = 0;
      let vi = 0;
      let vj = 0;
      for (let k = 0; k < wLen; k++) {
        const di = wi[k] - mi;
        const dj = wj[k] - mj;
        cov += di * dj;
        vi += di * di;
        vj += dj * dj;
      }
      const phaseAlignment = vi > 1e-9 && vj > 1e-9 ? cov / Math.sqrt(vi * vj) : 0;

      // 2) Excess gap-residual cosine similarity (zero-centered around Geo(p0) baseline)
      let dotB = 0;
      let normBi = 0;
      let normBj = 0;
      for (let k = 0; k < bi.length; k++) {
        dotB += bi[k] * bj[k];
        normBi += bi[k] * bi[k];
        normBj += bj[k] * bj[k];
      }
      const residualHistSim = normBi > 1e-9 && normBj > 1e-9 ? dotB / Math.sqrt(normBi * normBj) : 0;
      const cycleDiff = Math.abs(pi - pj);
      const periodSimilarity = Math.exp(-cycleDiff / Math.max(2, (pi + pj) * 0.25));

      // Combined zero-centered synchrony score [-1, 1] above Geometric random expectation
      const synchrony = Math.max(
        -1,
        Math.min(1, 0.65 * phaseAlignment + 0.35 * residualHistSim)
      );

      cycleSimilarityMatrix[i][j] = synchrony;
      cycleSimilarityMatrix[j][i] = synchrony;

      const absSync = Math.abs(synchrony);
      sumAbsOffDiag += absSync;
      offDiagCount++;
      if (absSync >= 0.32) strongSyncPairs++;

      pairs.push({
        a: minNum + i,
        b: minNum + j,
        synchrony,
        phaseAlignment,
        periodSimilarity,
        cycleDiff,
      });
    }
  }

  pairs.sort((x, y) => Math.abs(y.synchrony) - Math.abs(x.synchrony));
  const signalBallsCount = ballDiagnostics.filter((d) => d.regime === 'signal').length;
  const mixedBallsCount = ballDiagnostics.filter((d) => d.regime === 'mixed').length;
  const noiseBallsCount = ballDiagnostics.filter((d) => d.regime === 'noise').length;

  const repetitionIndex = offDiagCount > 0 ? Math.min(1, strongSyncPairs / offDiagCount) : 0;
  let globalRegime: CycleRegime = 'noise';
  if (signalBallsCount >= Math.max(3, Math.round(D * 0.14)) && repetitionIndex >= 0.12) {
    globalRegime = 'signal';
  } else if (signalBallsCount >= 1 || mixedBallsCount >= Math.round(D * 0.28) || repetitionIndex >= 0.08) {
    globalRegime = 'mixed';
  }

  const sumDistribution = computeDrawSumDistribution(numbersByDraw, minNum, maxNum, K, sumSigmaBand);

  return {
    lotteryId,
    poolId: pool.pool_id,
    poolKind: pool.kind,
    minimum: minNum,
    maximum: maxNum,
    numbersDrawn: K,
    drawsAnalyzed: T,
    theoreticalRate: p0,
    theoreticalMeanGap,
    theoreticalCv,
    sumDistribution,
    pairLiftMatrix,
    ballDiagnostics,
    synchrony: {
      domainSize: D,
      numbers: ballDiagnostics.map((d) => d.number),
      cycleSimilarityMatrix,
      meanAbsSynchrony: offDiagCount > 0 ? sumAbsOffDiag / offDiagCount : 0,
      repetitionIndex,
      globalRegime,
      signalBallsCount,
      mixedBallsCount,
      noiseBallsCount,
      maxPair: pairs[0] || null,
      topPairs: pairs.slice(0, 12),
    },
  };
}

/**
 * Builds causal per-draw cycle feature tensors [T_usable][D * F] using ONLY draws < t.
 * Also returns the feature vector for the upcoming next draw (using draws 0..T-1).
 */
function buildCausalCycleTensors(
  numbersByDraw: number[][],
  minNum: number,
  D: number,
  K: number,
  gapSeqLen: number
): {
  featureDim: number;
  sampleDrawIndices: number[];
  sampleX: Float64Array[];
  sampleY: Float64Array[];
  nextDrawX: Float64Array;
} {
  const T = numbersByDraw.length;
  const p0 = Math.min(0.95, Math.max(0.01, K / D));
  const meanGapExp = 1 / p0;
  const cvGeo = Math.sqrt(Math.max(0.01, 1 - p0));
  const logMeanGap = Math.log(1 + meanGapExp);
  const featDim = gapSeqLen + 11;

  const centerNum = minNum + (D - 1) / 2;
  const halfRange = Math.max(1, (D - 1) / 2);
  const theoreticalMeanSum = K * centerNum;
  const theoreticalStdSum = Math.max(1, Math.sqrt((K * (D * D - 1)) / 12));

  const lastHit = new Int32Array(D).fill(-1);
  const hitCount = new Int32Array(D);
  const gapSum = new Float64Array(D);
  const gapSqSum = new Float64Array(D);
  const gapCount = new Int32Array(D);
  const gapRing: Float64Array[] = Array.from({ length: D }, () => new Float64Array(gapSeqLen).fill(meanGapExp));
  const ringPtr = new Int32Array(D);
  const emaRate = new Float64Array(D).fill(p0);
  const emaAlpha = 0.08;
  const rateStd = Math.sqrt(p0 * (1 - p0)) || 0.1;

  let prevSumZ = 0;
  let emaSumZ5 = 0;
  let causalSumTotal = 0;
  let causalSumSq = 0;

  const minWarmup = Math.min(Math.max(12, Math.floor(T * 0.15)), Math.max(12, T - 15));
  const sampleDrawIndices: number[] = [];
  const sampleX: Float64Array[] = [];
  const sampleY: Float64Array[] = [];

  const fillDrawTensor = (t: number, out: Float64Array) => {
    for (let b = 0; b < D; b++) {
      const base = b * featDim;
      // Sequence of recent inter-arrival gaps (most recent first)
      const gCnt = gapCount[b];
      const ptr = ringPtr[b];
      for (let s = 0; s < gapSeqLen; s++) {
        const ringIdx = (ptr - 1 - s + gapSeqLen * 4) % gapSeqLen;
        const gVal = gapRing[b][ringIdx];
        out[base + s] = Math.log(1 + gVal) / logMeanGap - 1;
      }

      const lag = lastHit[b] >= 0 ? Math.max(1, t - lastHit[b]) : Math.max(1, t + 1);
      const empMeanGap = gCnt > 0 ? gapSum[b] / gCnt : meanGapExp;
      const shrink = Math.min(1, gCnt / 12);
      const estPeriod = Math.max(2, shrink * empMeanGap + (1 - shrink) * meanGapExp);
      const phase = lag / estPeriod;

      let cvNorm = 0;
      if (gCnt >= 3) {
        const variance = Math.max(0, gapSqSum[b] / gCnt - empMeanGap * empMeanGap);
        const cv = Math.sqrt(variance) / Math.max(1, empMeanGap);
        cvNorm = Math.max(-2, Math.min(2, cv / cvGeo - 1));
      }

      out[base + gapSeqLen + 0] = Math.log(1 + lag) / logMeanGap - 1;
      out[base + gapSeqLen + 1] = Math.sin(2 * Math.PI * phase);
      out[base + gapSeqLen + 2] = Math.cos(2 * Math.PI * phase);
      out[base + gapSeqLen + 3] = Math.sin(4 * Math.PI * phase);
      out[base + gapSeqLen + 4] = Math.cos(4 * Math.PI * phase);
      out[base + gapSeqLen + 5] = cvNorm;
      out[base + gapSeqLen + 6] = Math.max(-3, Math.min(3, (emaRate[b] - p0) / rateStd));
      out[base + gapSeqLen + 7] = Math.max(-2, Math.min(2, estPeriod * p0 - 1));
      out[base + gapSeqLen + 8] = ((minNum + b) - centerNum) / halfRange;
      out[base + gapSeqLen + 9] = prevSumZ;
      out[base + gapSeqLen + 10] = emaSumZ5;
    }
  };

  const drawHitScratch = new Uint8Array(D);
  for (let t = 0; t < T; t++) {
    drawHitScratch.fill(0);
    const nums = numbersByDraw[t];
    let drawSum = 0;
    for (let i = 0; i < nums.length; i++) {
      const b = nums[i] - minNum;
      if (b >= 0 && b < D) {
        drawHitScratch[b] = 1;
        drawSum += nums[i];
      }
    }

    if (t >= minWarmup) {
      const x = new Float64Array(D * featDim);
      fillDrawTensor(t, x);
      const y = new Float64Array(D);
      for (let b = 0; b < D; b++) y[b] = drawHitScratch[b];
      sampleDrawIndices.push(t);
      sampleX.push(x);
      sampleY.push(y);
    }

    // Causal state update AFTER draw t is recorded
    causalSumTotal += drawSum;
    causalSumSq += drawSum * drawSum;
    const nSeen = t + 1;
    const meanSeen = causalSumTotal / nSeen;
    const stdSeen =
      nSeen >= 8
        ? Math.max(1, Math.sqrt(Math.max(1, causalSumSq / nSeen - meanSeen * meanSeen)))
        : theoreticalStdSum;
    const causalMeanBlend = nSeen >= 15 ? meanSeen : 0.5 * meanSeen + 0.5 * theoreticalMeanSum;
    prevSumZ = Math.max(-3, Math.min(3, (drawSum - causalMeanBlend) / stdSeen));
    emaSumZ5 = 0.67 * emaSumZ5 + 0.33 * prevSumZ;

    for (let b = 0; b < D; b++) {
      const hit = drawHitScratch[b];
      emaRate[b] = (1 - emaAlpha) * emaRate[b] + emaAlpha * hit;
      if (hit === 1) {
        if (lastHit[b] >= 0) {
          const gap = t - lastHit[b];
          gapRing[b][ringPtr[b]] = gap;
          ringPtr[b] = (ringPtr[b] + 1) % gapSeqLen;
          gapSum[b] += gap;
          gapSqSum[b] += gap * gap;
          gapCount[b]++;
        }
        lastHit[b] = t;
        hitCount[b]++;
      }
    }
  }

  const nextDrawX = new Float64Array(D * featDim);
  fillDrawTensor(T, nextDrawX);

  return { featureDim: featDim, sampleDrawIndices, sampleX, sampleY, nextDrawX };
}

/**
 * Trains CycleNet end-to-end (Per-Number Cycle Encoder + Multi-Head Cross-Number Self-Attention + AdamW)
 * with strict causal walk-forward train/validation split and permutation/baseline audit.
 */
export async function trainCycleNeuralNetwork(
  draws: Draw[],
  lotteryId: string,
  pool: Pool,
  config: CycleNetConfig,
  diagnosticsSnapshot: CycleAnalysisSnapshot,
  onEpochProgress?: (epochMetric: CycleNetEpochMetric, totalEpochs: number) => void,
  shouldCancel?: () => boolean
): Promise<CycleNetTrainingResult> {
  const tStart = performance.now();
  const { sortedDraws, numbersByDraw } = getSortedPoolDraws(draws, pool, config.lookbackDraws);
  const T = numbersByDraw.length;
  const minNum = pool.minimum;
  const maxNum = pool.maximum;
  const D = Math.max(1, maxNum - minNum + 1);
  const K = Math.max(1, pool.numbers_drawn);
  const p0 = Math.min(0.95, Math.max(0.01, K / D));
  const baseLogit = logit(p0);

  const gapSeqLen = Math.max(4, Math.min(16, Math.round(config.gapSeqLen)));
  let H = Math.max(8, Math.min(24, Math.round(config.hiddenDim)));
  let M = Math.max(1, Math.min(4, Math.round(config.attentionHeads)));
  while (H % M !== 0 && M > 1) M--;
  const dk = H / M;
  const epochs = Math.max(6, Math.min(60, Math.round(config.epochs)));

  const { featureDim: F, sampleX, sampleY, nextDrawX } = buildCausalCycleTensors(
    numbersByDraw,
    minNum,
    D,
    K,
    gapSeqLen
  );

  // Strict chronological 80% Train / 20% Walk-Forward OOS Validation
  const totalSamples = sampleX.length;
  const valCount = Math.max(6, Math.min(Math.floor(totalSamples * 0.2), 180));
  const trainCount = Math.max(10, totalSamples - valCount);
  const maxTrainWindow = 280;
  const trainStart = Math.max(0, trainCount - maxTrainWindow);
  const effectiveTrainCount = trainCount - trainStart;

  const rng = createRng(1337 + D * 17 + H * 13 + epochs);
  const randNormal = (std: number) => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  // Parameter arrays
  const E = new Float64Array(D * H);
  const W1 = new Float64Array(H * F);
  const b1 = new Float64Array(H);
  const W2 = new Float64Array(H * H);
  const b2 = new Float64Array(H);
  const WQ = new Float64Array(H * H);
  const bQ = new Float64Array(H);
  const WK = new Float64Array(H * H);
  const bK = new Float64Array(H);
  const WV = new Float64Array(H * H);
  const bV = new Float64Array(H);
  const WO = new Float64Array(H * H);
  const bO = new Float64Array(H);
  const wOut = new Float64Array(H);
  const bOut = new Float64Array(1);

  const initArr = (arr: Float64Array, std: number) => {
    for (let i = 0; i < arr.length; i++) arr[i] = randNormal(std);
  };
  initArr(E, 0.06);
  initArr(W1, Math.sqrt(2 / (F + H)) * 0.6);
  initArr(W2, Math.sqrt(2 / (2 * H)) * 0.4);
  initArr(WQ, Math.sqrt(1 / H) * 0.45);
  initArr(WK, Math.sqrt(1 / H) * 0.45);
  initArr(WV, Math.sqrt(1 / H) * 0.35);
  initArr(WO, Math.sqrt(1 / H) * 0.25);
  initArr(wOut, Math.sqrt(1 / H) * 0.25);

  const params = [E, W1, b1, W2, b2, WQ, bQ, WK, bK, WV, bV, WO, bO, wOut, bOut];
  const grads = params.map((p) => new Float64Array(p.length));
  const adamM = params.map((p) => new Float64Array(p.length));
  const adamV = params.map((p) => new Float64Array(p.length));
  const paramCount = params.reduce((s, p) => s + p.length, 0);

  // Preallocated scratch buffers (zero allocation inside training loops)
  const uBuf = new Float64Array(D * H);
  const hEncBuf = new Float64Array(D * H);
  const qBuf = new Float64Array(D * H);
  const kBuf = new Float64Array(D * H);
  const vBuf = new Float64Array(D * H);
  const attnProbs = new Float64Array(M * D * D);
  const attnOut = new Float64Array(D * H);
  const zBuf = new Float64Array(D * H);
  const probsBuf = new Float64Array(D);

  const dzBuf = new Float64Array(D * H);
  const dAttnOut = new Float64Array(D * H);
  const dQ = new Float64Array(D * H);
  const dK = new Float64Array(D * H);
  const dV = new Float64Array(D * H);
  const dhEnc = new Float64Array(D * H);
  const duBuf = new Float64Array(D * H);
  const dAScratch = new Float64Array(D);
  const dSScratch = new Float64Array(D);
  const sRowScratch = new Float64Array(D);

  const [gE, gW1, gb1, gW2, gb2, gWQ, gbQ, gWK, gbK, gWV, gbV, gWO, gbO, gwOut, gbOut] = grads;

  const forwardDraw = (x: Float64Array) => {
    for (let b = 0; b < D; b++) {
      const xOff = b * F;
      const hOff = b * H;
      for (let h = 0; h < H; h++) {
        let s1 = b1[h] + E[hOff + h];
        const w1Off = h * F;
        for (let f = 0; f < F; f++) {
          s1 += W1[w1Off + f] * x[xOff + f];
        }
        uBuf[hOff + h] = Math.tanh(s1);
      }
      for (let h = 0; h < H; h++) {
        let s2 = b2[h];
        const w2Off = h * H;
        for (let k = 0; k < H; k++) {
          s2 += W2[w2Off + k] * uBuf[hOff + k];
        }
        hEncBuf[hOff + h] = uBuf[hOff + h] + Math.tanh(s2);
      }
      for (let h = 0; h < H; h++) {
        let sq = bQ[h];
        let sk = bK[h];
        let sv = bV[h];
        const wOff = h * H;
        for (let k = 0; k < H; k++) {
          const hk = hEncBuf[hOff + k];
          sq += WQ[wOff + k] * hk;
          sk += WK[wOff + k] * hk;
          sv += WV[wOff + k] * hk;
        }
        qBuf[hOff + h] = sq;
        kBuf[hOff + h] = sk;
        vBuf[hOff + h] = sv;
      }
    }

    const scale = 1 / Math.sqrt(dk);
    attnOut.fill(0);
    for (let m = 0; m < M; m++) {
      const h0 = m * dk;
      const mOff = m * D * D;
      for (let i = 0; i < D; i++) {
        const qiOff = i * H + h0;
        let maxLogit = -1e9;
        for (let j = 0; j < D; j++) {
          const kjOff = j * H + h0;
          let dot = 0;
          for (let r = 0; r < dk; r++) {
            dot += qBuf[qiOff + r] * kBuf[kjOff + r];
          }
          const val = dot * scale;
          sRowScratch[j] = val;
          if (val > maxLogit) maxLogit = val;
        }
        let expSum = 0;
        for (let j = 0; j < D; j++) {
          const e = Math.exp(sRowScratch[j] - maxLogit);
          sRowScratch[j] = e;
          expSum += e;
        }
        const invSum = 1 / Math.max(1e-12, expSum);
        const rowOff = mOff + i * D;
        const outOff = i * H + h0;
        for (let j = 0; j < D; j++) {
          const aij = sRowScratch[j] * invSum;
          attnProbs[rowOff + j] = aij;
          const vjOff = j * H + h0;
          for (let r = 0; r < dk; r++) {
            attnOut[outOff + r] += aij * vBuf[vjOff + r];
          }
        }
      }
    }

    for (let b = 0; b < D; b++) {
      const hOff = b * H;
      let zLogit = baseLogit + bOut[0];
      for (let h = 0; h < H; h++) {
        let so = bO[h];
        const woOff = h * H;
        for (let k = 0; k < H; k++) {
          so += WO[woOff + k] * attnOut[hOff + k];
        }
        const zh = hEncBuf[hOff + h] + so;
        zBuf[hOff + h] = zh;
        zLogit += wOut[h] * zh;
      }
      probsBuf[b] = sigmoid(zLogit);
    }
  };

  const backwardDraw = (x: Float64Array, y: Float64Array, invBatch: number) => {
    const invD = invBatch / D;
    for (let b = 0; b < D; b++) {
      const dLogit = (probsBuf[b] - y[b]) * invD;
      gbOut[0] += dLogit;
      const hOff = b * H;
      for (let h = 0; h < H; h++) {
        gwOut[h] += dLogit * zBuf[hOff + h];
        const dzh = dLogit * wOut[h];
        dzBuf[hOff + h] = dzh;
        dhEnc[hOff + h] = dzh;
        gbO[h] += dzh;
      }
    }

    for (let b = 0; b < D; b++) {
      const hOff = b * H;
      for (let k = 0; k < H; k++) {
        let dA = 0;
        for (let h = 0; h < H; h++) {
          const dzh = dzBuf[hOff + h];
          gWO[h * H + k] += dzh * attnOut[hOff + k];
          dA += WO[h * H + k] * dzh;
        }
        dAttnOut[hOff + k] = dA;
      }
    }

    dQ.fill(0);
    dK.fill(0);
    dV.fill(0);
    const scale = 1 / Math.sqrt(dk);
    for (let m = 0; m < M; m++) {
      const h0 = m * dk;
      const mOff = m * D * D;
      for (let i = 0; i < D; i++) {
        const rowOff = mOff + i * D;
        const outOff = i * H + h0;
        let dotAdA = 0;
        for (let j = 0; j < D; j++) {
          const aij = attnProbs[rowOff + j];
          const vjOff = j * H + h0;
          let sum = 0;
          for (let r = 0; r < dk; r++) {
            const dOutVal = dAttnOut[outOff + r];
            sum += dOutVal * vBuf[vjOff + r];
            dV[vjOff + r] += aij * dOutVal;
          }
          dAScratch[j] = sum;
          dotAdA += aij * sum;
        }
        for (let j = 0; j < D; j++) {
          dSScratch[j] = attnProbs[rowOff + j] * (dAScratch[j] - dotAdA);
        }
        const qiOff = i * H + h0;
        for (let j = 0; j < D; j++) {
          const ds = dSScratch[j] * scale;
          const kjOff = j * H + h0;
          for (let r = 0; r < dk; r++) {
            dQ[qiOff + r] += ds * kBuf[kjOff + r];
            dK[kjOff + r] += ds * qBuf[qiOff + r];
          }
        }
      }
    }

    for (let b = 0; b < D; b++) {
      const hOff = b * H;
      for (let h = 0; h < H; h++) {
        const dq = dQ[hOff + h];
        const dkVal = dK[hOff + h];
        const dv = dV[hOff + h];
        gbQ[h] += dq;
        gbK[h] += dkVal;
        gbV[h] += dv;
        const wOff = h * H;
        for (let k = 0; k < H; k++) {
          const hk = hEncBuf[hOff + k];
          gWQ[wOff + k] += dq * hk;
          gWK[wOff + k] += dkVal * hk;
          gWV[wOff + k] += dv * hk;
        }
      }
      for (let k = 0; k < H; k++) {
        let sum = 0;
        for (let h = 0; h < H; h++) {
          const idx = h * H + k;
          sum += WQ[idx] * dQ[hOff + h] + WK[idx] * dK[hOff + h] + WV[idx] * dV[hOff + h];
        }
        dhEnc[hOff + k] += sum;
      }
    }

    for (let b = 0; b < D; b++) {
      const hOff = b * H;
      const xOff = b * F;
      for (let h = 0; h < H; h++) {
        const t2 = hEncBuf[hOff + h] - uBuf[hOff + h];
        const dz2 = dhEnc[hOff + h] * (1 - t2 * t2);
        gb2[h] += dz2;
        const w2Off = h * H;
        for (let k = 0; k < H; k++) {
          gW2[w2Off + k] += dz2 * uBuf[hOff + k];
        }
        duBuf[hOff + h] = dz2;
      }
      for (let k = 0; k < H; k++) {
        let sum = dhEnc[hOff + k];
        for (let h = 0; h < H; h++) {
          sum += W2[h * H + k] * duBuf[hOff + h];
        }
        const uVal = uBuf[hOff + k];
        const dz1 = sum * (1 - uVal * uVal);
        gb1[k] += dz1;
        gE[hOff + k] += dz1;
        const w1Off = k * F;
        for (let f = 0; f < F; f++) {
          gW1[w1Off + f] += dz1 * x[xOff + f];
        }
      }
    }
  };

  let adamStep = 0;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const applyAdamW = (lr: number) => {
    adamStep++;
    const b1Corr = 1 - Math.pow(beta1, adamStep);
    const b2Corr = 1 - Math.pow(beta2, adamStep);

    let normSq = 0;
    for (let pIdx = 0; pIdx < grads.length; pIdx++) {
      const g = grads[pIdx];
      for (let i = 0; i < g.length; i++) normSq += g[i] * g[i];
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > 3.0 ? 3.0 / norm : 1.0;

    for (let pIdx = 0; pIdx < params.length; pIdx++) {
      const p = params[pIdx];
      const g = grads[pIdx];
      const m = adamM[pIdx];
      const v = adamV[pIdx];
      const isBias = p === b1 || p === b2 || p === bQ || p === bK || p === bV || p === bO || p === bOut;
      const wd = isBias ? 0 : config.l2Decay;

      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * clipScale;
        m[i] = beta1 * m[i] + (1 - beta1) * gi;
        v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
        const mHat = m[i] / b1Corr;
        const vHat = v[i] / b2Corr;
        p[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + wd * p[i]);
        g[i] = 0;
      }
    }
  };

  const evaluateSlice = (startIdx: number, endIdx: number) => {
    let lossSum = 0;
    let brierSum = 0;
    let topKHits = 0;
    let totalLabels = 0;
    const nDraws = Math.max(1, endIdx - startIdx);

    for (let idx = startIdx; idx < endIdx; idx++) {
      forwardDraw(sampleX[idx]);
      const y = sampleY[idx];
      const pairs: { idx: number; p: number }[] = [];
      for (let b = 0; b < D; b++) {
        const pb = probsBuf[b];
        const yb = y[b];
        lossSum += bceLoss(pb, yb);
        brierSum += (pb - yb) * (pb - yb);
        pairs.push({ idx: b, p: pb });
      }
      pairs.sort((a, b) => b.p - a.p);
      for (let r = 0; r < K && r < pairs.length; r++) {
        if (y[pairs[r].idx] === 1) topKHits++;
      }
      totalLabels += D;
    }

    return {
      logLoss: lossSum / Math.max(1, totalLabels),
      brier: brierSum / Math.max(1, totalLabels),
      topKAccuracy: topKHits / (nDraws * K),
    };
  };

  // Uniform baseline metrics on exact validation slice
  let uniformLossSum = 0;
  let uniformBrierSum = 0;
  let uniformTotal = 0;
  for (let idx = trainCount; idx < totalSamples; idx++) {
    const y = sampleY[idx];
    for (let b = 0; b < D; b++) {
      uniformLossSum += bceLoss(p0, y[b]);
      uniformBrierSum += (p0 - y[b]) * (p0 - y[b]);
      uniformTotal++;
    }
  }
  const uniformBaselineLogLoss = uniformTotal > 0 ? uniformLossSum / uniformTotal : bceLoss(p0, p0);
  const uniformBaselineBrier = uniformTotal > 0 ? uniformBrierSum / uniformTotal : p0 * (1 - p0);
  const uniformBaselineTopKAccuracy = p0;

  // Training indices shuffled deterministically per epoch in mini-batches
  const trainOrder = new Int32Array(effectiveTrainCount);
  for (let i = 0; i < effectiveTrainCount; i++) trainOrder[i] = trainStart + i;
  const batchSize = 12;
  const epochHistory: CycleNetEpochMetric[] = [];

  // Keep best validation weights + Early Stopping
  let bestValLoss = Number.POSITIVE_INFINITY;
  let bestEpoch = 0;
  let epochsWithoutImprovement = 0;
  let earlyStopped = false;
  const patience = config.earlyStoppingPatience > 0 ? config.earlyStoppingPatience : epochs + 1;
  const bestSnapshot = params.map((p) => new Float64Array(p));

  for (let epoch = 1; epoch <= epochs; epoch++) {
    if (shouldCancel?.()) break;

    // Fisher-Yates shuffle on trainOrder
    for (let i = effectiveTrainCount - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = trainOrder[i];
      trainOrder[i] = trainOrder[j];
      trainOrder[j] = tmp;
    }

    // Cosine LR decay
    const cosineFactor = 0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / Math.max(1, epochs)));
    const currentLr = config.learningRate * (0.15 + 0.85 * cosineFactor);

    let epochTrainLoss = 0;
    for (let start = 0; start < effectiveTrainCount; start += batchSize) {
      const end = Math.min(effectiveTrainCount, start + batchSize);
      const actualBatch = end - start;
      const invBatch = 1 / actualBatch;

      for (let bi = start; bi < end; bi++) {
        const sIdx = trainOrder[bi];
        forwardDraw(sampleX[sIdx]);
        const y = sampleY[sIdx];
        for (let b = 0; b < D; b++) {
          epochTrainLoss += bceLoss(probsBuf[b], y[b]);
        }
        backwardDraw(sampleX[sIdx], y, invBatch);
      }
      applyAdamW(currentLr);
    }

    const trainLogLoss = epochTrainLoss / Math.max(1, effectiveTrainCount * D);
    const valMetrics = evaluateSlice(trainCount, totalSamples);
    if (valMetrics.logLoss < bestValLoss - 1e-5) {
      bestValLoss = valMetrics.logLoss;
      bestEpoch = epoch;
      epochsWithoutImprovement = 0;
      for (let i = 0; i < params.length; i++) bestSnapshot[i].set(params[i]);
    } else {
      epochsWithoutImprovement++;
    }

    const metric: CycleNetEpochMetric = {
      epoch,
      trainLogLoss,
      valLogLoss: valMetrics.logLoss,
      valBrier: valMetrics.brier,
      uniformLogLoss: uniformBaselineLogLoss,
    };
    epochHistory.push(metric);
    onEpochProgress?.(metric, epochs);

    // Yield frame so React renders live convergence and cancel button stays responsive
    await new Promise((resolve) => setTimeout(resolve, 0));

    if (epoch >= 8 && epochsWithoutImprovement >= patience) {
      earlyStopped = true;
      break;
    }
  }

  // Restore best validation checkpoint
  for (let i = 0; i < params.length; i++) params[i].set(bestSnapshot[i]);
  const finalVal = evaluateSlice(trainCount, totalSamples);

  // Walk-Forward OOS Ticket Simulation across the unseen 20% validation draws
  const oosTicketBacktest = simulateOosTicketWalkForward(
    sortedDraws,
    sampleX,
    sampleY,
    trainCount,
    totalSamples,
    minNum,
    D,
    K,
    gapSeqLen,
    diagnosticsSnapshot,
    config,
    forwardDraw,
    probsBuf
  );

  // Forward pass on upcoming next draw to capture calibrated probabilities & Cross-Number Attention Matrix
  forwardDraw(nextDrawX);
  const rawProbsRecord: Record<number, number> = {};
  const rawLogits: number[] = [];
  for (let b = 0; b < D; b++) {
    rawProbsRecord[minNum + b] = probsBuf[b];
    rawLogits.push(logit(probsBuf[b]));
  }
  const normalizedProbs = normalizeBallProbabilities(rawProbsRecord, minNum, maxNum, K);

  // Average head attention matrix A[D x D] on the next-draw state
  const attentionMatrix: number[][] = Array.from({ length: D }, () => new Array<number>(D).fill(0));
  for (let m = 0; m < M; m++) {
    const mOff = m * D * D;
    for (let i = 0; i < D; i++) {
      const rowOff = mOff + i * D;
      for (let j = 0; j < D; j++) {
        attentionMatrix[i][j] += attnProbs[rowOff + j] / M;
      }
    }
  }

  // Build per-ball predictions combining Neural probability, Phase Readiness, Low-Noise Weight, Attention Boost
  const diagByNum = new Map(diagnosticsSnapshot.ballDiagnostics.map((d) => [d.number, d]));
  const totalProbSum = Object.values(normalizedProbs).reduce((a, b) => a + b, 0) || K;
  const ballPredictions: CycleNetBallPrediction[] = [];

  for (let i = 0; i < D; i++) {
    const num = minNum + i;
    const prob = normalizedProbs[num] ?? p0;
    const diag = diagByNum.get(num);
    const phase = diag?.phase ?? 1.0;
    // Smooth Gaussian readiness around cycle completion (phase ~ 1.0), plus slight bonus if overdue
    const phaseScore = Math.exp(-Math.pow((phase - 1.05) / 0.45, 2));
    const snr = diag?.spectralSnr ?? 1.0;
    const cvRatio = diag?.cvRatio ?? 1.0;
    const lowNoiseWeight = Math.max(0.2, Math.min(2.0, 0.55 * snr + 0.45 * (1.15 / Math.max(0.5, cvRatio))));

    // Attention boost: how strongly top other balls attend to ball i (excluding self)
    const partnerScores: { partner: number; weight: number }[] = [];
    let incomingAttn = 0;
    for (let j = 0; j < D; j++) {
      if (i === j) continue;
      const w = 0.5 * (attentionMatrix[i][j] + attentionMatrix[j][i]);
      incomingAttn += w * (normalizedProbs[minNum + j] ?? p0);
      partnerScores.push({ partner: minNum + j, weight: w });
    }
    partnerScores.sort((a, b) => b.weight - a.weight);
    const attentionBoost = incomingAttn / Math.max(1e-6, K * (1 / D));

    const stability = diag?.splitHalfStability ?? 0.5;
    const jointScore =
      Math.log(Math.max(1e-6, prob)) +
      0.32 * phaseScore +
      0.20 * (lowNoiseWeight - 1) +
      0.22 * (attentionBoost - 1) +
      0.18 * (stability - 0.5);

    ballPredictions.push({
      number: num,
      rawLogit: rawLogits[i],
      probability: prob,
      normalizedSharePct: (prob / totalProbSum) * 100,
      phaseScore,
      lowNoiseWeight,
      attentionBoost,
      jointScore,
      topAttentionPartners: partnerScores.slice(0, 5),
    });
  }

  // Optional comparison against existing 7-model ML ensemble (fast cached lookup if enough draws)
  let ensembleBenchmark: { name: string; logLoss: number; brierScore: number } | null = null;
  try {
    if (sortedDraws.length >= 60) {
      const validDraws = numbersByDraw.map((nums, idx) => ({ drawIndex: idx, nums }));
      const { signature, timeline } = getCachedTimeline(validDraws, minNum, maxNum, K);
      const ensTrainEnd = Math.max(20, validDraws.length - valCount);
      const trainedSuite = peekCachedTrainedMlSuite(signature, ensTrainEnd);
      if (trainedSuite) {
        let ensLoss = 0;
        let ensBrier = 0;
        let ensTotal = 0;
        for (let s = ensTrainEnd; s < validDraws.length; s++) {
          const targetSet = timeline.targetsByDraw.get(s);
          if (!targetSet) continue;
          const preds = trainedSuite.predictDrawFromTimeline(s, false);
          for (let num = minNum; num <= maxNum; num++) {
            let sumP = 0;
            for (const mId of META_MODEL_ORDER) sumP += preds[mId][num] ?? p0;
            const avgP = sumP / META_MODEL_ORDER.length;
            const y = targetSet.has(num) ? 1 : 0;
            ensLoss += bceLoss(avgP, y);
            ensBrier += (avgP - y) * (avgP - y);
            ensTotal++;
          }
        }
        if (ensTotal > 0) {
          ensembleBenchmark = {
            name: 'Ensamble Base (7 Modelos)',
            logLoss: ensLoss / ensTotal,
            brierScore: ensBrier / ensTotal,
          };
        }
      }
    }
  } catch {
    ensembleBenchmark = null;
  }

  const meanSum = diagnosticsSnapshot.sumDistribution.meanSum;
  const stdSum = diagnosticsSnapshot.sumDistribution.stdSum;

  const candidateCombos = selectCycleNetCombinations(
    ballPredictions,
    diagByNum,
    attentionMatrix,
    diagnosticsSnapshot.pairLiftMatrix,
    minNum,
    K,
    meanSum,
    stdSum,
    config.sumSigmaBand,
    config.maxConsecutives,
    config.applyStructuralFilters
  );

  const noiseFloorRatio = uniformBaselineLogLoss > 0 ? finalVal.logLoss / uniformBaselineLogLoss : 1;
  let globalNoiseVerdict: CycleRegime = diagnosticsSnapshot.synchrony.globalRegime;
  if (noiseFloorRatio <= 0.985 && finalVal.topKAccuracy > uniformBaselineTopKAccuracy * 1.05) {
    globalNoiseVerdict = 'signal';
  } else if (noiseFloorRatio <= 1.005 || diagnosticsSnapshot.synchrony.signalBallsCount > 0) {
    globalNoiseVerdict = 'mixed';
  } else {
    globalNoiseVerdict = 'noise';
  }

  return {
    lotteryId,
    poolId: pool.pool_id,
    poolKind: pool.kind,
    minimum: minNum,
    maximum: maxNum,
    numbersDrawn: K,
    drawsUsed: T,
    trainDraws: effectiveTrainCount,
    valDraws: valCount,
    paramCount,
    fitTimeMs: Math.round(performance.now() - tStart),
    bestEpoch: bestEpoch || epochHistory.length,
    earlyStopped,
    epochHistory,
    finalValLogLoss: finalVal.logLoss,
    finalValBrier: finalVal.brier,
    finalValTopKAccuracy: finalVal.topKAccuracy,
    uniformBaselineLogLoss,
    uniformBaselineBrier,
    uniformBaselineTopKAccuracy,
    ensembleBenchmark,
    globalNoiseVerdict,
    noiseFloorRatio,
    attentionMatrix,
    ballPredictions,
    candidateCombos,
    oosTicketBacktest,
  };
}

function simulateOosTicketWalkForward(
  sortedDraws: Draw[],
  sampleX: Float64Array[],
  sampleY: Float64Array[],
  trainCount: number,
  totalSamples: number,
  minNum: number,
  D: number,
  K: number,
  gapSeqLen: number,
  diagnosticsSnapshot: CycleAnalysisSnapshot,
  config: CycleNetConfig,
  forwardDraw: (x: Float64Array) => void,
  probsBuf: Float64Array
): CycleNetOosTicketBacktest {
  const drawsTested = Math.max(0, totalSamples - trainCount);
  const featDim = gapSeqLen + 11;
  const hitCountsByBin = new Array<number>(K + 1).fill(0);
  let totalTicketHits = 0;
  let totalTop10Hits = 0;
  let maxHitsInDraw = 0;
  let bestDrawDate: string | null = null;
  const topN = Math.min(D, 10);

  const diagByNum = new Map(diagnosticsSnapshot.ballDiagnostics.map((d) => [d.number, d]));
  const meanSum = diagnosticsSnapshot.sumDistribution.meanSum;
  const stdSum = diagnosticsSnapshot.sumDistribution.stdSum;
  const sumMin = Math.round(meanSum - config.sumSigmaBand * stdSum);
  const sumMax = Math.round(meanSum + config.sumSigmaBand * stdSum);

  const offsetDraw = sortedDraws.length - totalSamples;

  for (let idx = trainCount; idx < totalSamples; idx++) {
    forwardDraw(sampleX[idx]);
    const x = sampleX[idx];
    const y = sampleY[idx];

    const scored: { num: number; prob: number; score: number }[] = [];
    for (let b = 0; b < D; b++) {
      const p = probsBuf[b];
      const base = b * featDim;
      const sin1 = x[base + gapSeqLen + 1];
      const cos1 = x[base + gapSeqLen + 2];
      const phaseCloseness = 0.5 * (cos1 + 1); // cos(2*pi*phase) peaks at phase=0,1,2
      const snr = diagByNum.get(minNum + b)?.spectralSnr ?? 1.0;
      const s = Math.log(Math.max(1e-6, p)) + 0.25 * phaseCloseness + 0.1 * (snr - 1) + 0.05 * sin1;
      scored.push({ num: minNum + b, prob: p, score: s });
    }

    // Top-10 probability capture
    const byProb = scored.slice().sort((a, b) => b.prob - a.prob);
    for (let i = 0; i < topN; i++) {
      if (y[byProb[i].num - minNum] === 1) totalTop10Hits++;
    }

    // Select Ticket #1 respecting sum band + parity quickly
    scored.sort((a, b) => b.score - a.score);
    const chosen = scored.slice(0, K);
    if (config.applyStructuralFilters && K >= 3) {
      for (let step = 0; step < K * 2; step++) {
        const curSum = chosen.reduce((a, c) => a + c.num, 0);
        if (curSum >= sumMin && curSum <= sumMax) break;
        const needLower = curSum > sumMax;
        let bestOut = -1;
        let bestIn: { num: number; prob: number; score: number } | null = null;
        let bestGain = -Infinity;
        const chosenSet = new Set(chosen.map((c) => c.num));
        for (let oi = 0; oi < chosen.length; oi++) {
          for (const cand of scored.slice(0, Math.min(D, K + 12))) {
            if (chosenSet.has(cand.num)) continue;
            if (needLower && cand.num >= chosen[oi].num) continue;
            if (!needLower && cand.num <= chosen[oi].num) continue;
            const nextSum = curSum - chosen[oi].num + cand.num;
            if (Math.abs(nextSum - meanSum) >= Math.abs(curSum - meanSum)) continue;
            const g = cand.score - chosen[oi].score;
            if (g > bestGain) {
              bestGain = g;
              bestOut = oi;
              bestIn = cand;
            }
          }
        }
        if (bestOut >= 0 && bestIn) chosen[bestOut] = bestIn;
        else break;
      }
    }

    let hits = 0;
    for (const c of chosen) {
      if (y[c.num - minNum] === 1) hits++;
    }
    hitCountsByBin[hits]++;
    totalTicketHits += hits;
    if (hits > maxHitsInDraw) {
      maxHitsInDraw = hits;
      const dObj = sortedDraws[offsetDraw + idx];
      bestDrawDate = dObj?.draw_date || null;
    }
  }

  const totalCombos = Math.max(1, nChooseK(D, K));
  const hitDistribution = hitCountsByBin.map((count, h) => {
    const theoP = (nChooseK(K, h) * nChooseK(D - K, K - h)) / totalCombos;
    return {
      hits: h,
      count,
      pct: drawsTested > 0 ? (count / drawsTested) * 100 : 0,
      theoreticalPct: theoP * 100,
    };
  });

  const theoreticalAvgHits = (K * K) / Math.max(1, D);
  const theoreticalAtLeast1HitPct = (1 - (hitDistribution[0]?.theoreticalPct ?? 0) / 100) * 100;
  const theoreticalAtLeast2HitsPct = hitDistribution
    .filter((b) => b.hits >= 2)
    .reduce((acc, b) => acc + b.theoreticalPct, 0);

  const atLeast1Count = hitCountsByBin.slice(1).reduce((a, b) => a + b, 0);
  const atLeast2Count = hitCountsByBin.slice(2).reduce((a, b) => a + b, 0);

  return {
    drawsTested,
    avgHitsPerDraw: drawsTested > 0 ? totalTicketHits / drawsTested : 0,
    theoreticalAvgHits,
    atLeast1HitPct: drawsTested > 0 ? (atLeast1Count / drawsTested) * 100 : 0,
    theoreticalAtLeast1HitPct,
    atLeast2HitsPct: drawsTested > 0 ? (atLeast2Count / drawsTested) * 100 : 0,
    theoreticalAtLeast2HitsPct,
    top10CapturePct: drawsTested > 0 ? (totalTop10Hits / (drawsTested * K)) * 100 : 0,
    theoreticalTop10Pct: (topN / Math.max(1, D)) * 100,
    maxHitsInDraw,
    bestDrawDate,
    hitDistribution,
  };
}

export async function computeEnsembleBenchmarkOnDemand(
  draws: Draw[],
  pool: Pool,
  valDrawsCount: number,
  lookbackDraws: number = 0
): Promise<{ name: string; logLoss: number; brierScore: number } | null> {
  const { sortedDraws, numbersByDraw } = getSortedPoolDraws(draws, pool, lookbackDraws);
  if (sortedDraws.length < 60) return null;
  await new Promise((resolve) => setTimeout(resolve, 10));

  const minNum = pool.minimum;
  const maxNum = pool.maximum;
  const D = Math.max(1, maxNum - minNum + 1);
  const K = Math.max(1, pool.numbers_drawn);
  const p0 = Math.min(0.95, Math.max(0.01, K / D));

  const validDraws = numbersByDraw.map((nums, idx) => ({ drawIndex: idx, nums }));
  const { signature, timeline } = getCachedTimeline(validDraws, minNum, maxNum, K);
  const ensTrainEnd = Math.max(20, validDraws.length - valDrawsCount);
  const trainedSuite = getCachedTrainedMlSuite(signature, timeline, ensTrainEnd, minNum, maxNum, K);

  let ensLoss = 0;
  let ensBrier = 0;
  let ensTotal = 0;
  for (let s = ensTrainEnd; s < validDraws.length; s++) {
    const targetSet = timeline.targetsByDraw.get(s);
    if (!targetSet) continue;
    const preds = trainedSuite.predictDrawFromTimeline(s, false);
    for (let num = minNum; num <= maxNum; num++) {
      let sumP = 0;
      for (const mId of META_MODEL_ORDER) sumP += preds[mId][num] ?? p0;
      const avgP = sumP / META_MODEL_ORDER.length;
      const y = targetSet.has(num) ? 1 : 0;
      ensLoss += bceLoss(avgP, y);
      ensBrier += (avgP - y) * (avgP - y);
      ensTotal++;
    }
  }
  if (ensTotal === 0) return null;
  return {
    name: 'Ensamble Base (7 Modelos)',
    logLoss: ensLoss / ensTotal,
    brierScore: ensBrier / ensTotal,
  };
}

function maxConsecutiveRun(nums: number[]): number {
  if (nums.length === 0) return 0;
  let maxRun = 1;
  let run = 1;
  for (let i = 1; i < nums.length; i++) {
    if (nums[i] === nums[i - 1] + 1) {
      run++;
      if (run > maxRun) maxRun = run;
    } else {
      run = 1;
    }
  }
  return maxRun;
}

function countDecades(nums: number[]): number {
  const decs = new Set<number>();
  for (const n of nums) decs.add(Math.floor((n - 1) / 10));
  return decs.size;
}

export function selectCycleNetCombinations(
  ballPredictions: CycleNetBallPrediction[],
  diagByNum: Map<number, BallCycleDiagnostic>,
  attentionMatrix: number[][],
  pairLiftMatrix: number[][],
  minNum: number,
  K: number,
  meanSum: number,
  stdSum: number,
  sumSigmaBand: number = 1.5,
  maxConsecutives: number = 2,
  applyStructuralFilters: boolean = true
): CycleNetCandidateCombo[] {
  const clampedSigma = Math.max(0.75, Math.min(3.0, sumSigmaBand));
  const sumRangeMin = Math.round(meanSum - clampedSigma * stdSum);
  const sumRangeMax = Math.round(meanSum + clampedSigma * stdSum);
  const domainSize = ballPredictions.length;

  const sorted = ballPredictions.slice().sort((a, b) => b.jointScore - a.jointScore);
  // Build balanced pool: Top-12 overall + up to 5 top candidates from underrepresented low/mid/high zones
  const topMap = new Map<number, CycleNetBallPrediction>();
  for (const item of sorted.slice(0, Math.min(sorted.length, Math.max(K + 6, 13)))) {
    topMap.set(item.number, item);
  }
  if (sorted.length > 16) {
    const midPoint = minNum + domainSize / 2;
    for (const item of sorted) {
      if (topMap.size >= 17) break;
      if (item.number < midPoint && !topMap.has(item.number)) topMap.set(item.number, item);
    }
  }
  const topPool = Array.from(topMap.values());

  const combos: CycleNetCandidateCombo[] = [];
  const chosen = new Array<CycleNetBallPrediction>(K);
  let visited = 0;

  const explore = (startIdx: number, depth: number) => {
    if (visited >= 7500 || combos.length >= 1500) return;
    if (depth === K) {
      visited++;
      const nums = chosen.map((c) => c.number).sort((a, b) => a - b);
      const sum = nums.reduce((a, b) => a + b, 0);
      const sumZ = (sum - meanSum) / Math.max(1, stdSum);
      const inSumRange = sum >= sumRangeMin && sum <= sumRangeMax;
      const evenCount = nums.filter((n) => n % 2 === 0).length;
      const oddCount = K - evenCount;
      const consecRun = maxConsecutiveRun(nums);
      const decadesCovered = countDecades(nums);

      if (applyStructuralFilters && K >= 3) {
        if (!inSumRange) return;
        if (evenCount === 0 || oddCount === 0) return;
        if (maxConsecutives > 0 && consecRun > maxConsecutives) return;
        if (domainSize >= 30 && K >= 5 && decadesCovered < 3) return;
      }

      let jointSum = 0;
      let probSum = 0;
      let phaseSum = 0;
      let snrSum = 0;
      let attnPairSum = 0;
      let liftPairSum = 0;
      let pairCount = 0;

      for (let i = 0; i < K; i++) {
        const ci = chosen[i];
        jointSum += ci.jointScore;
        probSum += ci.probability;
        const diag = diagByNum.get(ci.number);
        phaseSum += diag?.phase ?? 1.0;
        snrSum += diag?.spectralSnr ?? 1.0;
        const idxI = ci.number - minNum;
        for (let j = i + 1; j < K; j++) {
          const idxJ = chosen[j].number - minNum;
          if (idxI >= 0 && idxJ >= 0 && idxI < attentionMatrix.length && idxJ < attentionMatrix.length) {
            attnPairSum += 0.5 * (attentionMatrix[idxI][idxJ] + attentionMatrix[idxJ][idxI]);
            liftPairSum += pairLiftMatrix[idxI]?.[idxJ] ?? 1.0;
            pairCount++;
          }
        }
      }

      const meanAttn = pairCount > 0 ? attnPairSum / pairCount : 0;
      const meanLift = pairCount > 0 ? liftPairSum / pairCount : 1.0;
      const comboScore =
        jointSum / K +
        meanAttn * 2.4 +
        (meanLift - 1) * 0.35 +
        (decadesCovered >= 4 ? 0.04 : 0) -
        Math.abs(sumZ) * 0.08;

      const matureBalls = nums.filter((n) => {
        const ph = diagByNum.get(n)?.phase ?? 0;
        return ph >= 0.8 && ph <= 1.35;
      }).length;
      const lowNoiseBalls = nums.filter((n) => (diagByNum.get(n)?.regime ?? 'noise') !== 'noise').length;

      const reasons: string[] = [
        `${matureBalls}/${K} en fase · ${lowNoiseBalls}/${K} con señal/mixto · ${decadesCovered} decenas (máx ${consecRun} consec.)`,
        `Lift pares ${meanLift.toFixed(2)}x · Atención ${(meanAttn * 100).toFixed(2)}% · SNR ${(snrSum / K).toFixed(2)}x`,
        `Suma ${sum} (rango ${sumRangeMin}–${sumRangeMax}, Z=${sumZ >= 0 ? '+' : ''}${sumZ.toFixed(2)})`,
      ];

      combos.push({
        rank: 0,
        numbers: nums,
        jointScore: comboScore,
        meanProb: probSum / K,
        meanPhase: phaseSum / K,
        meanSnr: snrSum / K,
        meanAttentionSynergy: meanAttn,
        meanPairLift: meanLift,
        maxConsecRun: consecRun,
        decadesCovered,
        sum,
        sumZScore: sumZ,
        inSumRange,
        sumRangeMin,
        sumRangeMax,
        parity: `${evenCount}P / ${oddCount}I`,
        reasons,
      });
      return;
    }

    for (let i = startIdx; i <= topPool.length - (K - depth); i++) {
      chosen[depth] = topPool[i];
      explore(i + 1, depth + 1);
    }
  };

  explore(0, 0);

  // If filters were too strict, repair deterministically using remaining sorted balls
  if (combos.length === 0 && sorted.length >= K) {
    const picked = sorted.slice(0, K);
    const chosenSet = new Set(picked.map((p) => p.number));
    for (let step = 0; step < K * 3; step++) {
      const curSum = picked.reduce((a, b) => a + b.number, 0);
      if (curSum >= sumRangeMin && curSum <= sumRangeMax) break;
      const needLower = curSum > sumRangeMax;
      let bestOutIdx = -1;
      let bestInCand: CycleNetBallPrediction | null = null;
      let bestDeltaScore = -Infinity;

      for (let outIdx = 0; outIdx < picked.length; outIdx++) {
        const outBall = picked[outIdx];
        for (const cand of sorted) {
          if (chosenSet.has(cand.number)) continue;
          if (needLower && cand.number >= outBall.number) continue;
          if (!needLower && cand.number <= outBall.number) continue;
          const nextSum = curSum - outBall.number + cand.number;
          const distBefore = Math.abs(curSum - meanSum);
          const distAfter = Math.abs(nextSum - meanSum);
          if (distAfter >= distBefore) continue;
          const score = cand.jointScore - outBall.jointScore - (distAfter / Math.max(1, stdSum)) * 0.25;
          if (score > bestDeltaScore) {
            bestDeltaScore = score;
            bestOutIdx = outIdx;
            bestInCand = cand;
          }
        }
      }
      if (bestOutIdx >= 0 && bestInCand) {
        chosenSet.delete(picked[bestOutIdx].number);
        picked[bestOutIdx] = bestInCand;
        chosenSet.add(bestInCand.number);
      } else {
        break;
      }
    }

    const fallbackNums = picked.map((c) => c.number).sort((a, b) => a - b);
    const sum = fallbackNums.reduce((a, b) => a + b, 0);
    const sumZ = (sum - meanSum) / Math.max(1, stdSum);
    const evenCount = fallbackNums.filter((n) => n % 2 === 0).length;
    const inRange = sum >= sumRangeMin && sum <= sumRangeMax;
    combos.push({
      rank: 1,
      numbers: fallbackNums,
      jointScore: picked.reduce((a, b) => a + b.jointScore, 0) / K,
      meanProb: picked.reduce((a, b) => a + b.probability, 0) / K,
      meanPhase: picked.reduce((a, b) => a + (diagByNum.get(b.number)?.phase ?? 1), 0) / K,
      meanSnr: picked.reduce((a, b) => a + (diagByNum.get(b.number)?.spectralSnr ?? 1), 0) / K,
      meanAttentionSynergy: 0,
      meanPairLift: 1.0,
      maxConsecRun: maxConsecutiveRun(fallbackNums),
      decadesCovered: countDecades(fallbackNums),
      sum,
      sumZScore: sumZ,
      inSumRange: inRange,
      sumRangeMin,
      sumRangeMax,
      parity: `${evenCount}P / ${K - evenCount}I`,
      reasons: [
        `Suma ${sum} (rango ${sumRangeMin}–${sumRangeMax}, Z=${sumZ >= 0 ? '+' : ''}${sumZ.toFixed(2)}) · Ajuste neural dentro de banda`,
      ],
    });
  }

  combos.sort((a, b) => b.jointScore - a.jointScore);
  const selected: CycleNetCandidateCombo[] = [];
  for (const c of combos) {
    if (selected.length === 0) {
      selected.push({ ...c, rank: 1 });
    } else if (selected.length < 5) {
      const tooSimilar = selected.some((s) => {
        const overlap = c.numbers.filter((n) => s.numbers.includes(n)).length;
        return overlap >= K && K > 1;
      });
      if (!tooSimilar) {
        selected.push({ ...c, rank: selected.length + 1 });
      }
    }
    if (selected.length >= 5) break;
  }

  return selected;
}
