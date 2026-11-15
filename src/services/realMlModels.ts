import type { IndividualModelId } from '../types/lottery';

export interface CausalSample {
  drawIdx: number;
  ball: number;
  features: Float64Array; // length = FEATURE_DIM (10)
  label: number; // 0 or 1
}

export interface SequenceStepSample {
  drawIdx: number;
  ball: number;
  seq: Float64Array[]; // length = SEQ_LEN, each length = FEATURE_DIM
  label: number; // 0 or 1
}

export interface RealMlTrainingDiagnostics {
  algorithm: string;
  trainSamples: number;
  iterationsOrTrees: number;
  paramCount: number;
  trainLogLoss: number;
  fitTimeMs: number;
}

export interface NextDrawFeatureSnapshot {
  featuresByBall: Map<number, Float64Array>;
  seqByBall: Map<number, Float64Array[]>;
  markovO1: Record<number, number>;
  markovO2: Record<number, number>;
  dirichletState: { cumCounts: Record<number, number>; lags: Record<number, number>; stepCount: number };
}

export interface TrainedRealMlEnsemble {
  predictDrawFromTimeline: (stepIdx: number, isNextDraw?: boolean) => Record<IndividualModelId, Record<number, number>>;
  predictFromSnapshot: (snap: NextDrawFeatureSnapshot) => Record<IndividualModelId, Record<number, number>>;
  diagnostics: Record<IndividualModelId, RealMlTrainingDiagnostics>;
}

export const FEATURE_DIM = 18;
export const SEQ_LEN = 5;

export function sigmoid(z: number): number {
  if (z > 20) return 1 - 2e-9;
  if (z < -20) return 2e-9;
  return 1 / (1 + Math.exp(-z));
}

export function logit(p: number): number {
  const c = Math.min(0.999, Math.max(0.001, p));
  return Math.log(c / (1 - c));
}

function bceLoss(prob: number, y: number): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, prob));
  return -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
}

// Acklam inverse standard normal CDF approximation (error < 1.15e-9)
function invNormCdf(p: number): number {
  const c = Math.min(0.9999, Math.max(0.0001, p));
  const a1 = -3.969683028665376e1;
  const a2 = 2.209460984245205e2;
  const a3 = -2.759285104469687e2;
  const a4 = 1.383577518672690e2;
  const a5 = -3.066479806614716e1;
  const a6 = 2.506628277459239e0;
  const b1 = -5.447609879822406e1;
  const b2 = 1.615858368580409e2;
  const b3 = -1.556989798598866e2;
  const b4 = 6.680131188771972e1;
  const b5 = -1.328068155288572e1;
  const c1 = -7.784894002430293e-3;
  const c2 = -3.223964580411365e-1;
  const c3 = -2.400758277161838e0;
  const c4 = -2.549732539343734e0;
  const c5 = 4.374664141464968e0;
  const c6 = 2.938163982698783e0;
  const d1 = 7.784695709041462e-3;
  const d2 = 3.224671290700398e-1;
  const d3 = 2.445134137142996e0;
  const d4 = 3.754408661907416e0;
  const pLow = 0.02425;
  const pHigh = 1 - pLow;

  if (c < pLow) {
    const q = Math.sqrt(-2 * Math.log(c));
    return (
      (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
      ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
    );
  }
  if (c <= pHigh) {
    const q = c - 0.5;
    const r = q * q;
    return (
      ((((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q) /
      (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - c));
  return -(
    (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
  );
}

// Deterministic seeded PRNG (Mulberry32) so ML initialization is reproducible across reloads
function createSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let pivot = i;
    let maxAbs = Math.abs(M[i][i]);
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(M[r][i]) > maxAbs) {
        maxAbs = Math.abs(M[r][i]);
        pivot = r;
      }
    }
    if (maxAbs < 1e-12) {
      M[i][i] += 1e-4;
    }
    if (pivot !== i) {
      const tmp = M[i];
      M[i] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[i][i] || 1e-6;
    for (let j = i; j <= n; j++) M[i][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const factor = M[r][i];
      for (let j = i; j <= n; j++) M[r][j] -= factor * M[i][j];
    }
  }
  return M.map((row) => row[n]);
}

function invertMatrix(A: number[][]): number[][] {
  const n = A.length;
  const aug = A.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let i = 0; i < n; i++) {
    let pivot = i;
    let maxVal = Math.abs(aug[i][i]);
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(aug[r][i]) > maxVal) {
        maxVal = Math.abs(aug[r][i]);
        pivot = r;
      }
    }
    if (maxVal < 1e-10) aug[i][i] += 1e-4;
    if (pivot !== i) {
      const tmp = aug[i];
      aug[i] = aug[pivot];
      aug[pivot] = tmp;
    }
    const diag = aug[i][i] || 1e-6;
    for (let j = 0; j < 2 * n; j++) aug[i][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const factor = aug[r][i];
      for (let j = 0; j < 2 * n; j++) aug[r][j] -= factor * aug[i][j];
    }
  }
  return aug.map((row) => row.slice(n));
}

export function normalizeBallProbabilities(
  raw: Record<number, number>,
  minimum: number,
  maximum: number,
  numbersDrawn: number
): Record<number, number> {
  const domainSize = Math.max(1, maximum - minimum + 1);
  const p0 = Math.min(0.99, Math.max(0.001, numbersDrawn / domainSize));
  const rawLogits = new Float64Array(domainSize);
  let idx = 0;
  for (let num = minimum; num <= maximum; num++) {
    const p = Math.min(0.995, Math.max(0.0005, raw[num] ?? p0));
    rawLogits[idx++] = Math.log(p / (1 - p));
  }

  // Exact logit-shift solver (bisection on shift delta so sum sigmoid(logit_i + delta) === numbersDrawn)
  let lo = -6.0;
  let hi = 6.0;
  for (let iter = 0; iter < 18; iter++) {
    const mid = 0.5 * (lo + hi);
    let sumP = 0;
    for (let i = 0; i < domainSize; i++) {
      sumP += sigmoid(rawLogits[i] + mid);
    }
    if (sumP < numbersDrawn) lo = mid;
    else hi = mid;
  }
  const delta = 0.5 * (lo + hi);

  const out: Record<number, number> = {};
  idx = 0;
  for (let num = minimum; num <= maximum; num++) {
    const p = Math.min(0.98, Math.max(0.001, sigmoid(rawLogits[idx++] + delta)));
    out[num] = parseFloat(p.toFixed(5));
  }
  return out;
}

function computeDrawLogitShift(
  rawLogits: Float64Array,
  start: number,
  end: number,
  targetSum: number
): number {
  let lo = -6.0;
  let hi = 6.0;
  for (let iter = 0; iter < 14; iter++) {
    const mid = 0.5 * (lo + hi);
    let sumP = 0;
    for (let i = start; i < end; i++) {
      sumP += sigmoid(rawLogits[i] + mid);
    }
    if (sumP < targetSum) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function fitCausalLogitShrinkage(
  rawLogits: Float64Array,
  yVal: Uint8Array,
  baseLogit: number
): number {
  const nVal = rawLogits.length;
  if (nVal < 20) return 0.75;

  // Mild base calibration [0.45 .. 1.0]: avoids collapsing signals toward uniform before meta-stacking while bounding neural/tree variance
  let bestGamma = 0.55;
  let bestLL = Infinity;
  for (const gamma of [0.45, 0.65, 0.85, 1.0]) {
    let ll = 0;
    for (let i = 0; i < nVal; i++) {
      const p = sigmoid(baseLogit + gamma * (rawLogits[i] - baseLogit));
      ll += bceLoss(p, yVal[i]);
    }
    ll /= nVal;
    if (ll < bestLL - 5e-6) {
      bestLL = ll;
      bestGamma = gamma;
    }
  }
  return bestGamma;
}

// ============================================================================
// 1. REAL CAUSAL FEATURE EXTRACTION FOR ALL HISTORICAL DRAWS
// ============================================================================
export interface CausalFeatureTimeline {
  samplesByDraw: Map<number, Map<number, Float64Array>>;
  seqByDraw: Map<number, Map<number, Float64Array[]>>;
  targetsByDraw: Map<number, Set<number>>;
  markovO1ByDraw: Map<number, Record<number, number>>;
  markovO2ByDraw: Map<number, Record<number, number>>;
  dirichletStateByDraw: Map<
    number,
    { cumCounts: Record<number, number>; lags: Record<number, number>; stepCount: number }
  >;
  nextFeatures: Map<number, Float64Array>;
  nextSeq: Map<number, Float64Array[]>;
  nextMarkovO1: Record<number, number>;
  nextMarkovO2: Record<number, number>;
  nextDirichletState: { cumCounts: Record<number, number>; lags: Record<number, number>; stepCount: number };
}

export function buildCausalFeatureTimeline(
  validDraws: { drawIndex: number; nums: number[] }[],
  minimum: number,
  maximum: number,
  numbersDrawn: number
): CausalFeatureTimeline {
  const domainSize = Math.max(1, maximum - minimum + 1);
  const p0 = numbersDrawn / domainSize;
  const meanReturn = domainSize / Math.max(1, numbersDrawn);
  const midPoint = (minimum + maximum) / 2;
  const halfSpan = Math.max(1, (maximum - minimum) / 2);

  const period1 = Math.max(4, Math.floor(meanReturn));
  const period2 = Math.max(6, Math.round(meanReturn * 1.618));
  const kFreq1 = (2 * Math.PI) / period1;
  const kFreq2 = (2 * Math.PI) / period2;

  const cumCounts: Record<number, number> = {};
  const emaDensity: Record<number, number> = {};
  const emaFast: Record<number, number> = {};
  const emaSlow: Record<number, number> = {};
  const lastSeenIdx: Record<number, number> = {};
  const gapSum: Record<number, number> = {};
  const gapSqSum: Record<number, number> = {};
  const gapCount: Record<number, number> = {};
  const dftReal1: Record<number, number> = {};
  const dftImag1: Record<number, number> = {};
  const dftReal2: Record<number, number> = {};
  const dftImag2: Record<number, number> = {};
  // Flat typed matrices for Markov1, Markov2 & Co-occurrence (10x faster than Object.entries)
  const matSize = domainSize * domainSize;
  const markov1Mat = new Float64Array(matSize);
  const markov2Mat = new Float64Array(matSize);
  const cooccurMat = new Float64Array(matSize);

  // Causal empirical return-hazard table by lag bucket (0..15)
  const MAX_LAG_BUCKET = 15;
  const lagBucketTrials = new Float64Array(MAX_LAG_BUCKET + 1);
  const lagBucketHits = new Float64Array(MAX_LAG_BUCKET + 1);

  const recent5Window: number[][] = [];
  const recent10Window: number[][] = [];
  const recent30Window: number[][] = [];
  const recent10Counts: Record<number, number> = {};
  const recent30Counts: Record<number, number> = {};

  const numDecades = Math.max(1, Math.floor(maximum / 10) + 1);
  const decadeSize = new Float64Array(numDecades);
  const recent5DecadeCounts = new Float64Array(numDecades);
  const endingSize = new Float64Array(10);
  const recent10EndingCounts = new Float64Array(10);

  for (let b = minimum; b <= maximum; b++) {
    cumCounts[b] = 0;
    emaDensity[b] = p0;
    emaFast[b] = p0;
    emaSlow[b] = p0;
    lastSeenIdx[b] = -1;
    gapSum[b] = 0;
    gapSqSum[b] = 0;
    gapCount[b] = 0;
    dftReal1[b] = 0;
    dftImag1[b] = 0;
    dftReal2[b] = 0;
    dftImag2[b] = 0;
    recent10Counts[b] = 0;
    recent30Counts[b] = 0;
    decadeSize[Math.floor(b / 10)] += 1;
    endingSize[Math.abs(b) % 10] += 1;
  }

  const samplesByDraw = new Map<number, Map<number, Float64Array>>();
  const seqByDraw = new Map<number, Map<number, Float64Array[]>>();
  const targetsByDraw = new Map<number, Set<number>>();
  const markovO1ByDraw = new Map<number, Record<number, number>>();
  const markovO2ByDraw = new Map<number, Record<number, number>>();
  const dirichletStateByDraw = new Map<
    number,
    { cumCounts: Record<number, number>; lags: Record<number, number>; stepCount: number }
  >();

  const ballSeqBuffer = new Map<number, Float64Array[]>();
  for (let b = minimum; b <= maximum; b++) {
    ballSeqBuffer.set(b, []);
  }

  const m1Vec = new Float64Array(domainSize);
  const m2Vec = new Float64Array(domainSize);
  const coocVec = new Float64Array(domainSize);
  const pmiVec = new Float64Array(domainSize);

  const computeStepMaps = (t: number) => {
    const prev1 = t > 0 ? validDraws[t - 1].nums : [];
    const prev2 = t > 1 ? validDraws[t - 2].nums : [];
    const prev1Set = new Set(prev1);

    m1Vec.fill(0);
    m2Vec.fill(0);
    coocVec.fill(0);
    pmiVec.fill(0);

    const p1Len = Math.max(1, prev1.length);
    const stepDenPmi = Math.max(2, t);
    for (const p of prev1) {
      const pIdx = p - minimum;
      if (pIdx < 0 || pIdx >= domainSize) continue;
      const baseOff = pIdx * domainSize;
      const cP = cumCounts[p] + 1;
      for (let bIdx = 0; bIdx < domainSize; bIdx++) {
        m1Vec[bIdx] += markov1Mat[baseOff + bIdx];
        const cv = cooccurMat[baseOff + bIdx];
        if (cv > 0) {
          coocVec[bIdx] += cv;
          const b = minimum + bIdx;
          const cB = (cumCounts[b] || 0) + 1;
          const pJoint = (cv + 0.5) / stepDenPmi;
          const pIndep = ((cP / stepDenPmi) * (cB / stepDenPmi)) + 1e-6;
          pmiVec[bIdx] += Math.log(pJoint / pIndep);
        }
      }
    }
    for (const p of prev2) {
      const pIdx = p - minimum;
      if (pIdx < 0 || pIdx >= domainSize) continue;
      const baseOff = pIdx * domainSize;
      for (let bIdx = 0; bIdx < domainSize; bIdx++) {
        m2Vec[bIdx] += markov2Mat[baseOff + bIdx];
      }
    }

    const m1Row: Record<number, number> = {};
    const m2Row: Record<number, number> = {};
    const coocRow: Record<number, number> = {};
    const pmiRow: Record<number, number> = {};
    for (let bIdx = 0; bIdx < domainSize; bIdx++) {
      const b = minimum + bIdx;
      m1Row[b] = m1Vec[bIdx];
      m2Row[b] = m2Vec[bIdx];
      coocRow[b] = coocVec[bIdx];
      pmiRow[b] = pmiVec[bIdx];
    }

    const r5Den = Math.max(1, recent5Window.length);
    const r10Den = Math.max(1, recent10Window.length);
    const r30Den = Math.max(1, recent30Window.length);
    const stepDen = Math.max(1, t);
    const m1Den = Math.max(1, prev1.length * Math.max(1, t - 1));
    const m2Den = Math.max(1, prev2.length * Math.max(1, t - 2));

    const prev1Mean = prev1.length > 0 ? prev1.reduce((a, b) => a + b, 0) / prev1.length : midPoint;
    const prevSumDev = (prev1Mean - midPoint) / halfSpan;
    const prevEvensRatio =
      prev1.length > 0 ? prev1.filter((n) => n % 2 === 0).length / prev1.length - 0.5 : 0;

    const cos1 = Math.cos(kFreq1 * t);
    const sin1 = Math.sin(kFreq1 * t);
    const cos2 = Math.cos(kFreq2 * t);

    const featMap = new Map<number, Float64Array>();
    const lagSnap: Record<number, number> = {};
    const cumSnap: Record<number, number> = {};

    for (let b = minimum; b <= maximum; b++) {
      const lag = lastSeenIdx[b] === -1 ? t : t - 1 - lastSeenIdx[b];
      lagSnap[b] = lag;
      cumSnap[b] = cumCounts[b];

      const freqAll = cumCounts[b] / stepDen;
      const freq10 = recent10Counts[b] / r10Den;
      const freq30 = recent30Counts[b] / r30Den;
      const lagNorm = Math.min(4, Math.max(-1.5, (lag - meanReturn) / Math.max(1, meanReturn)));

      const m1Prob = (m1Row[b] + 1) / (m1Den + domainSize / Math.max(1, numbersDrawn));
      const m2Prob = (m2Row[b] + 1) / (m2Den + domainSize / Math.max(1, numbersDrawn));
      const coocSignal = coocRow[b] / Math.max(1, prev1.length * stepDen);

      let adjCount = 0;
      for (const pn of prev1) {
        if (Math.abs(pn - b) <= 2) adjCount += 1;
      }
      const neighborAdj = prev1Set.has(b) ? -0.35 : adjCount / p1Len;

      const dftProj =
        ((dftReal1[b] * cos1 - dftImag1[b] * sin1) + 0.5 * dftReal2[b] * cos2) /
        Math.max(1, stepDen);

      const lagBucket = Math.min(MAX_LAG_BUCKET, Math.max(0, Math.floor(lag / Math.max(1, meanReturn / 5))));
      const empHazard = (lagBucketHits[lagBucket] + 12 * p0) / (lagBucketTrials[lagBucket] + 12) - p0;
      const pmiSignal = Math.max(-1.5, Math.min(1.5, pmiRow[b] / p1Len));

      const decIdx = Math.floor(b / 10);
      const decCap = Math.max(1, decadeSize[decIdx]);
      const decadeDeficit = p0 - recent5DecadeCounts[decIdx] / (r5Den * decCap);

      const endIdx = Math.abs(b) % 10;
      const endCap = Math.max(1, endingSize[endIdx]);
      const endingDeficit = p0 - recent10EndingCounts[endIdx] / (r10Den * endCap);

      const posNorm = (b - midPoint) / halfSpan;
      const sumRevertInteract = -prevSumDev * posNorm;
      const parityInteract = -prevEvensRatio * (b % 2 === 0 ? 1 : -1);

      const gCnt = gapCount[b];
      const gMean = gCnt >= 2 ? gapSum[b] / gCnt : meanReturn;
      const gVar = gCnt >= 3 ? Math.max(1, gapSqSum[b] / gCnt - gMean * gMean) : meanReturn * meanReturn;
      const gapZ = Math.max(-3, Math.min(3, (lag - gMean) / Math.sqrt(gVar)));

      const emaMomentum = emaFast[b] - emaSlow[b];

      const vec = new Float64Array(FEATURE_DIM);
      vec[0] = freqAll - p0;
      vec[1] = freq10 - p0;
      vec[2] = freq30 - p0;
      vec[3] = emaDensity[b] - p0;
      vec[4] = lagNorm;
      vec[5] = m1Prob - p0;
      vec[6] = m2Prob - p0;
      vec[7] = neighborAdj + coocSignal;
      vec[8] = dftProj;
      vec[9] = posNorm;
      vec[10] = empHazard;
      vec[11] = pmiSignal;
      vec[12] = decadeDeficit;
      vec[13] = endingDeficit;
      vec[14] = sumRevertInteract;
      vec[15] = parityInteract;
      vec[16] = gapZ;
      vec[17] = emaMomentum;

      featMap.set(b, vec);
      const buf = ballSeqBuffer.get(b)!;
      buf.push(vec);
      if (buf.length > SEQ_LEN) buf.shift();
    }

    const seqMap = new Map<number, Float64Array[]>();
    for (let b = minimum; b <= maximum; b++) {
      const buf = ballSeqBuffer.get(b)!;
      const padded: Float64Array[] = [];
      for (let s = 0; s < SEQ_LEN; s++) {
        const idx = s - (SEQ_LEN - buf.length);
        padded.push(idx >= 0 ? buf[idx] : buf[0]);
      }
      seqMap.set(b, padded);
    }

    return { featMap, seqMap, m1Row, m2Row, cumSnap, lagSnap };
  };

  for (let t = 0; t < validDraws.length; t++) {
    const snap = computeStepMaps(t);
    samplesByDraw.set(t, snap.featMap);
    seqByDraw.set(t, snap.seqMap);
    targetsByDraw.set(t, new Set(validDraws[t].nums));
    markovO1ByDraw.set(t, snap.m1Row);
    markovO2ByDraw.set(t, snap.m2Row);
    dirichletStateByDraw.set(t, {
      cumCounts: snap.cumSnap,
      lags: snap.lagSnap,
      stepCount: t,
    });

    // Update running state with draw t AFTER extracting causal features for draw t
    const nums = validDraws[t].nums;
    const numSet = new Set(nums);
    const cos1 = Math.cos(kFreq1 * t);
    const sin1 = Math.sin(kFreq1 * t);
    const cos2 = Math.cos(kFreq2 * t);
    const sin2 = Math.sin(kFreq2 * t);

    for (let b = minimum; b <= maximum; b++) {
      const hit = numSet.has(b) ? 1 : 0;
      const lag = lastSeenIdx[b] === -1 ? t : t - 1 - lastSeenIdx[b];
      const lagBucket = Math.min(MAX_LAG_BUCKET, Math.max(0, Math.floor(lag / Math.max(1, meanReturn / 5))));
      lagBucketTrials[lagBucket] += 1;
      lagBucketHits[lagBucket] += hit;

      if (hit === 1 && lastSeenIdx[b] >= 0) {
        const observedGap = t - 1 - lastSeenIdx[b];
        gapSum[b] += observedGap;
        gapSqSum[b] += observedGap * observedGap;
        gapCount[b] += 1;
      }

      emaDensity[b] = 0.94 * emaDensity[b] + 0.06 * hit;
      emaFast[b] = 0.78 * emaFast[b] + 0.22 * hit;
      emaSlow[b] = 0.96 * emaSlow[b] + 0.04 * hit;
    }

    recent5Window.push(nums);
    recent10Window.push(nums);
    recent30Window.push(nums);
    for (const b of nums) {
      cumCounts[b] += 1;
      recent10Counts[b] += 1;
      recent30Counts[b] += 1;
      recent5DecadeCounts[Math.floor(b / 10)] += 1;
      recent10EndingCounts[Math.abs(b) % 10] += 1;
      lastSeenIdx[b] = t;
      dftReal1[b] += cos1;
      dftImag1[b] -= sin1;
      dftReal2[b] += cos2;
      dftImag2[b] -= sin2;
    }
    if (recent5Window.length > 5) {
      const dropped5 = recent5Window.shift()!;
      for (const b of dropped5) recent5DecadeCounts[Math.floor(b / 10)] = Math.max(0, recent5DecadeCounts[Math.floor(b / 10)] - 1);
    }
    if (recent10Window.length > 10) {
      const dropped = recent10Window.shift()!;
      for (const b of dropped) {
        recent10Counts[b] = Math.max(0, recent10Counts[b] - 1);
        recent10EndingCounts[Math.abs(b) % 10] = Math.max(0, recent10EndingCounts[Math.abs(b) % 10] - 1);
      }
    }
    if (recent30Window.length > 30) {
      const dropped = recent30Window.shift()!;
      for (const b of dropped) recent30Counts[b] = Math.max(0, recent30Counts[b] - 1);
    }

    // Co-occurrence within draw t
    for (let i = 0; i < nums.length; i++) {
      const pIdx = nums[i] - minimum;
      if (pIdx < 0 || pIdx >= domainSize) continue;
      const baseOff = pIdx * domainSize;
      for (let j = 0; j < nums.length; j++) {
        if (i === j) continue;
        const cIdx = nums[j] - minimum;
        if (cIdx >= 0 && cIdx < domainSize) cooccurMat[baseOff + cIdx] += 1;
      }
    }

    // Markov order-1 and order-2 transitions into draw t
    if (t >= 1) {
      for (const prev of validDraws[t - 1].nums) {
        const pIdx = prev - minimum;
        if (pIdx < 0 || pIdx >= domainSize) continue;
        const baseOff = pIdx * domainSize;
        for (const curr of nums) {
          const cIdx = curr - minimum;
          if (cIdx >= 0 && cIdx < domainSize) markov1Mat[baseOff + cIdx] += 1;
        }
      }
    }
    if (t >= 2) {
      for (const prev2 of validDraws[t - 2].nums) {
        const pIdx = prev2 - minimum;
        if (pIdx < 0 || pIdx >= domainSize) continue;
        const baseOff = pIdx * domainSize;
        for (const curr of nums) {
          const cIdx = curr - minimum;
          if (cIdx >= 0 && cIdx < domainSize) markov2Mat[baseOff + cIdx] += 1;
        }
      }
    }
  }

  // Next unseen draw t = validDraws.length
  const nextSnap = computeStepMaps(validDraws.length);

  return {
    samplesByDraw,
    seqByDraw,
    targetsByDraw,
    markovO1ByDraw,
    markovO2ByDraw,
    dirichletStateByDraw,
    nextFeatures: nextSnap.featMap,
    nextSeq: nextSnap.seqMap,
    nextMarkovO1: nextSnap.m1Row,
    nextMarkovO2: nextSnap.m2Row,
    nextDirichletState: {
      cumCounts: nextSnap.cumSnap,
      lags: nextSnap.lagSnap,
      stepCount: validDraws.length,
    },
  };
}

// ============================================================================
// 2. FEATURE STANDARDIZER (FIT ONLY ON TRAINING SLICE - ZERO DATA LEAKAGE)
// ============================================================================
interface FeatureScaler {
  means: Float64Array;
  stds: Float64Array;
  transform: (vec: Float64Array) => Float64Array;
}

function fitFeatureScaler(samples: CausalSample[]): FeatureScaler {
  const n = Math.max(1, samples.length);
  const means = new Float64Array(FEATURE_DIM);
  const stds = new Float64Array(FEATURE_DIM);

  for (const s of samples) {
    for (let f = 0; f < FEATURE_DIM; f++) means[f] += s.features[f];
  }
  for (let f = 0; f < FEATURE_DIM; f++) means[f] /= n;

  for (const s of samples) {
    for (let f = 0; f < FEATURE_DIM; f++) {
      const d = s.features[f] - means[f];
      stds[f] += d * d;
    }
  }
  for (let f = 0; f < FEATURE_DIM; f++) {
    stds[f] = Math.max(1e-4, Math.sqrt(stds[f] / n));
  }

  return {
    means,
    stds,
    transform: (vec: Float64Array) => {
      const out = new Float64Array(FEATURE_DIM);
      for (let f = 0; f < FEATURE_DIM; f++) {
        out[f] = Math.max(-5, Math.min(5, (vec[f] - means[f]) / stds[f]));
      }
      return out;
    },
  };
}

// ============================================================================
// MODEL A: CATBOOST-STYLE OBLIVIOUS SYMMETRIC GBDT (LISTWISE NEWTON G/H + ES)
// ============================================================================
interface ObliviousTree {
  depth: number;
  splitFeatures: number[];
  splitThresholds: number[];
  leafWeights: Float64Array; // length = 2^depth (centered per draw)
}

function buildDrawGroups(
  drawIds: Int32Array,
  y: Uint8Array,
  startRow: number,
  endRow: number
): { starts: Int32Array; ends: Int32Array; kVals: Float64Array; count: number } {
  const starts: number[] = [];
  const ends: number[] = [];
  const kVals: number[] = [];
  let i = startRow;
  while (i < endRow) {
    const dId = drawIds[i];
    const gStart = i;
    let kSum = 0;
    while (i < endRow && drawIds[i] === dId) {
      kSum += y[i];
      i++;
    }
    if (i > gStart && kSum > 0) {
      starts.push(gStart - startRow);
      ends.push(i - startRow);
      kVals.push(kSum);
    }
  }
  return {
    starts: Int32Array.from(starts),
    ends: Int32Array.from(ends),
    kVals: Float64Array.from(kVals),
    count: starts.length,
  };
}

function trainRealXgboost(
  X: Float64Array[],
  y: Uint8Array,
  drawIds: Int32Array,
  p0: number
): {
  predictProb: (x: Float64Array) => number;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const n = X.length;
  const maxTrees = 12;
  const lr = 0.06;
  const numBins = 12;
  const depth = 2; // 4 symmetric oblivious leaves per tree
  const baseLogit = logit(p0);

  if (n < 30) {
    return {
      predictProb: () => p0,
      diag: {
        algorithm: 'Oblivious CatBoost-XGB (Listwise Softmax G/H)',
        trainSamples: n,
        iterationsOrTrees: 0,
        paramCount: 1,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  // Align window start strictly at a draw boundary (up to ~180 draws = 9,000 rows for responsive fit)
  let startRow = Math.max(0, n - 9000);
  if (startRow > 0) {
    const boundaryId = drawIds[startRow];
    while (startRow < n && drawIds[startRow] === boundaryId) startRow++;
  }
  const Xsub = startRow > 0 ? X.slice(startRow) : X;
  const ySub = startRow > 0 ? y.subarray(startRow) : y;
  const dSub = startRow > 0 ? drawIds.subarray(startRow) : drawIds;
  const nSub = Xsub.length;

  const groups = buildDrawGroups(dSub, ySub, 0, nSub);
  if (groups.count < 4) {
    return {
      predictProb: () => p0,
      diag: {
        algorithm: 'Oblivious CatBoost-XGB (Listwise Softmax G/H)',
        trainSamples: nSub,
        iterationsOrTrees: 0,
        paramCount: 1,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  // Split strictly on draw boundaries (75% train draws, 25% causal validation draws)
  const splitDraw = Math.max(2, Math.floor(groups.count * 0.75));
  const splitIdx = splitDraw < groups.count ? groups.starts[splitDraw] : nSub;
  const nTrain = splitIdx;
  const nVal = nSub - splitIdx;

  // Scale regularization & split-gain threshold proportionally to sample size to prevent null-noise overfitting
  const lambda = Math.max(45.0, nTrain * 0.015);
  const gamma = 1.65;

  const thresholds: number[][] = Array.from({ length: FEATURE_DIM }, () => []);
  const colTmp = new Float64Array(nTrain);
  for (let f = 0; f < FEATURE_DIM; f++) {
    for (let i = 0; i < nTrain; i++) colTmp[i] = Xsub[i][f];
    colTmp.sort();
    const tList: number[] = [];
    for (let b = 1; b < numBins; b++) {
      const val = colTmp[Math.floor((b / numBins) * (nTrain - 1))];
      if (tList.length === 0 || val > tList[tList.length - 1] + 1e-6) {
        tList.push(val);
      }
    }
    thresholds[f] = tList;
  }

  const binned: Uint8Array[] = Array.from({ length: FEATURE_DIM }, () => new Uint8Array(nTrain));
  for (let f = 0; f < FEATURE_DIM; f++) {
    const tList = thresholds[f];
    const rowBin = binned[f];
    for (let i = 0; i < nTrain; i++) {
      const v = Xsub[i][f];
      let bIdx = 0;
      while (bIdx < tList.length && v > tList[bIdx]) bIdx++;
      rowBin[i] = bIdx;
    }
  }

  // Listwise softmax scores (shift-invariant per draw)
  const scoresTrain = new Float64Array(nTrain);
  const scoresVal = new Float64Array(nVal);
  const grads = new Float64Array(nTrain);
  const hess = new Float64Array(nTrain);
  const leafAssign = new Int32Array(nTrain);
  const trees: ObliviousTree[] = [];

  const evalObliviousTree = (tree: ObliviousTree, x: Float64Array): number => {
    let idx = 0;
    for (let d = 0; d < tree.depth; d++) {
      idx = (idx << 1) | (x[tree.splitFeatures[d]] > tree.splitThresholds[d] ? 1 : 0);
    }
    return tree.leafWeights[idx];
  };

  // Evaluate listwise softmax NLL on validation draws
  const evalValListwiseLoss = (scVal: Float64Array): number => {
    let nllSum = 0;
    let totalK = 0;
    for (let g = splitDraw; g < groups.count; g++) {
      const gStart = groups.starts[g] - splitIdx;
      const gEnd = groups.ends[g] - splitIdx;
      const kd = groups.kVals[g];
      let maxS = -Infinity;
      for (let i = gStart; i < gEnd; i++) {
        if (scVal[i] > maxS) maxS = scVal[i];
      }
      let sumExp = 0;
      for (let i = gStart; i < gEnd; i++) sumExp += Math.exp(scVal[i] - maxS);
      const logZ = maxS + Math.log(Math.max(1e-12, sumExp));
      for (let i = gStart; i < gEnd; i++) {
        if (ySub[splitIdx + i] === 1) {
          nllSum += logZ - scVal[i];
        }
      }
      totalK += kd;
    }
    return nllSum / Math.max(1, totalK);
  };

  let bestValLoss = nVal > 0 ? evalValListwiseLoss(scoresVal) : Infinity;
  let bestTreeCount = 0;
  let bestValScores = new Float64Array(nVal);

  for (let m = 0; m < maxTrees; m++) {
    for (let g = 0; g < splitDraw; g++) {
      const gStart = groups.starts[g];
      const gEnd = groups.ends[g];
      const kd = groups.kVals[g];
      let maxS = -Infinity;
      for (let i = gStart; i < gEnd; i++) {
        if (scoresTrain[i] > maxS) maxS = scoresTrain[i];
      }
      let sumExp = 0;
      for (let i = gStart; i < gEnd; i++) {
        const e = Math.exp(scoresTrain[i] - maxS);
        grads[i] = e;
        sumExp += e;
      }
      const invSum = 1 / Math.max(1e-12, sumExp);
      for (let i = gStart; i < gEnd; i++) {
        const q = grads[i] * invSum;
        grads[i] = kd * q - ySub[i];
        hess[i] = Math.max(1e-4, kd * q * (1 - q));
      }
    }

    leafAssign.fill(0);
    const splitFeatures: number[] = [];
    const splitThresholds: number[] = [];
    let numLeaves = 1;

    for (let d = 0; d < depth; d++) {
      let bestGain = 0;
      let bestFeat = -1;
      let bestBin = -1;

      const leafG = new Float64Array(numLeaves);
      const leafH = new Float64Array(numLeaves);
      for (let i = 0; i < nTrain; i++) {
        const lid = leafAssign[i];
        leafG[lid] += grads[i];
        leafH[lid] += hess[i];
      }
      let parentTotal = 0;
      for (let lid = 0; lid < numLeaves; lid++) {
        parentTotal += (leafG[lid] * leafG[lid]) / (leafH[lid] + lambda);
      }

      for (let f = 0; f < FEATURE_DIM; f++) {
        const tList = thresholds[f];
        const bCount = tList.length + 1;
        if (bCount <= 1) continue;

        const binG = new Float64Array(numLeaves * bCount);
        const binH = new Float64Array(numLeaves * bCount);
        const rowBin = binned[f];
        for (let i = 0; i < nTrain; i++) {
          const offset = leafAssign[i] * bCount + rowBin[i];
          binG[offset] += grads[i];
          binH[offset] += hess[i];
        }

        const GL = new Float64Array(numLeaves);
        const HL = new Float64Array(numLeaves);
        for (let b = 0; b < bCount - 1; b++) {
          let splitScore = 0;
          let validSplit = true;
          for (let lid = 0; lid < numLeaves; lid++) {
            const offset = lid * bCount + b;
            GL[lid] += binG[offset];
            HL[lid] += binH[offset];
            const GR = leafG[lid] - GL[lid];
            const HR = leafH[lid] - HL[lid];
            if (HL[lid] < 0.25 || HR < 0.25) {
              validSplit = false;
            }
            splitScore += (GL[lid] * GL[lid]) / (HL[lid] + lambda) + (GR * GR) / (HR + lambda);
          }
          if (!validSplit) continue;
          const gain = 0.5 * (splitScore - parentTotal) - gamma;
          if (gain > bestGain) {
            bestGain = gain;
            bestFeat = f;
            bestBin = b;
          }
        }
      }

      if (bestFeat === -1) break;
      splitFeatures.push(bestFeat);
      splitThresholds.push(thresholds[bestFeat][bestBin]);
      const rowBin = binned[bestFeat];
      for (let i = 0; i < nTrain; i++) {
        leafAssign[i] = (leafAssign[i] << 1) | (rowBin[i] > bestBin ? 1 : 0);
      }
      numLeaves <<= 1;
    }

    if (splitFeatures.length === 0) break;

    const leafG = new Float64Array(numLeaves);
    const leafH = new Float64Array(numLeaves);
    for (let i = 0; i < nTrain; i++) {
      const lid = leafAssign[i];
      leafG[lid] += grads[i];
      leafH[lid] += hess[i];
    }

    const leafWeights = new Float64Array(numLeaves);
    let meanW = 0;
    for (let lid = 0; lid < numLeaves; lid++) {
      leafWeights[lid] = Math.max(-0.4, Math.min(0.4, -leafG[lid] / (leafH[lid] + lambda)));
      meanW += leafWeights[lid];
    }
    meanW /= numLeaves;
    for (let lid = 0; lid < numLeaves; lid++) {
      leafWeights[lid] -= meanW;
    }

    const tree: ObliviousTree = {
      depth: splitFeatures.length,
      splitFeatures,
      splitThresholds,
      leafWeights,
    };
    trees.push(tree);

    for (let i = 0; i < nTrain; i++) {
      scoresTrain[i] += lr * leafWeights[leafAssign[i]];
    }
    if (nVal > 0) {
      for (let i = 0; i < nVal; i++) {
        scoresVal[i] += lr * evalObliviousTree(tree, Xsub[splitIdx + i]);
      }
      const vLoss = evalValListwiseLoss(scoresVal);
      if (vLoss < bestValLoss - 1e-5) {
        bestValLoss = vLoss;
        bestTreeCount = trees.length;
        bestValScores = Float64Array.from(scoresVal);
      }
    } else {
      bestTreeCount = trees.length;
    }
  }

  // If validation didn't confirm additional trees, retain only 1 weak tree at light amplitude (prevents pure-noise overfit)
  const finalTrees = bestTreeCount > 0 ? trees.slice(0, bestTreeCount) : trees.slice(0, Math.min(trees.length, 1));
  if (bestTreeCount === 0 && finalTrees.length > 0 && nVal > 0) {
    for (let i = 0; i < nVal; i++) {
      bestValScores[i] = lr * evalObliviousTree(finalTrees[0], Xsub[splitIdx + i]);
    }
  }

  const valRawLogits = new Float64Array(nVal);
  for (let i = 0; i < nVal; i++) valRawLogits[i] = baseLogit + bestValScores[i];
  for (let g = splitDraw; g < groups.count; g++) {
    const gStart = groups.starts[g] - splitIdx;
    const gEnd = groups.ends[g] - splitIdx;
    const shift = computeDrawLogitShift(valRawLogits, gStart, gEnd, groups.kVals[g]);
    for (let i = gStart; i < gEnd; i++) valRawLogits[i] += shift;
  }
  const shrinkGamma =
    bestTreeCount === 0
      ? 0.45
      : nVal > 0 && finalTrees.length > 0
        ? fitCausalLogitShrinkage(valRawLogits, ySub.subarray(splitIdx), baseLogit)
        : 0.85;

  let trainLL = 0;
  for (let i = 0; i < nSub; i++) {
    let sc = baseLogit;
    for (let m = 0; m < finalTrees.length; m++) sc += shrinkGamma * lr * evalObliviousTree(finalTrees[m], Xsub[i]);
    trainLL += bceLoss(sigmoid(sc), ySub[i]);
  }

  return {
    predictProb: (x: Float64Array) => {
      if (finalTrees.length === 0) return p0;
      let score = baseLogit;
      for (let m = 0; m < finalTrees.length; m++) score += shrinkGamma * lr * evalObliviousTree(finalTrees[m], x);
      return sigmoid(score);
    },
    diag: {
      algorithm: 'Oblivious CatBoost-XGB (Listwise Softmax G/H)',
      trainSamples: nSub,
      iterationsOrTrees: finalTrees.length,
      paramCount: Math.max(1, finalTrees.length * 6),
      trainLogLoss: parseFloat((trainLL / Math.max(1, nSub)).toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// MODEL B: REAL SELF-ATTENTION TRANSFORMER ENCODER (ADAM + ANALYTICAL BACKPROP)
// ============================================================================
function trainRealTransformer(
  rawSeqList: SequenceStepSample[],
  scaler: FeatureScaler,
  y: Uint8Array,
  p0: number
): {
  predictProb: (seq: Float64Array[]) => number;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const n = rawSeqList.length;
  const dModel = 4;
  const rng = createSeededRng(202601);
  const randn = (scale = 0.16) => (rng() - 0.5) * scale;

  const paramList: Float64Array[] = [];
  const makeMat = (size: number, initVal = NaN, scale = 0.16) => {
    const arr = new Float64Array(size);
    for (let i = 0; i < size; i++) arr[i] = Number.isNaN(initVal) ? randn(scale) : initVal;
    paramList.push(arr);
    return arr;
  };

  const W_in = makeMat(FEATURE_DIM * dModel, NaN, 0.36);
  const posEnc = makeMat(SEQ_LEN * dModel, NaN, 0.2);
  const W_q = makeMat(dModel * dModel, NaN, 0.45);
  const W_k = makeMat(dModel * dModel, NaN, 0.45);
  const W_v = makeMat(dModel * dModel, NaN, 0.45);
  const W_ff = makeMat(dModel * dModel, NaN, 0.45);
  const b_ff = makeMat(dModel, 0);
  const w_out = makeMat(dModel, NaN, 0.24);
  const baseLogit = logit(p0);
  const b_out = makeMat(1, baseLogit);

  const totalParams = paramList.reduce((acc, p) => acc + p.length, 0);
  if (n < 32) {
    return {
      predictProb: () => p0,
      diag: {
        algorithm: 'Transformer Self-Attention (Adam BCE)',
        trainSamples: n,
        iterationsOrTrees: 0,
        paramCount: totalParams,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  // Chronological split on complete draw boundaries: first 80% train pool, final ~20% (up to 950 rows) causal val
  const splitPtRaw = Math.max(24, Math.floor(n * 0.8));
  let splitPt = splitPtRaw;
  const valBoundary = rawSeqList[Math.min(n - 1, Math.max(splitPtRaw, n - 950))].drawIdx;
  let valStart = Math.max(splitPtRaw, n - 950);
  while (valStart < n && rawSeqList[valStart].drawIdx === valBoundary) valStart++;
  if (valStart >= n) valStart = splitPtRaw;
  splitPt = Math.min(splitPt, valStart);

  const valIndices: number[] = [];
  for (let i = valStart; i < n; i++) valIndices.push(i);

  // Use complete chronological draws up to ~950 rows before valStart so class prior K/D is exact
  const trRawStart = Math.max(0, splitPt - 950);
  let trStart = trRawStart;
  if (trStart > 0) {
    const trBound = rawSeqList[trStart].drawIdx;
    while (trStart < splitPt && rawSeqList[trStart].drawIdx === trBound) trStart++;
    if (trStart >= splitPt) trStart = trRawStart;
  }
  const trainIdx: number[] = [];
  for (let i = trStart; i < splitPt; i++) trainIdx.push(i);

  // Scale ONLY sampled train & val sequences instead of all 16,000 rows
  const scaledCache = new Map<number, Float64Array[]>();
  const getScaledSeq = (idx: number) => {
    let hit = scaledCache.get(idx);
    if (!hit) {
      hit = rawSeqList[idx].seq.map((stepVec) => scaler.transform(stepVec));
      scaledCache.set(idx, hit);
    }
    return hit;
  };
  for (let i = 0; i < trainIdx.length; i++) getScaledSeq(trainIdx[i]);
  for (let i = 0; i < valIndices.length; i++) getScaledSeq(valIndices[i]);

  const mList = paramList.map((p) => new Float64Array(p.length));
  const vList = paramList.map((p) => new Float64Array(p.length));
  const gradList = paramList.map((p) => new Float64Array(p.length));
  const lr = 0.006;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const l2 = 0.036;
  const invSqrtD = 1 / Math.sqrt(dModel);

  // Reusable forward/backward scratch buffers (zero GC allocation per sample)
  const cH = Array.from({ length: SEQ_LEN }, () => new Float64Array(dModel));
  const cK = Array.from({ length: SEQ_LEN }, () => new Float64Array(dModel));
  const cV = Array.from({ length: SEQ_LEN }, () => new Float64Array(dModel));
  const cQ = new Float64Array(dModel);
  const cScores = new Float64Array(SEQ_LEN);
  const cAttn = new Float64Array(SEQ_LEN);
  const cCtx = new Float64Array(dModel);
  const cResid = new Float64Array(dModel);
  const cFfAct = new Float64Array(dModel);

  const dFfAct = new Float64Array(dModel);
  const dResid = new Float64Array(dModel);
  const dH = Array.from({ length: SEQ_LEN }, () => new Float64Array(dModel));
  const dAttn = new Float64Array(SEQ_LEN);
  const dV = Array.from({ length: SEQ_LEN }, () => new Float64Array(dModel));
  const dQ = new Float64Array(dModel);
  const dK = Array.from({ length: SEQ_LEN }, () => new Float64Array(dModel));

  const forwardFast = (seq: Float64Array[]): { prob: number; z: number } => {
    for (let s = 0; s < SEQ_LEN; s++) {
      const xs = seq[s];
      const hs = cH[s];
      const ks = cK[s];
      const vs = cV[s];
      const pOff = s * dModel;
      for (let j = 0; j < dModel; j++) {
        let sum = posEnc[pOff + j];
        for (let f = 0; f < FEATURE_DIM; f++) sum += xs[f] * W_in[f * dModel + j];
        hs[j] = Math.tanh(sum);
      }
      for (let j = 0; j < dModel; j++) {
        let sk = 0;
        let sv = 0;
        for (let i = 0; i < dModel; i++) {
          sk += hs[i] * W_k[i * dModel + j];
          sv += hs[i] * W_v[i * dModel + j];
        }
        ks[j] = sk;
        vs[j] = sv;
      }
    }

    const hLast = cH[SEQ_LEN - 1];
    for (let j = 0; j < dModel; j++) {
      let sq = 0;
      for (let i = 0; i < dModel; i++) sq += hLast[i] * W_q[i * dModel + j];
      cQ[j] = sq;
    }

    let maxS = -Infinity;
    for (let s = 0; s < SEQ_LEN; s++) {
      let dot = 0;
      const ks = cK[s];
      for (let j = 0; j < dModel; j++) dot += cQ[j] * ks[j];
      cScores[s] = dot * invSqrtD;
      if (cScores[s] > maxS) maxS = cScores[s];
    }
    let attnSum = 0;
    for (let s = 0; s < SEQ_LEN; s++) {
      cAttn[s] = Math.exp(cScores[s] - maxS);
      attnSum += cAttn[s];
    }
    const invASum = 1 / (attnSum || 1);
    for (let s = 0; s < SEQ_LEN; s++) cAttn[s] *= invASum;

    cCtx.fill(0);
    for (let s = 0; s < SEQ_LEN; s++) {
      const a = cAttn[s];
      const vs = cV[s];
      for (let j = 0; j < dModel; j++) cCtx[j] += a * vs[j];
    }

    for (let j = 0; j < dModel; j++) cResid[j] = hLast[j] + cCtx[j];

    for (let j = 0; j < dModel; j++) {
      let sum = b_ff[j];
      for (let i = 0; i < dModel; i++) sum += cResid[i] * W_ff[i * dModel + j];
      cFfAct[j] = Math.tanh(sum);
    }

    let z = b_out[0];
    for (let j = 0; j < dModel; j++) z += cFfAct[j] * w_out[j];
    return { prob: sigmoid(z), z };
  };

  const batchSize = Math.min(180, trainIdx.length);
  const epochs = 6;

  let bestParams = paramList.map((p) => Float64Array.from(p));
  let bestValLL = Infinity;
  let bestValLogits = new Float64Array(valIndices.length);
  bestValLogits.fill(baseLogit);
  {
    let initLL = 0;
    for (let vi = 0; vi < valIndices.length; vi++) initLL += bceLoss(p0, y[valIndices[vi]]);
    bestValLL = initLL / Math.max(1, valIndices.length);
  }
  let bestEpoch = 0;

  let adamStep = 0;
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = trainIdx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = trainIdx[i];
      trainIdx[i] = trainIdx[j];
      trainIdx[j] = tmp;
    }

    for (let start = 0; start < trainIdx.length; start += batchSize) {
      const end = Math.min(trainIdx.length, start + batchSize);
      const count = end - start;
      for (const g of gradList) g.fill(0);

      for (let bi = start; bi < end; bi++) {
        const idx = trainIdx[bi];
        const seq = scaledCache.get(idx)!;
        const { prob } = forwardFast(seq);
        const dz = prob - y[idx];

        gradList[8][0] += dz;
        for (let j = 0; j < dModel; j++) {
          gradList[7][j] += dz * cFfAct[j];
          dFfAct[j] = dz * w_out[j];
        }

        dResid.fill(0);
        for (let j = 0; j < dModel; j++) {
          const dPre = dFfAct[j] * (1 - cFfAct[j] * cFfAct[j]);
          gradList[6][j] += dPre;
          for (let i = 0; i < dModel; i++) {
            gradList[5][i * dModel + j] += cResid[i] * dPre;
            dResid[i] += dPre * W_ff[i * dModel + j];
          }
        }

        for (let s = 0; s < SEQ_LEN; s++) dH[s].fill(0);
        for (let j = 0; j < dModel; j++) dH[SEQ_LEN - 1][j] += dResid[j];

        for (let s = 0; s < SEQ_LEN; s++) {
          let dot = 0;
          const vs = cV[s];
          const dVs = dV[s];
          const a = cAttn[s];
          for (let j = 0; j < dModel; j++) {
            dot += dResid[j] * vs[j];
            dVs[j] = dResid[j] * a;
          }
          dAttn[s] = dot;
        }
        let sumAttnD = 0;
        for (let s = 0; s < SEQ_LEN; s++) sumAttnD += cAttn[s] * dAttn[s];

        dQ.fill(0);
        for (let s = 0; s < SEQ_LEN; s++) {
          const dScore = cAttn[s] * (dAttn[s] - sumAttnD) * invSqrtD;
          const ks = cK[s];
          const dKs = dK[s];
          for (let j = 0; j < dModel; j++) {
            dQ[j] += dScore * ks[j];
            dKs[j] = dScore * cQ[j];
          }
        }

        const hLast = cH[SEQ_LEN - 1];
        const dHLast = dH[SEQ_LEN - 1];
        for (let j = 0; j < dModel; j++) {
          for (let i = 0; i < dModel; i++) {
            gradList[2][i * dModel + j] += hLast[i] * dQ[j];
            dHLast[i] += dQ[j] * W_q[i * dModel + j];
          }
        }

        for (let s = 0; s < SEQ_LEN; s++) {
          const hs = cH[s];
          const dHs = dH[s];
          const dKs = dK[s];
          const dVs = dV[s];
          for (let j = 0; j < dModel; j++) {
            for (let i = 0; i < dModel; i++) {
              gradList[3][i * dModel + j] += hs[i] * dKs[j];
              gradList[4][i * dModel + j] += hs[i] * dVs[j];
              dHs[i] += dKs[j] * W_k[i * dModel + j] + dVs[j] * W_v[i * dModel + j];
            }
          }
          const xs = seq[s];
          const pOff = s * dModel;
          for (let j = 0; j < dModel; j++) {
            const dPreH = dHs[j] * (1 - hs[j] * hs[j]);
            gradList[1][pOff + j] += dPreH;
            for (let f = 0; f < FEATURE_DIM; f++) {
              gradList[0][f * dModel + j] += xs[f] * dPreH;
            }
          }
        }
      }

      adamStep++;
      const bc1 = 1 - Math.pow(beta1, adamStep);
      const bc2 = 1 - Math.pow(beta2, adamStep);
      for (let pIdx = 0; pIdx < paramList.length; pIdx++) {
        const w = paramList[pIdx];
        const g = gradList[pIdx];
        const m = mList[pIdx];
        const v = vList[pIdx];
        for (let i = 0; i < w.length; i++) {
          const penalty = pIdx === 8 ? 0.2 * (w[i] - baseLogit) : l2 * w[i];
          const gi = Math.max(-2, Math.min(2, g[i] / count + penalty));
          m[i] = beta1 * m[i] + (1 - beta1) * gi;
          v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
          w[i] -= (lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + eps);
        }
      }
    }

    if (valIndices.length >= 20) {
      const tmpLogits = new Float64Array(valIndices.length);
      for (let vi = 0; vi < valIndices.length; vi++) {
        tmpLogits[vi] = forwardFast(scaledCache.get(valIndices[vi])!).z;
      }
      // Per-draw exact logit-shift alignment on contiguous validation draws
      let gStart = 0;
      let vLL = 0;
      while (gStart < valIndices.length) {
        const dId = rawSeqList[valIndices[gStart]].drawIdx;
        let gEnd = gStart;
        let kSum = 0;
        while (gEnd < valIndices.length && rawSeqList[valIndices[gEnd]].drawIdx === dId) {
          kSum += y[valIndices[gEnd]];
          gEnd++;
        }
        const shift = kSum > 0 ? computeDrawLogitShift(tmpLogits, gStart, gEnd, kSum) : 0;
        for (let vi = gStart; vi < gEnd; vi++) {
          tmpLogits[vi] += shift;
          vLL += bceLoss(sigmoid(tmpLogits[vi]), y[valIndices[vi]]);
        }
        gStart = gEnd;
      }
      vLL /= valIndices.length;
      if (vLL < bestValLL) {
        bestValLL = vLL;
        bestValLogits = tmpLogits;
        bestParams = paramList.map((p) => Float64Array.from(p));
        bestEpoch = ep + 1;
      }
    }
  }

  if (valIndices.length >= 20 && bestEpoch > 0) {
    for (let pIdx = 0; pIdx < paramList.length; pIdx++) paramList[pIdx].set(bestParams[pIdx]);
  }
  const yVal = new Uint8Array(valIndices.length);
  for (let vi = 0; vi < valIndices.length; vi++) yVal[vi] = y[valIndices[vi]];
  const shrinkGamma = fitCausalLogitShrinkage(bestValLogits, yVal, baseLogit);

  let trainLL = 0;
  for (let i = 0; i < trainIdx.length; i++) {
    const idx = trainIdx[i];
    const z = forwardFast(scaledCache.get(idx)!).z;
    trainLL += bceLoss(sigmoid(baseLogit + shrinkGamma * (z - baseLogit)), y[idx]);
  }

  return {
    predictProb: (seq: Float64Array[]) => {
      const z = forwardFast(seq).z;
      return sigmoid(baseLogit + shrinkGamma * (z - baseLogit));
    },
    diag: {
      algorithm: 'Transformer Self-Attention (Adam BCE)',
      trainSamples: trainIdx.length,
      iterationsOrTrees: bestEpoch || epochs,
      paramCount: totalParams,
      trainLogLoss: parseFloat((trainLL / Math.max(1, trainIdx.length)).toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// MODEL C: REAL GATED LSTM SEQUENCE NETWORK (TRUNCATED BPTT + ADAM)
// ============================================================================
function trainRealLstm(
  rawSeqList: SequenceStepSample[],
  scaler: FeatureScaler,
  y: Uint8Array,
  p0: number
): {
  predictProb: (seq: Float64Array[]) => number;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const n = rawSeqList.length;
  const H = 4;
  const rng = createSeededRng(7331);
  const randn = (scale = 0.16) => (rng() - 0.5) * scale;

  const paramList: Float64Array[] = [];
  const makeMat = (size: number, initVal = NaN, scale = 0.16) => {
    const arr = new Float64Array(size);
    for (let i = 0; i < size; i++) arr[i] = Number.isNaN(initVal) ? randn(scale) : initVal;
    paramList.push(arr);
    return arr;
  };

  const Wf = makeMat(FEATURE_DIM * H, NaN, 0.25);
  const Uf = makeMat(H * H, NaN, 0.25);
  const bf = makeMat(H, 1.0);
  const Wi = makeMat(FEATURE_DIM * H, NaN, 0.25);
  const Ui = makeMat(H * H, NaN, 0.25);
  const bi = makeMat(H, 0);
  const Wc = makeMat(FEATURE_DIM * H, NaN, 0.25);
  const Uc = makeMat(H * H, NaN, 0.25);
  const bc = makeMat(H, 0);
  const Wo = makeMat(FEATURE_DIM * H, NaN, 0.25);
  const Uo = makeMat(H * H, NaN, 0.25);
  const bo = makeMat(H, 0);
  const wy = makeMat(H, NaN, 0.14);
  const baseLogit = logit(p0);
  const by = makeMat(1, baseLogit);

  const totalParams = paramList.reduce((acc, p) => acc + p.length, 0);
  if (n < 32) {
    return {
      predictProb: () => p0,
      diag: {
        algorithm: 'LSTM Gated Cell (BPTT + Adam)',
        trainSamples: n,
        iterationsOrTrees: 0,
        paramCount: totalParams,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  const splitPtRaw = Math.max(24, Math.floor(n * 0.8));
  let splitPt = splitPtRaw;
  const valBoundary = rawSeqList[Math.min(n - 1, Math.max(splitPtRaw, n - 950))].drawIdx;
  let valStart = Math.max(splitPtRaw, n - 950);
  while (valStart < n && rawSeqList[valStart].drawIdx === valBoundary) valStart++;
  if (valStart >= n) valStart = splitPtRaw;
  splitPt = Math.min(splitPt, valStart);

  const valIndices: number[] = [];
  for (let i = valStart; i < n; i++) valIndices.push(i);

  const trRawStart = Math.max(0, splitPt - 950);
  let trStart = trRawStart;
  if (trStart > 0) {
    const trBound = rawSeqList[trStart].drawIdx;
    while (trStart < splitPt && rawSeqList[trStart].drawIdx === trBound) trStart++;
    if (trStart >= splitPt) trStart = trRawStart;
  }
  const trainIdx: number[] = [];
  for (let i = trStart; i < splitPt; i++) trainIdx.push(i);

  const scaledCache = new Map<number, Float64Array[]>();
  const getScaledSeq = (idx: number) => {
    let hit = scaledCache.get(idx);
    if (!hit) {
      hit = rawSeqList[idx].seq.map((stepVec) => scaler.transform(stepVec));
      scaledCache.set(idx, hit);
    }
    return hit;
  };
  for (let i = 0; i < trainIdx.length; i++) getScaledSeq(trainIdx[i]);
  for (let i = 0; i < valIndices.length; i++) getScaledSeq(valIndices[i]);

  const mList = paramList.map((p) => new Float64Array(p.length));
  const vList = paramList.map((p) => new Float64Array(p.length));
  const gradList = paramList.map((p) => new Float64Array(p.length));

  // Reusable scratch buffers
  const hSteps = Array.from({ length: SEQ_LEN + 1 }, () => new Float64Array(H));
  const cSteps = Array.from({ length: SEQ_LEN + 1 }, () => new Float64Array(H));
  const fSteps = Array.from({ length: SEQ_LEN }, () => new Float64Array(H));
  const iSteps = Array.from({ length: SEQ_LEN }, () => new Float64Array(H));
  const gSteps = Array.from({ length: SEQ_LEN }, () => new Float64Array(H));
  const oSteps = Array.from({ length: SEQ_LEN }, () => new Float64Array(H));
  const tanhCSteps = Array.from({ length: SEQ_LEN }, () => new Float64Array(H));
  const dhNext = new Float64Array(H);
  const dcNext = new Float64Array(H);
  const dhPrev = new Float64Array(H);
  const dcPrev = new Float64Array(H);

  const forwardFast = (seq: Float64Array[]): { prob: number; z: number } => {
    hSteps[0].fill(0);
    cSteps[0].fill(0);

    for (let s = 0; s < SEQ_LEN; s++) {
      const xs = seq[s];
      const hPrev = hSteps[s];
      const cPrev = cSteps[s];
      const f = fSteps[s];
      const ig = iSteps[s];
      const g = gSteps[s];
      const o = oSteps[s];
      const c = cSteps[s + 1];
      const tanhC = tanhCSteps[s];
      const h = hSteps[s + 1];

      for (let k = 0; k < H; k++) {
        let sf = bf[k];
        let si = bi[k];
        let sg = bc[k];
        let so = bo[k];
        for (let d = 0; d < FEATURE_DIM; d++) {
          const xv = xs[d];
          const off = d * H + k;
          sf += xv * Wf[off];
          si += xv * Wi[off];
          sg += xv * Wc[off];
          so += xv * Wo[off];
        }
        for (let r = 0; r < H; r++) {
          const hv = hPrev[r];
          const off = r * H + k;
          sf += hv * Uf[off];
          si += hv * Ui[off];
          sg += hv * Uc[off];
          so += hv * Uo[off];
        }
        f[k] = sigmoid(sf);
        ig[k] = sigmoid(si);
        g[k] = Math.tanh(sg);
        o[k] = sigmoid(so);
        c[k] = f[k] * cPrev[k] + ig[k] * g[k];
        tanhC[k] = Math.tanh(c[k]);
        h[k] = o[k] * tanhC[k];
      }
    }

    const hFinal = hSteps[SEQ_LEN];
    let z = by[0];
    for (let k = 0; k < H; k++) z += hFinal[k] * wy[k];
    return { prob: sigmoid(z), z };
  };

  const batchSize = Math.min(180, trainIdx.length);
  const epochs = 6;

  const lr = 0.006;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const l2 = 0.045;
  let adamStep = 0;

  let bestParams = paramList.map((p) => Float64Array.from(p));
  let bestValLL = Infinity;
  let bestValLogits = new Float64Array(valIndices.length);
  bestValLogits.fill(baseLogit);
  {
    let initLL = 0;
    for (let vi = 0; vi < valIndices.length; vi++) initLL += bceLoss(p0, y[valIndices[vi]]);
    bestValLL = initLL / Math.max(1, valIndices.length);
  }
  let bestEpoch = 0;

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = trainIdx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = trainIdx[i];
      trainIdx[i] = trainIdx[j];
      trainIdx[j] = tmp;
    }

    for (let start = 0; start < trainIdx.length; start += batchSize) {
      const end = Math.min(trainIdx.length, start + batchSize);
      const count = end - start;
      for (const g of gradList) g.fill(0);

      for (let biIdx = start; biIdx < end; biIdx++) {
        const idx = trainIdx[biIdx];
        const seq = scaledCache.get(idx)!;
        const { prob } = forwardFast(seq);

        const dz = prob - y[idx];
        gradList[13][0] += dz;
        dcNext.fill(0);
        for (let k = 0; k < H; k++) {
          gradList[12][k] += dz * hSteps[SEQ_LEN][k];
          dhNext[k] = dz * wy[k];
        }

        for (let s = SEQ_LEN - 1; s >= 0; s--) {
          const xs = seq[s];
          const hPrev = hSteps[s];
          const cPrev = cSteps[s];
          const f = fSteps[s];
          const ig = iSteps[s];
          const g = gSteps[s];
          const o = oSteps[s];
          const tanhC = tanhCSteps[s];

          dhPrev.fill(0);
          dcPrev.fill(0);

          for (let k = 0; k < H; k++) {
            const dhk = dhNext[k];
            const dTanhC = dhk * o[k];
            const dck = dcNext[k] + dTanhC * (1 - tanhC[k] * tanhC[k]);

            const doPre = dhk * tanhC[k] * o[k] * (1 - o[k]);
            const dfPre = dck * cPrev[k] * f[k] * (1 - f[k]);
            const diPre = dck * g[k] * ig[k] * (1 - ig[k]);
            const dgPre = dck * ig[k] * (1 - g[k] * g[k]);

            dcPrev[k] = dck * f[k];

            gradList[2][k] += dfPre;
            gradList[5][k] += diPre;
            gradList[8][k] += dgPre;
            gradList[11][k] += doPre;

            for (let d = 0; d < FEATURE_DIM; d++) {
              const xv = xs[d];
              const off = d * H + k;
              gradList[0][off] += xv * dfPre;
              gradList[3][off] += xv * diPre;
              gradList[6][off] += xv * dgPre;
              gradList[9][off] += xv * doPre;
            }
            for (let r = 0; r < H; r++) {
              const hv = hPrev[r];
              const off = r * H + k;
              gradList[1][off] += hv * dfPre;
              gradList[4][off] += hv * diPre;
              gradList[7][off] += hv * dgPre;
              gradList[10][off] += hv * doPre;
              dhPrev[r] +=
                dfPre * Uf[off] +
                diPre * Ui[off] +
                dgPre * Uc[off] +
                doPre * Uo[off];
            }
          }
          for (let k = 0; k < H; k++) {
            dhNext[k] = dhPrev[k];
            dcNext[k] = dcPrev[k];
          }
        }
      }

      adamStep++;
      const bc1 = 1 - Math.pow(beta1, adamStep);
      const bc2 = 1 - Math.pow(beta2, adamStep);
      for (let pIdx = 0; pIdx < paramList.length; pIdx++) {
        const w = paramList[pIdx];
        const g = gradList[pIdx];
        const m = mList[pIdx];
        const v = vList[pIdx];
        for (let i = 0; i < w.length; i++) {
          const penalty = pIdx === 13 ? 0.2 * (w[i] - baseLogit) : l2 * w[i];
          const gi = Math.max(-2, Math.min(2, g[i] / count + penalty));
          m[i] = beta1 * m[i] + (1 - beta1) * gi;
          v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
          w[i] -= (lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + eps);
        }
      }
    }

    if (valIndices.length >= 20) {
      const tmpLogits = new Float64Array(valIndices.length);
      for (let vi = 0; vi < valIndices.length; vi++) {
        tmpLogits[vi] = forwardFast(scaledCache.get(valIndices[vi])!).z;
      }
      let gStart = 0;
      let vLL = 0;
      while (gStart < valIndices.length) {
        const dId = rawSeqList[valIndices[gStart]].drawIdx;
        let gEnd = gStart;
        let kSum = 0;
        while (gEnd < valIndices.length && rawSeqList[valIndices[gEnd]].drawIdx === dId) {
          kSum += y[valIndices[gEnd]];
          gEnd++;
        }
        const shift = kSum > 0 ? computeDrawLogitShift(tmpLogits, gStart, gEnd, kSum) : 0;
        for (let vi = gStart; vi < gEnd; vi++) {
          tmpLogits[vi] += shift;
          vLL += bceLoss(sigmoid(tmpLogits[vi]), y[valIndices[vi]]);
        }
        gStart = gEnd;
      }
      vLL /= valIndices.length;
      if (vLL < bestValLL) {
        bestValLL = vLL;
        bestValLogits = tmpLogits;
        bestParams = paramList.map((p) => Float64Array.from(p));
        bestEpoch = ep + 1;
      }
    }
  }

  if (valIndices.length >= 20 && bestEpoch > 0) {
    for (let pIdx = 0; pIdx < paramList.length; pIdx++) paramList[pIdx].set(bestParams[pIdx]);
  }
  const yVal = new Uint8Array(valIndices.length);
  for (let vi = 0; vi < valIndices.length; vi++) yVal[vi] = y[valIndices[vi]];
  const shrinkGamma = fitCausalLogitShrinkage(bestValLogits, yVal, baseLogit);

  let trainLL = 0;
  for (let i = 0; i < trainIdx.length; i++) {
    const idx = trainIdx[i];
    const z = forwardFast(scaledCache.get(idx)!).z;
    trainLL += bceLoss(sigmoid(baseLogit + shrinkGamma * (z - baseLogit)), y[idx]);
  }

  return {
    predictProb: (seq: Float64Array[]) => {
      const z = forwardFast(seq).z;
      return sigmoid(baseLogit + shrinkGamma * (z - baseLogit));
    },
    diag: {
      algorithm: 'LSTM Gated Cell (BPTT + Adam)',
      trainSamples: trainIdx.length,
      iterationsOrTrees: bestEpoch || epochs,
      paramCount: totalParams,
      trainLogLoss: parseFloat((trainLL / Math.max(1, trainIdx.length)).toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// MODEL D: LISTWISE MULTINOMIAL SPECTRAL RIDGE LOGISTIC (EXACT FULL HESSIAN IRLS)
// ============================================================================
function trainSpectralRidgeLogistic(
  X: Float64Array[],
  y: Uint8Array,
  drawIds: Int32Array,
  p0: number
): {
  predictProb: (x: Float64Array) => number;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const n = X.length;
  // Align window start strictly on a draw boundary (~160 draws = 8,000 rows for crisp fast IRLS)
  let sStart = Math.max(0, n - 8000);
  if (sStart > 0) {
    const boundaryId = drawIds[sStart];
    while (sStart < n && drawIds[sStart] === boundaryId) sStart++;
  }
  const Xsub = sStart > 0 ? X.slice(sStart) : X;
  const ySub = sStart > 0 ? y.subarray(sStart) : y;
  const dSub = sStart > 0 ? drawIds.subarray(sStart) : drawIds;
  const nSub = Xsub.length;

  const basisDim = FEATURE_DIM + 3;
  const buildBasis = (x: Float64Array) => {
    const z = new Float64Array(basisDim);
    for (let f = 0; f < FEATURE_DIM; f++) z[f] = x[f];
    z[FEATURE_DIM] = Math.cos(Math.PI * 0.5 * x[8]);
    z[FEATURE_DIM + 1] = Math.sin(Math.PI * 0.5 * x[8]) * x[4];
    z[FEATURE_DIM + 2] = x[10] * x[4];
    return z;
  };

  const groups = buildDrawGroups(dSub, ySub, 0, nSub);
  if (nSub < 25 || groups.count < 4) {
    return {
      predictProb: () => p0,
      diag: {
        algorithm: 'Spectral Ridge Logistic (Listwise Multinomial IRLS)',
        trainSamples: nSub,
        iterationsOrTrees: 0,
        paramCount: basisDim,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  const Z = Xsub.map(buildBasis);
  const baseLogit = logit(p0);
  const gradBuf = new Array<number>(basisDim).fill(0);
  const hessBuf: number[][] = Array.from({ length: basisDim }, () => new Array<number>(basisDim).fill(0));
  const zBar = new Float64Array(basisDim);
  const drawScores = new Float64Array(256);

  // Full Listwise Multinomial Softmax IRLS (supports warm-starting along CV regularization path):
  const fitListwiseIrls = (
    endGroup: number,
    lambda: number,
    numIters: number,
    warmW?: Float64Array
  ): Float64Array => {
    const wFit = warmW ? Float64Array.from(warmW) : new Float64Array(basisDim);
    for (let it = 0; it < numIters; it++) {
      gradBuf.fill(0);
      for (let j = 0; j < basisDim; j++) hessBuf[j].fill(0);

      for (let g = 0; g < endGroup; g++) {
        const gStart = groups.starts[g];
        const gEnd = groups.ends[g];
        const kd = groups.kVals[g];
        let maxL = -Infinity;
        for (let i = gStart; i < gEnd; i++) {
          const zi = Z[i];
          let lin = 0;
          for (let j = 0; j < basisDim; j++) lin += wFit[j] * zi[j];
          drawScores[i - gStart] = lin;
          if (lin > maxL) maxL = lin;
        }
        let sumE = 0;
        for (let i = gStart; i < gEnd; i++) {
          const e = Math.exp(drawScores[i - gStart] - maxL);
          drawScores[i - gStart] = e;
          sumE += e;
        }
        const invS = 1 / Math.max(1e-12, sumE);
        zBar.fill(0);

        for (let i = gStart; i < gEnd; i++) {
          const q = drawScores[i - gStart] * invS;
          const err = kd * q - ySub[i];
          const wQ = kd * q;
          const zi = Z[i];
          for (let j = 0; j < basisDim; j++) {
            const zj = zi[j];
            gradBuf[j] += err * zj;
            zBar[j] += q * zj;
            const wQzj = wQ * zj;
            const rowH = hessBuf[j];
            for (let k = j; k < basisDim; k++) {
              rowH[k] += wQzj * zi[k];
            }
          }
        }
        for (let j = 0; j < basisDim; j++) {
          const kZbJ = kd * zBar[j];
          const rowH = hessBuf[j];
          for (let k = j; k < basisDim; k++) {
            rowH[k] -= kZbJ * zBar[k];
          }
        }
      }

      for (let j = 0; j < basisDim; j++) {
        gradBuf[j] += lambda * wFit[j];
        for (let k = 0; k < j; k++) hessBuf[j][k] = hessBuf[k][j];
        hessBuf[j][j] += lambda + 1e-3;
      }
      const delta = solveLinearSystem(hessBuf, gradBuf);
      for (let j = 0; j < basisDim; j++) {
        wFit[j] -= Math.max(-0.6, Math.min(0.6, delta[j]));
      }
    }
    return wFit;
  };

  // Causal draw-level 75/25 validation split with warm-started row-scaled Ridge CV
  const valSplitGroup = Math.max(2, Math.floor(groups.count * 0.75));
  const valStartRow = valSplitGroup < groups.count ? groups.starts[valSplitGroup] : nSub;
  let bestLambda = Math.max(250, valStartRow * 4.0);
  let bestValNLL = Infinity;
  let bestValLogits = new Float64Array(Math.max(1, nSub - valStartRow));
  bestValLogits.fill(baseLogit);
  let prevWCand: Float64Array | undefined;

  if (valSplitGroup < groups.count) {
    for (const mult of [55.0, 15.0, 4.0, 1.0]) {
      const candLambda = Math.max(120.0, valStartRow * mult);
      const wCand = fitListwiseIrls(valSplitGroup, candLambda, 2, prevWCand);
      prevWCand = wCand;
      let nllSum = 0;
      let totalK = 0;
      const tmpLogits = new Float64Array(nSub - valStartRow);
      for (let g = valSplitGroup; g < groups.count; g++) {
        const gStart = groups.starts[g];
        const gEnd = groups.ends[g];
        const kd = groups.kVals[g];
        let maxL = -Infinity;
        for (let i = gStart; i < gEnd; i++) {
          const zi = Z[i];
          let lin = 0;
          for (let j = 0; j < basisDim; j++) lin += wCand[j] * zi[j];
          tmpLogits[i - valStartRow] = baseLogit + lin;
          if (lin > maxL) maxL = lin;
        }
        let sumE = 0;
        for (let i = gStart; i < gEnd; i++) sumE += Math.exp(tmpLogits[i - valStartRow] - baseLogit - maxL);
        const logZ = maxL + Math.log(Math.max(1e-12, sumE));
        for (let i = gStart; i < gEnd; i++) {
          if (ySub[i] === 1) nllSum += logZ - (tmpLogits[i - valStartRow] - baseLogit);
        }
        totalK += kd;
      }
      const meanNLL = nllSum / Math.max(1, totalK);
      if (meanNLL < bestValNLL) {
        bestValNLL = meanNLL;
        bestLambda = candLambda * (nSub / Math.max(1, valStartRow));
        bestValLogits = tmpLogits;
      }
    }
  }

  if (valSplitGroup < groups.count) {
    for (let g = valSplitGroup; g < groups.count; g++) {
      const gStart = groups.starts[g] - valStartRow;
      const gEnd = groups.ends[g] - valStartRow;
      const shift = computeDrawLogitShift(bestValLogits, gStart, gEnd, groups.kVals[g]);
      for (let i = gStart; i < gEnd; i++) bestValLogits[i] += shift;
    }
  }
  const shrinkGamma =
    valSplitGroup < groups.count
      ? fitCausalLogitShrinkage(bestValLogits, ySub.subarray(valStartRow), baseLogit)
      : 0.75;
  const finalIters = 3;
  const w = fitListwiseIrls(groups.count, bestLambda, finalIters);
  let trainLL = 0;
  for (let i = 0; i < nSub; i++) {
    const zi = Z[i];
    let lin = 0;
    for (let j = 0; j < basisDim; j++) lin += w[j] * zi[j];
    const calZ = baseLogit + shrinkGamma * lin;
    trainLL += bceLoss(sigmoid(calZ), ySub[i]);
  }

  return {
    predictProb: (x: Float64Array) => {
      const z = buildBasis(x);
      let lin = 0;
      for (let j = 0; j < basisDim; j++) lin += w[j] * z[j];
      return sigmoid(baseLogit + shrinkGamma * lin);
    },
    diag: {
      algorithm: 'Spectral Ridge Logistic (Listwise Multinomial IRLS)',
      trainSamples: nSub,
      iterationsOrTrees: finalIters,
      paramCount: basisDim,
      trainLogLoss: parseFloat((trainLL / nSub).toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// MODEL E: REAL GAUSSIAN COPULA + SHRINKAGE QUADRATIC/LOGISTIC CLASSIFIER (MLE)
// ============================================================================
function trainGaussianCopulaClassifier(
  Xraw: Float64Array[],
  y: Uint8Array,
  p0: number
): {
  predictProb: (xRaw: Float64Array) => number;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const n = Xraw.length;
  const dim = 6; // Top 6 continuous features for stable Copula covariance estimation
  const baseLogit = logit(p0);

  if (n < 36) {
    return {
      predictProb: () => p0,
      diag: {
        algorithm: 'Gaussian Copula Shrinkage Discriminant (MLE)',
        trainSamples: n,
        iterationsOrTrees: 0,
        paramCount: 1,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  const splitIdx = Math.max(24, Math.floor(n * 0.75));
  const sortedCols: Float64Array[] = Array.from({ length: dim }, (_, f) => {
    const arr = new Float64Array(splitIdx);
    for (let i = 0; i < splitIdx; i++) arr[i] = Xraw[i][f];
    arr.sort();
    return arr;
  });

  const toGaussianMarginal = (xRaw: Float64Array): Float64Array => {
    const z = new Float64Array(dim);
    for (let f = 0; f < dim; f++) {
      const val = xRaw[f];
      const col = sortedCols[f];
      let lo = 0;
      let hi = splitIdx - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (col[mid] <= val) lo = mid + 1;
        else hi = mid - 1;
      }
      const u = (lo + 0.5) / (splitIdx + 1);
      z[f] = invNormCdf(u);
    }
    return z;
  };

  const Ztrain = new Array<Float64Array>(splitIdx);
  for (let i = 0; i < splitIdx; i++) Ztrain[i] = toGaussianMarginal(Xraw[i]);

  const mu1 = new Float64Array(dim);
  const mu0 = new Float64Array(dim);
  let n1 = 0;
  let n0 = 0;
  for (let i = 0; i < splitIdx; i++) {
    if (y[i] === 1) {
      n1++;
      for (let f = 0; f < dim; f++) mu1[f] += Ztrain[i][f];
    } else {
      n0++;
      for (let f = 0; f < dim; f++) mu0[f] += Ztrain[i][f];
    }
  }
  for (let f = 0; f < dim; f++) {
    mu1[f] /= Math.max(1, n1);
    mu0[f] /= Math.max(1, n0);
  }

  const cov: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
  for (let i = 0; i < splitIdx; i++) {
    const mu = y[i] === 1 ? mu1 : mu0;
    for (let a = 0; a < dim; a++) {
      for (let b = a; b < dim; b++) {
        cov[a][b] += (Ztrain[i][a] - mu[a]) * (Ztrain[i][b] - mu[b]);
      }
    }
  }
  const shrink = 0.35;
  for (let a = 0; a < dim; a++) {
    for (let b = a; b < dim; b++) {
      const val = cov[a][b] / Math.max(1, splitIdx - 2);
      const shrunk = a === b ? (1 - shrink) * val + shrink * 1.0 : (1 - shrink) * val;
      cov[a][b] = shrunk;
      cov[b][a] = shrunk;
    }
  }
  const invCov = invertMatrix(cov);
  const priorRatio = Math.log(Math.max(1, n1) / Math.max(1, n0));

  const wCop = new Float64Array(dim);
  const muDiff = new Float64Array(dim);
  const muAvg = new Float64Array(dim);
  for (let f = 0; f < dim; f++) {
    muDiff[f] = mu1[f] - mu0[f];
    muAvg[f] = 0.5 * (mu1[f] + mu0[f]);
  }
  let cOffset = 0;
  for (let a = 0; a < dim; a++) {
    let s = 0;
    for (let b = 0; b < dim; b++) s += invCov[a][b] * muDiff[b];
    wCop[a] = s * 0.5;
    cOffset += wCop[a] * muAvg[a];
  }
  const bias = priorRatio - cOffset;

  // Calibrate discriminant shrinkage causally on holdout [splitIdx .. n-1]
  const nVal = n - splitIdx;
  const valLogits = new Float64Array(nVal);
  for (let i = splitIdx; i < n; i++) {
    const z = toGaussianMarginal(Xraw[i]);
    let score = bias;
    for (let f = 0; f < dim; f++) score += wCop[f] * z[f];
    valLogits[i - splitIdx] = score;
  }
  const shrinkGamma = fitCausalLogitShrinkage(valLogits, y.subarray(splitIdx), baseLogit);

  let trainLL = 0;
  for (let i = 0; i < n; i++) {
    const z = i < splitIdx ? Ztrain[i] : toGaussianMarginal(Xraw[i]);
    let score = bias;
    for (let f = 0; f < dim; f++) score += wCop[f] * z[f];
    const calZ = baseLogit + shrinkGamma * (score - baseLogit);
    trainLL += bceLoss(sigmoid(calZ), y[i]);
  }

  return {
    predictProb: (xRaw: Float64Array) => {
      if (shrinkGamma <= 0) return p0;
      const z = toGaussianMarginal(xRaw);
      let score = bias;
      for (let f = 0; f < dim; f++) score += wCop[f] * z[f];
      return sigmoid(baseLogit + shrinkGamma * (score - baseLogit));
    },
    diag: {
      algorithm: 'Gaussian Copula Rank + Shrinkage Sigma (MLE)',
      trainSamples: n,
      iterationsOrTrees: shrinkGamma <= 0 ? 0 : 1,
      paramCount: dim * dim + 2 * dim,
      trainLogLoss: parseFloat((trainLL / n).toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// MODEL F: REAL MARKOV O1/O2 TRANSITION OPTIMIZER (CV HYPERPARAMETER FIT)
// ============================================================================
function trainMarkovOptimizer(
  timeline: CausalFeatureTimeline,
  trainEnd: number,
  minimum: number,
  maximum: number,
  numbersDrawn: number
): {
  predictFromRows: (m1: Record<number, number>, m2: Record<number, number>, stepCount: number) => Record<number, number>;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const domainSize = Math.max(1, maximum - minimum + 1);
  const p0 = numbersDrawn / domainSize;
  const valStart = Math.max(4, Math.floor(trainEnd * 0.65));

  let bestAlpha1 = 0.7;
  let bestSmooth = 15.0;
  let bestLL = Infinity;

  const evalCandidate = (a1: number, smooth: number): number => {
    let ll = 0;
    let cnt = 0;
    for (let t = valStart; t < trainEnd; t++) {
      const m1 = timeline.markovO1ByDraw.get(t);
      const m2 = timeline.markovO2ByDraw.get(t);
      const tgt = timeline.targetsByDraw.get(t);
      if (!m1 || !m2 || !tgt) continue;
      let sum = 0;
      const raw: Record<number, number> = {};
      for (let b = minimum; b <= maximum; b++) {
        const s1 = (m1[b] || 0) / Math.max(1, numbersDrawn * Math.max(1, t - 1));
        const s2 = (m2[b] || 0) / Math.max(1, numbersDrawn * Math.max(1, t - 2));
        const mixed = a1 * s1 + (1 - a1) * s2;
        const val = (mixed * Math.max(1, t) + smooth * p0) / (Math.max(1, t) + smooth);
        raw[b] = val;
        sum += val;
      }
      const scale = numbersDrawn / (sum || 1);
      for (let b = minimum; b <= maximum; b++) {
        ll += bceLoss(raw[b] * scale, tgt.has(b) ? 1 : 0);
        cnt++;
      }
    }
    return cnt > 0 ? ll / cnt : bceLoss(p0, p0);
  };

  if (trainEnd >= 10) {
    for (const a1 of [0.15, 0.3, 0.5, 0.7, 0.85, 1.0]) {
      for (const sm of [5, 15, 45, 140, 450, 1500]) {
        const ll = evalCandidate(a1, sm);
        if (ll < bestLL) {
          bestLL = ll;
          bestAlpha1 = a1;
          bestSmooth = sm;
        }
      }
    }
  } else {
    bestLL = bceLoss(p0, p0);
  }

  return {
    predictFromRows: (m1, m2, stepCount) => {
      const raw: Record<number, number> = {};
      for (let b = minimum; b <= maximum; b++) {
        const s1 = (m1[b] || 0) / Math.max(1, numbersDrawn * Math.max(1, stepCount - 1));
        const s2 = (m2[b] || 0) / Math.max(1, numbersDrawn * Math.max(1, stepCount - 2));
        const mixed = bestAlpha1 * s1 + (1 - bestAlpha1) * s2;
        raw[b] = (mixed * Math.max(1, stepCount) + bestSmooth * p0) / (Math.max(1, stepCount) + bestSmooth);
      }
      return normalizeBallProbabilities(raw, minimum, maximum, numbersDrawn);
    },
    diag: {
      algorithm: 'Markov O1/O2 + Laplace Empirical Opt',
      trainSamples: Math.max(0, (trainEnd - valStart) * domainSize),
      iterationsOrTrees: 24,
      paramCount: 2,
      trainLogLoss: parseFloat(bestLL.toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// MODEL G: REAL EMPIRICAL BAYES DIRICHLET-BETA + LOGISTIC HAZARD MLE
// ============================================================================
function trainDirichletHazardMle(
  X: Float64Array[],
  y: Uint8Array,
  cumCounts: Float64Array,
  stepCounts: Float64Array,
  p0: number,
  domainSize: number
): {
  predictProb: (x: Float64Array, cumCount: number, lag: number, stepCount: number) => number;
  diag: RealMlTrainingDiagnostics;
} {
  const tStart = performance.now();
  const n = X.length;
  const baseLogit = logit(p0);
  const weights = new Float64Array([baseLogit, 0, 0, 0]);
  let bestAlphaPrior = Math.max(24, domainSize * 6.0);
  let bestAlphaMix = 0.5;

  if (n < 24) {
    return {
      predictProb: (_x, cum, _lag, step) =>
        (cum + bestAlphaPrior * p0) / (Math.max(1, step) + bestAlphaPrior),
      diag: {
        algorithm: 'Dirichlet-Beta Empirical Bayes + Hazard MLE',
        trainSamples: n,
        iterationsOrTrees: 0,
        paramCount: 6,
        trainLogLoss: bceLoss(p0, p0),
        fitTimeMs: 0,
      },
    };
  }

  const splitIdx = Math.max(16, Math.floor(n * 0.75));
  const lambda = Math.max(70.0, splitIdx * 0.25);
  const iters = 7;

  const fitDir = (endIdx: number) => {
    const wFit = new Float64Array([baseLogit, 0, 0, 0]);
    for (let it = 0; it < iters; it++) {
      const grad = [0, 0, 0, 0];
      const hess = [
        [1e-4, 0, 0, 0],
        [0, lambda, 0, 0],
        [0, 0, lambda, 0],
        [0, 0, 0, lambda],
      ];
      for (let i = 0; i < endIdx; i++) {
        const f0 = X[i][0];
        const f4 = X[i][4];
        const f10 = X[i][10];
        const p = sigmoid(wFit[0] + wFit[1] * f0 + wFit[2] * f4 + wFit[3] * f10);
        const err = p - y[i];
        const wt = Math.max(1e-4, p * (1 - p));
        const z = [1, f0, f4, f10];
        for (let a = 0; a < 4; a++) {
          grad[a] += err * z[a];
          for (let b = 0; b < 4; b++) hess[a][b] += wt * z[a] * z[b];
        }
      }
      for (let a = 1; a < 4; a++) grad[a] += lambda * wFit[a];
      const delta = solveLinearSystem(hess, grad);
      for (let a = 0; a < 4; a++) wFit[a] -= Math.max(-0.6, Math.min(0.6, delta[a]));
    }
    return wFit;
  };

  const wVal = fitDir(splitIdx);
  const nVal = n - splitIdx;
  const valLogits = new Float64Array(nVal);
  for (let i = splitIdx; i < n; i++) {
    valLogits[i - splitIdx] = wVal[0] + wVal[1] * X[i][0] + wVal[2] * X[i][4] + wVal[3] * X[i][10];
  }
  const hazShrink = fitCausalLogitShrinkage(valLogits, y.subarray(splitIdx), baseLogit);

  // Causal Empirical Bayes tuning of Dirichlet prior pseudocount alphaPrior & hazard convex mix alphaMix
  const alphaCandidates = [
    Math.max(24, domainSize * 1.1),
    domainSize * 2.5,
    domainSize * 6.0,
    domainSize * 14.0,
    domainSize * 28.0,
  ];
  const mixCandidates = [0.25, 0.5, 0.75, 0.9];
  const valHazProbs = new Float64Array(nVal);
  for (let k = 0; k < nVal; k++) {
    valHazProbs[k] = sigmoid(baseLogit + hazShrink * (valLogits[k] - baseLogit));
  }

  let bestValLL = Infinity;
  for (const candAlpha of alphaCandidates) {
    for (const candMix of mixCandidates) {
      let vLL = 0;
      for (let k = 0; k < nVal; k++) {
        const idx = splitIdx + k;
        const stepC = Math.max(1, stepCounts[idx]);
        const shrinkFreq = (cumCounts[idx] + candAlpha * p0) / (stepC + candAlpha);
        const pMix = candMix * shrinkFreq + (1 - candMix) * valHazProbs[k];
        vLL += bceLoss(pMix, y[idx]);
      }
      vLL /= Math.max(1, nVal);
      if (vLL < bestValLL - 1e-7) {
        bestValLL = vLL;
        bestAlphaPrior = candAlpha;
        bestAlphaMix = candMix;
      }
    }
  }

  const finalW = fitDir(n);
  weights.set(finalW);

  let trainLL = 0;
  for (let i = 0; i < n; i++) {
    const shrinkFreq = (cumCounts[i] + bestAlphaPrior * p0) / (Math.max(1, stepCounts[i]) + bestAlphaPrior);
    const lin = weights[0] + weights[1] * X[i][0] + weights[2] * X[i][4] + weights[3] * X[i][10];
    const haz = sigmoid(baseLogit + hazShrink * (lin - baseLogit));
    trainLL += bceLoss(bestAlphaMix * shrinkFreq + (1 - bestAlphaMix) * haz, y[i]);
  }

  return {
    predictProb: (x: Float64Array, cumCount: number, _lag: number, stepCount: number) => {
      const shrinkFreq = (cumCount + bestAlphaPrior * p0) / (Math.max(1, stepCount) + bestAlphaPrior);
      const lin = weights[0] + weights[1] * x[0] + weights[2] * x[4] + weights[3] * x[10];
      const haz = sigmoid(baseLogit + hazShrink * (lin - baseLogit));
      return bestAlphaMix * shrinkFreq + (1 - bestAlphaMix) * haz;
    },
    diag: {
      algorithm: `Dirichlet-Beta EB (α=${Math.round(bestAlphaPrior)}, m=${bestAlphaMix.toFixed(2)}) + Hazard MLE`,
      trainSamples: n,
      iterationsOrTrees: iters,
      paramCount: 6,
      trainLogLoss: parseFloat((trainLL / n).toFixed(4)),
      fitTimeMs: parseFloat((performance.now() - tStart).toFixed(1)),
    },
  };
}

// ============================================================================
// META-LEARNER: NON-NEGATIVE ELASTIC-NET LOGISTIC STACKING IN LOGIT SPACE
// ============================================================================
export interface LogitMetaStacker {
  weights: Record<IndividualModelId, number>; // normalized weights summing to 1 (for display)
  rawSlopes: Record<IndividualModelId, number>; // actual learned log-odds slopes w_m >= 0
  shrinkageAlpha: number; // optimal shrinkage toward uniform prior p0
  intercept: number;
  predictEnsemble: (
    modelProbs: Record<IndividualModelId, Record<number, number>>,
    minimum: number,
    maximum: number,
    numbersDrawn: number
  ) => Record<number, number>;
}

export const META_MODEL_ORDER: IndividualModelId[] = [
  'transformer',
  'xgboost',
  'lstm',
  'markov',
  'spectral_wave',
  'copula_flow',
  'dirichlet_poisson',
];

export function fitLogitElasticNetMetaLearner(
  oosSteps: {
    modelProbs: Record<IndividualModelId, Record<number, number>>;
    actualSet: Set<number>;
  }[],
  minimum: number,
  maximum: number,
  numbersDrawn: number,
  fallbackWeights?: Record<IndividualModelId, number>
): LogitMetaStacker {
  const domainSize = Math.max(1, maximum - minimum + 1);
  const p0 = Math.min(0.99, Math.max(0.001, numbersDrawn / domainSize));
  const baseLogit = logit(p0);
  const kModels = META_MODEL_ORDER.length;

  const defaultSlopes = {} as Record<IndividualModelId, number>;
  const defaultNormWeights = {} as Record<IndividualModelId, number>;
  META_MODEL_ORDER.forEach((id) => {
    const fw = fallbackWeights?.[id] ?? 1 / kModels;
    defaultSlopes[id] = fw;
    defaultNormWeights[id] = fw;
  });

  if (oosSteps.length < 4) {
    return {
      weights: defaultNormWeights,
      rawSlopes: defaultSlopes,
      shrinkageAlpha: 0.5,
      intercept: 0,
      predictEnsemble: (modelProbs, min, max, k) => {
        const raw: Record<number, number> = {};
        for (let b = min; b <= max; b++) {
          let zSum = 0;
          for (const id of META_MODEL_ORDER) {
            zSum += defaultSlopes[id] * (logit(modelProbs[id]?.[b] ?? p0) - baseLogit);
          }
          raw[b] = sigmoid(baseLogit + 0.5 * zSum);
        }
        return normalizeBallProbabilities(raw, min, max, k);
      },
    };
  }

  // Build centered logit matrix Z[i][m] = logit(p_m) - logit(p0)
  const nSamples = oosSteps.length * domainSize;
  const Z: Float64Array[] = new Array(nSamples);
  const Y = new Uint8Array(nSamples);
  let rowIdx = 0;
  for (let s = 0; s < oosSteps.length; s++) {
    const step = oosSteps[s];
    for (let b = minimum; b <= maximum; b++) {
      const vec = new Float64Array(kModels);
      for (let m = 0; m < kModels; m++) {
        const p = step.modelProbs[META_MODEL_ORDER[m]]?.[b] ?? p0;
        vec[m] = logit(p) - baseLogit;
      }
      Z[rowIdx] = vec;
      Y[rowIdx] = step.actualSet.has(b) ? 1 : 0;
      rowIdx++;
    }
  }

  // Split 65/35 cleanly on draw boundaries inside OOS meta-fit window (up to 336 OOS draws) for Exact Newton-Raphson Elastic-Net Meta-Stacking
  const splitDraw = Math.max(2, Math.floor(oosSteps.length * 0.65));
  const metaSplit = splitDraw * domainSize;
  const hasVal = oosSteps.length - splitDraw >= 1;

  // Variance-normalized column metrics so Newton IRLS penalizes model risk equally in log-odds space
  const colVars = new Float64Array(kModels);
  const colStds = new Float64Array(kModels);
  const endStat = hasVal ? metaSplit : nSamples;
  for (let m = 0; m < kModels; m++) {
    let s2 = 0;
    for (let i = 0; i < endStat; i++) s2 += Z[i][m] * Z[i][m];
    colVars[m] = Math.max(1e-5, s2 / Math.max(1, endStat));
    colStds[m] = Math.sqrt(colVars[m]);
  }

  const gMeta = new Array<number>(kModels + 1).fill(0);
  const hMeta: number[][] = Array.from({ length: kModels + 1 }, () => new Array<number>(kModels + 1).fill(0));

  // Solve directly in raw logit space Z with variance-scaled L1/L2 penalties + non-negative active set + bounded amplitude
  const solveElasticNet = (endRow: number, l1: number, l2: number): { w: Float64Array; b0: number } => {
    const dim = kModels + 1; // [b0, w_0 .. w_6]
    const wVec = new Float64Array(dim);
    const active = new Uint8Array(kModels).fill(1);
    const nFit = Math.max(1, endRow);
    const l2Scaled = l2 * nFit;
    const l1Scaled = l1 * nFit;

    for (let iter = 0; iter < 5; iter++) {
      gMeta.fill(0);
      for (let a = 0; a < dim; a++) hMeta[a].fill(0);

      for (let i = 0; i < nFit; i++) {
        const zi = Z[i];
        let lin = baseLogit + wVec[0];
        for (let m = 0; m < kModels; m++) {
          if (active[m]) lin += wVec[m + 1] * zi[m];
        }
        const p = sigmoid(lin);
        const err = p - Y[i];
        const wt = Math.max(1e-4, p * (1 - p));
        gMeta[0] += err;
        hMeta[0][0] += wt;

        for (let m = 0; m < kModels; m++) {
          if (!active[m]) continue;
          const zm = zi[m];
          gMeta[m + 1] += err * zm;
          hMeta[0][m + 1] += wt * zm;
          const wtZm = wt * zm;
          for (let k = m; k < kModels; k++) {
            if (active[k]) hMeta[m + 1][k + 1] += wtZm * zi[k];
          }
        }
      }

      hMeta[0][0] += Math.max(2.0, nFit * 0.05);
      gMeta[0] += Math.max(2.0, nFit * 0.05) * wVec[0];

      for (let m = 0; m < kModels; m++) {
        hMeta[m + 1][0] = hMeta[0][m + 1];
        if (!active[m]) {
          gMeta[m + 1] = 0;
          hMeta[m + 1][m + 1] = 1;
          for (let k = 0; k < dim; k++) {
            if (k !== m + 1) {
              hMeta[m + 1][k] = 0;
              hMeta[k][m + 1] = 0;
            }
          }
          hMeta[0][m + 1] = 0;
          hMeta[m + 1][0] = 0;
        } else {
          // Regularize on standardized variance scale so small-variance models aren't over-amplified or zeroed
          const penScale = colVars[m];
          gMeta[m + 1] += l2Scaled * penScale * wVec[m + 1] + l1Scaled * colStds[m];
          hMeta[m + 1][m + 1] += l2Scaled * penScale + 1e-2;
          for (let k = 0; k < m; k++) hMeta[m + 1][k + 1] = hMeta[k + 1][m + 1];
        }
      }

      const step = solveLinearSystem(hMeta, gMeta);
      let dropped = false;
      wVec[0] = Math.max(-0.25, Math.min(0.25, wVec[0] - step[0]));
      for (let m = 0; m < kModels; m++) {
        if (!active[m]) continue;
        const cand = wVec[m + 1] - step[m + 1];
        if (cand <= 0) {
          wVec[m + 1] = 0;
          active[m] = 0;
          dropped = true;
        } else {
          wVec[m + 1] = Math.min(1.25, cand);
        }
      }
      if (!dropped && iter >= 2) {
        // KKT optimality check: re-activate any dropped variable whose negative gradient beats L1 threshold
        let bestReact = -1;
        let maxViolation = 1e-3;
        for (let m = 0; m < kModels; m++) {
          if (active[m]) continue;
          let gInact = 0;
          for (let i = 0; i < nFit; i++) {
            const zi = Z[i];
            let lin = baseLogit + wVec[0];
            for (let j = 0; j < kModels; j++) {
              if (active[j]) lin += wVec[j + 1] * zi[j];
            }
            gInact += (sigmoid(lin) - Y[i]) * zi[m];
          }
          const viol = -gInact - l1Scaled * colStds[m];
          if (viol > maxViolation) {
            maxViolation = viol;
            bestReact = m;
          }
        }
        if (bestReact >= 0) {
          active[bestReact] = 1;
          continue;
        }
        let maxStep = 0;
        for (let a = 0; a < dim; a++) maxStep = Math.max(maxStep, Math.abs(step[a]));
        if (maxStep < 1e-4) break;
      }
    }

    const w = new Float64Array(kModels);
    let wSum = 0;
    for (let m = 0; m < kModels; m++) {
      w[m] = Math.max(0, wVec[m + 1]);
      wSum += w[m];
    }
    // Constrain total linear combination amplitude <= 1.35 to guarantee zero variance explosion
    if (wSum > 1.35) {
      const sc = 1.35 / wSum;
      for (let m = 0; m < kModels; m++) w[m] *= sc;
    }
    return { w, b0: wVec[0] };
  };

  const alphaGrid = [0.08, 0.14, 0.22, 0.32, 0.45, 0.62, 0.8, 1.0];
  let bestL1 = 0.00005;
  let bestL2 = 2.2;
  let bestAlpha = 0.32;
  let bestValLL = Infinity;

  if (hasVal) {
    const valLogits = new Float64Array(nSamples - metaSplit);
    for (const [l1, l2] of [
      [0.0, 0.25],
      [0.00005, 0.8],
      [0.0001, 2.2],
      [0.0, 5.5],
      [0.0, 12.0],
    ]) {
      const { w: wCand, b0: bCand } = solveElasticNet(metaSplit, l1, l2);
      for (const alpha of alphaGrid) {
        for (let s = splitDraw; s < oosSteps.length; s++) {
          const drawOff = (s - splitDraw) * domainSize;
          const rowBase = s * domainSize;
          for (let b = 0; b < domainSize; b++) {
            const zi = Z[rowBase + b];
            let lin = 0;
            for (let m = 0; m < kModels; m++) lin += wCand[m] * zi[m];
            valLogits[drawOff + b] = baseLogit + alpha * (bCand + lin);
          }
          const shift = computeDrawLogitShift(valLogits, drawOff, drawOff + domainSize, numbersDrawn);
          for (let b = 0; b < domainSize; b++) valLogits[drawOff + b] += shift;
        }
        let vLL = 0;
        for (let i = 0; i < valLogits.length; i++) {
          vLL += bceLoss(sigmoid(valLogits[i]), Y[metaSplit + i]);
        }
        vLL /= Math.max(1, valLogits.length);
        if (vLL < bestValLL - 1e-7) {
          bestValLL = vLL;
          bestL1 = l1;
          bestL2 = l2;
          bestAlpha = alpha;
        }
      }
    }
  }

  const finalFit = solveElasticNet(nSamples, bestL1, bestL2);
  const rawSlopes = {} as Record<IndividualModelId, number>;
  const weights = {} as Record<IndividualModelId, number>;
  let slopeSum = 0;
  for (let m = 0; m < kModels; m++) {
    const s = Math.max(0, finalFit.w[m]);
    rawSlopes[META_MODEL_ORDER[m]] = s;
    slopeSum += s;
  }

  if (slopeSum <= 1e-4) {
    for (let m = 0; m < kModels; m++) {
      const id = META_MODEL_ORDER[m];
      const fw = fallbackWeights?.[id] ?? parseFloat((1 / kModels).toFixed(4));
      weights[id] = fw;
      rawSlopes[id] = fw * 0.75;
    }
    if (hasVal) {
      let fbBestLL = Infinity;
      let fbBestAlpha = 0.22;
      const fbLogits = new Float64Array(nSamples - metaSplit);
      for (const alpha of [0.08, 0.14, 0.22, 0.35, 0.5, 0.7]) {
        for (let s = splitDraw; s < oosSteps.length; s++) {
          const drawOff = (s - splitDraw) * domainSize;
          const rowBase = s * domainSize;
          for (let b = 0; b < domainSize; b++) {
            const zi = Z[rowBase + b];
            let lin = 0;
            for (let m = 0; m < kModels; m++) lin += rawSlopes[META_MODEL_ORDER[m]] * zi[m];
            fbLogits[drawOff + b] = baseLogit + alpha * lin;
          }
          const shift = computeDrawLogitShift(fbLogits, drawOff, drawOff + domainSize, numbersDrawn);
          for (let b = 0; b < domainSize; b++) fbLogits[drawOff + b] += shift;
        }
        let ll = 0;
        for (let i = 0; i < fbLogits.length; i++) ll += bceLoss(sigmoid(fbLogits[i]), Y[metaSplit + i]);
        ll /= Math.max(1, fbLogits.length);
        if (ll < fbBestLL - 1e-7) {
          fbBestLL = ll;
          fbBestAlpha = alpha;
        }
      }
      bestAlpha = fbBestAlpha;
    } else {
      bestAlpha = 0.32;
    }
  } else {
    for (let m = 0; m < kModels; m++) {
      const id = META_MODEL_ORDER[m];
      weights[id] = parseFloat((rawSlopes[id] / slopeSum).toFixed(4));
    }
  }

  const intercept = finalFit.b0 * bestAlpha;

  return {
    weights,
    rawSlopes,
    shrinkageAlpha: bestAlpha,
    intercept,
    predictEnsemble: (modelProbs, min, max, k) => {
      const raw: Record<number, number> = {};
      for (let b = min; b <= max; b++) {
        let lin = 0;
        for (let m = 0; m < kModels; m++) {
          const id = META_MODEL_ORDER[m];
          const p = modelProbs[id]?.[b] ?? p0;
          lin += rawSlopes[id] * (logit(p) - baseLogit);
        }
        raw[b] = sigmoid(baseLogit + bestAlpha * (finalFit.b0 + lin));
      }
      return normalizeBallProbabilities(raw, min, max, k);
    },
  };
}

export function trainRealMlSuite(
  timeline: CausalFeatureTimeline,
  trainEnd: number,
  minimum: number,
  maximum: number,
  numbersDrawn: number
): TrainedRealMlEnsemble {
  const domainSize = Math.max(1, maximum - minimum + 1);
  const p0 = Math.min(0.99, Math.max(0.001, numbersDrawn / domainSize));

  // Expand causal base training lookback up to 320 draws (~16,000 ball-draw rows)
  const trainStart = Math.max(3, trainEnd - 320);
  const rawSamples: CausalSample[] = [];
  const rawSeqSamples: SequenceStepSample[] = [];

  for (let t = trainStart; t < trainEnd; t++) {
    const featMap = timeline.samplesByDraw.get(t);
    const seqMap = timeline.seqByDraw.get(t);
    const tgt = timeline.targetsByDraw.get(t);
    if (!featMap || !seqMap || !tgt) continue;
    for (let b = minimum; b <= maximum; b++) {
      const fv = featMap.get(b);
      const sq = seqMap.get(b);
      if (!fv || !sq) continue;
      const yVal = tgt.has(b) ? 1 : 0;
      rawSamples.push({ drawIdx: t, ball: b, features: fv, label: yVal });
      rawSeqSamples.push({ drawIdx: t, ball: b, seq: sq, label: yVal });
    }
  }

  const scaler = fitFeatureScaler(rawSamples);
  const Xscaled = rawSamples.map((s) => scaler.transform(s.features));
  const Xraw = rawSamples.map((s) => s.features);
  const yArr = new Uint8Array(rawSamples.length);
  const drawIdArr = new Int32Array(rawSamples.length);
  const dirCumCounts = new Float64Array(rawSamples.length);
  const dirStepCounts = new Float64Array(rawSamples.length);
  for (let i = 0; i < rawSamples.length; i++) {
    const smp = rawSamples[i];
    yArr[i] = smp.label;
    drawIdArr[i] = smp.drawIdx;
    const dState = timeline.dirichletStateByDraw.get(smp.drawIdx);
    dirCumCounts[i] = dState?.cumCounts[smp.ball] || 0;
    dirStepCounts[i] = dState?.stepCount || smp.drawIdx;
  }

  const xgbModel = trainRealXgboost(Xscaled, yArr, drawIdArr, p0);
  const transModel = trainRealTransformer(rawSeqSamples, scaler, yArr, p0);
  const lstmModel = trainRealLstm(rawSeqSamples, scaler, yArr, p0);
  const spectralModel = trainSpectralRidgeLogistic(Xscaled, yArr, drawIdArr, p0);
  const copulaModel = trainGaussianCopulaClassifier(Xraw, yArr, p0);
  const markovModel = trainMarkovOptimizer(timeline, trainEnd, minimum, maximum, numbersDrawn);
  const dirichletModel = trainDirichletHazardMle(Xscaled, yArr, dirCumCounts, dirStepCounts, p0, domainSize);

  const predictFromSnapshot = (
    snap: NextDrawFeatureSnapshot
  ): Record<IndividualModelId, Record<number, number>> => {
    const rawT: Record<number, number> = {};
    const rawX: Record<number, number> = {};
    const rawL: Record<number, number> = {};
    const rawS: Record<number, number> = {};
    const rawC: Record<number, number> = {};
    const rawD: Record<number, number> = {};

    for (let b = minimum; b <= maximum; b++) {
      const fRaw = snap.featuresByBall.get(b) || new Float64Array(FEATURE_DIM);
      const fSc = scaler.transform(fRaw);
      const sqRaw = snap.seqByBall.get(b) || Array.from({ length: SEQ_LEN }, () => fRaw);
      const sqSc = sqRaw.map((v) => scaler.transform(v));

      rawX[b] = xgbModel.predictProb(fSc);
      rawT[b] = transModel.predictProb(sqSc);
      rawL[b] = lstmModel.predictProb(sqSc);
      rawS[b] = spectralModel.predictProb(fSc);
      rawC[b] = copulaModel.predictProb(fRaw);
      rawD[b] = dirichletModel.predictProb(
        fSc,
        snap.dirichletState.cumCounts[b] || 0,
        snap.dirichletState.lags[b] || snap.dirichletState.stepCount,
        snap.dirichletState.stepCount
      );
    }

    return {
      transformer: normalizeBallProbabilities(rawT, minimum, maximum, numbersDrawn),
      xgboost: normalizeBallProbabilities(rawX, minimum, maximum, numbersDrawn),
      lstm: normalizeBallProbabilities(rawL, minimum, maximum, numbersDrawn),
      markov: markovModel.predictFromRows(snap.markovO1, snap.markovO2, snap.dirichletState.stepCount),
      spectral_wave: normalizeBallProbabilities(rawS, minimum, maximum, numbersDrawn),
      copula_flow: normalizeBallProbabilities(rawC, minimum, maximum, numbersDrawn),
      dirichlet_poisson: normalizeBallProbabilities(rawD, minimum, maximum, numbersDrawn),
    };
  };

  const predictDrawFromTimeline = (
    stepIdx: number,
    isNextDraw = false
  ): Record<IndividualModelId, Record<number, number>> =>
    predictFromSnapshot({
      featuresByBall: isNextDraw
        ? timeline.nextFeatures
        : timeline.samplesByDraw.get(stepIdx) || timeline.nextFeatures,
      seqByBall: isNextDraw
        ? timeline.nextSeq
        : timeline.seqByDraw.get(stepIdx) || timeline.nextSeq,
      markovO1: isNextDraw
        ? timeline.nextMarkovO1
        : timeline.markovO1ByDraw.get(stepIdx) || timeline.nextMarkovO1,
      markovO2: isNextDraw
        ? timeline.nextMarkovO2
        : timeline.markovO2ByDraw.get(stepIdx) || timeline.nextMarkovO2,
      dirichletState: isNextDraw
        ? timeline.nextDirichletState
        : timeline.dirichletStateByDraw.get(stepIdx) || timeline.nextDirichletState,
    });

  return {
    predictDrawFromTimeline,
    predictFromSnapshot,
    diagnostics: {
      transformer: transModel.diag,
      xgboost: xgbModel.diag,
      lstm: lstmModel.diag,
      markov: markovModel.diag,
      spectral_wave: spectralModel.diag,
      copula_flow: copulaModel.diag,
      dirichlet_poisson: dirichletModel.diag,
    },
  };
}

const TIMELINE_CACHE = new Map<string, CausalFeatureTimeline>();
const SUITE_CACHE = new Map<string, TrainedRealMlEnsemble>();

export function buildDrawsSignature(
  validDraws: { drawIndex: number; nums: number[] }[],
  minimum: number,
  maximum: number,
  numbersDrawn: number
): string {
  const n = validDraws.length;
  const first = n > 0 ? validDraws[0].nums.join('-') : '';
  const mid = n > 2 ? validDraws[Math.floor(n / 2)].nums.join('-') : '';
  const last = n > 0 ? validDraws[n - 1].nums.join('-') : '';
  return `${minimum}:${maximum}:${numbersDrawn}:${n}:${first}|${mid}|${last}`;
}

export function getCachedTimeline(
  validDraws: { drawIndex: number; nums: number[] }[],
  minimum: number,
  maximum: number,
  numbersDrawn: number
): { signature: string; timeline: CausalFeatureTimeline } {
  const signature = buildDrawsSignature(validDraws, minimum, maximum, numbersDrawn);
  const hit = TIMELINE_CACHE.get(signature);
  if (hit) return { signature, timeline: hit };

  const timeline = buildCausalFeatureTimeline(validDraws, minimum, maximum, numbersDrawn);
  if (TIMELINE_CACHE.size >= 16) {
    const firstKey = TIMELINE_CACHE.keys().next().value;
    if (firstKey) TIMELINE_CACHE.delete(firstKey);
  }
  TIMELINE_CACHE.set(signature, timeline);
  return { signature, timeline };
}

export function getCachedTrainedMlSuite(
  signature: string,
  timeline: CausalFeatureTimeline,
  trainEnd: number,
  minimum: number,
  maximum: number,
  numbersDrawn: number
): TrainedRealMlEnsemble {
  const key = `${signature}::trainEnd=${trainEnd}`;
  const hit = SUITE_CACHE.get(key);
  if (hit) return hit;

  const trained = trainRealMlSuite(timeline, trainEnd, minimum, maximum, numbersDrawn);
  if (SUITE_CACHE.size >= 36) {
    const firstKey = SUITE_CACHE.keys().next().value;
    if (firstKey) SUITE_CACHE.delete(firstKey);
  }
  SUITE_CACHE.set(key, trained);
  return trained;
}

export function peekCachedTrainedMlSuite(
  signature: string,
  trainEnd: number
): TrainedRealMlEnsemble | null {
  return SUITE_CACHE.get(`${signature}::trainEnd=${trainEnd}`) || null;
}

