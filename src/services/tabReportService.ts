import type {
  AlphaDualBandResult,
  BacktestStudyReport,
  CalibrationMethod,
  CycleNetConfig,
  CycleNetTrainingResult,
  Draw,
  EnsembleStrategy,
  FullPipelineExecutionResult,
  Lottery,
  Pool,
  PredictionResult,
  Ruleset,
  SecondPoolMetrics,
} from '../types/lottery';
import {
  calculateFrequency,
  calculateInformationTheoreticMetrics,
  calculateNumberDelays,
  calculateSecondPoolMetrics,
  calculateStatisticalStructure,
  executeFullPipeline,
  executeFullPipelineForPool,
  generateAlphaDualBandAnalysis,
  generateCandidatePredictions,
  mineAssociationRules,
  runKMeansClustering,
  runWalkForwardBacktest,
} from './lottoEngine';
import {
  DEFAULT_CYCLENET_CONFIG,
  computeCycleNoiseDiagnostics,
  getCachedCycleNetSession,
  selectCycleNetPortfolio,
  setCachedCycleNetSession,
  trainCycleNeuralNetwork,
} from './cycleNeuralEngine';

export type TabReportId = 'dashboard' | 'alpha_lab' | 'neural_net' | 'backtest' | 'charts' | 'history';

export interface TabReportOption {
  rank: number;
  label: string;
  primaryNumbers: number[];
  bonusNumbers?: number[];
  complementaryNumber?: number;
  reintegro?: number;
  sum: number;
  parity: string;
  scoreLabel: string;
  scoreValue: string;
  probabilityLabel: string;
  probabilityValue: string;
  detailNote?: string;
}

export interface TabReportMetric {
  label: string;
  value: string;
  hint?: string;
}

export interface TabReportData {
  tabId: TabReportId;
  tabTitle: string;
  tabSubtitle: string;
  lotteryId: string;
  lotteryName: string;
  rulesetLabel: string;
  drawsCount: number;
  generatedAt: string;
  bestHeadline: string;
  bestSummary: string;
  bestOption: TabReportOption | null;
  options: TabReportOption[];
  metrics: TabReportMetric[];
  methodologyNote: string;
}

export interface MasterReportBundle {
  lotteryId: string;
  lotteryName: string;
  rulesetLabel: string;
  drawsCount: number;
  generatedAt: string;
  tabs: TabReportData[];
}

export const TAB_REPORT_META: Record<TabReportId, { title: string; shortTitle: string; subtitle: string }> = {
  dashboard: {
    title: 'Dashboard — Motor Estocástico (6 Pasos y 7 Modelos)',
    shortTitle: 'Dashboard',
    subtitle: 'Ensemble calibrado con filtro gaussiano, paridad e información de Shannon',
  },
  alpha_lab: {
    title: 'Alpha Lab — Motor Dual-Band y Cobertura Wheeling',
    shortTitle: 'Alpha Lab',
    subtitle: 'Partición Top 20% (Bando 1) + Banda Exterior (Bando 2) con poda activa de cola fría',
  },
  neural_net: {
    title: 'Red Neuronal CycleNet — Ciclos, Ruido FDR y EV',
    shortTitle: 'Red Neuronal',
    subtitle: 'Encoder por número + Multi-Head Attention causal + Wheeling t-si-m y Anti-Popularidad',
  },
  backtest: {
    title: 'Backtest Walk-Forward — Validación Fuera de Muestra (OOS)',
    shortTitle: 'Backtest',
    subtitle: 'Auditoría cronológica sin fuga futura: récord OOS, deciles y bloque Top-12',
  },
  charts: {
    title: 'Gráficas y Estadística Descriptiva',
    shortTitle: 'Gráficas',
    subtitle: 'Síntesis Top 5 por Frecuencias (Z-Score), Retardos, Apriori Lift, K-Means y Gaussiana',
  },
  history: {
    title: 'Historial de Sorteos y Consenso Empírico',
    shortTitle: 'Historial',
    subtitle: 'Integridad del archivo histórico, últimos sorteos reales y ventanas temporales',
  },
};

function getPoolsFromRuleset(ruleset: Ruleset): {
  primaryPool: Pool;
  bonusPool?: Pool;
  compPool?: Pool;
  reintegroPool?: Pool;
} {
  const primaryPool = ruleset.pools[0] || {
    pool_id: 'main',
    kind: 'primary',
    minimum: 1,
    maximum: 50,
    numbers_drawn: 5,
    allow_replacement: false,
  };
  const bonusPool = ruleset.pools.find(
    (p) => p.pool_id === 'bonus' || p.pool_id === 'estrellas' || p.kind === 'bonus'
  );
  const compPool = ruleset.pools.find(
    (p) => p.pool_id === 'complementario' || p.kind === 'supplementary'
  );
  const reintegroPool = ruleset.pools.find(
    (p) => p.pool_id === 'reintegro' || p.kind === 'reintegro'
  );
  return { primaryPool, bonusPool, compPool, reintegroPool };
}

export function formatRulesetLabel(ruleset: Ruleset): string {
  const { primaryPool, bonusPool, compPool, reintegroPool } = getPoolsFromRuleset(ruleset);
  const parts: string[] = [
    `${primaryPool.numbers_drawn}/${primaryPool.maximum - primaryPool.minimum + 1} [${primaryPool.minimum}-${primaryPool.maximum}]`,
  ];
  if (bonusPool) {
    parts.push(
      `+${bonusPool.numbers_drawn}/${bonusPool.maximum - bonusPool.minimum + 1} [${bonusPool.minimum}-${bonusPool.maximum}]`
    );
  }
  if (compPool) parts.push(`+Comp(${compPool.minimum}-${compPool.maximum})`);
  if (reintegroPool) parts.push(`+Reint(${reintegroPool.minimum}-${reintegroPool.maximum})`);
  return parts.join(' ');
}

function calcSum(nums: number[]): number {
  return nums.reduce((acc, n) => acc + n, 0);
}

function calcParity(nums: number[]): string {
  const even = nums.filter((n) => n % 2 === 0).length;
  const odd = nums.length - even;
  return `${even}P / ${odd}I`;
}

function fillValidCombo(
  seedNumbers: number[],
  fallbackRanked: number[],
  kDrawn: number,
  minVal: number,
  maxVal: number
): number[] {
  const picked: number[] = [];
  const seen = new Set<number>();

  for (const n of seedNumbers) {
    if (Number.isInteger(n) && n >= minVal && n <= maxVal && !seen.has(n)) {
      seen.add(n);
      picked.push(n);
      if (picked.length === kDrawn) break;
    }
  }
  if (picked.length < kDrawn) {
    for (const n of fallbackRanked) {
      if (Number.isInteger(n) && n >= minVal && n <= maxVal && !seen.has(n)) {
        seen.add(n);
        picked.push(n);
        if (picked.length === kDrawn) break;
      }
    }
  }
  if (picked.length < kDrawn) {
    for (let n = minVal; n <= maxVal && picked.length < kDrawn; n++) {
      if (!seen.has(n)) {
        seen.add(n);
        picked.push(n);
      }
    }
  }
  return picked.sort((a, b) => a - b);
}

function rotateBonusFromPool(
  rankedBonus: number[],
  bonusCount: number,
  optionIdx: number,
  bonusPool?: Pool
): number[] | undefined {
  if (!bonusPool || bonusCount <= 0) return undefined;
  const minB = bonusPool.minimum;
  const maxB = bonusPool.maximum;
  const fullPool = rankedBonus.length > 0
    ? rankedBonus
    : Array.from({ length: maxB - minB + 1 }, (_, i) => minB + i);

  const topPool = fullPool.slice(0, Math.min(fullPool.length, Math.max(bonusCount + 2, 5)));
  const selected: number[] = [];
  const used = new Set<number>();

  for (let i = 0; i < bonusCount && topPool.length > 0; i++) {
    const candidate = topPool[(optionIdx + i) % topPool.length];
    if (!used.has(candidate)) {
      used.add(candidate);
      selected.push(candidate);
    }
  }
  for (const n of fullPool) {
    if (selected.length >= bonusCount) break;
    if (!used.has(n)) {
      used.add(n);
      selected.push(n);
    }
  }
  return selected.sort((a, b) => a - b);
}

function buildExtraPoolRankings(
  draws: Draw[],
  ruleset: Ruleset,
  secondPoolMetrics: SecondPoolMetrics | null
): {
  rankedBonus: number[];
  topComp?: number;
  topReintegro?: number;
} {
  const { bonusPool, compPool, reintegroPool } = getPoolsFromRuleset(ruleset);
  let rankedBonus: number[] = [];
  if (bonusPool && secondPoolMetrics && secondPoolMetrics.frequencies.length > 0) {
    rankedBonus = [...secondPoolMetrics.frequencies]
      .sort((a, b) => b.count - a.count || a.number - b.number)
      .map((f) => f.number);
  } else if (bonusPool) {
    rankedBonus = Array.from(
      { length: bonusPool.maximum - bonusPool.minimum + 1 },
      (_, i) => bonusPool.minimum + i
    );
  }

  let topComp: number | undefined;
  if (compPool && draws.length > 0) {
    const freq = calculateFrequency(
      draws,
      compPool.pool_id,
      compPool.minimum,
      compPool.maximum,
      compPool.numbers_drawn
    );
    topComp = [...freq].sort((a, b) => b.count - a.count)[0]?.number ?? compPool.minimum;
  }

  let topReintegro: number | undefined;
  if (reintegroPool && draws.length > 0) {
    const freq = calculateFrequency(
      draws,
      reintegroPool.pool_id,
      reintegroPool.minimum,
      reintegroPool.maximum,
      reintegroPool.numbers_drawn
    );
    topReintegro = [...freq].sort((a, b) => b.count - a.count)[0]?.number ?? reintegroPool.minimum;
  }

  return { rankedBonus, topComp, topReintegro };
}

function impliedJointProb(
  primaryNumbers: number[],
  probMap: Record<number, number>,
  kDrawn: number,
  domainSize: number
): number {
  let prod = 1;
  const fallback = kDrawn / Math.max(1, domainSize);
  for (const n of primaryNumbers) {
    const p = Math.min(0.95, Math.max(1e-4, probMap[n] ?? fallback));
    prod *= p;
  }
  return prod;
}

function formatProbPct(prob: number): string {
  if (!Number.isFinite(prob) || prob <= 0) return '0.0000%';
  const pct = prob * 100;
  if (pct >= 0.01) return `${pct.toFixed(4)}%`;
  return `${pct.toExponential(2)}%`;
}

// ---------------------------------------------------------------------------
// 1. DASHBOARD REPORT
// ---------------------------------------------------------------------------
export function buildDashboardTabReport(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
  prediction?: PredictionResult | null;
  pipelineResult?: FullPipelineExecutionResult | null;
  calibrationMethod?: CalibrationMethod;
  ensembleStrategy?: EnsembleStrategy;
}): TabReportData {
  const { lottery, draws, ruleset } = params;
  const calibrationMethod = params.calibrationMethod ?? 'isotonic';
  const ensembleStrategy = params.ensembleStrategy ?? 'hierarchical_residual';
  const { primaryPool, bonusPool } = getPoolsFromRuleset(ruleset);

  const prediction =
    params.prediction && (params.prediction.pools[primaryPool.pool_id]?.candidates.length || 0) >= 5
      ? params.prediction
      : generateCandidatePredictions(draws, ruleset, 5);

  const pipeline =
    params.pipelineResult ||
    executeFullPipeline(draws, ruleset, calibrationMethod, 5, ensembleStrategy);

  const infoMetrics = calculateInformationTheoreticMetrics(
    draws,
    primaryPool.pool_id,
    primaryPool.minimum,
    primaryPool.maximum,
    primaryPool.numbers_drawn
  );
  const secondPoolMetrics = calculateSecondPoolMetrics(draws, ruleset);
  const { rankedBonus, topComp, topReintegro } = buildExtraPoolRankings(draws, ruleset, secondPoolMetrics);

  const rawCandidates = prediction.pools[primaryPool.pool_id]?.candidates || [];
  const ensembleRec = pipeline.primaryExecution.step6Report.recommendedPrimaryNumbers || [];
  const fusedProbs = pipeline.primaryExecution.step3Ensemble.fusedProbabilities || {};
  const rankedByEnsemble = Object.entries(fusedProbs)
    .map(([num, p]) => ({ num: Number(num), p }))
    .sort((a, b) => b.p - a.p)
    .map((x) => x.num);

  const options: TabReportOption[] = [];
  const usedKeys = new Set<string>();

  for (let i = 0; i < Math.min(5, rawCandidates.length); i++) {
    const c = rawCandidates[i];
    const nums = [...c.numbers].sort((a, b) => a - b);
    usedKeys.add(nums.join('-'));
    options.push({
      rank: i + 1,
      label: i === 0 ? 'Mejor Candidato Multi-Criterio' : `Candidato Rank #${i + 1}`,
      primaryNumbers: nums,
      bonusNumbers:
        c.bonusNumbers && c.bonusNumbers.length > 0
          ? c.bonusNumbers
          : rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, i, bonusPool),
      complementaryNumber: c.complementaryNumber ?? topComp,
      reintegro: c.reintegro ?? topReintegro,
      sum: c.sum ?? calcSum(nums),
      parity: c.parity ?? calcParity(nums),
      scoreLabel: 'Score Compuesto',
      scoreValue: c.score.toFixed(3),
      probabilityLabel: 'P(Implícita)',
      probabilityValue: formatProbPct(c.model_implied_combination_probability),
      detailNote:
        i === 0 && ensembleRec.length === primaryPool.numbers_drawn
          ? `Consenso Pipeline 6 Pasos: [${ensembleRec.join(', ')}]`
          : `Suma ${c.sum ?? calcSum(nums)} · Gauss ${c.gaussianSumScore?.toFixed(2) ?? '-'}`,
    });
  }

  // Guarantee exactly 5 options if fewer than 5 were produced
  let fallbackSeed = 0;
  while (options.length < 5 && rankedByEnsemble.length >= primaryPool.numbers_drawn) {
    const candidateNums = fillValidCombo(
      rankedByEnsemble.slice(fallbackSeed, fallbackSeed + primaryPool.numbers_drawn + 2),
      rankedByEnsemble,
      primaryPool.numbers_drawn,
      primaryPool.minimum,
      primaryPool.maximum
    );
    const key = candidateNums.join('-');
    fallbackSeed++;
    if (!usedKeys.has(key)) {
      usedKeys.add(key);
      const idx = options.length;
      const prob = impliedJointProb(
        candidateNums,
        fusedProbs,
        primaryPool.numbers_drawn,
        primaryPool.maximum - primaryPool.minimum + 1
      );
      options.push({
        rank: idx + 1,
        label: `Ensemble Alternativo #${idx + 1}`,
        primaryNumbers: candidateNums,
        bonusNumbers: rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, idx, bonusPool),
        complementaryNumber: topComp,
        reintegro: topReintegro,
        sum: calcSum(candidateNums),
        parity: calcParity(candidateNums),
        scoreLabel: 'Score Ensemble',
        scoreValue: (pipeline.primaryExecution.step6Report.confidenceScore - idx * 2.1).toFixed(1),
        probabilityLabel: 'P(Implícita)',
        probabilityValue: formatProbPct(prob),
        detailNote: `Derivado de probabilidades calibradas (${calibrationMethod})`,
      });
    }
    if (fallbackSeed > 25) break;
  }

  const ens = pipeline.primaryExecution.step3Ensemble;
  const cal = pipeline.primaryExecution.step5Calibration;
  const funnel = pipeline.primaryExecution.step4Funnel;
  const bestOption = options[0] || null;

  return {
    tabId: 'dashboard',
    tabTitle: TAB_REPORT_META.dashboard.title,
    tabSubtitle: TAB_REPORT_META.dashboard.subtitle,
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    bestHeadline: bestOption
      ? `Mejor Predicción Dashboard (#1): ${bestOption.primaryNumbers.join(' - ')}`
      : 'Sin combinaciones suficientes',
    bestSummary: `Estrategia activa: ${ens.strategyName} con calibración ${cal.method}. Entropía de Shannon ${infoMetrics.shannonEntropy.toFixed(3)} bits (${infoMetrics.regimeState}).`,
    bestOption,
    options,
    metrics: [
      { label: 'Log-Loss Ensemble', value: ens.logLoss.toFixed(5), hint: `Uniforme: ${ens.uniformBaseline?.logLoss.toFixed(5) ?? '-'}` },
      { label: 'Brier Score', value: ens.brierScore.toFixed(5) },
      { label: 'ECE Calibrado', value: cal.eceAfter.toFixed(5), hint: `Ganancia: ${cal.calibrationGain.toFixed(1)}%` },
      { label: 'Entropía Shannon', value: `${infoMetrics.shannonEntropy.toFixed(3)} bits` },
      { label: 'Régimen Sistema', value: infoMetrics.regimeState },
      { label: 'Reducción Embudo', value: `${funnel.reductionRate.toFixed(1)}%` },
    ],
    methodologyNote:
      'Los 5 candidatos combinan probabilidades marginales calibradas (7 modelos: Transformer, XGBoost, LSTM, Markov, Spectral, Copula y Dirichlet-Poisson) filtradas por campana gaussiana, paridad y densidad estructural.',
  };
}

// ---------------------------------------------------------------------------
// 2. ALPHA LAB REPORT
// ---------------------------------------------------------------------------
export function buildAlphaLabTabReport(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
  alphaResult?: AlphaDualBandResult | null;
  strategy?: '3_top_2_ext' | '2_top_3_ext';
  ensembleStrategy?: EnsembleStrategy;
}): TabReportData {
  const { lottery, draws, ruleset } = params;
  const strategy = params.strategy ?? '3_top_2_ext';
  const ensembleStrategy = params.ensembleStrategy ?? 'deep_covariance_attention';

  const result =
    params.alphaResult ||
    generateAlphaDualBandAnalysis(draws, ruleset, strategy, ensembleStrategy);

  const top5 = result.topCandidateCombos.slice(0, 5);
  const options: TabReportOption[] = top5.map((c, idx) => ({
    rank: idx + 1,
    label: idx === 0 ? `Combinación Más Asertiva (${c.zoneFootprint})` : `Opción Dual-Band #${idx + 1} (${c.zoneFootprint})`,
    primaryNumbers: [...c.primaryNumbers].sort((a, b) => a - b),
    bonusNumbers: c.bonusNumbers ? [...c.bonusNumbers].sort((a, b) => a - b) : undefined,
    sum: c.totalSum,
    parity: c.parity,
    scoreLabel: 'Asertividad',
    scoreValue: c.assertiveScore.toFixed(3),
    probabilityLabel: 'Confianza / P',
    probabilityValue: `${c.confidenceIndex.toFixed(1)} (${formatProbPct(c.jointProbability)})`,
    detailNote: `Bando 1: ${c.bando1Count} · Bando 2: ${c.bando2Count} · Z-Suma: ${c.sumZScore.toFixed(2)}`,
  }));

  const bestOption = options[0] || null;
  const topPair = result.topCooccurringPairs?.[0];

  return {
    tabId: 'alpha_lab',
    tabTitle: TAB_REPORT_META.alpha_lab.title,
    tabSubtitle: TAB_REPORT_META.alpha_lab.subtitle,
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    bestHeadline: bestOption
      ? `Mejor Predicción Alpha Lab (#1): ${bestOption.primaryNumbers.join(' - ')}`
      : 'Sin combinaciones Alpha Lab',
    bestSummary: `Partición ${result.strategy === '3_top_2_ext' ? '3 Top (B1) + 2 Ext (B2)' : '2 Top (B1) + 3 Ext (B2)'} · Estrategia ${result.modelMetrics.strategyName} · Poda activa de ${result.prunedDomainCount} bolas de Banda C.`,
    bestOption,
    options,
    metrics: [
      { label: 'Retención Bando 1', value: `${result.bando1HitSharePct.toFixed(1)}%` },
      { label: 'Retención Bando 2', value: `${result.bando2HitSharePct.toFixed(1)}%` },
      { label: 'Log-Loss Modelo', value: result.modelMetrics.logLoss.toFixed(5), hint: `Uniforme: ${result.modelMetrics.uniformLogLoss?.toFixed(5) ?? '-'}` },
      { label: 'Bolas Podadas (Banda C)', value: String(result.prunedDomainCount) },
      { label: 'Cobertura Wheeling 12b', value: result.wheelingSystem ? `${result.wheelingSystem.coveragePercentage.toFixed(1)}%` : 'N/A' },
      { label: 'Top Par Lift', value: topPair ? `${topPair.label} (${topPair.lift.toFixed(2)}x)` : 'N/A' },
    ],
    methodologyNote:
      'Alpha Lab divide el bombo en Bando 1 (sub-zonas Alfa, Beta, Gamma) y Bando 2 (Bandas A, B y poda C), acoplando suma gaussiana residual y afinidad por Lift histórico.',
  };
}

// ---------------------------------------------------------------------------
// 3. NEURAL NET (CYCLENET) REPORT
// ---------------------------------------------------------------------------
export async function buildNeuralNetTabReport(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
  existingResult?: CycleNetTrainingResult | null;
  existingConfig?: CycleNetConfig;
}): Promise<TabReportData> {
  const { lottery, draws, ruleset } = params;
  const { primaryPool, bonusPool } = getPoolsFromRuleset(ruleset);
  const config: CycleNetConfig = {
    ...DEFAULT_CYCLENET_CONFIG,
    ...(params.existingConfig || {}),
  };

  const diagnostics = computeCycleNoiseDiagnostics(
    draws,
    lottery.lottery_id,
    primaryPool,
    config.lookbackDraws,
    config.noiseSnrThreshold,
    config.sumSigmaBand,
    config.autoRegimeSegmentation
  );

  let res: CycleNetTrainingResult | null = params.existingResult || null;

  if (!res) {
    const cached = getCachedCycleNetSession(lottery.lottery_id, primaryPool.pool_id);
    if (cached && cached.result) {
      res = cached.result;
    }
  }

  if (!res) {
    const autoConfig: CycleNetConfig = {
      ...config,
      baggingSeeds: 1,
      epochs: Math.min(12, config.epochs),
      earlyStoppingPatience: Math.min(3, config.earlyStoppingPatience),
    };
    res = await trainCycleNeuralNetwork(draws, lottery.lottery_id, primaryPool, autoConfig, diagnostics);
    setCachedCycleNetSession(lottery.lottery_id, primaryPool.pool_id, autoConfig, res);
  }

  // Ensure bonus stars/balls are coupled if lottery has a secondary pool
  let rankedBonus: number[] = [];
  if (bonusPool) {
    const secCached = getCachedCycleNetSession(lottery.lottery_id, bonusPool.pool_id);
    if (secCached && secCached.result) {
      rankedBonus = [...secCached.result.ballPredictions]
        .sort((a, b) => b.probability - a.probability)
        .map((p) => p.number);
    } else {
      const spm = calculateSecondPoolMetrics(draws, ruleset);
      rankedBonus = buildExtraPoolRankings(draws, ruleset, spm).rankedBonus;
    }
  }

  // Obtain Top 5 portfolio tickets
  let combos = res.candidateCombos || [];
  let portfolioCoverage = res.portfolioCoverage;
  if (combos.length < 5) {
    const diagByNum = new Map(diagnostics.ballDiagnostics.map((d) => [d.number, d]));
    const portfolioRes = selectCycleNetPortfolio(
      res.ballPredictions,
      diagByNum,
      res.attentionMatrix,
      diagnostics.pairLiftMatrix,
      primaryPool.minimum,
      primaryPool.maximum,
      primaryPool.numbers_drawn,
      diagnostics.sumDistribution.meanSum,
      diagnostics.sumDistribution.stdSum,
      config.sumSigmaBand,
      config.maxConsecutives,
      config.maxTicketOverlap,
      config.applyStructuralFilters,
      5,
      config.selectionMode,
      config.antiPopularityWeight
    );
    combos = portfolioRes.combos;
    portfolioCoverage = portfolioRes.coverage;
  }

  const probMap: Record<number, number> = {};
  res.ballPredictions.forEach((bp) => {
    probMap[bp.number] = bp.probability;
  });
  const domainSize = primaryPool.maximum - primaryPool.minimum + 1;

  const top5 = combos.slice(0, 5);
  const options: TabReportOption[] = top5.map((c, idx) => {
    const coupledBonus =
      res.coupledSecondaryPool?.rotatedCombos && res.coupledSecondaryPool.rotatedCombos.length > 0
        ? res.coupledSecondaryPool.rotatedCombos[idx % res.coupledSecondaryPool.rotatedCombos.length]
        : undefined;
    const bonusNums =
      c.bonusNumbers && c.bonusNumbers.length > 0
        ? [...c.bonusNumbers].sort((a, b) => a - b)
        : coupledBonus
        ? [...coupledBonus].sort((a, b) => a - b)
        : rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, idx, bonusPool);

    const impliedP = impliedJointProb(c.numbers, probMap, primaryPool.numbers_drawn, domainSize);

    return {
      rank: idx + 1,
      label:
        idx === 0
          ? `Boleto Óptimo CycleNet (${config.selectionMode === 'wheeling' ? 'Wheeling' : 'Diversificado'})`
          : `Boleto CycleNet #${idx + 1}`,
      primaryNumbers: [...c.numbers].sort((a, b) => a - b),
      bonusNumbers: bonusNums,
      sum: c.sum,
      parity: c.parity,
      scoreLabel: 'EV Anti-Pop',
      scoreValue: `${Math.round(c.antiPopularityScore)}/100`,
      probabilityLabel: 'Score Red / P',
      probabilityValue: `${c.jointScore.toFixed(2)} (${formatProbPct(impliedP)})`,
      detailNote: `Cumpleaños: ${c.birthdayCount} · Filtro Suma: ${c.inSumRange ? 'OK' : 'Relajado'}`,
    };
  });

  const bestOption = options[0] || null;
  const fdrSig = diagnostics.synchrony.fdrSignificantCount ?? 0;

  return {
    tabId: 'neural_net',
    tabTitle: TAB_REPORT_META.neural_net.title,
    tabSubtitle: TAB_REPORT_META.neural_net.subtitle,
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    bestHeadline: bestOption
      ? `Mejor Predicción CycleNet (#1): ${bestOption.primaryNumbers.join(' - ')}`
      : 'Sin predicciones CycleNet',
    bestSummary: `Entrenado con ${res.baggingSeeds ?? config.baggingSeeds}x Bagging, Early Stopping (época ${res.bestEpoch}) y Temperatura Causal T=${res.calibrationTemperature.toFixed(2)}. Test FDR q<0.10: ${fdrSig} bolas significativas.`,
    bestOption,
    options,
    metrics: [
      { label: 'OOS Log-Loss', value: res.finalValLogLoss.toFixed(5), hint: `Azar: ${res.uniformBaselineLogLoss.toFixed(5)}` },
      { label: 'Brier Score OOS', value: res.finalValBrier.toFixed(5) },
      { label: 'Temperatura Causal', value: `T = ${res.calibrationTemperature.toFixed(2)}` },
      { label: 'Significativas FDR', value: `${fdrSig} / ${domainSize}` },
      { label: 'Régimen Global', value: res.globalNoiseVerdict === 'noise' ? 'Azar Puro' : res.globalNoiseVerdict === 'mixed' ? 'Mixto' : 'Señal' },
      {
        label: 'Cobertura Cartera',
        value: portfolioCoverage ? `${portfolioCoverage.pairCoveragePct.toFixed(1)}% pares` : 'N/A',
        hint: portfolioCoverage ? `2-si-K: ${portfolioCoverage.guarantee2IfKPct.toFixed(1)}%` : undefined,
      },
    ],
    methodologyNote:
      'CycleNet evalúa gaps reales por bola con Multi-Head Attention sin fuga temporal ni filtración OOS, audita falsos positivos mediante Benjamini-Hochberg (FDR) y optimiza los boletos con Wheeling t-si-m y puntuación Anti-Popularidad (EV).',
  };
}

// ---------------------------------------------------------------------------
// 4. BACKTEST WALK-FORWARD REPORT
// ---------------------------------------------------------------------------
export function buildBacktestTabReport(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
  backtestReport?: BacktestStudyReport | null;
  windowSize?: number;
  ensembleStrategy?: EnsembleStrategy;
  calibrationMethod?: CalibrationMethod;
}): TabReportData {
  const { lottery, draws, ruleset } = params;
  const windowSize = params.windowSize ?? 40;
  const ensembleStrategy = params.ensembleStrategy ?? 'deep_covariance_attention';
  const calibrationMethod = params.calibrationMethod ?? 'isotonic';
  const { primaryPool, bonusPool } = getPoolsFromRuleset(ruleset);
  const minVal = primaryPool.minimum;
  const maxVal = primaryPool.maximum;
  const kDrawn = primaryPool.numbers_drawn;
  const domainSize = maxVal - minVal + 1;

  const report =
    params.backtestReport ||
    runWalkForwardBacktest(draws, ruleset, windowSize, ensembleStrategy, calibrationMethod);

  // Latest causal OOS probabilities using full history up to now for next-draw options
  const sortedDraws = [...draws].sort((a, b) => (a.draw_date || '').localeCompare(b.draw_date || ''));
  const latestPipe = executeFullPipelineForPool(
    sortedDraws,
    primaryPool,
    calibrationMethod,
    ensembleStrategy,
    true
  );
  const fusedProbs = latestPipe.step3Ensemble.fusedProbabilities;
  const rankedNums = Object.entries(fusedProbs)
    .map(([n, p]) => ({ num: Number(n), p }))
    .sort((a, b) => b.p - a.p)
    .map((x) => x.num);

  const secondPoolMetrics = calculateSecondPoolMetrics(draws, ruleset);
  const { rankedBonus, topComp, topReintegro } = buildExtraPoolRankings(draws, ruleset, secondPoolMetrics);

  // Build 5 distinct Walk-Forward OOS strategies for next draw
  const top10 = rankedNums.slice(0, Math.min(10, rankedNums.length));
  const top12 = rankedNums.slice(0, Math.min(12, rankedNums.length));
  const q4Band = rankedNums.slice(Math.floor(domainSize * 0.2), Math.floor(domainSize * 0.4));

  const rawSeeds: { label: string; seed: number[]; note: string }[] = [
    {
      label: 'Top-K Directo Validación OOS',
      seed: rankedNums.slice(0, kDrawn),
      note: 'Bolas líderes del Decil 10 en la última ventana walk-forward',
    },
    {
      label: 'Núcleo Top-10 Rotado (Anti-Solapamiento)',
      seed: rankedNums.filter((_, idx) => idx % 2 === 0).slice(0, kDrawn),
      note: `Bloque Top-10 captura >=1 acierto en ${report.hitPeriodAnalysis?.top10AtLeast1HitPct.toFixed(1) ?? '-'}% de sorteos`,
    },
    {
      label: 'Cobertura Bloque Top-12 (Bandas Altas)',
      seed: [
        top12[0],
        top12[2],
        top12[5],
        top12[8],
        top12[10],
        top12[11],
      ].filter((x): x is number => typeof x === 'number'),
      note: `Bloque Top-12 cubre >=1 bola en ${report.hitPeriodAnalysis?.top12AtLeast1HitPct.toFixed(1) ?? '-'}% de sorteos`,
    },
    {
      label: 'Híbrido Real Backtest (Decil 10 + Q4)',
      seed: [
        ...top10.slice(0, Math.max(1, Math.ceil(kDrawn * 0.55))),
        ...q4Band.slice(0, Math.max(1, kDrawn - Math.ceil(kDrawn * 0.55))),
      ],
      note: `Refleja el reparto empírico Top 20% (${report.top20PercentHitShare.toFixed(1)}%) + Medio-Alto Q4`,
    },
    {
      label: 'Equilibrio Paridad & Suma OOS',
      seed: (() => {
        const evens = rankedNums.filter((n) => n % 2 === 0);
        const odds = rankedNums.filter((n) => n % 2 !== 0);
        const half = Math.floor(kDrawn / 2);
        return [...evens.slice(0, half), ...odds.slice(0, kDrawn - half)];
      })(),
      note: 'Balance estricto par/impar dentro del percentil superior OOS',
    },
  ];

  const usedKeys = new Set<string>();
  const options: TabReportOption[] = [];
  rawSeeds.forEach((item, idx) => {
    let combo = fillValidCombo(item.seed, rankedNums, kDrawn, minVal, maxVal);
    if (usedKeys.has(combo.join('-'))) {
      combo = fillValidCombo(rankedNums.slice(idx + 1), rankedNums, kDrawn, minVal, maxVal);
    }
    usedKeys.add(combo.join('-'));
    const prob = impliedJointProb(combo, fusedProbs, kDrawn, domainSize);
    options.push({
      rank: idx + 1,
      label: item.label,
      primaryNumbers: combo,
      bonusNumbers: rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, idx, bonusPool),
      complementaryNumber: topComp,
      reintegro: topReintegro,
      sum: calcSum(combo),
      parity: calcParity(combo),
      scoreLabel: 'Peso OOS Medio',
      scoreValue: `${(
        (combo.reduce((s, n) => s + (fusedProbs[n] || kDrawn / domainSize), 0) / kDrawn) *
        100
      ).toFixed(2)}%`,
      probabilityLabel: 'P(Implícita)',
      probabilityValue: formatProbPct(prob),
      detailNote: item.note,
    });
  });

  const bestHist = report.bestDraw;
  const bestOption = options[0] || null;

  return {
    tabId: 'backtest',
    tabTitle: TAB_REPORT_META.backtest.title,
    tabSubtitle: TAB_REPORT_META.backtest.subtitle,
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    bestHeadline: bestHist
      ? `Mejor Resultado OOS: ${bestHist.primaryHits}/${kDrawn} aciertos (${bestHist.drawDate}) · Top Opción #1: ${bestOption?.primaryNumbers.join(' - ') ?? '-'}`
      : `Mejor Predicción OOS (#1): ${bestOption?.primaryNumbers.join(' - ') ?? '-'}`,
    bestSummary: bestHist
      ? `Evaluados ${report.drawsEvaluated} sorteos out-of-sample. Mejor acierto histórico: [${bestHist.hitPrimaryNumbers.join(', ') || 'ninguno'}] de [${bestHist.actualPrimary.join(', ')}]. Concentración en Top 20%: ${report.top20PercentHitShare.toFixed(1)}%.`
      : `Validación walk-forward sobre ${report.drawsEvaluated} sorteos.`,
    bestOption,
    options,
    metrics: [
      { label: 'Récord OOS (1 Boleto)', value: `${report.maxPrimaryHits} / ${kDrawn}`, hint: bestHist ? bestHist.drawDate : undefined },
      { label: 'Sorteos >=1 Acierto', value: `${report.hitPeriodAnalysis?.singleTicket1PlusPct.toFixed(1) ?? '0.0'}%`, hint: `Teórico: ${report.hitPeriodAnalysis?.theoreticalUniform1PlusPct.toFixed(1) ?? '-'}%` },
      { label: 'Acierto en Top-12', value: `${report.hitPeriodAnalysis?.top12AtLeast1HitPct.toFixed(1) ?? '0.0'}%` },
      { label: 'Concentración Top 20%', value: `${report.top20PercentHitShare.toFixed(1)}%` },
      { label: 'Ratio Fiabilidad D10/D1', value: `${report.reliabilityRatio.toFixed(2)}x` },
      { label: 'Ganancia Discriminante', value: `${report.predictiveDiscriminantGain.toFixed(2)}x` },
    ],
    methodologyNote:
      'El estudio walk-forward entrena exclusivamente con sorteos anteriores a cada fecha t (sin fuga futura) y genera las 5 opciones a partir de la frontera OOS más reciente.',
  };
}

// ---------------------------------------------------------------------------
// 5. CHARTS & DESCRIPTIVE STATISTICS REPORT
// ---------------------------------------------------------------------------
export function buildChartsTabReport(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
}): TabReportData {
  const { lottery, draws, ruleset } = params;
  const { primaryPool, bonusPool } = getPoolsFromRuleset(ruleset);
  const minVal = primaryPool.minimum;
  const maxVal = primaryPool.maximum;
  const kDrawn = primaryPool.numbers_drawn;
  const domainSize = maxVal - minVal + 1;

  const freqs = calculateFrequency(draws, primaryPool.pool_id, minVal, maxVal, kDrawn);
  const delays = calculateNumberDelays(draws, primaryPool.pool_id, minVal, maxVal);
  const stats = calculateStatisticalStructure(draws, primaryPool.pool_id, minVal, maxVal, kDrawn);
  const clusters = runKMeansClustering(draws, primaryPool.pool_id, 4);
  const rules = mineAssociationRules(draws, primaryPool.pool_id, 0.015, 1.05);
  const secondPoolMetrics = calculateSecondPoolMetrics(draws, ruleset);
  const { rankedBonus, topComp, topReintegro } = buildExtraPoolRankings(draws, ruleset, secondPoolMetrics);

  const byFreqDesc = [...freqs].sort((a, b) => b.count - a.count || a.number - b.number);
  const byDelayDesc = [...delays].sort((a, b) => b.delay - a.delay || b.maxHistoricalDelay - a.maxHistoricalDelay);
  const freqMap: Record<number, number> = {};
  freqs.forEach((f) => {
    freqMap[f.number] = f.frequency;
  });
  const fallbackRanked = byFreqDesc.map((f) => f.number);

  // 1. Frequency / Hot Z-score
  const opt1Nums = fillValidCombo(
    byFreqDesc.slice(0, kDrawn).map((f) => f.number),
    fallbackRanked,
    kDrawn,
    minVal,
    maxVal
  );

  // 2. Delay / Overdue regression
  const opt2Nums = fillValidCombo(
    byDelayDesc.slice(0, kDrawn).map((d) => d.number),
    fallbackRanked,
    kDrawn,
    minVal,
    maxVal
  );

  // 3. Association Rules (Top Lift pairs)
  const liftSeeds: number[] = [];
  for (const r of [...rules].sort((a, b) => b.lift - a.lift)) {
    for (const n of [...r.antecedents, ...r.consequents]) {
      if (!liftSeeds.includes(n)) liftSeeds.push(n);
    }
    if (liftSeeds.length >= kDrawn) break;
  }
  const opt3Nums = fillValidCombo(liftSeeds, fallbackRanked, kDrawn, minVal, maxVal);

  // 4. Dominant K-Means Cluster Centroid
  const dominantCluster = [...clusters.summaries].sort((a, b) => b.size - a.size)[0];
  const centroidSeeds = dominantCluster
    ? dominantCluster.centroid.map((v) => Math.min(maxVal, Math.max(minVal, Math.round(v))))
    : fallbackRanked.slice(0, kDrawn);
  const opt4Nums = fillValidCombo(centroidSeeds, fallbackRanked, kDrawn, minVal, maxVal);

  // 5. Gaussian + Parity Synthesis (blended hot + moderate delay inside meanSum +/- 1 std)
  const compositeRanked = freqs
    .map((f) => {
      const d = delays.find((x) => x.number === f.number);
      const delayRatio = d && d.avgHistoricalDelay > 0 ? d.delay / d.avgHistoricalDelay : 1;
      const score = f.frequency * 0.65 + (Math.min(2.5, delayRatio) / Math.max(1, domainSize)) * 0.35;
      return { num: f.number, score };
    })
    .sort((a, b) => b.score - a.score)
    .map((x) => x.num);

  const halfEven = Math.floor(kDrawn / 2);
  const evenPool = compositeRanked.filter((n) => n % 2 === 0);
  const oddPool = compositeRanked.filter((n) => n % 2 !== 0);
  const opt5Nums = fillValidCombo(
    [...evenPool.slice(0, halfEven), ...oddPool.slice(0, kDrawn - halfEven)],
    compositeRanked,
    kDrawn,
    minVal,
    maxVal
  );

  const specs = [
    {
      label: 'Top Frecuencia Histórica (Z-Score Máx)',
      nums: opt1Nums,
      scoreLabel: 'Z-Medio',
      scoreValue: (
        opt1Nums.reduce((s, n) => s + (freqs.find((f) => f.number === n)?.zScore ?? 0), 0) / kDrawn
      ).toFixed(2),
      note: `Bolas con mayor aparición acumulada en ${draws.length} sorteos`,
    },
    {
      label: 'Top Regresión por Retardo (Atrasos)',
      nums: opt2Nums,
      scoreLabel: 'Retardo Medio',
      scoreValue: `${(
        opt2Nums.reduce((s, n) => s + (delays.find((d) => d.number === n)?.delay ?? 0), 0) / kDrawn
      ).toFixed(1)} sort.`,
      note: 'Mayor tiempo sin salir respecto a su ciclo medio histórico',
    },
    {
      label: 'Top Reglas Apriori (Máximo Lift)',
      nums: opt3Nums,
      scoreLabel: 'Top Lift',
      scoreValue: rules[0] ? `${rules[0].lift.toFixed(2)}x` : '1.00x',
      note: rules[0]
        ? `Pares de mayor co-ocurrencia (${rules[0].antecedents.join(',')} -> ${rules[0].consequents.join(',')})`
        : 'Basado en soporte conjunto histórico',
    },
    {
      label: 'Centroide K-Means Dominante',
      nums: opt4Nums,
      scoreLabel: 'Peso Clúster',
      scoreValue: dominantCluster ? `${dominantCluster.percentage.toFixed(1)}%` : '25.0%',
      note: dominantCluster
        ? `Clúster #${dominantCluster.clusterId + 1} (${dominantCluster.size} sorteos, suma media ${dominantCluster.meanSum.toFixed(1)})`
        : 'Centroide de agrupación estructural',
    },
    {
      label: 'Síntesis Gaussiana (Frecuencia + Paridad)',
      nums: opt5Nums,
      scoreLabel: 'Suma vs Media',
      scoreValue: `${calcSum(opt5Nums)} / ${stats.meanSum.toFixed(0)}`,
      note: `Equilibrio ${calcParity(opt5Nums)} dentro de la banda normal N(${stats.meanSum.toFixed(1)}, ${stats.stdSum.toFixed(1)})`,
    },
  ];

  const options: TabReportOption[] = specs.map((sp, idx) => ({
    rank: idx + 1,
    label: sp.label,
    primaryNumbers: sp.nums,
    bonusNumbers: rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, idx, bonusPool),
    complementaryNumber: topComp,
    reintegro: topReintegro,
    sum: calcSum(sp.nums),
    parity: calcParity(sp.nums),
    scoreLabel: sp.scoreLabel,
    scoreValue: sp.scoreValue,
    probabilityLabel: 'Frec. Implícita',
    probabilityValue: formatProbPct(impliedJointProb(sp.nums, freqMap, kDrawn, domainSize)),
    detailNote: sp.note,
  }));

  const bestOption = options[0] || null;
  const hottest = byFreqDesc[0];
  const mostDelayed = byDelayDesc[0];

  return {
    tabId: 'charts',
    tabTitle: TAB_REPORT_META.charts.title,
    tabSubtitle: TAB_REPORT_META.charts.subtitle,
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    bestHeadline: bestOption
      ? `Mejor Opción Estadística (#1): ${bestOption.primaryNumbers.join(' - ')}`
      : 'Sin datos estadísticos',
    bestSummary: `Bola más frecuente: #${hottest?.number ?? '-'} (${hottest?.count ?? 0} apariciones, Z=${hottest?.zScore.toFixed(2) ?? '0'}). Mayor retardo actual: #${mostDelayed?.number ?? '-'} (${mostDelayed?.delay ?? 0} sorteos).`,
    bestOption,
    options,
    metrics: [
      { label: 'Bola Más Caliente', value: hottest ? `#${hottest.number} (Z=${hottest.zScore.toFixed(2)})` : '-' },
      { label: 'Mayor Retardo Actual', value: mostDelayed ? `#${mostDelayed.number} (${mostDelayed.delay} sort.)` : '-' },
      { label: 'Suma Media Observada', value: stats.meanSum.toFixed(1), hint: `Teórica: ${stats.theoreticalMeanSum.toFixed(1)}` },
      { label: 'Desv. Estándar Suma', value: stats.stdSum.toFixed(1) },
      { label: 'Regla Apriori Top Lift', value: rules[0] ? `${rules[0].lift.toFixed(2)}x` : 'N/A' },
      { label: 'Clúster K-Means Mayor', value: dominantCluster ? `${dominantCluster.percentage.toFixed(1)}%` : 'N/A' },
    ],
    methodologyNote:
      'Cada una de las 5 opciones sintetiza uno de los pilares de la pestaña Gráficas: Frecuencia Z-Score, Retardos, Reglas Apriori, Centroide K-Means y Campana Gaussiana.',
  };
}

// ---------------------------------------------------------------------------
// 6. HISTORY REPORT
// ---------------------------------------------------------------------------
export function buildHistoryTabReport(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
}): TabReportData {
  const { lottery, draws, ruleset } = params;
  const { primaryPool, bonusPool } = getPoolsFromRuleset(ruleset);
  const minVal = primaryPool.minimum;
  const maxVal = primaryPool.maximum;
  const kDrawn = primaryPool.numbers_drawn;
  const domainSize = maxVal - minVal + 1;

  const sortedDesc = [...draws].sort(
    (a, b) => (b.draw_date || '').localeCompare(a.draw_date || '') || Number(b.event_id) - Number(a.event_id)
  );
  const latestDraw = sortedDesc[0] || null;
  const earliestDraw = sortedDesc[sortedDesc.length - 1] || null;

  const secondPoolMetrics = calculateSecondPoolMetrics(draws, ruleset);
  const { rankedBonus, topComp, topReintegro } = buildExtraPoolRankings(draws, ruleset, secondPoolMetrics);

  const windows: { label: string; slice: Draw[]; note: string }[] = [
    { label: 'Ventana Ultra-Reciente (Últimos 25)', slice: sortedDesc.slice(0, 25), note: 'Tendencia empírica de los 25 sorteos más recientes' },
    { label: 'Ventana Corta (Últimos 50)', slice: sortedDesc.slice(0, 50), note: 'Frecuencias acumuladas en los últimos 50 sorteos' },
    { label: 'Ventana Media (Últimos 150)', slice: sortedDesc.slice(0, 150), note: 'Estabilidad muestral a medio plazo (150 sorteos)' },
    { label: 'Histórico Completo (Todas las Fechas)', slice: sortedDesc, note: `Frecuencia global sobre los ${sortedDesc.length} sorteos guardados` },
  ];

  const allFreqs = calculateFrequency(sortedDesc, primaryPool.pool_id, minVal, maxVal, kDrawn);
  const allFreqMap: Record<number, number> = {};
  allFreqs.forEach((f) => {
    allFreqMap[f.number] = f.frequency;
  });
  const globalRanked = [...allFreqs].sort((a, b) => b.count - a.count).map((f) => f.number);

  const options: TabReportOption[] = [];
  const scoreAccumulator: Record<number, number> = {};
  for (let n = minVal; n <= maxVal; n++) scoreAccumulator[n] = 0;

  windows.forEach((w, idx) => {
    const wf = calculateFrequency(w.slice, primaryPool.pool_id, minVal, maxVal, kDrawn);
    const ranked = [...wf].sort((a, b) => b.count - a.count || b.zScore - a.zScore).map((f) => f.number);
    ranked.slice(0, Math.min(12, ranked.length)).forEach((num, rankIdx) => {
      scoreAccumulator[num] = (scoreAccumulator[num] || 0) + (12 - rankIdx);
    });
    const combo = fillValidCombo(ranked.slice(0, kDrawn), globalRanked, kDrawn, minVal, maxVal);
    options.push({
      rank: idx + 1,
      label: w.label,
      primaryNumbers: combo,
      bonusNumbers: rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, idx, bonusPool),
      complementaryNumber: topComp,
      reintegro: topReintegro,
      sum: calcSum(combo),
      parity: calcParity(combo),
      scoreLabel: 'Muestra',
      scoreValue: `${w.slice.length} sort.`,
      probabilityLabel: 'Frec. Implícita',
      probabilityValue: formatProbPct(impliedJointProb(combo, allFreqMap, kDrawn, domainSize)),
      detailNote: w.note,
    });
  });

  // 5th option: Multi-window empirical consensus
  const consensusRanked = Object.entries(scoreAccumulator)
    .sort((a, b) => b[1] - a[1])
    .map(([n]) => Number(n));
  const consensusCombo = fillValidCombo(consensusRanked.slice(0, kDrawn), globalRanked, kDrawn, minVal, maxVal);
  options.push({
    rank: 5,
    label: 'Consenso Empírico Multi-Ventana',
    primaryNumbers: consensusCombo,
    bonusNumbers: rotateBonusFromPool(rankedBonus, bonusPool?.numbers_drawn || 0, 4, bonusPool),
    complementaryNumber: topComp,
    reintegro: topReintegro,
    sum: calcSum(consensusCombo),
    parity: calcParity(consensusCombo),
    scoreLabel: 'Consenso',
    scoreValue: '4 Ventanas',
    probabilityLabel: 'Frec. Implícita',
    probabilityValue: formatProbPct(impliedJointProb(consensusCombo, allFreqMap, kDrawn, domainSize)),
    detailNote: 'Bolas con presencia simultánea más alta entre corto, medio y largo plazo',
  });

  const bestOption = options[4] || options[0] || null;
  const latestMain = latestDraw?.pool_numbers[primaryPool.pool_id] || latestDraw?.pool_numbers['main'] || [];
  const latestBonus = bonusPool
    ? latestDraw?.pool_numbers[bonusPool.pool_id] || latestDraw?.pool_numbers['bonus'] || []
    : [];

  return {
    tabId: 'history',
    tabTitle: TAB_REPORT_META.history.title,
    tabSubtitle: TAB_REPORT_META.history.subtitle,
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    bestHeadline: bestOption
      ? `Consenso Histórico (#5): ${bestOption.primaryNumbers.join(' - ')}`
      : 'Sin histórico suficiente',
    bestSummary: latestDraw
      ? `Último sorteo oficial registrado (${latestDraw.draw_date}): [${latestMain.join(', ')}]${latestBonus.length ? ` + [${latestBonus.join(', ')}]` : ''}. Rango activo: ${earliestDraw?.draw_date ?? '-'} a ${latestDraw.draw_date}.`
      : 'No hay sorteos registrados.',
    bestOption,
    options,
    metrics: [
      { label: 'Total Sorteos Reales', value: String(draws.length) },
      { label: 'Primer Sorteo', value: earliestDraw?.draw_date || '-' },
      { label: 'Último Sorteo', value: latestDraw?.draw_date || '-' },
      { label: 'Última Combinación', value: latestMain.length ? latestMain.join('-') : '-' },
      { label: 'Bola Líder Histórica', value: globalRanked[0] ? `#${globalRanked[0]}` : '-' },
      { label: 'Estrella / Bonus Top', value: rankedBonus[0] ? `#${rankedBonus[0]}` : 'N/A' },
    ],
    methodologyNote:
      'Resume la cobertura temporal del archivo histórico real y compara las combinaciones líderes por frecuencia empírica en 4 horizontes (25, 50, 150 y total) más su consenso.',
  };
}

// ---------------------------------------------------------------------------
// MASTER BUNDLE (ALL TABS)
// ---------------------------------------------------------------------------
export async function buildMasterReportBundle(params: {
  lottery: Lottery;
  draws: Draw[];
  ruleset: Ruleset;
  cachedTabs?: Partial<Record<TabReportId, TabReportData>>;
  dashboardPrediction?: PredictionResult | null;
  dashboardPipeline?: FullPipelineExecutionResult | null;
  calibrationMethod?: CalibrationMethod;
  ensembleStrategy?: EnsembleStrategy;
  onProgress?: (msg: string) => void;
}): Promise<MasterReportBundle> {
  const {
    lottery,
    draws,
    ruleset,
    cachedTabs,
    dashboardPrediction,
    dashboardPipeline,
    calibrationMethod,
    ensembleStrategy,
    onProgress,
  } = params;

  const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

  onProgress?.('Calculando Dashboard (Motor Estocástico)...');
  await tick();
  const dashboard =
    cachedTabs?.dashboard ||
    buildDashboardTabReport({
      lottery,
      draws,
      ruleset,
      prediction: dashboardPrediction,
      pipelineResult: dashboardPipeline,
      calibrationMethod,
      ensembleStrategy,
    });

  onProgress?.('Calculando Alpha Lab (Dual-Band)...');
  await tick();
  const alphaLab =
    cachedTabs?.alpha_lab ||
    buildAlphaLabTabReport({ lottery, draws, ruleset });

  onProgress?.('Calculando Red Neuronal CycleNet...');
  await tick();
  const neuralNet =
    cachedTabs?.neural_net ||
    (await buildNeuralNetTabReport({ lottery, draws, ruleset }));

  onProgress?.('Calculando Backtest Walk-Forward OOS...');
  await tick();
  const backtest =
    cachedTabs?.backtest ||
    buildBacktestTabReport({ lottery, draws, ruleset });

  onProgress?.('Calculando Gráficas y Estadística...');
  await tick();
  const charts =
    cachedTabs?.charts ||
    buildChartsTabReport({ lottery, draws, ruleset });

  onProgress?.('Calculando Historial y Ventanas...');
  await tick();
  const history =
    cachedTabs?.history ||
    buildHistoryTabReport({ lottery, draws, ruleset });

  return {
    lotteryId: lottery.lottery_id,
    lotteryName: lottery.name,
    rulesetLabel: formatRulesetLabel(ruleset),
    drawsCount: draws.length,
    generatedAt: new Date().toISOString(),
    tabs: [dashboard, alphaLab, neuralNet, backtest, charts, history],
  };
}
