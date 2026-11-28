import React, { useEffect, useMemo, useRef, useState } from 'react';
import { SupportedLocale } from '../../i18n/translations';
import {
  BallCycleDiagnostic,
  CycleAnalysisSnapshot,
  CycleNetBallPrediction,
  CycleNetConfig,
  CycleNetEpochMetric,
  CycleNetTrainingResult,
  CycleRegime,
  Lottery,
  Pool,
  Ruleset,
} from '../../types/lottery';
import { LottoStorage } from '../../services/storage';
import {
  auditManualTicket,
  clearCachedCycleNetSession,
  computeCycleNoiseDiagnostics,
  computeEnsembleBenchmarkOnDemand,
  DEFAULT_CYCLENET_CONFIG,
  getCachedCycleNetSession,
  selectCycleNetPortfolio,
  setCachedCycleNetSession,
  trainCycleNeuralNetwork,
} from '../../services/cycleNeuralEngine';
import { LottoBall } from '../LottoBall';
import { TabPdfButton } from '../Reports/TabReportsPanel';
import { buildNeuralNetTabReport } from '../../services/tabReportService';
import { downloadSingleTabPdf } from '../../services/pdfReportGenerator';
import {
  Activity,
  ArrowUpDown,
  BarChart2,
  Check,
  ClipboardCheck,
  Copy,
  Crosshair,
  Download,
  FileText,
  Grid,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  TrendingDown,
} from 'lucide-react';

interface NeuralNetTabProps {
  currentLocale: SupportedLocale;
  lotteries: Lottery[];
  selectedLotteryId: string;
  onLotterySelect: (id: string) => void;
}

type SortKey =
  | 'number'
  | 'hitsCount'
  | 'estimatedPeriod'
  | 'currentLag'
  | 'phase'
  | 'cvRatio'
  | 'spectralSnr'
  | 'permutationPValue'
  | 'fdrQValue'
  | 'splitHalfStability'
  | 'probability';

const PRESETS: Record<'conservador' | 'equilibrado' | 'profundo', Partial<CycleNetConfig>> = {
  conservador: { gapSeqLen: 6, hiddenDim: 8, attentionHeads: 1, epochs: 16, learningRate: 0.006, l2Decay: 0.0025 },
  equilibrado: { gapSeqLen: 8, hiddenDim: 16, attentionHeads: 2, epochs: 24, learningRate: 0.008, l2Decay: 0.001 },
  profundo: { gapSeqLen: 12, hiddenDim: 24, attentionHeads: 4, epochs: 36, learningRate: 0.007, l2Decay: 0.0008 },
};

function regimeLabel(regime: CycleRegime): { glyph: string; text: string; toneClass: string } {
  if (regime === 'signal') {
    return { glyph: '●', text: 'Señal Periódica', toneClass: 'text-emerald-400' };
  }
  if (regime === 'mixed') {
    return { glyph: '▲', text: 'Ruido Mixto', toneClass: 'text-amber-400' };
  }
  return { glyph: '○', text: 'Azar Puro', toneClass: 'text-rose-400' };
}

function heatColor(val: number, mode: 'synchrony' | 'attention', maxAttn: number): string {
  if (mode === 'synchrony') {
    const clamped = Math.max(-1, Math.min(1, val));
    if (clamped >= 0) {
      const t = Math.min(1, clamped / 0.75);
      const r = Math.round(15 + t * 6);
      const g = Math.round(23 + t * 159);
      const b = Math.round(42 + t * 170);
      return `rgb(${r}, ${g}, ${b})`;
    } else {
      const t = Math.min(1, Math.abs(clamped) / 0.75);
      const r = Math.round(15 + t * 225);
      const g = Math.round(23 + t * 135);
      const b = Math.round(42 - t * 20);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }
  const ratio = Math.min(1, Math.max(0, val / Math.max(1e-6, maxAttn)));
  const r = Math.round(15 + ratio * 230);
  const g = Math.round(23 + ratio * 145);
  const b = Math.round(42 + (1 - Math.abs(ratio - 0.5) * 2) * 165);
  return `rgb(${r}, ${g}, ${b})`;
}

export const NeuralNetTab: React.FC<NeuralNetTabProps> = ({
  lotteries,
  selectedLotteryId,
  onLotterySelect,
}) => {
  const [config, setConfig] = useState<CycleNetConfig>(DEFAULT_CYCLENET_CONFIG);
  const [activePreset, setActivePreset] = useState<'conservador' | 'equilibrado' | 'profundo' | 'custom'>(
    'equilibrado'
  );
  const [selectedPoolId, setSelectedPoolId] = useState<string>('main');
  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [isBenchmarkingEnsemble, setIsBenchmarkingEnsemble] = useState<boolean>(false);
  const [isCouplingSecondary, setIsCouplingSecondary] = useState<boolean>(false);
  const [liveEpochs, setLiveEpochs] = useState<CycleNetEpochMetric[]>([]);
  const [trainingResult, setTrainingResult] = useState<CycleNetTrainingResult | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);

  const [selectedBall, setSelectedBall] = useState<number | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>('spectralSnr');
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [matrixMode, setMatrixMode] = useState<'synchrony' | 'attention'>('synchrony');
  const [hoveredCell, setHoveredCell] = useState<{ i: number; j: number } | null>(null);
  const [hoveredEpochIdx, setHoveredEpochIdx] = useState<number | null>(null);
  const [copiedComboRank, setCopiedComboRank] = useState<number | null>(null);
  const [copiedAllPortfolio, setCopiedAllPortfolio] = useState<boolean>(false);
  const [manualTicketInput, setManualTicketInput] = useState<string>('');

  const cancelRef = useRef<boolean>(false);

  const activeDraws = useMemo(() => LottoStorage.getDraws(selectedLotteryId), [selectedLotteryId]);
  const activeRuleset = useMemo<Ruleset>(() => {
    const rules = LottoStorage.getRulesets(selectedLotteryId);
    return (
      rules[0] || {
        lottery_id: selectedLotteryId,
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
      }
    );
  }, [selectedLotteryId]);

  const activePool: Pool = useMemo(() => {
    const found = activeRuleset.pools.find((p) => p.pool_id === selectedPoolId);
    return found || activeRuleset.pools[0];
  }, [activeRuleset, selectedPoolId]);

  const secondaryPool: Pool | null = useMemo(() => {
    if (activeRuleset.pools.length <= 1 || activePool.kind !== 'primary') return null;
    return activeRuleset.pools.find((p) => p.pool_id !== activePool.pool_id) || null;
  }, [activeRuleset, activePool]);

  // Hydrate cached CycleNet session when switching tabs, lotteries, or pools
  useEffect(() => {
    cancelRef.current = true;
    setIsTraining(false);
    setIsBenchmarkingEnsemble(false);
    setIsCouplingSecondary(false);
    setLiveEpochs([]);
    setTrainError(null);
    setHoveredCell(null);
    setHoveredEpochIdx(null);

    const targetPoolId = activeRuleset.pools.some((p) => p.pool_id === selectedPoolId)
      ? selectedPoolId
      : activeRuleset.pools[0]?.pool_id || 'main';
    if (targetPoolId !== selectedPoolId) {
      setSelectedPoolId(targetPoolId);
    }

    const cached = getCachedCycleNetSession(selectedLotteryId, targetPoolId);
    if (cached) {
      setConfig(cached.config);
      setTrainingResult(cached.result);
      setMatrixMode('attention');
    } else {
      setTrainingResult(null);
      setMatrixMode('synchrony');
    }
  }, [selectedLotteryId, activeRuleset, selectedPoolId]);

  // Keep SESSION_CACHE updated when post-training structural parameters (sumSigmaBand, maxConsecutives, etc.) change
  useEffect(() => {
    if (
      trainingResult &&
      trainingResult.lotteryId === selectedLotteryId &&
      trainingResult.poolId === activePool.pool_id
    ) {
      setCachedCycleNetSession(selectedLotteryId, activePool.pool_id, config, trainingResult);
    }
  }, [config, trainingResult, selectedLotteryId, activePool.pool_id]);

  // Compute causal periodicity, noise ratios, sum distribution & cross-number synchrony immediately
  const diagnostics: CycleAnalysisSnapshot = useMemo(() => {
    return computeCycleNoiseDiagnostics(
      activeDraws,
      selectedLotteryId,
      activePool,
      config.lookbackDraws,
      config.noiseSnrThreshold,
      config.sumSigmaBand,
      config.autoRegimeSegmentation
    );
  }, [
    activeDraws,
    selectedLotteryId,
    activePool,
    config.lookbackDraws,
    config.noiseSnrThreshold,
    config.sumSigmaBand,
    config.autoRegimeSegmentation,
  ]);

  // Ensure a valid inspected ball is always selected
  const inspectedBallNum = useMemo(() => {
    if (
      selectedBall !== null &&
      selectedBall >= activePool.minimum &&
      selectedBall <= activePool.maximum
    ) {
      return selectedBall;
    }
    const topSnr = diagnostics.ballDiagnostics.slice().sort((a, b) => b.spectralSnr - a.spectralSnr)[0];
    return topSnr?.number ?? activePool.minimum;
  }, [selectedBall, activePool, diagnostics.ballDiagnostics]);

  const inspectedDiag: BallCycleDiagnostic | undefined = useMemo(
    () => diagnostics.ballDiagnostics.find((d) => d.number === inspectedBallNum),
    [diagnostics.ballDiagnostics, inspectedBallNum]
  );

  const predictionByNum = useMemo(() => {
    const m = new Map<number, CycleNetBallPrediction>();
    if (trainingResult) {
      for (const p of trainingResult.ballPredictions) m.set(p.number, p);
    }
    return m;
  }, [trainingResult]);

  // Re-evaluate portfolio combos + exact Wheeling (t-si-m) coverage instantaneously on parameter changes
  const effectivePortfolio = useMemo(() => {
    if (!trainingResult) return { combos: [], coverage: null };
    const diagByNum = new Map(diagnostics.ballDiagnostics.map((d) => [d.number, d]));

    return selectCycleNetPortfolio(
      trainingResult.ballPredictions,
      diagByNum,
      trainingResult.attentionMatrix,
      diagnostics.pairLiftMatrix,
      activePool.minimum,
      activePool.maximum,
      activePool.numbers_drawn,
      diagnostics.sumDistribution.meanSum,
      diagnostics.sumDistribution.stdSum,
      config.sumSigmaBand,
      config.maxConsecutives,
      config.maxTicketOverlap,
      config.applyStructuralFilters,
      config.portfolioSize,
      config.selectionMode,
      config.antiPopularityWeight
    );
  }, [
    trainingResult,
    activePool.minimum,
    activePool.maximum,
    activePool.numbers_drawn,
    diagnostics.ballDiagnostics,
    diagnostics.pairLiftMatrix,
    diagnostics.sumDistribution.meanSum,
    diagnostics.sumDistribution.stdSum,
    config.sumSigmaBand,
    config.maxConsecutives,
    config.maxTicketOverlap,
    config.applyStructuralFilters,
    config.portfolioSize,
    config.selectionMode,
    config.antiPopularityWeight,
  ]);
  const effectiveCandidateCombos = effectivePortfolio.combos;
  const effectiveCoverage = effectivePortfolio.coverage;

  const parsedManualNumbers = useMemo(() => {
    const tokens = manualTicketInput
      .split(/[\s,;|\-]+/)
      .map((t) => t.trim())
      .filter(Boolean);
    return tokens.map((t) => Number(t)).filter((n) => Number.isInteger(n));
  }, [manualTicketInput]);

  const manualAudit = useMemo(() => {
    if (parsedManualNumbers.length === 0) return null;
    return auditManualTicket(
      parsedManualNumbers,
      diagnostics,
      config,
      trainingResult?.ballPredictions
    );
  }, [parsedManualNumbers, diagnostics, config, trainingResult?.ballPredictions]);

  const sortedBallRows = useMemo(() => {
    const rows = diagnostics.ballDiagnostics.slice();
    rows.sort((a, b) => {
      let va = 0;
      let vb = 0;
      if (sortKey === 'probability') {
        va = predictionByNum.get(a.number)?.probability ?? a.empiricalRate;
        vb = predictionByNum.get(b.number)?.probability ?? b.empiricalRate;
      } else {
        va = a[sortKey];
        vb = b[sortKey];
      }
      return sortAsc ? va - vb : vb - va;
    });
    return rows;
  }, [diagnostics.ballDiagnostics, predictionByNum, sortKey, sortAsc]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(key === 'number' || key === 'permutationPValue' || key === 'cvRatio');
    }
  };

  const handleApplyPreset = (preset: 'conservador' | 'equilibrado' | 'profundo') => {
    setActivePreset(preset);
    setConfig((prev) => ({ ...prev, ...PRESETS[preset] }));
  };

  const handleStartTraining = async () => {
    if (diagnostics.drawsAnalyzed < 30) {
      setTrainError('Se requieren al menos 30 sorteos válidos en el bombo para entrenar la red neuronal.');
      return;
    }
    setTrainError(null);
    cancelRef.current = false;
    setIsTraining(true);
    setLiveEpochs([]);
    setHoveredEpochIdx(null);

    try {
      const result = await trainCycleNeuralNetwork(
        activeDraws,
        selectedLotteryId,
        activePool,
        config,
        diagnostics,
        (epochMetric) => {
          setLiveEpochs((prev) => [...prev, epochMetric]);
        },
        () => cancelRef.current
      );
      if (!cancelRef.current) {
        setTrainingResult(result);
        setCachedCycleNetSession(selectedLotteryId, activePool.pool_id, config, result);
        setMatrixMode('attention');
      }
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Error durante el entrenamiento neuronal.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleBenchmarkEnsemble = async () => {
    if (!trainingResult || isBenchmarkingEnsemble) return;
    setIsBenchmarkingEnsemble(true);
    try {
      const bench = await computeEnsembleBenchmarkOnDemand(
        activeDraws,
        activePool,
        trainingResult.valDraws,
        config.lookbackDraws,
        config.autoRegimeSegmentation
      );
      if (bench) {
        const updated: CycleNetTrainingResult = {
          ...trainingResult,
          ensembleBenchmark: bench,
        };
        setTrainingResult(updated);
        setCachedCycleNetSession(selectedLotteryId, activePool.pool_id, config, updated);
      }
    } finally {
      setIsBenchmarkingEnsemble(false);
    }
  };

  const handleCoupleSecondaryPool = async () => {
    if (!trainingResult || !secondaryPool || isCouplingSecondary) return;
    setIsCouplingSecondary(true);
    try {
      const secDiag = computeCycleNoiseDiagnostics(
        activeDraws,
        selectedLotteryId,
        secondaryPool,
        config.lookbackDraws,
        config.noiseSnrThreshold,
        config.sumSigmaBand,
        config.autoRegimeSegmentation
      );
      if (secDiag.drawsAnalyzed < 30) {
        setTrainError(`No hay suficientes sorteos en ${secondaryPool.pool_id} para acoplar.`);
        return;
      }
      const secConfig: CycleNetConfig = {
        ...config,
        epochs: Math.min(config.epochs, 18),
        hiddenDim: Math.min(config.hiddenDim, 16),
        portfolioSize: Math.max(5, config.portfolioSize),
        baggingSeeds: 1,
      };
      const secRes = await trainCycleNeuralNetwork(
        activeDraws,
        selectedLotteryId,
        secondaryPool,
        secConfig,
        secDiag
      );
      const secNums =
        secRes.candidateCombos[0]?.numbers ||
        secRes.ballPredictions
          .slice()
          .sort((a, b) => b.jointScore - a.jointScore)
          .slice(0, secondaryPool.numbers_drawn)
          .map((p) => p.number)
          .sort((a, b) => a - b);
      const rotatedCombos = secRes.candidateCombos.slice(0, Math.max(5, config.portfolioSize)).map((c) => c.numbers);
      const secMeanProb =
        secRes.ballPredictions
          .filter((p) => secNums.includes(p.number))
          .reduce((a, b) => a + b.probability, 0) / Math.max(1, secNums.length);

      const updated: CycleNetTrainingResult = {
        ...trainingResult,
        coupledSecondaryPool: {
          poolId: secondaryPool.pool_id,
          poolKind: secondaryPool.kind,
          numbers: secNums,
          rotatedCombos: rotatedCombos.length > 0 ? rotatedCombos : [secNums],
          meanProb: secMeanProb,
        },
      };
      setTrainingResult(updated);
      setCachedCycleNetSession(selectedLotteryId, activePool.pool_id, config, updated);
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Error al acoplar bombo secundario.');
    } finally {
      setIsCouplingSecondary(false);
    }
  };

  const handleCancelTraining = () => {
    cancelRef.current = true;
    setIsTraining(false);
  };

  const handleClearSavedSession = () => {
    clearCachedCycleNetSession(selectedLotteryId, activePool.pool_id);
    setTrainingResult(null);
    setLiveEpochs([]);
    setMatrixMode('synchrony');
  };

  const handleCopyCombo = (rank: number, nums: number[], bonusNums?: number[], bonusLabel?: string) => {
    const text =
      bonusNums && bonusNums.length > 0
        ? `${nums.join(', ')} | ${bonusLabel || 'Extra'}: ${bonusNums.join(', ')}`
        : nums.join(', ');
    navigator.clipboard.writeText(text);
    setCopiedComboRank(rank);
    setTimeout(() => setCopiedComboRank(null), 1800);
  };

  const handleCopyAllPortfolio = () => {
    if (effectiveCandidateCombos.length === 0) return;
    const coupledSec = trainingResult?.coupledSecondaryPool;
    const lines = effectiveCandidateCombos.map((c, idx) => {
      const rowBonus =
        coupledSec?.rotatedCombos && coupledSec.rotatedCombos.length > 0
          ? coupledSec.rotatedCombos[idx % coupledSec.rotatedCombos.length]
          : coupledSec?.numbers;
      const bonusPart =
        rowBonus && rowBonus.length > 0 ? ` + ${coupledSec?.poolId || 'Extra'}: ${rowBonus.join(', ')}` : '';
      return `#${c.rank}: ${c.numbers.join(', ')}${bonusPart} | Suma ${c.sum} | EV ${c.antiPopularityScore}/100`;
    });
    navigator.clipboard.writeText(lines.join('\n'));
    setCopiedAllPortfolio(true);
    setTimeout(() => setCopiedAllPortfolio(false), 1800);
  };

  const handleExportPortfolio = (format: 'txt' | 'csv') => {
    if (effectiveCandidateCombos.length === 0) return;
    const coupledSec = trainingResult?.coupledSecondaryPool;
    const stamp = new Date().toISOString().slice(0, 10);
    let content = '';
    let mime = 'text/plain;charset=utf-8';

    if (format === 'csv') {
      mime = 'text/csv;charset=utf-8';
      const header = [
        'Rank',
        'Numeros',
        coupledSec ? coupledSec.poolId : 'Secundario',
        'Suma',
        'SumaZ',
        'Paridad',
        'Decenas',
        'MaxConsecutivos',
        'AntiPopularidadEV',
        'LiftPares',
        'ProbMediaPct',
      ].join(',');
      const rows = effectiveCandidateCombos.map((c, idx) => {
        const rowBonus =
          coupledSec?.rotatedCombos && coupledSec.rotatedCombos.length > 0
            ? coupledSec.rotatedCombos[idx % coupledSec.rotatedCombos.length]
            : coupledSec?.numbers;
        return [
          c.rank,
          `"${c.numbers.join(' ')}"`,
          `"${rowBonus ? rowBonus.join(' ') : ''}"`,
          c.sum,
          c.sumZScore.toFixed(2),
          c.parity,
          c.decadesCovered,
          c.maxConsecRun,
          c.antiPopularityScore,
          c.meanPairLift.toFixed(2),
          (c.meanProb * 100).toFixed(2),
        ].join(',');
      });
      content = [header, ...rows].join('\n');
    } else {
      const covLine = effectiveCoverage
        ? `Modo: ${effectiveCoverage.selectionMode.toUpperCase()} (${effectiveCoverage.portfolioSize} boletos) | Bloque [${effectiveCoverage.blockNumbers.join(', ')}] | Cobertura Pares: ${effectiveCoverage.pairCoveragePct.toFixed(1)}% | Tríos: ${effectiveCoverage.tripleCoveragePct.toFixed(1)}% | Garantía >=3 si K en bloque: ${effectiveCoverage.guarantee3IfKPct.toFixed(1)}%`
        : '';
      const header = [
        `CARTERA CYCLENET · ${selectedLotteryId.toUpperCase()} (${activePool.pool_id}) · ${stamp}`,
        `Régimen: ${diagnostics.regimeInfo.reason}`,
        covLine,
        '----------------------------------------------------------------------',
      ].filter(Boolean);
      const rows = effectiveCandidateCombos.map((c, idx) => {
        const rowBonus =
          coupledSec?.rotatedCombos && coupledSec.rotatedCombos.length > 0
            ? coupledSec.rotatedCombos[idx % coupledSec.rotatedCombos.length]
            : coupledSec?.numbers;
        const secStr =
          rowBonus && rowBonus.length > 0 ? ` + ${coupledSec?.poolId}: [${rowBonus.join(', ')}]` : '';
        return `#${String(c.rank).padStart(2, '0')} | [${c.numbers.join(', ')}]${secStr} | Suma ${c.sum} (Z=${c.sumZScore >= 0 ? '+' : ''}${c.sumZScore.toFixed(2)}) | ${c.parity} | EV Anti-Pop: ${c.antiPopularityScore}/100`;
      });
      content = [...header, ...rows].join('\n');
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cartera_${selectedLotteryId}_${activePool.pool_id}_${stamp}.${format}`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleGenerateHighEvManualSample = () => {
    const K = activePool.numbers_drawn;
    const minN = activePool.minimum;
    const maxN = activePool.maximum;
    const picked = new Set<number>();
    const highPool: number[] = [];
    for (let n = minN; n <= maxN; n++) {
      if (n > 31 || maxN < 36) highPool.push(n);
    }
    const allPool: number[] = [];
    for (let n = minN; n <= maxN; n++) allPool.push(n);

    // Pick balanced mix biased above 31 to maximize anti-popularity EV inside sum band
    let bestNums: number[] = [];
    let bestScore = -1;
    for (let attempt = 0; attempt < 60; attempt++) {
      picked.clear();
      const targetHigh = maxN >= 36 ? Math.min(highPool.length, Math.max(2, Math.ceil(K * 0.6))) : 0;
      while (picked.size < targetHigh) {
        picked.add(highPool[Math.floor(Math.random() * highPool.length)]);
      }
      while (picked.size < K) {
        picked.add(allPool[Math.floor(Math.random() * allPool.length)]);
      }
      const cand = Array.from(picked).sort((a, b) => a - b);
      const audit = auditManualTicket(cand, diagnostics, config);
      const score = audit.antiPopularityScore + (audit.inSumRange ? 25 : 0);
      if (score > bestScore) {
        bestScore = score;
        bestNums = cand;
      }
    }
    setManualTicketInput(bestNums.join(', '));
  };

  const activeEpochsSeries = isTraining ? liveEpochs : trainingResult?.epochHistory || [];
  const activeMatrix =
    matrixMode === 'attention' && trainingResult
      ? trainingResult.attentionMatrix
      : diagnostics.synchrony.cycleSimilarityMatrix;

  const maxAttnValue = useMemo(() => {
    if (matrixMode !== 'attention' || !trainingResult) return 1;
    let maxV = 0.05;
    for (let i = 0; i < trainingResult.attentionMatrix.length; i++) {
      for (let j = 0; j < trainingResult.attentionMatrix[i].length; j++) {
        if (i !== j && trainingResult.attentionMatrix[i][j] > maxV) {
          maxV = trainingResult.attentionMatrix[i][j];
        }
      }
    }
    return maxV;
  }, [matrixMode, trainingResult]);

  const verdictInfo = regimeLabel(
    trainingResult ? trainingResult.globalNoiseVerdict : diagnostics.synchrony.globalRegime
  );

  const hoveredPairDetails = useMemo(() => {
    if (!hoveredCell) return null;
    const { i, j } = hoveredCell;
    const numA = activePool.minimum + i;
    const numB = activePool.minimum + j;
    const dA = diagnostics.ballDiagnostics[i];
    const dB = diagnostics.ballDiagnostics[j];
    const syncVal = diagnostics.synchrony.cycleSimilarityMatrix[i]?.[j] ?? 0;
    const attnVal = trainingResult ? trainingResult.attentionMatrix[i]?.[j] ?? 0 : null;
    return { numA, numB, dA, dB, syncVal, attnVal };
  }, [hoveredCell, activePool.minimum, diagnostics, trainingResult]);

  const inspectedPrediction = predictionByNum.get(inspectedBallNum);

  // SVG dimensions for Loss Curve
  const chartW = 640;
  const chartH = 210;
  const padL = 50;
  const padR = 16;
  const padT = 14;
  const padB = 26;

  const lossBounds = useMemo(() => {
    if (activeEpochsSeries.length === 0) return { minY: 0.2, maxY: 0.5 };
    let minV = Infinity;
    let maxV = -Infinity;
    for (const pt of activeEpochsSeries) {
      minV = Math.min(minV, pt.trainLogLoss, pt.valLogLoss, pt.uniformLogLoss);
      maxV = Math.max(maxV, pt.trainLogLoss, pt.valLogLoss, pt.uniformLogLoss);
    }
    const span = Math.max(0.008, maxV - minV);
    return { minY: Math.max(0, minV - span * 0.18), maxY: maxV + span * 0.18 };
  }, [activeEpochsSeries]);

  const buildPolyline = (getter: (m: CycleNetEpochMetric) => number) => {
    if (activeEpochsSeries.length === 0) return '';
    const n = Math.max(1, activeEpochsSeries.length - 1);
    const { minY, maxY } = lossBounds;
    const ySpan = Math.max(1e-6, maxY - minY);
    return activeEpochsSeries
      .map((m, idx) => {
        const x = padL + (activeEpochsSeries.length === 1 ? 0.5 : idx / n) * (chartW - padL - padR);
        const y = padT + (1 - (getter(m) - minY) / ySpan) * (chartH - padT - padB);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  const baselineY = useMemo(() => {
    if (activeEpochsSeries.length === 0) return padT + (chartH - padT - padB) / 2;
    const { minY, maxY } = lossBounds;
    const ySpan = Math.max(1e-6, maxY - minY);
    const bVal = activeEpochsSeries[0].uniformLogLoss;
    return padT + (1 - (bVal - minY) / ySpan) * (chartH - padT - padB);
  }, [activeEpochsSeries, lossBounds]);

  return (
    <div className="space-y-4">
      {/* Top Telemetry Ribbon */}
      <div className="bg-slate-950 border border-slate-800 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <label className="text-[11px] uppercase tracking-wider font-mono text-slate-400">
              Lotería
            </label>
            <select
              value={selectedLotteryId}
              onChange={(e) => onLotterySelect(e.target.value)}
              className="bg-slate-900 border border-slate-700 text-slate-100 text-xs font-medium rounded px-2.5 py-1.5 focus:outline-none focus:border-cyan-500"
            >
              {lotteries.map((l) => (
                <option key={l.lottery_id} value={l.lottery_id}>
                  {l.name}
                </option>
              ))}
            </select>
          </div>

          {activeRuleset.pools.length > 1 && (
            <div className="flex items-center gap-2">
              <label className="text-[11px] uppercase tracking-wider font-mono text-slate-400">
                Bombo
              </label>
              <select
                value={activePool.pool_id}
                onChange={(e) => setSelectedPoolId(e.target.value)}
                className="bg-slate-900 border border-slate-700 text-slate-100 text-xs font-medium rounded px-2.5 py-1.5 focus:outline-none focus:border-cyan-500"
              >
                {activeRuleset.pools.map((p) => (
                  <option key={p.pool_id} value={p.pool_id}>
                    {p.pool_id} ({p.numbers_drawn}/{p.maximum - p.minimum + 1})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="text-xs font-mono tabular-nums text-slate-400 flex flex-wrap items-center gap-2">
            <span>
              MUESTRA:{' '}
              <strong className="text-slate-100">{diagnostics.drawsAnalyzed}</strong>
              {diagnostics.regimeInfo.applied && (
                <span className="text-cyan-400">/{diagnostics.regimeInfo.totalRawDraws}</span>
              )}{' '}
              sorteos
            </span>
            <span>·</span>
            <span>
              CICLO TEÓRICO AZAR: <strong className="text-slate-100">{diagnostics.theoreticalMeanGap.toFixed(2)}</strong>
            </span>
            <span>·</span>
            <span>
              REPETICIÓN INTER-BOLAS:{' '}
              <strong className="text-cyan-400">
                {(diagnostics.synchrony.repetitionIndex * 100).toFixed(1)}%
              </strong>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums">
          <div className="flex items-center gap-1.5">
            <span className="text-slate-400 uppercase text-[11px]">Estado Estructural:</span>
            <span className={`font-semibold whitespace-nowrap ${verdictInfo.toneClass}`}>
              {verdictInfo.glyph} {verdictInfo.text}
            </span>
          </div>
          {trainingResult && (
            <div className="flex items-center gap-3 text-slate-300 border-l border-slate-800 pl-4">
              <span>
                OOS LOG-LOSS:{' '}
                <strong
                  className={
                    trainingResult.finalValLogLoss < trainingResult.uniformBaselineLogLoss
                      ? 'text-emerald-400'
                      : 'text-rose-400'
                  }
                >
                  {trainingResult.finalValLogLoss.toFixed(5)}
                </strong>{' '}
                <span className="text-slate-500">
                  (Azar {trainingResult.uniformBaselineLogLoss.toFixed(5)})
                </span>
              </span>
              <button
                type="button"
                onClick={handleClearSavedSession}
                className="text-[11px] text-slate-500 hover:text-rose-400 flex items-center gap-1 cursor-pointer"
                title="Borrar sesión guardada en navegador"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          )}
          <TabPdfButton
            label="PDF CycleNet (Top 5)"
            disabled={activeDraws.length === 0}
            onGenerate={async () => {
              const activeLottery = lotteries.find((l) => l.lottery_id === selectedLotteryId);
              if (!activeLottery) return;
              const rep = await buildNeuralNetTabReport({
                lottery: activeLottery,
                draws: activeDraws,
                ruleset: activeRuleset,
                existingResult: trainingResult,
                existingConfig: config,
              });
              downloadSingleTabPdf(rep);
            }}
          />
        </div>
      </div>

      {/* Asymmetric Split Scientific Console */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left Control & Hyperparameter Column */}
        <aside className="lg:col-span-4 xl:col-span-3 bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-cyan-400" />
              <h2 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                Arquitectura CycleNet
              </h2>
            </div>
            <button
              type="button"
              onClick={() => {
                setActivePreset('equilibrado');
                setConfig(DEFAULT_CYCLENET_CONFIG);
              }}
              className="text-[11px] font-mono text-slate-400 hover:text-cyan-400 flex items-center gap-1 whitespace-nowrap cursor-pointer"
              title="Restablecer valores recomendados"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          </div>

          {/* Preset Selector */}
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider font-mono text-slate-400 block">
              Perfil de Capacidad
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {(['conservador', 'equilibrado', 'profundo'] as const).map((pKey) => (
                <button
                  key={pKey}
                  type="button"
                  disabled={isTraining}
                  onClick={() => handleApplyPreset(pKey)}
                  className={`px-2 py-1.5 text-[11px] font-mono rounded border transition whitespace-nowrap cursor-pointer ${
                    activePreset === pKey
                      ? 'bg-cyan-950/60 border-cyan-500 text-cyan-300 font-semibold'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {pKey.charAt(0).toUpperCase() + pKey.slice(1)}
                </button>
              ))}
            </div>
          </div>

          {/* Lookback Window */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-[11px] font-mono">
              <span className="text-slate-400 uppercase">Ventana Histórica</span>
              <span className="text-slate-200 tabular-nums">
                {config.lookbackDraws === 0 ? 'Todo el historial' : `${config.lookbackDraws} sorteos`}
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {[0, 300, 600, 1000].map((win) => (
                <button
                  key={win}
                  type="button"
                  disabled={isTraining}
                  onClick={() => setConfig((c) => ({ ...c, lookbackDraws: win }))}
                  className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                    config.lookbackDraws === win
                      ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {win === 0 ? 'Todo' : win}
                </button>
              ))}
            </div>
          </div>

          {/* Hyperparameter Sliders */}
          <div className="space-y-3 pt-1 border-t border-slate-800">
            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Secuencia de Saltos (L)</span>
                <span className="text-cyan-300 tabular-nums">{config.gapSeqLen} ciclos</span>
              </div>
              <input
                type="range"
                min={4}
                max={14}
                step={1}
                disabled={isTraining}
                value={config.gapSeqLen}
                onChange={(e) => {
                  setActivePreset('custom');
                  setConfig((c) => ({ ...c, gapSeqLen: Number(e.target.value) }));
                }}
                className="w-full accent-cyan-500 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Dimensión Oculta (H)</span>
                <span className="text-cyan-300 tabular-nums">{config.hiddenDim} neuronas</span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {[8, 16, 24].map((h) => (
                  <button
                    key={h}
                    type="button"
                    disabled={isTraining}
                    onClick={() => {
                      setActivePreset('custom');
                      setConfig((c) => ({
                        ...c,
                        hiddenDim: h,
                        attentionHeads: h === 8 ? Math.min(2, c.attentionHeads) : c.attentionHeads,
                      }));
                    }}
                    className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                      config.hiddenDim === h
                        ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                        : 'bg-slate-900 border-slate-800 text-slate-400'
                    }`}
                  >
                    H={h}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Cabezas Atención Cruzada</span>
                <span className="text-cyan-300 tabular-nums">{config.attentionHeads} cabezas</span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {[1, 2, 4].map((heads) => (
                  <button
                    key={heads}
                    type="button"
                    disabled={isTraining || config.hiddenDim % heads !== 0}
                    onClick={() => {
                      setActivePreset('custom');
                      setConfig((c) => ({ ...c, attentionHeads: heads }));
                    }}
                    className={`py-1 text-[11px] font-mono rounded border cursor-pointer disabled:opacity-35 ${
                      config.attentionHeads === heads
                        ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                        : 'bg-slate-900 border-slate-800 text-slate-400'
                    }`}
                  >
                    {heads}x
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Épocas de Entrenamiento</span>
                <span className="text-cyan-300 tabular-nums">{config.epochs}</span>
              </div>
              <input
                type="range"
                min={8}
                max={50}
                step={2}
                disabled={isTraining}
                value={config.epochs}
                onChange={(e) => {
                  setActivePreset('custom');
                  setConfig((c) => ({ ...c, epochs: Number(e.target.value) }));
                }}
                className="w-full accent-cyan-500 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Tasa Aprendizaje / L2</span>
                <span className="text-cyan-300 tabular-nums">
                  {config.learningRate.toFixed(3)} · {config.l2Decay.toFixed(4)}
                </span>
              </div>
              <input
                type="range"
                min={0.002}
                max={0.02}
                step={0.001}
                disabled={isTraining}
                value={config.learningRate}
                onChange={(e) => {
                  setActivePreset('custom');
                  setConfig((c) => ({ ...c, learningRate: Number(e.target.value) }));
                }}
                className="w-full accent-cyan-500 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Umbral SNR Señal/Ruido</span>
                <span className="text-amber-300 tabular-nums">{config.noiseSnrThreshold.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={1.2}
                max={2.5}
                step={0.05}
                disabled={isTraining}
                value={config.noiseSnrThreshold}
                onChange={(e) => setConfig((c) => ({ ...c, noiseSnrThreshold: Number(e.target.value) }))}
                className="w-full accent-amber-500 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Rango Suma Gaussiana</span>
                <span className="text-cyan-300 tabular-nums">
                  ±{config.sumSigmaBand.toFixed(1)}σ ({diagnostics.sumDistribution.rangeMin}–
                  {diagnostics.sumDistribution.rangeMax})
                </span>
              </div>
              <input
                type="range"
                min={1.0}
                max={2.5}
                step={0.1}
                value={config.sumSigmaBand}
                onChange={(e) => setConfig((c) => ({ ...c, sumSigmaBand: Number(e.target.value) }))}
                className="w-full accent-cyan-500 cursor-pointer"
              />
              <div className="text-[10px] font-mono text-slate-500 flex justify-between mt-0.5 tabular-nums">
                <span>Cubre {diagnostics.sumDistribution.inBandPct.toFixed(1)}% de sorteos</span>
                <span>μ={diagnostics.sumDistribution.meanSum.toFixed(1)}</span>
              </div>
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Máx. Consecutivos en Boleto</span>
                <span className="text-cyan-300 tabular-nums">
                  {config.maxConsecutives === 0 ? 'Sin límite' : `≤ ${config.maxConsecutives} seguidos`}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {[
                  { val: 0, label: 'Libre' },
                  { val: 1, label: '≤1' },
                  { val: 2, label: '≤2' },
                  { val: 3, label: '≤3' },
                ].map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => setConfig((c) => ({ ...c, maxConsecutives: opt.val }))}
                    className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                      config.maxConsecutives === opt.val
                        ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                        : 'bg-slate-900 border-slate-800 text-slate-400'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Diversidad Cartera (Solape Máx.)</span>
                <span className="text-cyan-300 tabular-nums">
                  {config.maxTicketOverlap === 0 ? 'Sin límite' : `≤ ${config.maxTicketOverlap} iguales`}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {[
                  { val: 2, label: '≤2' },
                  { val: 3, label: '≤3' },
                  { val: 4, label: '≤4' },
                  { val: 0, label: 'Libre' },
                ].map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => setConfig((c) => ({ ...c, maxTicketOverlap: opt.val }))}
                    className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                      config.maxTicketOverlap === opt.val
                        ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                        : 'bg-slate-900 border-slate-800 text-slate-400'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-[11px] font-mono mb-1">
                <span className="text-slate-400">Parada Temprana (OOS)</span>
                <span className="text-cyan-300 tabular-nums">
                  {config.earlyStoppingPatience === 0
                    ? 'Desactivada'
                    : `${config.earlyStoppingPatience} épocas`}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {[0, 4, 5, 8].map((pat) => (
                  <button
                    key={pat}
                    type="button"
                    disabled={isTraining}
                    onClick={() => setConfig((c) => ({ ...c, earlyStoppingPatience: pat }))}
                    className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                      config.earlyStoppingPatience === pat
                        ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                        : 'bg-slate-900 border-slate-800 text-slate-400'
                    }`}
                  >
                    {pat === 0 ? 'Off' : `${pat} ép`}
                  </button>
                ))}
              </div>
            </div>

            {/* Portfolio Mode, Size, Anti-Popularity EV, Bagging */}
            <div className="pt-2 border-t border-slate-800 space-y-2.5">
              <div>
                <div className="flex justify-between text-[11px] font-mono mb-1">
                  <span className="text-slate-400">Modo & Tamaño Cartera</span>
                  <span className="text-cyan-300 tabular-nums">
                    {config.selectionMode === 'wheeling' ? 'Wheeling' : 'Diverso'} · {config.portfolioSize} bol.
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1 mb-1.5">
                  {[
                    { id: 'wheeling' as const, label: 'Wheeling t-si-m' },
                    { id: 'diversified' as const, label: 'Solape Directo' },
                  ].map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, selectionMode: m.id }))}
                      className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                        config.selectionMode === m.id
                          ? 'bg-cyan-950/60 border-cyan-500 text-cyan-300 font-semibold'
                          : 'bg-slate-900 border-slate-800 text-slate-400'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
                <div className="grid grid-cols-3 gap-1">
                  {[5, 8, 12].map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, portfolioSize: sz }))}
                      className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                        config.portfolioSize === sz
                          ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                          : 'bg-slate-900 border-slate-800 text-slate-400'
                      }`}
                    >
                      {sz} boletos
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex justify-between text-[11px] font-mono mb-1">
                  <span className="text-slate-400">Índice Anti-Popularidad (EV)</span>
                  <span className="text-emerald-300 tabular-nums">
                    {config.antiPopularityWeight === 0
                      ? 'Off'
                      : config.antiPopularityWeight >= 0.6
                      ? 'EV Máx'
                      : 'Equil.'}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1">
                  {[
                    { val: 0, label: 'Off (0%)' },
                    { val: 0.35, label: 'Equil. 35%' },
                    { val: 0.7, label: 'EV 70%' },
                  ].map((opt) => (
                    <button
                      key={opt.val}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, antiPopularityWeight: opt.val }))}
                      className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                        Math.abs(config.antiPopularityWeight - opt.val) < 0.05
                          ? 'bg-slate-800 border-emerald-500 text-emerald-300'
                          : 'bg-slate-900 border-slate-800 text-slate-400'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex justify-between text-[11px] font-mono mb-1">
                  <span className="text-slate-400">Bagging Multi-Semilla</span>
                  <span className="text-cyan-300 tabular-nums">{config.baggingSeeds}x red(es)</span>
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {[
                    { val: 1, label: '1x Rápido' },
                    { val: 3, label: '3x Estable (Bag)' },
                  ].map((opt) => (
                    <button
                      key={opt.val}
                      type="button"
                      disabled={isTraining}
                      onClick={() => setConfig((c) => ({ ...c, baggingSeeds: opt.val }))}
                      className={`py-1 text-[11px] font-mono rounded border cursor-pointer ${
                        config.baggingSeeds === opt.val
                          ? 'bg-slate-800 border-cyan-500 text-cyan-300'
                          : 'bg-slate-900 border-slate-800 text-slate-400'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Toggles: Structural Filters + Historical Regime Segmentation */}
          <div className="space-y-2 pt-2 border-t border-slate-800">
            <label className="flex items-start gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={config.applyStructuralFilters}
                onChange={(e) => setConfig((c) => ({ ...c, applyStructuralFilters: e.target.checked }))}
                className="mt-0.5 accent-cyan-500"
              />
              <span className="text-xs text-slate-300 leading-snug">
                Respetar rango de suma [{diagnostics.sumDistribution.rangeMin}–{diagnostics.sumDistribution.rangeMax}], paridad, decenas y máx. consecutivos
              </span>
            </label>

            <label className="flex items-start gap-2 cursor-pointer">
              <input
                type="checkbox"
                disabled={isTraining}
                checked={config.autoRegimeSegmentation}
                onChange={(e) => setConfig((c) => ({ ...c, autoRegimeSegmentation: e.target.checked }))}
                className="mt-0.5 accent-cyan-500"
              />
              <span className="text-xs text-slate-300 leading-snug">
                Segmentar cambios de régimen histórico{' '}
                <span className="block text-[10px] font-mono text-cyan-400/90 mt-0.5">
                  {diagnostics.regimeInfo.reason}
                </span>
              </span>
            </label>
          </div>

          {/* Train / Cancel Trigger */}
          <div className="pt-2 border-t border-slate-800 space-y-2">
            {!isTraining ? (
              <button
                type="button"
                onClick={handleStartTraining}
                className="w-full py-2.5 px-3 rounded bg-cyan-600 hover:bg-cyan-500 text-slate-950 font-semibold text-xs uppercase tracking-wider font-mono flex items-center justify-center gap-2 transition cursor-pointer whitespace-nowrap"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                Entrenar Red Neuronal
              </button>
            ) : (
              <button
                type="button"
                onClick={handleCancelTraining}
                className="w-full py-2.5 px-3 rounded bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs uppercase tracking-wider font-mono flex items-center justify-center gap-2 transition cursor-pointer whitespace-nowrap"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                Cancelar ({liveEpochs.length}/{config.epochs})
              </button>
            )}

            {isTraining && (
              <div className="w-full bg-slate-900 border border-slate-800 h-2 rounded overflow-hidden">
                <div
                  className="bg-cyan-500 h-full transition-all duration-150"
                  style={{ width: `${Math.min(100, (liveEpochs.length / Math.max(1, config.epochs)) * 100)}%` }}
                />
              </div>
            )}

            {trainError && (
              <p className="text-xs text-rose-400 font-mono bg-rose-950/40 border border-rose-900 rounded p-2">
                {trainError}
              </p>
            )}

            <div className="text-[11px] font-mono text-slate-400 space-y-1 pt-1">
              <div className="flex justify-between">
                <span>Bolas Señal (FDR q≤0.15):</span>
                <span className="text-emerald-400 tabular-nums">
                  {diagnostics.synchrony.signalBallsCount} ({diagnostics.synchrony.fdrSignificantCount} FDR)
                </span>
              </div>
              <div className="flex justify-between">
                <span>Bolas Ruido Mixto:</span>
                <span className="text-amber-400 tabular-nums">{diagnostics.synchrony.mixedBallsCount}</span>
              </div>
              <div className="flex justify-between">
                <span>Bolas Azar Puro:</span>
                <span className="text-rose-400 tabular-nums">{diagnostics.synchrony.noiseBallsCount}</span>
              </div>
              {trainingResult && (
                <>
                  <div className="flex justify-between pt-1 border-t border-slate-800/70">
                    <span>Checkpoint / Bagging:</span>
                    <span className="text-cyan-300 tabular-nums">
                      Ép.{trainingResult.bestEpoch} · {trainingResult.baggingSeeds}x
                      {trainingResult.earlyStopped ? ' (ES)' : ''}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Calibración (T / ECE):</span>
                    <span className="text-slate-200 tabular-nums">
                      T={trainingResult.calibrationTemperature.toFixed(2)} · {(trainingResult.valEce * 100).toFixed(2)}%
                    </span>
                  </div>
                </>
              )}
            </div>
          </div>
        </aside>

        {/* Main Analysis Stage */}
        <section className="lg:col-span-8 xl:col-span-9 space-y-4">
          {/* Row 1: Convergence Curve & Noise Audit Metrics */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-7 bg-slate-950 border border-slate-800 rounded-lg p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex items-center gap-2">
                  <TrendingDown className="w-4 h-4 text-cyan-400" />
                  <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                    Convergencia Causal (Train vs Validación OOS)
                  </h3>
                </div>
                <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
                  <span className="flex items-center gap-1">
                    <span className="inline-block w-3 border-t-2 border-dashed border-amber-400" />
                    Train
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="inline-block w-3 border-t-2 border-cyan-400" />
                    Validación OOS
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="inline-block w-3 border-t border-dotted border-rose-400" />
                    Azar Geo(p₀)
                  </span>
                </div>
              </div>

              {activeEpochsSeries.length === 0 ? (
                <div className="h-[210px] border border-dashed border-slate-800 rounded flex flex-col items-center justify-center text-center px-6">
                  <Activity className="w-6 h-6 text-slate-600 mb-2" />
                  <p className="text-xs text-slate-300 font-medium">
                    Diagnóstico estadístico de ciclos y ruido cargado. Pulsa <strong className="text-cyan-400">Entrenar Red Neuronal</strong> para ajustar el codificador temporal con autoatención cruzada.
                  </p>
                  <p className="text-[11px] font-mono text-slate-500 mt-1">
                    Validación estricta 80% pasado / 20% futuro no visto (cero fuga temporal)
                  </p>
                </div>
              ) : (
                <div className="relative">
                  <svg
                    viewBox={`0 0 ${chartW} ${chartH}`}
                    className="w-full h-[210px] cursor-crosshair select-none"
                    onMouseLeave={() => setHoveredEpochIdx(null)}
                    onMouseMove={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const relX = ((e.clientX - rect.left) / rect.width) * chartW;
                      const frac = Math.max(0, Math.min(1, (relX - padL) / (chartW - padL - padR)));
                      const idx = Math.round(frac * Math.max(0, activeEpochsSeries.length - 1));
                      setHoveredEpochIdx(idx);
                    }}
                  >
                    {/* Grid lines */}
                    {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                      const y = padT + t * (chartH - padT - padB);
                      const val = lossBounds.maxY - t * (lossBounds.maxY - lossBounds.minY);
                      return (
                        <g key={t}>
                          <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#1e293b" strokeWidth={1} />
                          <text
                            x={padL - 6}
                            y={y + 3}
                            textAnchor="end"
                            className="fill-slate-500 text-[10px] font-mono"
                          >
                            {val.toFixed(4)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Uniform random baseline */}
                    <line
                      x1={padL}
                      y1={baselineY}
                      x2={chartW - padR}
                      y2={baselineY}
                      stroke="#fb7185"
                      strokeWidth={1.2}
                      strokeDasharray="3 3"
                    />

                    {/* Train curve */}
                    <polyline
                      fill="none"
                      stroke="#fbbf24"
                      strokeWidth={1.5}
                      strokeDasharray="5 3"
                      points={buildPolyline((m) => m.trainLogLoss)}
                    />

                    {/* Val OOS curve */}
                    <polyline
                      fill="none"
                      stroke="#06b6d4"
                      strokeWidth={2}
                      points={buildPolyline((m) => m.valLogLoss)}
                    />

                    {/* Crosshair */}
                    {hoveredEpochIdx !== null && activeEpochsSeries[hoveredEpochIdx] && (
                      <line
                        x1={
                          padL +
                          (activeEpochsSeries.length === 1
                            ? 0.5
                            : hoveredEpochIdx / Math.max(1, activeEpochsSeries.length - 1)) *
                            (chartW - padL - padR)
                        }
                        y1={padT}
                        x2={
                          padL +
                          (activeEpochsSeries.length === 1
                            ? 0.5
                            : hoveredEpochIdx / Math.max(1, activeEpochsSeries.length - 1)) *
                            (chartW - padL - padR)
                        }
                        y2={chartH - padB}
                        stroke="#64748b"
                        strokeWidth={1}
                      />
                    )}
                  </svg>

                  {hoveredEpochIdx !== null && activeEpochsSeries[hoveredEpochIdx] && (
                    <div className="mt-1 px-2.5 py-1 bg-slate-900 border border-slate-800 rounded text-[11px] font-mono tabular-nums flex flex-wrap gap-3 text-slate-300">
                      <span>Época {activeEpochsSeries[hoveredEpochIdx].epoch}</span>
                      <span className="text-amber-300">
                        Train: {activeEpochsSeries[hoveredEpochIdx].trainLogLoss.toFixed(5)}
                      </span>
                      <span className="text-cyan-300">
                        Val OOS: {activeEpochsSeries[hoveredEpochIdx].valLogLoss.toFixed(5)}
                      </span>
                      <span className="text-rose-300">
                        Azar: {activeEpochsSeries[hoveredEpochIdx].uniformLogLoss.toFixed(5)}
                      </span>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Noise Audit & Benchmark Card */}
            <div className="xl:col-span-5 bg-slate-950 border border-slate-800 rounded-lg p-4 flex flex-col justify-between space-y-3">
              <div>
                <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold mb-2">
                  Auditoría de Ruido y Comparativa OOS
                </h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Si el bombo es puramente aleatorio, la distancia entre apariciones sigue una ley{' '}
                  <span className="font-mono text-slate-200">Geo(p₀)</span> con{' '}
                  <span className="font-mono text-slate-200">CV={diagnostics.theoreticalCv.toFixed(3)}</span>. La red
                  comprueba si hay desviaciones reales y si se repiten entre números.
                </p>
              </div>

              <div className="grid grid-cols-2 gap-2.5 font-mono tabular-nums">
                <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                  <div className="text-[10px] uppercase text-slate-400">Val Log-Loss Red</div>
                  <div className="text-lg font-bold text-slate-100 mt-0.5">
                    {trainingResult ? trainingResult.finalValLogLoss.toFixed(5) : '—'}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {trainingResult
                      ? `Ratio vs Azar: ${(trainingResult.noiseFloorRatio * 100).toFixed(2)}%`
                      : 'Sin entrenar aún'}
                  </div>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                  <div className="text-[10px] uppercase text-slate-400">Brier Score OOS</div>
                  <div className="text-lg font-bold text-slate-100 mt-0.5">
                    {trainingResult ? trainingResult.finalValBrier.toFixed(5) : '—'}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {trainingResult
                      ? `Azar: ${trainingResult.uniformBaselineBrier.toFixed(5)}`
                      : `p₀=${(diagnostics.theoreticalRate * 100).toFixed(2)}%`}
                  </div>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                  <div className="text-[10px] uppercase text-slate-400">Top-K Hit Rate OOS</div>
                  <div className="text-lg font-bold text-cyan-400 mt-0.5">
                    {trainingResult ? `${(trainingResult.finalValTopKAccuracy * 100).toFixed(2)}%` : '—'}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Azar: {(diagnostics.theoreticalRate * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded p-2.5 flex flex-col justify-between">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10px] uppercase text-slate-400">Ensamble 7 Modelos</span>
                    {trainingResult && !trainingResult.ensembleBenchmark && (
                      <button
                        type="button"
                        disabled={isBenchmarkingEnsemble}
                        onClick={handleBenchmarkEnsemble}
                        className="text-[10px] font-mono text-cyan-400 hover:text-cyan-300 flex items-center gap-1 cursor-pointer whitespace-nowrap disabled:opacity-50"
                      >
                        <RefreshCw className={`w-2.5 h-2.5 ${isBenchmarkingEnsemble ? 'animate-spin' : ''}`} />
                        {isBenchmarkingEnsemble ? 'Calc...' : 'Comparar'}
                      </button>
                    )}
                  </div>
                  <div className="text-lg font-bold text-slate-100 mt-0.5">
                    {trainingResult?.ensembleBenchmark
                      ? trainingResult.ensembleBenchmark.logLoss.toFixed(5)
                      : '—'}
                  </div>
                  <div className="text-[11px] text-slate-400 truncate">
                    {trainingResult?.ensembleBenchmark
                      ? `Brier ${trainingResult.ensembleBenchmark.brierScore.toFixed(5)} · Δ ${(
                          (trainingResult.finalValLogLoss - trainingResult.ensembleBenchmark.logLoss) *
                          1000
                        ).toFixed(2)}m`
                      : trainingResult
                      ? `${trainingResult.paramCount.toLocaleString()} páram · ${trainingResult.fitTimeMs} ms`
                      : 'Requiere entrenar'}
                  </div>
                </div>
              </div>

              {diagnostics.synchrony.maxPair && (
                <div className="border-t border-slate-800 pt-2.5 text-xs font-mono flex items-center justify-between text-slate-300">
                  <span className="text-slate-400">Mayor repetición de ciclo:</span>
                  <span className="text-cyan-300 tabular-nums">
                    Bola {diagnostics.synchrony.maxPair.a} ↔ Bola {diagnostics.synchrony.maxPair.b} (
                    {(diagnostics.synchrony.maxPair.synchrony * 100).toFixed(1)}%)
                  </span>
                </div>
              )}
            </div>
          </div>

          {/* Row 2: Per-Number Periodicity, Noise & Neural Table + Selected Number Inspector */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            {/* Table */}
            <div className="xl:col-span-7 bg-slate-950 border border-slate-800 rounded-lg p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                  Periodicidad, Ruido y Probabilidad por Número
                </h3>
                <span className="text-[11px] font-mono text-slate-400">
                  Haz clic en una fila para inspeccionar su ciclo y repetición
                </span>
              </div>

              <div className="overflow-x-auto max-h-[360px] overflow-y-auto border border-slate-800 rounded">
                <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                  <thead className="bg-slate-900 sticky top-0 z-10 text-[10px] uppercase text-slate-400 border-b border-slate-800">
                    <tr>
                      {[
                        { key: 'number', label: 'Núm' },
                        { key: 'hitsCount', label: 'Salidas' },
                        { key: 'estimatedPeriod', label: 'Ciclo T̂' },
                        { key: 'currentLag', label: 'Atraso' },
                        { key: 'phase', label: 'Fase φ' },
                        { key: 'cvRatio', label: 'CV/Azar' },
                        { key: 'spectralSnr', label: 'SNR' },
                        { key: 'permutationPValue', label: 'p-val' },
                        { key: 'fdrQValue', label: 'FDR q' },
                        { key: 'splitHalfStability', label: 'Estab.' },
                        { key: 'probability', label: trainingResult ? 'P(Red)' : 'Frec.' },
                      ].map((col) => (
                        <th
                          key={col.key}
                          onClick={() => handleSort(col.key as SortKey)}
                          className="px-2 py-2 cursor-pointer hover:text-cyan-300 select-none whitespace-nowrap"
                        >
                          <span className="inline-flex items-center gap-1">
                            {col.label}
                            <ArrowUpDown className="w-2.5 h-2.5 opacity-60" />
                          </span>
                        </th>
                      ))}
                      <th className="px-2 py-2 whitespace-nowrap">Régimen</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-900">
                    {sortedBallRows.map((row) => {
                      const isSel = row.number === inspectedBallNum;
                      const rInfo = regimeLabel(row.regime);
                      const pred = predictionByNum.get(row.number);
                      const displayProb = pred ? pred.probability : row.empiricalRate;
                      const inWindow = row.phase >= 0.85 && row.phase <= 1.3;
                      return (
                        <tr
                          key={row.number}
                          onClick={() => setSelectedBall(row.number)}
                          className={`cursor-pointer transition ${
                            isSel
                              ? 'bg-cyan-950/45 text-slate-100'
                              : 'hover:bg-slate-900/80 text-slate-300'
                          }`}
                        >
                          <td className="px-2 py-1.5 font-bold text-slate-100">{row.number}</td>
                          <td className="px-2 py-1.5">{row.hitsCount}</td>
                          <td className="px-2 py-1.5">{row.estimatedPeriod.toFixed(1)}</td>
                          <td className="px-2 py-1.5">{row.currentLag}</td>
                          <td className={`px-2 py-1.5 ${inWindow ? 'text-cyan-300 font-semibold' : ''}`}>
                            {(row.phase * 100).toFixed(0)}%
                          </td>
                          <td
                            className={`px-2 py-1.5 ${
                              row.cvRatio < 0.88
                                ? 'text-emerald-400'
                                : row.cvRatio > 1.15
                                ? 'text-amber-400'
                                : 'text-slate-400'
                            }`}
                          >
                            {row.cvRatio.toFixed(2)}
                          </td>
                          <td
                            className={`px-2 py-1.5 ${
                              row.spectralSnr >= config.noiseSnrThreshold
                                ? 'text-emerald-400 font-semibold'
                                : 'text-slate-300'
                            }`}
                          >
                            {row.spectralSnr.toFixed(2)}x
                          </td>
                          <td className="px-2 py-1.5 text-slate-400">{row.permutationPValue.toFixed(2)}</td>
                          <td
                            className={`px-2 py-1.5 ${
                              row.fdrQValue <= 0.15 ? 'text-emerald-400 font-semibold' : 'text-slate-500'
                            }`}
                          >
                            {row.fdrQValue.toFixed(2)}
                          </td>
                          <td
                            className={`px-2 py-1.5 ${
                              row.splitHalfStability >= 0.72
                                ? 'text-emerald-400'
                                : row.splitHalfStability < 0.45
                                ? 'text-rose-400'
                                : 'text-slate-300'
                            }`}
                          >
                            {(row.splitHalfStability * 100).toFixed(0)}%
                          </td>
                          <td className="px-2 py-1.5 text-cyan-300 font-semibold">
                            {(displayProb * 100).toFixed(2)}%
                          </td>
                          <td className={`px-2 py-1.5 whitespace-nowrap ${rInfo.toneClass}`}>
                            {rInfo.glyph} {rInfo.text.split(' ')[0]}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Individual Ball Cycle vs Random Geometric Inspector */}
            <div className="xl:col-span-5 bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <div className="flex items-center gap-2">
                  <LottoBall number={inspectedBallNum} kind={activePool.kind} size="sm" />
                  <div>
                    <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                      Inspector de Ciclo · Bola {inspectedBallNum}
                    </h3>
                    {inspectedDiag && (
                      <p className="text-[11px] font-mono text-slate-400">
                        T̂={inspectedDiag.estimatedPeriod.toFixed(2)} · 1ªM:{inspectedDiag.half1Period.toFixed(1)}/2ªM:{inspectedDiag.half2Period.toFixed(1)} · FDR q={inspectedDiag.fdrQValue.toFixed(2)}
                      </p>
                    )}
                  </div>
                </div>
                {inspectedDiag && (
                  <span className={`text-xs font-mono font-semibold ${regimeLabel(inspectedDiag.regime).toneClass}`}>
                    {regimeLabel(inspectedDiag.regime).glyph} {regimeLabel(inspectedDiag.regime).text}
                  </span>
                )}
              </div>

              {inspectedDiag && (
                <>
                  {/* Recent Inter-arrival Gaps Strip */}
                  <div>
                    <div className="text-[11px] font-mono text-slate-400 mb-1">
                      Últimos intervalos reales entre salidas (sorteos):
                    </div>
                    <div className="flex flex-wrap gap-1 font-mono tabular-nums text-[11px]">
                      {inspectedDiag.recentGaps.length === 0 ? (
                        <span className="text-slate-500">Sin suficientes repeticiones</span>
                      ) : (
                        inspectedDiag.recentGaps.map((g, idx) => (
                          <span
                            key={idx}
                            className="px-1.5 py-0.5 bg-slate-900 border border-slate-800 rounded text-slate-200"
                          >
                            {g}
                          </span>
                        ))
                      )}
                      <span className="px-1.5 py-0.5 bg-cyan-950/60 border border-cyan-700 rounded text-cyan-300">
                        actual: {inspectedDiag.currentLag}
                      </span>
                    </div>
                  </div>

                  {/* Observed Gap Distribution vs Theoretical Geometric Baseline */}
                  <div>
                    <div className="flex justify-between text-[11px] font-mono text-slate-400 mb-1.5">
                      <span>Distribución de Saltos Observada vs Geo(p₀)</span>
                      <span>Entropía {(inspectedDiag.gapEntropyRatio * 100).toFixed(0)}%</span>
                    </div>
                    <div className="space-y-1.5">
                      {inspectedDiag.histogramComparison.map((bk) => {
                        const maxPct = Math.max(
                          35,
                          ...inspectedDiag.histogramComparison.map((x) => Math.max(x.observedPct, x.geometricPct))
                        );
                        return (
                          <div key={bk.gapBucket} className="grid grid-cols-12 items-center gap-2 text-[11px] font-mono tabular-nums">
                            <span className="col-span-2 text-slate-400">{bk.gapBucket}</span>
                            <div className="col-span-7 relative h-3.5 bg-slate-900 border border-slate-800 rounded overflow-hidden">
                              <div
                                className="h-full bg-cyan-600/75"
                                style={{ width: `${(bk.observedPct / maxPct) * 100}%` }}
                              />
                              <div
                                className="absolute top-0 bottom-0 w-0.5 bg-amber-400"
                                style={{ left: `${(bk.geometricPct / maxPct) * 100}%` }}
                                title={`Azar teórico: ${bk.geometricPct.toFixed(1)}%`}
                              />
                            </div>
                            <span className="col-span-3 text-right text-slate-300">
                              {bk.observedPct.toFixed(1)}%{' '}
                              <span className="text-amber-400">/{bk.geometricPct.toFixed(0)}%</span>
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Top Repeating / Synchronized Numbers for this Ball */}
                  <div className="pt-2 border-t border-slate-800">
                    <div className="text-[11px] font-mono text-slate-400 mb-1.5">
                      ¿Se repite este ciclo en otros números? (Pares más sincronizados):
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono tabular-nums">
                      {(inspectedPrediction
                        ? inspectedPrediction.topAttentionPartners.slice(0, 4).map((p) => ({
                            partner: p.partner,
                            scoreLabel: `Attn ${(p.weight * 100).toFixed(2)}%`,
                          }))
                        : diagnostics.synchrony.topPairs
                            .filter((p) => p.a === inspectedBallNum || p.b === inspectedBallNum)
                            .slice(0, 4)
                            .map((p) => ({
                              partner: p.a === inspectedBallNum ? p.b : p.a,
                              scoreLabel: `Sync ${(p.synchrony * 100).toFixed(0)}%`,
                            }))
                      ).map((item) => (
                        <button
                          key={item.partner}
                          type="button"
                          onClick={() => setSelectedBall(item.partner)}
                          className="flex items-center justify-between px-2 py-1 bg-slate-900 hover:bg-slate-800 border border-slate-800 rounded text-slate-200 cursor-pointer"
                        >
                          <span>Bola {item.partner}</span>
                          <span className="text-cyan-300">{item.scoreLabel}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Row 3: Cross-Number D x D Synchrony & Attention Heatmap */}
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Grid className="w-4 h-4 text-cyan-400" />
                <div>
                  <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                    Matriz Cruzada {diagnostics.synchrony.domainSize}×{diagnostics.synchrony.domainSize}: Repetición de Ciclos y Atención
                  </h3>
                  <p className="text-[11px] text-slate-400">
                    Verifica qué números comparten fase, periodo o flujo de atención neuronal mutua. Haz clic en cualquier celda para inspeccionar el par.
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setMatrixMode('synchrony')}
                  className={`px-2.5 py-1 text-[11px] font-mono rounded border cursor-pointer whitespace-nowrap ${
                    matrixMode === 'synchrony'
                      ? 'bg-cyan-950/60 border-cyan-500 text-cyan-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400'
                  }`}
                >
                  Sincronía Empírica
                </button>
                <button
                  type="button"
                  disabled={!trainingResult}
                  onClick={() => setMatrixMode('attention')}
                  className={`px-2.5 py-1 text-[11px] font-mono rounded border cursor-pointer whitespace-nowrap disabled:opacity-40 ${
                    matrixMode === 'attention'
                      ? 'bg-cyan-950/60 border-cyan-500 text-cyan-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400'
                  }`}
                >
                  Atención Neuronal {trainingResult ? '' : '(Entrenar)'}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
              <div className="xl:col-span-8 overflow-x-auto">
                <div
                  className="inline-grid gap-[1px] bg-slate-900 p-1 border border-slate-800 rounded cursor-crosshair"
                  style={{
                    gridTemplateColumns: `repeat(${diagnostics.synchrony.domainSize}, minmax(8px, 14px))`,
                  }}
                  onMouseLeave={() => setHoveredCell(null)}
                >
                  {activeMatrix.map((row, i) =>
                    row.map((val, j) => {
                      const isDiag = i === j;
                      const isHighlighted =
                        activePool.minimum + i === inspectedBallNum ||
                        activePool.minimum + j === inspectedBallNum;
                      return (
                        <button
                          key={`${i}_${j}`}
                          type="button"
                          onMouseEnter={() => setHoveredCell({ i, j })}
                          onClick={() => setSelectedBall(activePool.minimum + i)}
                          className={`aspect-square w-full block ${
                            isHighlighted ? 'ring-1 ring-white/40' : ''
                          }`}
                          style={{
                            backgroundColor: isDiag
                              ? '#1e293b'
                              : heatColor(val, matrixMode, maxAttnValue),
                          }}
                          aria-label={`Par ${activePool.minimum + i}-${activePool.minimum + j}`}
                        />
                      );
                    })
                  )}
                </div>

                <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mt-2 max-w-[560px]">
                  <span>
                    {matrixMode === 'synchrony' ? '-1.0 (Anti-fase)' : '0.0% Atención'}
                  </span>
                  <span className="text-slate-300">
                    {matrixMode === 'synchrony' ? '0.0 (Independiente)' : 'Escala Calibrada'}
                  </span>
                  <span>
                    {matrixMode === 'synchrony'
                      ? '+1.0 (Ciclo Compartido)'
                      : `${(maxAttnValue * 100).toFixed(1)}% Máx`}
                  </span>
                </div>
              </div>

              <div className="xl:col-span-4 bg-slate-900 border border-slate-800 rounded p-3 space-y-2.5 text-xs font-mono tabular-nums">
                <div className="flex items-center gap-1.5 text-slate-300 border-b border-slate-800 pb-1.5">
                  <Crosshair className="w-3.5 h-3.5 text-cyan-400" />
                  <span>Lectura de Celda</span>
                </div>
                {hoveredPairDetails ? (
                  <div className="space-y-1.5">
                    <div className="text-sm font-bold text-slate-100">
                      Bola {hoveredPairDetails.numA} ↔ Bola {hoveredPairDetails.numB}
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Sincronía de Ciclo:</span>
                      <span className="text-cyan-300">
                        {(hoveredPairDetails.syncVal * 100).toFixed(1)}%
                      </span>
                    </div>
                    {hoveredPairDetails.attnVal !== null && (
                      <div className="flex justify-between text-slate-300">
                        <span>Peso Atención Red:</span>
                        <span className="text-amber-300">
                          {(hoveredPairDetails.attnVal * 100).toFixed(2)}%
                        </span>
                      </div>
                    )}
                    <div className="flex justify-between text-slate-400 text-[11px]">
                      <span>Ciclo T̂({hoveredPairDetails.numA}):</span>
                      <span>{hoveredPairDetails.dA?.estimatedPeriod.toFixed(2)}</span>
                    </div>
                    <div className="flex justify-between text-slate-400 text-[11px]">
                      <span>Ciclo T̂({hoveredPairDetails.numB}):</span>
                      <span>{hoveredPairDetails.dB?.estimatedPeriod.toFixed(2)}</span>
                    </div>
                  </div>
                ) : (
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Pasa el cursor por cualquier celda de la matriz para inspeccionar si el ciclo de dos números oscila sincronizado o es ruido independiente.
                  </p>
                )}

                <div className="border-t border-slate-800 pt-2">
                  <div className="text-[10px] uppercase text-slate-400 mb-1">
                    Top Pares con Mayor Repetición
                  </div>
                  <div className="space-y-1">
                    {diagnostics.synchrony.topPairs.slice(0, 4).map((p) => (
                      <div
                        key={`${p.a}_${p.b}`}
                        onClick={() => setSelectedBall(p.a)}
                        className="flex justify-between text-[11px] cursor-pointer hover:text-cyan-300 text-slate-300"
                      >
                        <span>
                          {p.a} ↔ {p.b} (ΔT={p.cycleDiff.toFixed(1)})
                        </span>
                        <span className={p.synchrony >= 0 ? 'text-cyan-400' : 'text-amber-400'}>
                          {(p.synchrony * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Row 4: Draw Sum Distribution & Target Range Verification */}
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-cyan-400" />
                <div>
                  <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                    Distribución de Suma de los Resultados Sorteados & Rango Activo
                  </h3>
                  <p className="text-[11px] text-slate-400">
                    La red recibe el Z-score histórico de suma y restringe los boletos al rango central ±
                    {diagnostics.sumDistribution.sigmaBand.toFixed(1)}σ ({diagnostics.sumDistribution.rangeMin}–
                    {diagnostics.sumDistribution.rangeMax}), que agrupa el{' '}
                    {diagnostics.sumDistribution.inBandPct.toFixed(1)}% de sorteos reales.
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap gap-3 text-[11px] font-mono tabular-nums text-slate-300">
                <span>
                  μ obs: <strong className="text-slate-100">{diagnostics.sumDistribution.meanSum.toFixed(1)}</strong>
                </span>
                <span>·</span>
                <span>
                  σ obs: <strong className="text-slate-100">{diagnostics.sumDistribution.stdSum.toFixed(1)}</strong>
                </span>
                <span>·</span>
                <span>
                  Q25–Q75:{' '}
                  <strong className="text-cyan-300">
                    {Math.round(diagnostics.sumDistribution.q25Sum)}–{Math.round(diagnostics.sumDistribution.q75Sum)}
                  </strong>
                </span>
                {diagnostics.sumDistribution.lastDrawSum !== null && (
                  <>
                    <span>·</span>
                    <span>
                      Último:{' '}
                      <strong className="text-amber-300">
                        {diagnostics.sumDistribution.lastDrawSum} (Z=
                        {(diagnostics.sumDistribution.lastDrawSumZ ?? 0) >= 0 ? '+' : ''}
                        {(diagnostics.sumDistribution.lastDrawSumZ ?? 0).toFixed(2)})
                      </strong>
                    </span>
                  </>
                )}
              </div>
            </div>

            {diagnostics.sumDistribution.bins.length > 0 && (() => {
              const sDist = diagnostics.sumDistribution;
              const bins = sDist.bins;
              const sw = 680;
              const sh = 175;
              const sPadL = 42;
              const sPadR = 14;
              const sPadT = 18;
              const sPadB = 28;
              const plotW = sw - sPadL - sPadR;
              const plotH = sh - sPadT - sPadB;
              const maxPct = Math.max(
                10,
                ...bins.map((b) => Math.max(b.observedPct, b.gaussianPct))
              ) * 1.15;
              const minDomain = bins[0].minSum;
              const maxDomain = bins[bins.length - 1].maxSum;
              const domainSpan = Math.max(1, maxDomain - minDomain);
              const xForSum = (sVal: number) =>
                sPadL + Math.max(0, Math.min(1, (sVal - minDomain) / domainSpan)) * plotW;
              const yForPct = (pct: number) => sPadT + (1 - pct / maxPct) * plotH;
              const rangeX1 = xForSum(sDist.rangeMin);
              const rangeX2 = xForSum(sDist.rangeMax);
              const gaussPts = bins
                .map((b) => `${xForSum(b.midSum).toFixed(1)},${yForPct(b.gaussianPct).toFixed(1)}`)
                .join(' ');
              const barW = Math.max(6, plotW / bins.length - 3);

              return (
                <div className="space-y-2">
                  <svg viewBox={`0 0 ${sw} ${sh}`} className="w-full h-[175px] select-none">
                    {/* Shaded Target Sum Band */}
                    <rect
                      x={rangeX1}
                      y={sPadT}
                      width={Math.max(2, rangeX2 - rangeX1)}
                      height={plotH}
                      fill="rgba(6, 182, 212, 0.08)"
                      stroke="rgba(6, 182, 212, 0.35)"
                      strokeDasharray="3 3"
                    />

                    {/* Horizontal Grid */}
                    {[0, 0.5, 1].map((f) => {
                      const y = sPadT + f * plotH;
                      const pctVal = (1 - f) * maxPct;
                      return (
                        <g key={f}>
                          <line x1={sPadL} y1={y} x2={sw - sPadR} y2={y} stroke="#1e293b" strokeWidth={1} />
                          <text x={sPadL - 5} y={y + 3} textAnchor="end" className="fill-slate-500 text-[9px] font-mono">
                            {pctVal.toFixed(0)}%
                          </text>
                        </g>
                      );
                    })}

                    {/* Histogram Bars */}
                    {bins.map((b) => {
                      const cx = xForSum(b.midSum);
                      const yTop = yForPct(b.observedPct);
                      const bh = Math.max(1, sPadT + plotH - yTop);
                      return (
                        <g key={b.label}>
                          <rect
                            x={cx - barW / 2}
                            y={yTop}
                            width={barW}
                            height={bh}
                            rx={1}
                            fill={b.inRange ? 'rgba(6, 182, 212, 0.55)' : 'rgba(100, 116, 139, 0.35)'}
                          >
                            <title>{`Suma ${b.label}: ${b.count} sorteos (${b.observedPct.toFixed(1)}%) · Gauss ${b.gaussianPct.toFixed(1)}%`}</title>
                          </rect>
                          <text
                            x={cx}
                            y={sh - 10}
                            textAnchor="middle"
                            className="fill-slate-500 text-[8.5px] font-mono"
                          >
                            {Math.round(b.midSum)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Gaussian Curve Overlay */}
                    <polyline fill="none" stroke="#f59e0b" strokeWidth={1.8} points={gaussPts} />

                    {/* Candidate Combination Sum Markers */}
                    {effectiveCandidateCombos.slice(0, 3).map((combo) => {
                      const cx = xForSum(combo.sum);
                      return (
                        <g key={combo.rank}>
                          <line
                            x1={cx}
                            y1={sPadT}
                            x2={cx}
                            y2={sPadT + plotH}
                            stroke={combo.rank === 1 ? '#10b981' : '#38bdf8'}
                            strokeWidth={combo.rank === 1 ? 1.8 : 1.1}
                          />
                          <text
                            x={cx}
                            y={sPadT - 4}
                            textAnchor="middle"
                            className={`text-[9px] font-mono font-bold ${
                              combo.rank === 1 ? 'fill-emerald-400' : 'fill-sky-300'
                            }`}
                          >
                            #{combo.rank}:{combo.sum}
                          </text>
                        </g>
                      );
                    })}
                  </svg>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                    <div className="flex flex-wrap items-center gap-4">
                      <span className="flex items-center gap-1.5">
                        <span className="inline-block w-2.5 h-2.5 bg-cyan-500/60" />
                        Observado en rango ({sDist.rangeMin}–{sDist.rangeMax})
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="inline-block w-3 border-t-2 border-amber-400" />
                        Campana Normal N(μ, σ²)
                      </span>
                      {effectiveCandidateCombos.length > 0 && (
                        <span className="flex items-center gap-1.5 text-emerald-400">
                          <span className="inline-block w-3 border-t-2 border-emerald-400" />
                          Marcadores #1–#3 de combinaciones generadas
                        </span>
                      )}
                    </div>
                    <span className="tabular-nums">
                      Mín {sDist.minObservedSum} · Máx {sDist.maxObservedSum} · Teórica {sDist.theoreticalMeanSum.toFixed(1)}
                    </span>
                  </div>
                </div>
              );
            })()}
          </div>

          {/* Row 5: Walk-Forward Out-of-Sample Ticket + Portfolio Backtest (Zero-Leak Unseen Draws) */}
          {trainingResult?.oosTicketBacktest && (() => {
            const bt = trainingResult.oosTicketBacktest;
            const avgDiff = bt.avgHitsPerDraw - bt.theoreticalAvgHits;
            return (
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-cyan-400" />
                    <div>
                      <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                        Backtest Walk-Forward OOS · Cero Fuga ({bt.drawsTested} sorteos futuros)
                      </h3>
                      <p className="text-[11px] text-slate-400">
                        Simula causalmente el Boleto #1 y la Cartera Top-5 diversificada usando únicamente suma, consecutivos, decenas y lift pasados antes de cada sorteo.
                      </p>
                    </div>
                  </div>
                  <span className="text-[11px] font-mono tabular-nums text-slate-300">
                    Máx #1: <strong className="text-emerald-400">{bt.maxHitsInDraw}</strong> · Máx Cartera 5:{' '}
                    <strong className="text-cyan-300">{bt.portfolioMaxHitsInDraw}</strong>
                    {bt.bestDrawDate ? ` (${bt.bestDrawDate})` : ''}
                  </span>
                </div>

                <div className="grid grid-cols-2 lg:grid-cols-5 gap-2.5 font-mono tabular-nums">
                  <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                    <div className="text-[10px] uppercase text-slate-400">Aciertos Medios #1</div>
                    <div className="text-base font-bold text-slate-100 mt-0.5">
                      {bt.avgHitsPerDraw.toFixed(3)}{' '}
                      <span className={`text-xs ${avgDiff >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        ({avgDiff >= 0 ? '+' : ''}
                        {avgDiff.toFixed(3)})
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400">Azar teórico: {bt.theoreticalAvgHits.toFixed(3)}</div>
                  </div>

                  <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                    <div className="text-[10px] uppercase text-slate-400">Sorteos ≥ 1 Ac. (#1)</div>
                    <div className="text-base font-bold text-cyan-300 mt-0.5">{bt.atLeast1HitPct.toFixed(1)}%</div>
                    <div className="text-[11px] text-slate-400">
                      Azar teórico: {bt.theoreticalAtLeast1HitPct.toFixed(1)}%
                    </div>
                  </div>

                  <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                    <div className="text-[10px] uppercase text-slate-400">Mejor Boleto Cartera 5</div>
                    <div className="text-base font-bold text-slate-100 mt-0.5">
                      {bt.portfolioBestAvgHits.toFixed(3)} ac.
                    </div>
                    <div className="text-[11px] text-slate-400">
                      ≥2 ac.: {bt.portfolioAtLeast2Pct.toFixed(1)}% · ≥3 ac.: {bt.portfolioAtLeast3Pct.toFixed(1)}%
                    </div>
                  </div>

                  <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                    <div className="text-[10px] uppercase text-slate-400">Captura Top-10 Red</div>
                    <div className="text-base font-bold text-emerald-400 mt-0.5">{bt.top10CapturePct.toFixed(1)}%</div>
                    <div className="text-[11px] text-slate-400">Azar Top-10: {bt.theoreticalTop10Pct.toFixed(1)}%</div>
                  </div>

                  <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                    <div className="text-[10px] uppercase text-slate-400">Calibración ECE OOS</div>
                    <div className="text-base font-bold text-slate-100 mt-0.5">
                      {(trainingResult.valEce * 100).toFixed(2)}%
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Temp T={trainingResult.calibrationTemperature.toFixed(2)}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2 pt-1 font-mono tabular-nums text-[11px]">
                  {bt.hitDistribution.map((bin) => {
                    const edge = bin.pct - bin.theoreticalPct;
                    return (
                      <div key={bin.hits} className="bg-slate-900/60 border border-slate-800 rounded px-2.5 py-2">
                        <div className="flex justify-between text-slate-300 font-semibold">
                          <span>{bin.hits} ac.</span>
                          <span className="text-slate-500">({bin.count})</span>
                        </div>
                        <div className="text-sm font-bold text-cyan-300 mt-0.5">{bin.pct.toFixed(1)}%</div>
                        <div className="text-[10px] text-slate-400">
                          Azar {bin.theoreticalPct.toFixed(1)}%{' '}
                          <span className={edge >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                            ({edge >= 0 ? '+' : ''}
                            {edge.toFixed(1)})
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })()}

          {/* Row 6: Candidate Winning Combinations (Wheeling t-if-m + Anti-Popularity EV + Export) */}
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                  Cartera {config.selectionMode === 'wheeling' ? 'Wheeling Conjunto t-si-m' : 'Diversificada'} · {effectiveCandidateCombos.length || config.portfolioSize} Boletos (EV Anti-Popularidad)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Combina CycleNet ({trainingResult?.baggingSeeds ?? config.baggingSeeds}x bagging), cobertura combinatoria, anti-popularidad (menos botes compartidos) y suma gaussiana.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {trainingResult && secondaryPool && (
                  <button
                    type="button"
                    disabled={isCouplingSecondary}
                    onClick={handleCoupleSecondaryPool}
                    className="px-2.5 py-1 rounded border border-amber-600/70 bg-amber-950/40 hover:bg-amber-900/50 text-amber-300 text-[11px] font-mono flex items-center gap-1.5 cursor-pointer whitespace-nowrap disabled:opacity-50"
                  >
                    <Layers className="w-3.5 h-3.5" />
                    {isCouplingSecondary
                      ? `Acoplando ${secondaryPool.pool_id}...`
                      : trainingResult.coupledSecondaryPool
                      ? `Recalcular ${secondaryPool.pool_id}`
                      : `Acoplar ${secondaryPool.pool_id} rotadas`}
                  </button>
                )}
                {effectiveCandidateCombos.length > 0 && (
                  <>
                    <button
                      type="button"
                      onClick={handleCopyAllPortfolio}
                      className="px-2 py-1 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-200 text-[11px] font-mono flex items-center gap-1 cursor-pointer whitespace-nowrap"
                    >
                      {copiedAllPortfolio ? (
                        <Check className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <Copy className="w-3 h-3" />
                      )}
                      {copiedAllPortfolio ? 'Copiada' : 'Copiar Cartera'}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportPortfolio('txt')}
                      className="px-2 py-1 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-cyan-300 text-[11px] font-mono flex items-center gap-1 cursor-pointer whitespace-nowrap"
                    >
                      <FileText className="w-3 h-3" />
                      TXT
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportPortfolio('csv')}
                      className="px-2 py-1 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-emerald-300 text-[11px] font-mono flex items-center gap-1 cursor-pointer whitespace-nowrap"
                    >
                      <Download className="w-3 h-3" />
                      CSV
                    </button>
                  </>
                )}
              </div>
            </div>

            {trainingResult && effectiveCoverage && (
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 bg-slate-900/70 border border-slate-800 rounded p-2.5 font-mono tabular-nums text-[11px]">
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Bloque Wheeling</div>
                  <div className="text-slate-100 font-semibold">
                    {effectiveCoverage.uniqueBallsUsed} bolas ({effectiveCoverage.blockSize} base)
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Cobertura Pares (2-2)</div>
                  <div className="text-cyan-300 font-bold">{effectiveCoverage.pairCoveragePct.toFixed(1)}%</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Cobertura Tríos (3-3)</div>
                  <div className="text-cyan-300 font-bold">{effectiveCoverage.tripleCoveragePct.toFixed(1)}%</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">
                    Garantía ≥3 si {activePool.numbers_drawn} en Top-{effectiveCoverage.blockSize}
                  </div>
                  <div className="text-emerald-400 font-bold">
                    {effectiveCoverage.guarantee3IfKPct.toFixed(1)}%{' '}
                    <span className="text-slate-500 font-normal">
                      (≥2: {effectiveCoverage.guarantee2IfKPct.toFixed(0)}%)
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Media EV Anti-Pop</div>
                  <div className="text-emerald-300 font-bold">
                    {effectiveCoverage.avgAntiPopularityScore.toFixed(0)}/100
                  </div>
                </div>
              </div>
            )}

            {!trainingResult ? (
              <div className="border border-dashed border-slate-800 rounded p-4 text-xs text-slate-400 font-mono">
                Entrena la red neuronal en el panel izquierdo para generar y auditar la cartera Wheeling respetando suma gaussiana, ciclos y anti-popularidad.
              </div>
            ) : (
              <div className="space-y-2.5">
                {effectiveCandidateCombos.map((combo, idx) => {
                  const coupledSec = trainingResult.coupledSecondaryPool;
                  const rowBonus =
                    coupledSec?.rotatedCombos && coupledSec.rotatedCombos.length > 0
                      ? coupledSec.rotatedCombos[idx % coupledSec.rotatedCombos.length]
                      : coupledSec?.numbers;
                  return (
                    <div
                      key={combo.rank}
                      className={`border rounded-lg p-3 flex flex-col md:flex-row md:items-center justify-between gap-3 ${
                        combo.rank === 1
                          ? 'bg-slate-900/90 border-cyan-600/70'
                          : 'bg-slate-900/50 border-slate-800'
                      }`}
                    >
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-mono font-bold text-cyan-400 w-7">
                            #{combo.rank}
                          </span>
                          <div className="flex flex-wrap items-center gap-1.5">
                            {combo.numbers.map((n) => (
                              <LottoBall key={n} number={n} kind={activePool.kind} size="md" />
                            ))}
                            {coupledSec && rowBonus && rowBonus.length > 0 && (
                              <>
                                <span className="text-xs font-mono text-amber-400 px-1">+</span>
                                {rowBonus.map((bn) => (
                                  <LottoBall
                                    key={`sec_${combo.rank}_${bn}`}
                                    number={bn}
                                    kind={coupledSec.poolKind}
                                    size="md"
                                  />
                                ))}
                              </>
                            )}
                          </div>
                          <span
                            className={`text-[11px] font-mono tabular-nums ml-1 ${
                              combo.inSumRange ? 'text-emerald-400' : 'text-amber-400'
                            }`}
                          >
                            {combo.inSumRange
                              ? `● Suma en rango (${combo.sum})`
                              : `▲ Fuera de rango (${combo.sum})`}
                          </span>
                          <span
                            className={`text-[11px] font-mono tabular-nums ${
                              combo.antiPopularityScore >= 65
                                ? 'text-emerald-400'
                                : combo.antiPopularityScore >= 45
                                ? 'text-slate-400'
                                : 'text-rose-400'
                            }`}
                          >
                            · EV {combo.antiPopularityScore}/100
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-slate-400 pl-9">
                          {combo.reasons.map((r, rIdx) => (
                            <span key={rIdx}>· {r}</span>
                          ))}
                        </div>
                      </div>

                      <div className="flex items-center gap-4 pl-9 md:pl-0 shrink-0 font-mono tabular-nums text-xs">
                        <div className="text-right">
                          <div className="text-[10px] uppercase text-slate-500">EV / Decenas</div>
                          <div className="text-slate-200">
                            {combo.antiPopularityScore} EV · {combo.decadesCovered} dec
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="text-[10px] uppercase text-slate-500">Paridad / Suma</div>
                          <div className="text-slate-200">
                            {combo.parity} · {combo.sum} (Z={combo.sumZScore >= 0 ? '+' : ''}
                            {combo.sumZScore.toFixed(2)})
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="text-[10px] uppercase text-slate-500">P Media / Fase</div>
                          <div className="text-cyan-300">
                            {(combo.meanProb * 100).toFixed(2)}% · {(combo.meanPhase * 100).toFixed(0)}%
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            handleCopyCombo(
                              combo.rank,
                              combo.numbers,
                              rowBonus,
                              coupledSec?.poolId
                            )
                          }
                          className="px-2.5 py-1.5 rounded border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] flex items-center gap-1 cursor-pointer whitespace-nowrap"
                        >
                          {copiedComboRank === combo.rank ? (
                            <>
                              <Check className="w-3.5 h-3.5 text-emerald-400" />
                              Copiado
                            </>
                          ) : (
                            <>
                              <Copy className="w-3.5 h-3.5" />
                              Copiar
                            </>
                          )}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Row 7: Manual Ticket Auditor & Anti-Popularity EV Analyzer */}
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ClipboardCheck className="w-4 h-4 text-emerald-400" />
                <div>
                  <h3 className="text-xs uppercase tracking-wider font-mono text-slate-200 font-semibold">
                    Auditor de Boleto Propio & Valor Esperado (EV Anti-Popularidad)
                  </h3>
                  <p className="text-[11px] text-slate-400">
                    Introduce {activePool.numbers_drawn} números ({activePool.minimum}–{activePool.maximum}) para evaluar si tu combinación evita fechas populares (1–31), progresiones y patrones de bote compartido.
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {effectiveCandidateCombos[0] && (
                  <button
                    type="button"
                    onClick={() => setManualTicketInput(effectiveCandidateCombos[0].numbers.join(', '))}
                    className="px-2.5 py-1 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-cyan-300 text-[11px] font-mono cursor-pointer whitespace-nowrap"
                  >
                    Cargar Boleto #1
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleGenerateHighEvManualSample}
                  className="px-2.5 py-1 rounded border border-emerald-700/70 bg-emerald-950/40 hover:bg-emerald-900/50 text-emerald-300 text-[11px] font-mono flex items-center gap-1 cursor-pointer whitespace-nowrap"
                >
                  <Sparkles className="w-3 h-3" />
                  Sugerir EV Alto
                </button>
              </div>
            </div>

            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="text"
                value={manualTicketInput}
                onChange={(e) => setManualTicketInput(e.target.value)}
                placeholder={`Ej.: ${Array.from(
                  { length: activePool.numbers_drawn },
                  (_, i) => activePool.minimum + i * 7 + 2
                )
                  .map((n, idx) => (n > activePool.maximum ? activePool.maximum - idx : n))
                  .join(', ')}`}
                className="flex-1 bg-slate-900 border border-slate-700 focus:border-cyan-500 rounded px-3 py-2 text-xs font-mono text-slate-100 placeholder:text-slate-600 focus:outline-none"
              />
              {manualTicketInput && (
                <button
                  type="button"
                  onClick={() => setManualTicketInput('')}
                  className="px-3 py-2 rounded border border-slate-800 bg-slate-900 hover:bg-slate-800 text-slate-400 text-xs font-mono cursor-pointer"
                >
                  Limpiar
                </button>
              )}
            </div>

            {manualAudit && (
              <div className="space-y-3 pt-1">
                {manualAudit.numbers.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2">
                    {manualAudit.numbers.map((n) => (
                      <LottoBall key={`audit_${n}`} number={n} kind={activePool.kind} size="md" />
                    ))}
                    {manualAudit.validationError && (
                      <span className="text-xs font-mono text-amber-400 ml-2">
                        {manualAudit.validationError}
                      </span>
                    )}
                  </div>
                )}

                {manualAudit.isValid && (
                  <>
                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 font-mono tabular-nums">
                      <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                        <div className="text-[10px] uppercase text-slate-400">EV Anti-Popularidad</div>
                        <div
                          className={`text-base font-bold mt-0.5 ${
                            manualAudit.antiPopularityScore >= 68
                              ? 'text-emerald-400'
                              : manualAudit.antiPopularityScore >= 46
                              ? 'text-amber-300'
                              : 'text-rose-400'
                          }`}
                        >
                          {manualAudit.antiPopularityScore}/100
                        </div>
                        <div className="text-[10px] text-slate-400 truncate">{manualAudit.evLabel}</div>
                      </div>

                      <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                        <div className="text-[10px] uppercase text-slate-400">Suma & Gaussiana</div>
                        <div
                          className={`text-base font-bold mt-0.5 ${
                            manualAudit.inSumRange ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {manualAudit.sum}{' '}
                          <span className="text-xs font-normal">
                            (Z={manualAudit.sumZScore >= 0 ? '+' : ''}
                            {manualAudit.sumZScore.toFixed(2)})
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-400">
                          Banda: {manualAudit.sumRangeMin}–{manualAudit.sumRangeMax}
                        </div>
                      </div>

                      <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                        <div className="text-[10px] uppercase text-slate-400">Estructura</div>
                        <div className="text-base font-bold text-slate-100 mt-0.5">
                          {manualAudit.parity}
                        </div>
                        <div className="text-[10px] text-slate-400">
                          {manualAudit.decadesCovered} dec. · máx {manualAudit.maxConsecRun} consec.
                        </div>
                      </div>

                      <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                        <div className="text-[10px] uppercase text-slate-400">Sesgo Cumpleaños</div>
                        <div className="text-base font-bold text-cyan-300 mt-0.5">
                          {manualAudit.birthdayCount}/{activePool.numbers_drawn} (≤31)
                        </div>
                        <div className="text-[10px] text-slate-400">
                          Progr.: {manualAudit.arithmeticPatternCount} · Term. rep.: {manualAudit.endingDigitRepeats}
                        </div>
                      </div>

                      <div className="bg-slate-900 border border-slate-800 rounded p-2.5">
                        <div className="text-[10px] uppercase text-slate-400">Ciclos / Red</div>
                        <div className="text-base font-bold text-slate-100 mt-0.5">
                          {manualAudit.meanProb !== null
                            ? `${(manualAudit.meanProb * 100).toFixed(2)}%`
                            : `Lift ${manualAudit.meanPairLift.toFixed(2)}x`}
                        </div>
                        <div className="text-[10px] text-slate-400">
                          Fase {(manualAudit.meanPhase * 100).toFixed(0)}% · Lift {manualAudit.meanPairLift.toFixed(2)}x
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-[11px] font-mono">
                      <div className="bg-emerald-950/20 border border-emerald-900/50 rounded p-2.5 space-y-1">
                        <div className="text-emerald-400 font-semibold uppercase text-[10px]">
                          Fortalezas del Boleto
                        </div>
                        {manualAudit.strengths.length === 0 ? (
                          <div className="text-slate-500">Sin fortalezas estructurales destacadas.</div>
                        ) : (
                          manualAudit.strengths.map((s, idx) => (
                            <div key={idx} className="text-slate-300">
                              ✓ {s}
                            </div>
                          ))
                        )}
                      </div>
                      <div className="bg-amber-950/20 border border-amber-900/50 rounded p-2.5 space-y-1">
                        <div className="text-amber-400 font-semibold uppercase text-[10px]">
                          Alertas / Riesgo de Reparto
                        </div>
                        {manualAudit.warnings.length === 0 ? (
                          <div className="text-emerald-300">
                            ✓ Sin alertas de popularidad ni desequilibrio estructural.
                          </div>
                        ) : (
                          manualAudit.warnings.map((w, idx) => (
                            <div key={idx} className="text-slate-300">
                              ▲ {w}
                            </div>
                          ))
                        )}
                      </div>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
