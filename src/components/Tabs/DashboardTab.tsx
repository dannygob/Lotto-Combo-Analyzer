import React, { useState, useEffect } from 'react';
import {
  Lottery,
  PredictionResult,
  InformationTheoreticMetrics,
  StatisticalStructureMetrics,
  PearsonAnalysisMetrics,
  ModelMetricComparison,
  SecondPoolMetrics,
  Ruleset,
  FullPipelineExecutionResult,
  CalibrationMethod,
  EnsembleStrategy,
} from '../../types/lottery';
import { SupportedLocale, translations } from '../../i18n/translations';
import { LottoStorage } from '../../services/storage';
import {
  generateCandidatePredictions,
  calculateInformationTheoreticMetrics,
  calculateStatisticalStructure,
  computePearsonMetrics,
  calculateSecondPoolMetrics,
  getModelEvaluations,
  executeFullPipeline,
} from '../../services/lottoEngine';
import { LottoBall } from '../LottoBall';
import { StochasticPipelineView } from '../Pipeline/StochasticPipelineView';
import { TabReportsPanel, TabPdfButton } from '../Reports/TabReportsPanel';
import { buildDashboardTabReport } from '../../services/tabReportService';
import { downloadSingleTabPdf } from '../../services/pdfReportGenerator';
import {
  Sparkles,
  BrainCircuit,
  AlertCircle,
  Binary,
  Layers,
  Cpu,
  Sigma,
  Grid3X3,
  ShieldCheck,
  ChevronDown,
  ChevronUp,
  Star,
  Clock,
  Flame,
  Snowflake,
  Minimize2,
  Maximize2,
  Trophy,
} from 'lucide-react';

interface DashboardTabProps {
  currentLocale: SupportedLocale;
  lotteries: Lottery[];
  selectedLotteryId: string;
  onLotterySelect: (id: string) => void;
  onNavigateTab: (tab: string) => void;
}

export const DashboardTab: React.FC<DashboardTabProps> = ({
  currentLocale,
  lotteries,
  selectedLotteryId,
  onLotterySelect,
  onNavigateTab,
}) => {
  const t = translations[currentLocale];
  const [candidateLimit, setCandidateLimit] = useState<number>(5);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [infoMetrics, setInfoMetrics] = useState<InformationTheoreticMetrics | null>(null);
  const [statMetrics, setStatMetrics] = useState<StatisticalStructureMetrics | null>(null);
  const [pearsonMetrics, setPearsonMetrics] = useState<PearsonAnalysisMetrics | null>(null);
  const [secondPoolMetrics, setSecondPoolMetrics] = useState<SecondPoolMetrics | null>(null);
  const [currentRuleset, setCurrentRuleset] = useState<Ruleset | null>(null);
  const [modelSuite, setModelSuite] = useState<ModelMetricComparison[]>([]);
  const [pipelineResult, setPipelineResult] = useState<FullPipelineExecutionResult | null>(null);
  const [calibrationMethod, setCalibrationMethod] = useState<CalibrationMethod>('isotonic');
  const [ensembleStrategy, setEnsembleStrategy] = useState<EnsembleStrategy>('hierarchical_residual');

  // Individual collapsible state for each card
  const [showPipeline, setShowPipeline] = useState<boolean>(true);
  const [showPredictions, setShowPredictions] = useState<boolean>(true);
  const [showSecondPool, setShowSecondPool] = useState<boolean>(true);
  const [showPearson, setShowPearson] = useState<boolean>(true);
  const [showInfoTheory, setShowInfoTheory] = useState<boolean>(true);
  const [showStats, setShowStats] = useState<boolean>(true);
  const [showModels, setShowModels] = useState<boolean>(true);
  const [showBasisDetail, setShowBasisDetail] = useState<boolean>(false);

  useEffect(() => {
    if (selectedLotteryId) {
      loadDashboardData();
    }
  }, [selectedLotteryId]);

  const getActiveOrDefaultRuleset = (): Ruleset => {
    const rules = LottoStorage.getRulesets(selectedLotteryId);
    return (
      rules[0] || {
        lottery_id: selectedLotteryId,
        version: 'v1',
        effective_from: '2020-01-01',
        pools: [{ pool_id: 'main', kind: 'primary', minimum: 1, maximum: 50, numbers_drawn: 5, allow_replacement: false }],
      }
    );
  };

  const loadDashboardData = () => {
    const draws = LottoStorage.getDraws(selectedLotteryId);
    const activeRuleset = getActiveOrDefaultRuleset();
    setCurrentRuleset(activeRuleset);

    const mainPool = activeRuleset.pools[0];

    // Layer 1: Information Theory
    const itm = calculateInformationTheoreticMetrics(
      draws,
      mainPool.pool_id,
      mainPool.minimum,
      mainPool.maximum,
      mainPool.numbers_drawn
    );
    setInfoMetrics(itm);

    // Layer 2: Statistical Structure
    const ssm = calculateStatisticalStructure(
      draws,
      mainPool.pool_id,
      mainPool.minimum,
      mainPool.maximum,
      mainPool.numbers_drawn
    );
    setStatMetrics(ssm);

    // Pearson Correlation
    const pm = computePearsonMetrics(
      draws,
      mainPool.pool_id,
      mainPool.numbers_drawn
    );
    setPearsonMetrics(pm);

    // Second Pool Analysis (Bonus / Stars)
    const spm = calculateSecondPoolMetrics(draws, activeRuleset);
    setSecondPoolMetrics(spm);

    // Candidates
    const initialPred = generateCandidatePredictions(draws, activeRuleset, 5);
    setPrediction(initialPred);

    // Full 6-Stage Pipeline & 7 Models Execution with active Ensemble
    const pipeRes = executeFullPipeline(draws, activeRuleset, calibrationMethod, 5, ensembleStrategy);
    setPipelineResult(pipeRes);

    // Real out-of-sample model evaluation table for this lottery
    setModelSuite(getModelEvaluations(draws, activeRuleset));
  };

  const handleRunPrediction = () => {
    const draws = LottoStorage.getDraws(selectedLotteryId);
    const activeRuleset = getActiveOrDefaultRuleset();
    const newPred = generateCandidatePredictions(draws, activeRuleset, candidateLimit);
    setPrediction(newPred);

    const pipeRes = executeFullPipeline(draws, activeRuleset, calibrationMethod, candidateLimit, ensembleStrategy);
    setPipelineResult(pipeRes);
  };

  const handleCalibrationChange = (method: CalibrationMethod) => {
    setCalibrationMethod(method);
    const draws = LottoStorage.getDraws(selectedLotteryId);
    if (currentRuleset) {
      const pipeRes = executeFullPipeline(draws, currentRuleset, method, candidateLimit, ensembleStrategy);
      setPipelineResult(pipeRes);
    }
  };

  const handleEnsembleStrategyChange = (strategy: EnsembleStrategy) => {
    setEnsembleStrategy(strategy);
    const draws = LottoStorage.getDraws(selectedLotteryId);
    if (currentRuleset) {
      const pipeRes = executeFullPipeline(draws, currentRuleset, calibrationMethod, candidateLimit, strategy);
      setPipelineResult(pipeRes);
    }
  };

  const handleToggleAll = (expand: boolean) => {
    setShowPipeline(expand);
    setShowPredictions(expand);
    setShowSecondPool(expand);
    setShowPearson(expand);
    setShowInfoTheory(expand);
    setShowStats(expand);
    setShowModels(expand);
    setShowBasisDetail(expand);
  };

  const activeDraws = LottoStorage.getDraws(selectedLotteryId);
  const hasSecondPool = Boolean(currentRuleset && currentRuleset.pools && currentRuleset.pools.length > 1);
  const primaryPool = currentRuleset?.pools[0];
  const secondPool = currentRuleset?.pools[1];

  return (
    <div className="space-y-6">
      {/* Top Bar: Selector & Global Expand/Collapse */}
      <div className="bg-slate-800/90 border border-slate-700/80 rounded-2xl p-4 sm:p-5 flex flex-col md:flex-row justify-between items-start md:items-center gap-4 shadow-xl backdrop-blur">
        <div className="flex items-center gap-3">
          <div className="p-2.5 bg-indigo-600/20 text-indigo-400 rounded-xl border border-indigo-500/30">
            <BrainCircuit className="w-5 h-5 text-indigo-400" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
                Lotería Activa:
              </span>
              <select
                value={selectedLotteryId}
                onChange={(e) => onLotterySelect(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1 text-sm font-bold text-white focus:outline-none focus:border-indigo-500 transition"
              >
                {lotteries.map((l) => (
                  <option key={l.lottery_id} value={l.lottery_id}>
                    {l.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-2 mt-1 text-xs text-slate-400">
              <span>{activeDraws.length} {t.drawsLoaded}</span>
              <span>•</span>
              <span className="font-mono text-indigo-300">
                Pool 1: {primaryPool?.numbers_drawn || 5}b [{primaryPool?.minimum || 1}-{primaryPool?.maximum || 50}]
              </span>
              {hasSecondPool && (
                <>
                  <span>•</span>
                  <span className="font-mono text-amber-400 font-semibold flex items-center gap-1">
                    <Star className="w-3 h-3 fill-amber-400" />
                    Pool 2: {secondPool?.numbers_drawn}b [{secondPool?.minimum}-{secondPool?.maximum}]
                  </span>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Global Expand / Collapse & Dashboard PDF Buttons */}
        <div className="flex flex-wrap items-center gap-2 self-end md:self-center">
          <TabPdfButton
            label="PDF Dashboard (Top 5)"
            disabled={activeDraws.length === 0}
            onGenerate={() => {
              const activeLottery = lotteries.find((l) => l.lottery_id === selectedLotteryId);
              if (!activeLottery) return;
              const rep = buildDashboardTabReport({
                lottery: activeLottery,
                draws: activeDraws,
                ruleset: getActiveOrDefaultRuleset(),
                prediction,
                pipelineResult,
                calibrationMethod,
                ensembleStrategy,
              });
              downloadSingleTabPdf(rep);
            }}
          />
          <button
            type="button"
            onClick={() => handleToggleAll(false)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-750 text-slate-300 text-xs border border-slate-700 transition"
            title={t.collapseAll}
          >
            <Minimize2 className="w-3.5 h-3.5 text-slate-400" />
            <span className="hidden sm:inline">{t.collapseAll}</span>
          </button>
          <button
            type="button"
            onClick={() => handleToggleAll(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-950/80 hover:bg-indigo-900 text-indigo-300 text-xs border border-indigo-700/60 transition"
            title={t.expandAll}
          >
            <Maximize2 className="w-3.5 h-3.5 text-indigo-300" />
            <span className="hidden sm:inline">{t.expandAll}</span>
          </button>
        </div>
      </div>

      {/* Centro de Reportes PDF por Pestaña (Pantalla Principal) */}
      <TabReportsPanel
        lottery={lotteries.find((l) => l.lottery_id === selectedLotteryId)}
        draws={activeDraws}
        ruleset={currentRuleset || getActiveOrDefaultRuleset()}
        dashboardPrediction={prediction}
        dashboardPipeline={pipelineResult}
        calibrationMethod={calibrationMethod}
        ensembleStrategy={ensembleStrategy}
        onNavigateTab={onNavigateTab}
      />

      {/* CARD 0: PIPELINE DE PREDICCIÓN ESTOCÁSTICA (6 PASOS & 7 MODELOS INDIVIDUALES) */}
      {pipelineResult && (
        <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
          <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-indigo-600 text-white shadow-md shadow-indigo-600/30">
                <BrainCircuit className="w-4 h-4 text-amber-300" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  <span>{t.pipelineSectionTitle}</span>
                  <span className="text-[10px] uppercase font-bold bg-indigo-950 text-indigo-300 border border-indigo-700 px-2 py-0.5 rounded-full">
                    6 Pasos • 7 Modelos
                  </span>
                </h3>
                <p className="text-xs text-slate-400">
                  {t.pipelineSectionSubtitle}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => setShowPipeline(!showPipeline)}
              className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
              title={showPipeline ? t.hideCard : t.showCard}
            >
              <span className="text-[11px] hidden sm:inline">
                {showPipeline ? t.hideCard : t.showCard}
              </span>
              {showPipeline ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          </div>

          {showPipeline && (
            <div className="p-4 sm:p-6">
              <StochasticPipelineView
                currentLocale={currentLocale}
                pipelineResult={pipelineResult}
                calibrationMethod={calibrationMethod}
                onChangeCalibrationMethod={handleCalibrationChange}
                ensembleStrategy={ensembleStrategy}
                onChangeEnsembleStrategy={handleEnsembleStrategyChange}
                onRerunPipeline={handleRunPrediction}
              />
            </div>
          )}
        </div>
      )}

      {/* CARD 1: GENERADOR DE CANDIDATOS & PRONÓSTICO (PREDICTION ENGINE) */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
        {/* Card Header with Collapsible Toggle */}
        <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-indigo-600 text-white shadow-md shadow-indigo-600/30">
              <Sparkles className="w-4 h-4 text-amber-300" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                <span>{t.predictionsTitle}</span>
                {hasSecondPool && (
                  <span className="text-[10px] uppercase font-bold bg-amber-950 text-amber-300 border border-amber-800 px-2 py-0.5 rounded-full flex items-center gap-1">
                    <Star className="w-2.5 h-2.5 fill-amber-300" />
                    Bolas + Bonus
                  </span>
                )}
              </h3>
              <p className="text-xs text-slate-400">
                Selección combinatoria multi-criterio optimizada con filtros de reducción gaussiana
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowPredictions(!showPredictions)}
              className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
              title={showPredictions ? t.hideCard : t.showCard}
            >
              <span className="text-[11px] hidden sm:inline">
                {showPredictions ? t.hideCard : t.showCard}
              </span>
              {showPredictions ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Card Body */}
        {showPredictions && (
          <div className="p-5 sm:p-6 space-y-6">
            {/* Control Bar: Limit, Ensemble Strategy & Run Button */}
            <div className="bg-slate-900/90 border border-slate-700/80 rounded-xl p-4 flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4">
              <div className="flex flex-wrap items-center gap-3 w-full lg:w-auto">
                {/* Candidate limit */}
                <div className="flex items-center gap-2">
                  <label className="text-xs font-semibold text-slate-300 whitespace-nowrap">
                    {t.candidateLimitLabel}
                  </label>
                  <select
                    value={candidateLimit}
                    onChange={(e) => setCandidateLimit(Number(e.target.value))}
                    className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500 font-mono"
                  >
                    <option value={3}>3</option>
                    <option value={5}>5 (Recomendado)</option>
                    <option value={8}>8</option>
                    <option value={10}>10</option>
                  </select>
                </div>

                {/* Ensemble Strategy Selector */}
                <div className="flex items-center gap-2 border-l border-slate-800 pl-3">
                  <label className="text-xs font-semibold text-slate-300 whitespace-nowrap flex items-center gap-1">
                    <Layers className="w-3.5 h-3.5 text-indigo-400" />
                    <span className="hidden sm:inline">Ensemble:</span>
                  </label>
                  <select
                    value={ensembleStrategy}
                    onChange={(e) => handleEnsembleStrategyChange(e.target.value as EnsembleStrategy)}
                    className="bg-slate-950 border border-indigo-700/60 rounded-lg px-2.5 py-1.5 text-xs text-indigo-300 font-medium focus:outline-none focus:border-indigo-500"
                  >
                    {(() => {
                      const sm = pipelineResult?.primaryExecution.step3Ensemble.allStrategyMetrics;
                      const fmt = (k: EnsembleStrategy, label: string) => {
                        const m = sm?.[k];
                        if (!m) return label;
                        const gain = m.r2Gain >= 0 ? `+${m.r2Gain.toFixed(1)}%` : `${m.r2Gain.toFixed(1)}%`;
                        return `${label} (R² = ${m.r2Score.toFixed(4)} • ${gain})`;
                      };
                      return (
                        <>
                          <option value="deep_covariance_attention">
                            ★ {fmt('deep_covariance_attention', 'Deep Covariance & Logit Shrinkage')}
                          </option>
                          <option value="hierarchical_residual">
                            {fmt('hierarchical_residual', 'Hierarchical Logit Residual Boosting')}
                          </option>
                          <option value="moe_regime">
                            {fmt('moe_regime', 'Online Hedge + MoE')}
                          </option>
                          <option value="stacking_elasticnet">
                            {fmt('stacking_elasticnet', 'Logit Elastic-Net Meta-Stacker')}
                          </option>
                          <option value="adaptive_brier">
                            {fmt('adaptive_brier', 'Convex Brier Softmax')}
                          </option>
                        </>
                      );
                    })()}
                  </select>
                </div>
              </div>

              <button
                type="button"
                onClick={handleRunPrediction}
                className="w-full lg:w-auto bg-indigo-600 hover:bg-indigo-500 text-white font-semibold px-5 py-2.5 rounded-xl text-xs transition flex items-center justify-center gap-2 shadow-lg shadow-indigo-600/30 cursor-pointer"
              >
                <Sparkles className="w-4 h-4 text-amber-300" />
                <span>{t.runPredictionBtn}</span>
              </button>
            </div>

            {/* Historical Empirical Benchmark Card (Euromillones Walk-Forward Reference) */}
            {selectedLotteryId === 'euromillones' && (
              <div className="p-4 rounded-xl bg-slate-900/90 border border-indigo-500/30 shadow-md space-y-2">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-2">
                  <div className="flex items-center gap-2">
                    <span className="p-1.5 rounded-lg bg-indigo-500/20 text-indigo-400">
                      <Trophy className="w-4 h-4 text-amber-400" />
                    </span>
                    <span className="text-xs font-bold text-white uppercase tracking-wider">
                      Referencia Histórica Euromillones (Walk-Forward {activeDraws.length} sorteos)
                    </span>
                  </div>
                  <span className="text-[11px] text-slate-400">
                    Evaluado en boleto cerrado (5+2)
                  </span>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
                  {/* Modelo Normal */}
                  <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-indigo-300">Modelo Normal (Clásico)</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-indigo-950 text-indigo-200 border border-indigo-700/50">
                        156 sorteos con premio oficial (7.82%)
                      </span>
                    </div>
                    <div className="flex items-center gap-3 pt-1">
                      <div>
                        <span className="text-[11px] text-slate-400 block">Máx. Bolas Principales:</span>
                        <strong className="text-emerald-400 font-mono text-sm">3 Aciertos</strong>{' '}
                        <span className="text-[10px] text-slate-500 font-mono">(en 9 sorteos)</span>
                      </div>
                      <div className="border-l border-slate-800 pl-3">
                        <span className="text-[11px] text-slate-400 block">Máx. Con Estrellas:</span>
                        <strong className="text-amber-300 font-mono text-sm">3 + 1</strong>{' '}
                        <span className="text-[10px] text-slate-400 font-mono">(3 sorteos)</span> y{' '}
                        <strong className="text-amber-300 font-mono text-sm">2 + 2</strong>{' '}
                        <span className="text-[10px] text-slate-400 font-mono">(3 sorteos)</span>
                      </div>
                    </div>
                  </div>

                  {/* Modelo Zonal Alpha */}
                  <div className="p-3 rounded-lg bg-slate-950/70 border border-emerald-500/30 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-emerald-300">Modelo Zonal (Alpha Lab Dual-Band)</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-950 text-emerald-200 border border-emerald-700/50">
                        153 sorteos con premio oficial (7.67%)
                      </span>
                    </div>
                    <div className="flex items-center gap-3 pt-1">
                      <div>
                        <span className="text-[11px] text-slate-400 block">Máx. Bolas Principales:</span>
                        <strong className="text-emerald-400 font-mono text-sm">3 Aciertos</strong>{' '}
                        <span className="text-[10px] text-slate-500 font-mono">(en 3 sorteos)</span>
                      </div>
                      <div className="border-l border-slate-800 pl-3">
                        <span className="text-[11px] text-slate-400 block">Máx. Con Estrellas:</span>
                        <strong className="text-amber-300 font-mono text-sm">3 + 0</strong>{' '}
                        <span className="text-[10px] text-slate-400 font-mono">(3 sorteos)</span> y{' '}
                        <strong className="text-amber-300 font-mono text-sm">2 + 2</strong>{' '}
                        <span className="text-[10px] text-slate-400 font-mono">(1 sorteo)</span>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="text-[10px] text-slate-400 italic pt-1">
                  Nota estadística: En ningún sorteo de la historia se alcanzó 4+1, 4+2 ni el pleno de 5+2 en una sola combinación fija. El techo empírico de un boleto único ha sido de 3+1 y 2+2.
                </div>
              </div>
            )}

            {/* Render Candidates */}
            {prediction && (
              <div className="space-y-4">
                <div className="flex justify-between items-center border-b border-slate-700/60 pb-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
                    <span>Combinaciones Óptimas Seleccionadas</span>
                  </span>
                  <span className="text-xs text-slate-400 font-mono">
                    Evento programado: {prediction.event.event_date}
                  </span>
                </div>

                <div className="space-y-3">
                  {(() => {
                    const primaryPoolId = currentRuleset?.pools[0]?.pool_id || 'main';
                    const candidatesList = prediction.pools[primaryPoolId]?.candidates || [];

                    if (candidatesList.length === 0) {
                      return (
                        <div className="p-6 text-center text-xs text-slate-400 bg-slate-900 rounded-xl">
                          No se han podido generar candidatos. Verifica que la lotería tenga sorteos registrados.
                        </div>
                      );
                    }

                    return candidatesList.map((c) => {
                      const probPercent = (c.model_implied_combination_probability * 100).toFixed(4);

                      return (
                        <div
                          key={c.rank}
                          className="bg-slate-900/90 border border-slate-700 hover:border-indigo-500/60 p-4 rounded-xl flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4 transition shadow-md group"
                        >
                          {/* Balls Area: Primary + Bonus (if present) */}
                          <div className="flex items-center space-x-3 flex-wrap gap-y-2">
                            <span className="text-xs font-extrabold text-indigo-300 bg-indigo-950/90 border border-indigo-700/60 px-2.5 py-1.5 rounded-lg shadow-sm">
                              #{c.rank}
                            </span>

                            {/* Primary Pool Balls */}
                            <div className="flex flex-wrap items-center gap-1.5">
                              {c.numbers.map((num) => (
                                <LottoBall key={`p-${num}`} number={num} kind="primary" size="md" />
                              ))}
                            </div>

                            {/* Complementary (if present) */}
                            {c.complementaryNumber !== undefined && (
                              <div className="flex items-center gap-1.5 pl-2 border-l border-slate-700">
                                <span className="text-emerald-400 font-bold text-sm mx-0.5">+</span>
                                <LottoBall number={c.complementaryNumber} kind="supplementary" size="md" />
                                <span className="text-[10px] uppercase font-bold text-emerald-400 bg-emerald-950/80 px-1.5 py-0.5 rounded border border-emerald-800">
                                  C
                                </span>
                              </div>
                            )}

                            {/* Reintegro (if present) */}
                            {c.reintegro !== undefined && (
                              <div className="flex items-center gap-1.5 pl-2 border-l border-slate-700">
                                <span className="text-rose-400 font-bold text-sm mx-0.5">+</span>
                                <LottoBall number={c.reintegro} kind="reintegro" size="md" />
                                <span className="text-[10px] uppercase font-bold text-rose-400 bg-rose-950/80 px-1.5 py-0.5 rounded border border-rose-800">
                                  R
                                </span>
                              </div>
                            )}

                            {/* Bonus Pool Balls (if lottery has second pool and no separate C/R) */}
                            {c.bonusNumbers && c.bonusNumbers.length > 0 && c.reintegro === undefined && (
                              <div className="flex items-center gap-1.5 pl-2 border-l border-slate-750">
                                <span className="text-amber-400 font-bold text-sm mx-1">+</span>
                                {c.bonusNumbers.map((bNum) => (
                                  <LottoBall key={`b-${bNum}`} number={bNum} kind="bonus" size="md" />
                                ))}
                                <span className="text-[10px] uppercase font-bold text-amber-400 bg-amber-950/80 px-2 py-0.5 rounded border border-amber-800 ml-1">
                                  Bonus
                                </span>
                              </div>
                            )}
                          </div>

                          {/* Scores & Metrics Badges */}
                          <div className="flex items-center gap-3 text-xs font-mono shrink-0 flex-wrap">
                            <div className="bg-slate-950 p-2 rounded-lg border border-slate-800 text-right">
                              <span className="text-[10px] text-slate-500 block">{t.sumParity}</span>
                              <span className="text-slate-200 font-bold">
                                Σ={c.sum} {c.bonusSum ? `(+${c.bonusSum})` : ''} • {c.parity}
                              </span>
                            </div>

                            <div className="bg-slate-950 p-2 rounded-lg border border-slate-800 text-right">
                              <span className="text-[10px] text-slate-500 block">{t.probImplied}</span>
                              <span className="text-indigo-400 font-bold">{probPercent}%</span>
                            </div>

                            <div className="bg-slate-950 p-2 rounded-lg border border-slate-800 text-right">
                              <span className="text-[10px] text-slate-500 block">{t.scoreLabel}</span>
                              <span className="text-emerald-400 font-bold">{c.score.toFixed(3)}</span>
                            </div>
                          </div>
                        </div>
                      );
                    });
                  })()}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* CARD 2: SEGUNDO POOL DE NÚMEROS (BOLAS BONUS / ESTRELLAS) */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
        {/* Card Header with Collapsible Toggle */}
        <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-amber-600/20 text-amber-400 border border-amber-500/30">
              <Star className="w-4 h-4 fill-amber-400 text-amber-400" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                <span>{t.secondPoolTitle}</span>
                {hasSecondPool ? (
                  <span className="text-[10px] uppercase font-bold bg-emerald-950 text-emerald-400 border border-emerald-800 px-2 py-0.5 rounded-full">
                    Activo: {secondPool?.numbers_drawn} bolas [1-{secondPool?.maximum}]
                  </span>
                ) : (
                  <span className="text-[10px] uppercase font-bold bg-slate-750 text-slate-400 border border-slate-650 px-2 py-0.5 rounded-full">
                    Omitido en formato
                  </span>
                )}
              </h3>
              <p className="text-xs text-slate-400">{t.secondPoolSubtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowSecondPool(!showSecondPool)}
              className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
              title={showSecondPool ? t.hideCard : t.showCard}
            >
              <span className="text-[11px] hidden sm:inline">
                {showSecondPool ? t.hideCard : t.showCard}
              </span>
              {showSecondPool ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Card Body */}
        {showSecondPool && (
          <div className="p-5 sm:p-6 space-y-4">
            {hasSecondPool && secondPoolMetrics ? (
              <div className="space-y-5">
                {/* Second Pool Metrics Row */}
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3.5 font-mono text-xs">
                  <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                    <span className="text-[11px] text-slate-400 block mb-1">Total Sorteos Pool 2</span>
                    <span className="text-sm font-bold text-amber-400">{secondPoolMetrics.totalDraws}</span>
                    <span className="text-[10px] text-slate-500 block mt-1">Extracciones evaluadas</span>
                  </div>

                  <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                    <span className="text-[11px] text-slate-400 block mb-1">{t.secondPoolEntropy}</span>
                    <span className="text-sm font-bold text-amber-300">{secondPoolMetrics.shannonEntropy} bits</span>
                    <span className="text-[10px] text-slate-500 block mt-1">Máx: {secondPoolMetrics.maxTheoreticalEntropy} bits</span>
                  </div>

                  <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                    <span className="text-[11px] text-slate-400 block mb-1">Redundancia Pool 2</span>
                    <span className="text-sm font-bold text-emerald-400">{secondPoolMetrics.redundancy}%</span>
                    <span className="text-[10px] text-slate-500 block mt-1">1 - H / H_max</span>
                  </div>

                  <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                    <span className="text-[11px] text-slate-400 block mb-1">{t.secondPoolMean}</span>
                    <span className="text-sm font-bold text-slate-200">{secondPoolMetrics.observedMean}</span>
                    <span className="text-[10px] text-slate-500 block mt-1">Teórica: {secondPoolMetrics.theoreticalMean}</span>
                  </div>

                  <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                    <span className="text-[11px] text-slate-400 block mb-1">Desviación Pool 2</span>
                    <span className="text-sm font-bold text-slate-200">±{secondPoolMetrics.observedStd}</span>
                    <span className="text-[10px] text-slate-500 block mt-1">Dispersión empírica</span>
                  </div>

                  <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                    <span className="text-[11px] text-slate-400 block mb-1">Rango y Cantidad</span>
                    <span className="text-sm font-bold text-slate-200">
                      {secondPoolMetrics.numbersDrawn} de {secondPoolMetrics.minimum}-{secondPoolMetrics.maximum}
                    </span>
                    <span className="text-[10px] text-slate-500 block mt-1">ID: {secondPoolMetrics.poolId}</span>
                  </div>
                </div>

                {/* Hot & Cold Numbers for Pool 2 */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* Hot */}
                  <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800 flex items-center justify-between">
                    <div>
                      <div className="flex items-center gap-1.5 text-xs font-bold text-amber-400 uppercase tracking-wider mb-1">
                        <Flame className="w-4 h-4 text-amber-400" />
                        <span>{t.secondPoolHot}</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Mayor frecuencia de aparición en sorteos recientes</p>
                    </div>
                    <div className="flex gap-2">
                      {secondPoolMetrics.hotNumbers.map((num) => (
                        <LottoBall key={`hot-b-${num}`} number={num} kind="bonus" size="md" />
                      ))}
                    </div>
                  </div>

                  {/* Cold */}
                  <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800 flex items-center justify-between">
                    <div>
                      <div className="flex items-center gap-1.5 text-xs font-bold text-cyan-400 uppercase tracking-wider mb-1">
                        <Snowflake className="w-4 h-4 text-cyan-400" />
                        <span>{t.secondPoolCold}</span>
                      </div>
                      <p className="text-[11px] text-slate-400">Menor frecuencia observada históricamente</p>
                    </div>
                    <div className="flex gap-2">
                      {secondPoolMetrics.coldNumbers.map((num) => (
                        <LottoBall key={`cold-b-${num}`} number={num} kind="bonus" size="md" />
                      ))}
                    </div>
                  </div>
                </div>

                {/* Delays / Lags Badges for Second Pool */}
                <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                      <Clock className="w-3.5 h-3.5 text-amber-400" />
                      <span>{t.secondPoolDelays} (Sorteos sin aparecer)</span>
                    </span>
                    <button
                      type="button"
                      onClick={() => onNavigateTab('charts')}
                      className="text-xs text-indigo-400 hover:text-indigo-300 underline font-medium"
                    >
                      Ver gráficas de Pool 2 →
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {secondPoolMetrics.delays.map((d) => (
                      <div
                        key={d.number}
                        className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-mono ${
                          d.delay > 15
                            ? 'bg-rose-950/70 border-rose-800 text-rose-300'
                            : d.delay > 7
                            ? 'bg-amber-950/70 border-amber-800 text-amber-300'
                            : 'bg-slate-900 border-slate-800 text-slate-300'
                        }`}
                      >
                        <span className="w-5 h-5 rounded-full bg-amber-500/20 text-amber-300 font-bold flex items-center justify-center text-[10px]">
                          {d.number}
                        </span>
                        <span className="font-semibold">{d.delay}s</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="bg-slate-900/80 p-5 rounded-xl border border-slate-800 flex flex-col sm:flex-row items-center justify-between gap-4">
                <div className="flex items-start gap-3">
                  <AlertCircle className="w-5 h-5 text-slate-400 shrink-0 mt-0.5" />
                  <div>
                    <h4 className="text-xs font-bold text-slate-200">
                      Formato de Pool Único Activo ({primaryPool?.numbers_drawn || 6} números)
                    </h4>
                    <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                      {t.secondPoolOmittedNotice}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigateTab('config')}
                  className="bg-slate-800 hover:bg-slate-700 text-indigo-300 border border-slate-700 text-xs font-medium px-4 py-2 rounded-xl transition whitespace-nowrap"
                >
                  Configurar Segundo Pool →
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* CARD 3: MÉTRICAS DE CORRELACIÓN DE PEARSON */}
      {pearsonMetrics && (
        <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
          <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-indigo-600/20 text-indigo-400 border border-indigo-500/30">
                <Grid3X3 className="w-4 h-4 text-indigo-400" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white">{t.pearsonTitle}</h3>
                <p className="text-xs text-slate-400">
                  Cuantificación de dependencia lineal por pares fuera de diagonal
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowPearson(!showPearson)}
                className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
                title={showPearson ? t.hideCard : t.showCard}
              >
                <span className="text-[11px] hidden sm:inline">
                  {showPearson ? t.hideCard : t.showCard}
                </span>
                {showPearson ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {showPearson && (
            <div className="p-5 sm:p-6 space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3.5 font-mono text-xs">
                <div className="bg-slate-900 p-3.5 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.pearsonAvg}</span>
                  <span className="text-base font-bold text-indigo-300">
                    {pearsonMetrics.meanPairwiseCorrelation}
                  </span>
                  <span className="text-[10px] text-slate-500 block mt-1">Promedio fuera de diagonal</span>
                </div>

                <div className="bg-slate-900 p-3.5 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.pearsonMax}</span>
                  <span className="text-base font-bold text-emerald-400">
                    +{pearsonMetrics.maxPairwiseCorrelation}
                  </span>
                  <span className="text-[10px] text-slate-500 block mt-1">Afinidad lineal máxima</span>
                </div>

                <div className="bg-slate-900 p-3.5 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.pearsonMin}</span>
                  <span className="text-base font-bold text-rose-400">
                    {pearsonMetrics.minPairwiseCorrelation}
                  </span>
                  <span className="text-[10px] text-slate-500 block mt-1">Repulsión sin reemplazo</span>
                </div>

                <div className="bg-slate-900 p-3.5 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.linearDepIndex}</span>
                  <span className="text-base font-bold text-amber-300">
                    {pearsonMetrics.linearDependencyIndex}
                  </span>
                  <span className="text-[10px] text-slate-500 block mt-1">Desviación de matriz I</span>
                </div>

                <div className="bg-slate-900 p-3.5 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.sigPairs}</span>
                  <span className="text-base font-bold text-slate-200">
                    {pearsonMetrics.significantPairsCount} pares
                  </span>
                  <span className="text-[10px] text-slate-500 block mt-1">Significación p &lt; 0.05</span>
                </div>
              </div>

              <div className="text-right">
                <button
                  type="button"
                  onClick={() => onNavigateTab('charts')}
                  className="text-xs text-indigo-400 hover:text-indigo-300 underline font-medium"
                >
                  {t.viewHeatmapInCharts}
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* CARD 4: TEORÍA DE LA INFORMACIÓN & ENTROPÍA (LAYER 1) */}
      {infoMetrics && (
        <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
          <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-indigo-600/20 text-indigo-400 border border-indigo-500/30">
                <Binary className="w-4 h-4 text-indigo-400" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  <span>{t.infoTheoryTitle}</span>
                  <span className="text-xs bg-indigo-950 text-indigo-300 border border-indigo-700 px-2.5 py-0.5 rounded-full font-mono">
                    {t.regimeState}: {infoMetrics.regimeState}
                  </span>
                </h3>
                <p className="text-xs text-slate-400">
                  Incertidumbre, divergencia KL contra uniforme y capacidad de canal
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowInfoTheory(!showInfoTheory)}
                className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
                title={showInfoTheory ? t.hideCard : t.showCard}
              >
                <span className="text-[11px] hidden sm:inline">
                  {showInfoTheory ? t.hideCard : t.showCard}
                </span>
                {showInfoTheory ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {showInfoTheory && (
            <div className="p-5 sm:p-6">
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3.5 font-mono text-xs">
                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.shannonEntropy}</span>
                  <span className="text-sm font-bold text-indigo-300">{infoMetrics.shannonEntropy} bits</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Máx: {infoMetrics.maxTheoreticalEntropy} bits</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.condEntropy}</span>
                  <span className="text-sm font-bold text-slate-200">{infoMetrics.conditionalEntropy} bits</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Inter-bolas H(X|Y)</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.mutualInfo}</span>
                  <span className="text-sm font-bold text-indigo-400">{infoMetrics.mutualInformation} bits</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Dependencia I(X;Y)</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.redundancy}</span>
                  <span className="text-sm font-bold text-emerald-400">{infoMetrics.redundancy}%</span>
                  <span className="text-[10px] text-slate-500 block mt-1">1 - H / H_max</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.klDivergence}</span>
                  <span className="text-sm font-bold text-slate-200">{infoMetrics.kullbackLeiblerDivergence}</span>
                  <span className="text-[10px] text-slate-500 block mt-1">D_KL(P || Uniforme)</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.spectralEntropy}</span>
                  <span className="text-sm font-bold text-slate-200">{infoMetrics.spectralEntropy}</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Frecuencias FFT</span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* CARD 5: ESTRUCTURA ESTADÍSTICA DE LA SUMA & MOMENTOS (LAYER 2) */}
      {statMetrics && (
        <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
          <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-emerald-600/20 text-emerald-400 border border-emerald-500/30">
                <Sigma className="w-4 h-4 text-emerald-400" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white">{t.statisticalStructureTitle}</h3>
                <p className="text-xs text-slate-400">
                  Distribución combinatoria de sumas, momentos centrales y reducción de espacio
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowStats(!showStats)}
                className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
                title={showStats ? t.hideCard : t.showCard}
              >
                <span className="text-[11px] hidden sm:inline">
                  {showStats ? t.hideCard : t.showCard}
                </span>
                {showStats ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {showStats && (
            <div className="p-5 sm:p-6">
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3.5 font-mono text-xs">
                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.meanObserved}</span>
                  <span className="text-sm font-bold text-slate-100">{statMetrics.meanSum}</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Teórica: {statMetrics.theoreticalMeanSum}</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.stdObserved}</span>
                  <span className="text-sm font-bold text-slate-100">{statMetrics.stdSum}</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Varianza: {statMetrics.varianceSum}</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.skewness}</span>
                  <span className="text-sm font-bold text-slate-200">{statMetrics.skewness}</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Normal teórica ~ 0.0</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.kurtosis}</span>
                  <span className="text-sm font-bold text-slate-200">{statMetrics.kurtosis}</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Mesocúrtica ~ 3.0</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.gaussianReduction}</span>
                  <span className="text-sm font-bold text-emerald-400">{statMetrics.spaceReductionPercentage}%</span>
                  <span className="text-[10px] text-slate-500 block mt-1">Filtro μ ± 2.5σ</span>
                </div>

                <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">{t.differentials}</span>
                  <span className="text-sm font-bold text-slate-200">
                    {statMetrics.differentials.up}↑ / {statMetrics.differentials.down}↓
                  </span>
                  <span className="text-[10px] text-slate-500 block mt-1">{statMetrics.differentials.same} iguales</span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* CARD 6: EVALUACIÓN COMPLETA DE MODELOS (LSTM OPTUNA, TRANSFORMER, XGBOOST) */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition-all">
        <div className="p-4 sm:p-5 border-b border-slate-700/80 flex justify-between items-center bg-slate-800/60">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-indigo-600/20 text-indigo-400 border border-indigo-500/30">
              <ShieldCheck className="w-4 h-4 text-indigo-400" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white">{t.modelPerformanceTitle}</h3>
              <p className="text-xs text-slate-400">{t.kfoldNotice}</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowModels(!showModels)}
              className="p-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1 border border-slate-700 transition"
              title={showModels ? t.hideCard : t.showCard}
            >
              <span className="text-[11px] hidden sm:inline">
                {showModels ? t.hideCard : t.showCard}
              </span>
              {showModels ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {showModels && (
          <div className="p-5 sm:p-6">
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-700 text-slate-400 font-semibold bg-slate-900/50">
                    <th className="py-2.5 px-3">Modelo</th>
                    <th className="py-2.5 px-3">Tipo</th>
                    <th className="py-2.5 px-3 text-right">MAE</th>
                    <th className="py-2.5 px-3 text-right">RMSE</th>
                    <th className="py-2.5 px-3 text-right">R²</th>
                    <th className="py-2.5 px-3 text-right">Log-Loss</th>
                    <th className="py-2.5 px-3 text-right">Brier</th>
                    <th className="py-2.5 px-3 text-right">ECE</th>
                    <th className="py-2.5 px-3 text-right">Top-3 Hits</th>
                    <th className="py-2.5 px-3 text-center">Estado</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 font-mono">
                  {modelSuite.map((m) => (
                    <tr key={m.name} className="hover:bg-slate-750/50 transition">
                      <td className="py-2.5 px-3 font-bold text-slate-200">
                        <div>{m.name}</div>
                        {m.trainingDiagnostics && (
                          <div className="text-[10px] font-normal text-slate-400 mt-0.5">
                            {m.trainingDiagnostics.trainSamples} muestras · {m.trainingDiagnostics.paramCount} params · {m.trainingDiagnostics.iterationsOrTrees} iter · trainLL {m.trainingDiagnostics.trainLogLoss.toFixed(4)}
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-slate-400 font-sans">{m.type}</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{m.mae.toFixed(2)}</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{m.rmse.toFixed(2)}</td>
                      <td className={`py-2.5 px-3 text-right font-bold ${m.r2 >= 0 ? 'text-emerald-300' : 'text-amber-300'}`}>{m.r2.toFixed(3)}</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{m.logLoss.toFixed(3)}</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{m.brierScore.toFixed(4)}</td>
                      <td className="py-2.5 px-3 text-right text-indigo-300 font-bold">{m.ece.toFixed(4)}</td>
                      <td className="py-2.5 px-3 text-right text-emerald-400 font-bold">
                        {m.partialMatch3}%
                      </td>
                      <td className="py-2.5 px-3 text-center">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] uppercase font-bold tracking-wider ${
                            m.status === 'active'
                              ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
                              : m.status === 'candidate'
                              ? 'bg-indigo-500/20 text-indigo-400 border border-indigo-500/30'
                              : 'bg-slate-700 text-slate-400'
                          }`}
                        >
                          {m.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* CARD 7: FUNDAMENTACIÓN MATEMÁTICA LLEVADA ABAJO (COLLAPSIBLE) */}
      <div className="bg-gradient-to-br from-indigo-950/40 via-slate-800 to-slate-900 border border-indigo-700/60 rounded-2xl shadow-xl overflow-hidden transition-all">
        <div className="p-4 sm:p-5 border-b border-indigo-900/60 flex justify-between items-center bg-indigo-950/20">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-400 bg-indigo-950/80 px-2 py-0.5 rounded border border-indigo-700/50">
                Arquitectura Multi-Capa
              </span>
              <h3 className="text-base font-bold text-white">{t.basisTitle}</h3>
            </div>
            <p className="text-xs text-slate-300 mt-0.5">{t.basisSubtitle}</p>
          </div>

          <button
            type="button"
            onClick={() => setShowBasisDetail(!showBasisDetail)}
            className="p-1.5 rounded-lg bg-indigo-950/80 hover:bg-indigo-900 text-indigo-300 text-xs flex items-center gap-1 border border-indigo-700/60 transition"
          >
            <span className="text-[11px] hidden sm:inline">
              {showBasisDetail ? t.hideCard : t.showCard}
            </span>
            {showBasisDetail ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>

        {showBasisDetail && (
          <div className="p-5 sm:p-6 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {/* Layer 1 */}
              <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 hover:border-indigo-500/50 transition">
                <div className="flex items-center gap-2 mb-2">
                  <Binary className="w-4 h-4 text-indigo-400 shrink-0" />
                  <h4 className="text-xs font-bold text-indigo-300">{t.layer1Title}</h4>
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed mb-2">{t.layer1Desc}</p>
                <div className="text-[10px] font-mono text-indigo-400 bg-slate-900 p-1.5 rounded border border-slate-800">
                  H(X) = -∑ p(x) log₂ p(x)
                </div>
              </div>

              {/* Layer 2 */}
              <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 hover:border-indigo-500/50 transition">
                <div className="flex items-center gap-2 mb-2">
                  <Sigma className="w-4 h-4 text-emerald-400 shrink-0" />
                  <h4 className="text-xs font-bold text-emerald-300">{t.layer2Title}</h4>
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed mb-2">{t.layer2Desc}</p>
                <div className="text-[10px] font-mono text-emerald-400 bg-slate-900 p-1.5 rounded border border-slate-800">
                  Σ ~ N(μ, σ²) | P(válida) &gt; 92%
                </div>
              </div>

              {/* Layer 3 */}
              <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 hover:border-indigo-500/50 transition">
                <div className="flex items-center gap-2 mb-2">
                  <Layers className="w-4 h-4 text-amber-400 shrink-0" />
                  <h4 className="text-xs font-bold text-amber-300">{t.layer3Title}</h4>
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed mb-2">{t.layer3Desc}</p>
                <div className="text-[10px] font-mono text-amber-400 bg-slate-900 p-1.5 rounded border border-slate-800">
                  P(i) = (c_i + α) / (N + α·M) · k
                </div>
              </div>

              {/* Layer 4 */}
              <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 hover:border-indigo-500/50 transition">
                <div className="flex items-center gap-2 mb-2">
                  <Cpu className="w-4 h-4 text-rose-400 shrink-0" />
                  <h4 className="text-xs font-bold text-rose-300">{t.layer4Title}</h4>
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed mb-2">{t.layer4Desc}</p>
                <div className="text-[10px] font-mono text-rose-400 bg-slate-900 p-1.5 rounded border border-slate-800">
                  Score(s) = w₁P + w₂C + w₃T + w₄D + w₅G
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-700/60 text-xs text-slate-400 italic flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-amber-400 shrink-0" />
              <span>{t.scientificNoteNotice}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
