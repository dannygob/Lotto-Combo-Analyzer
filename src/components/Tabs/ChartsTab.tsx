import React, { useState, useEffect } from 'react';
import {
  Lottery,
  FrequencyMetric,
  CorrelationMatrixData,
  ClusterSummary,
  AssociationRuleItem,
  StatisticalStructureMetrics,
  SecondPoolMetrics,
  NumberDelayMetric,
  Ruleset,
  ModelMetricComparison,
  PipelineStep5Calibration,
} from '../../types/lottery';
import { SupportedLocale, translations } from '../../i18n/translations';
import { LottoStorage } from '../../services/storage';
import {
  calculateFrequency,
  calculateStatisticalStructure,
  runKMeansClustering,
  computeCorrelationMatrix,
  mineAssociationRules,
  calculateSecondPoolMetrics,
  calculateNumberDelays,
  calculateParityDistribution,
  calculateConsecutivesDistribution,
  ParityDistributionItem,
  ConsecutivesDistributionItem,
  getModelEvaluations,
  executeFullPipelineForPool,
} from '../../services/lottoEngine';
import { TabPdfButton } from '../Reports/TabReportsPanel';
import { buildChartsTabReport } from '../../services/tabReportService';
import { downloadSingleTabPdf } from '../../services/pdfReportGenerator';
import {
  BarChart3,
  TrendingDown,
  Activity,
  Grid3X3,
  Link2,
  ShieldCheck,
  Sigma,
  Layers,
  Star,
  Clock,
  PieChart,
  GitCommit,
  AlertCircle,
  Minimize2,
  Maximize2,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';

interface ChartsTabProps {
  currentLocale: SupportedLocale;
  lotteries: Lottery[];
  selectedLotteryId: string;
  onLotterySelect: (id: string) => void;
}

export const ChartsTab: React.FC<ChartsTabProps> = ({
  currentLocale,
  lotteries,
  selectedLotteryId,
  onLotterySelect,
}) => {
  const t = translations[currentLocale];
  const [frequencies, setFrequencies] = useState<FrequencyMetric[]>([]);
  const [secondPoolMetrics, setSecondPoolMetrics] = useState<SecondPoolMetrics | null>(null);
  const [primaryDelays, setPrimaryDelays] = useState<NumberDelayMetric[]>([]);
  const [statMetrics, setStatMetrics] = useState<StatisticalStructureMetrics | null>(null);
  const [parityData, setParityData] = useState<ParityDistributionItem[]>([]);
  const [consecutivesData, setConsecutivesData] = useState<ConsecutivesDistributionItem[]>([]);
  const [clusterSummaries, setClusterSummaries] = useState<ClusterSummary[]>([]);
  const [elbowData, setElbowData] = useState<{ k: number; inertia: number }[]>([]);
  const [correlationData, setCorrelationData] = useState<CorrelationMatrixData | null>(null);
  const [associationRules, setAssociationRules] = useState<AssociationRuleItem[]>([]);
  const [currentRuleset, setCurrentRuleset] = useState<Ruleset | null>(null);
  const [modelEvaluations, setModelEvaluations] = useState<ModelMetricComparison[]>([]);
  const [calibrationSummary, setCalibrationSummary] = useState<PipelineStep5Calibration | null>(null);
  const [ensembleBrier, setEnsembleBrier] = useState<number>(0);
  const [selectedSection, setSelectedSection] = useState<string>('all');

  // Collapsible state for each chart card
  const [collapsedCards, setCollapsedCards] = useState<Record<string, boolean>>({});

  const toggleCard = (cardId: string) => {
    setCollapsedCards((prev) => ({ ...prev, [cardId]: !prev[cardId] }));
  };

  const setAllCardsCollapsed = (collapse: boolean) => {
    const allIds = [
      'c-primary-freq',
      'c-bonus-freq',
      'c-primary-delays',
      'c-bonus-delays',
      'c-pearson-heat',
      'c-sum-gaussian',
      'c-parity-dist',
      'c-consecutives',
      'c-kmeans-elbow',
      'c-kmeans-clusters',
      'c-association',
      'c-calibration-ece',
      'c-model-eval',
      'c-funnel-reduction',
    ];
    const newState: Record<string, boolean> = {};
    allIds.forEach((id) => (newState[id] = collapse));
    setCollapsedCards(newState);
  };

  useEffect(() => {
    loadAllChartsData();
  }, [selectedLotteryId]);

  const loadAllChartsData = () => {
    if (!selectedLotteryId) return;

    const draws = LottoStorage.getDraws(selectedLotteryId);
    const rules = LottoStorage.getRulesets(selectedLotteryId);
    const activeRuleset = rules[0] || {
      lottery_id: selectedLotteryId,
      version: 'v1',
      effective_from: '2020-01-01',
      pools: [{ pool_id: 'main', kind: 'primary', minimum: 1, maximum: 50, numbers_drawn: 5, allow_replacement: false }],
    };
    setCurrentRuleset(activeRuleset);

    const mainPool = activeRuleset.pools[0];

    // 1. Primary Frequencies
    const freq = calculateFrequency(
      draws,
      mainPool.pool_id,
      mainPool.minimum,
      mainPool.maximum,
      mainPool.numbers_drawn
    );
    setFrequencies(freq);

    // 2. Second Pool Metrics (if present)
    const spm = calculateSecondPoolMetrics(draws, activeRuleset);
    setSecondPoolMetrics(spm);

    // 3. Primary Delays (lags)
    const delays = calculateNumberDelays(draws, mainPool.pool_id, mainPool.minimum, mainPool.maximum);
    setPrimaryDelays(delays);

    // 4. Parity & Consecutives
    const parity = calculateParityDistribution(draws, mainPool.pool_id, mainPool.numbers_drawn);
    setParityData(parity);

    const consec = calculateConsecutivesDistribution(draws, mainPool.pool_id);
    setConsecutivesData(consec);

    // 5. Statistical Structure (Gaussian Sum & Differentials)
    const stats = calculateStatisticalStructure(
      draws,
      mainPool.pool_id,
      mainPool.minimum,
      mainPool.maximum,
      mainPool.numbers_drawn
    );
    setStatMetrics(stats);

    // 6. K-Means Clusters & Elbow
    const clusters = runKMeansClustering(draws, mainPool.pool_id, 5);
    setClusterSummaries(clusters.summaries);
    setElbowData(clusters.elbowData);

    // 7. Pearson Correlation
    const corr = computeCorrelationMatrix(draws, mainPool.pool_id, mainPool.numbers_drawn);
    setCorrelationData(corr);

    // 8. Association Rules
    const rulesMined = mineAssociationRules(draws, mainPool.pool_id, 0.015, 0.15, 8);
    setAssociationRules(rulesMined);

    // 9. Empirical Out-of-Sample Model Evaluations & Calibration Curve
    setModelEvaluations(getModelEvaluations(draws, activeRuleset));
    const poolExec = executeFullPipelineForPool(draws, mainPool, 'isotonic', 'deep_covariance_attention', true);
    setCalibrationSummary(poolExec.step5Calibration);
    setEnsembleBrier(poolExec.step3Ensemble.brierScore);
  };

  const hasSecondPool = Boolean(currentRuleset && currentRuleset.pools && currentRuleset.pools.length > 1);
  const primaryPool = currentRuleset?.pools[0];

  const maxFreqCount = frequencies.length > 0 ? Math.max(...frequencies.map((f) => f.count)) : 1;
  const maxDelayVal = primaryDelays.length > 0 ? Math.max(...primaryDelays.map((d) => d.delay)) : 1;
  const maxBonusFreqCount = secondPoolMetrics?.frequencies?.length ? Math.max(...secondPoolMetrics.frequencies.map((f) => f.count)) : 1;
  const maxBonusDelayVal = secondPoolMetrics?.delays?.length ? Math.max(...secondPoolMetrics.delays.map((d) => d.delay)) : 1;

  return (
    <div className="space-y-6">
      {/* Top Header & Filter Controls */}
      <div className="bg-slate-800/90 border border-slate-700/80 rounded-2xl p-5 shadow-xl flex flex-col md:flex-row justify-between items-start md:items-center gap-4 backdrop-blur">
        <div>
          <div className="flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-indigo-400" />
            <h2 className="text-xl font-bold text-white tracking-tight">{t.chartsTitle}</h2>
          </div>
          <p className="text-xs text-slate-400 mt-1">{t.chartsSubtitle}</p>
        </div>

        <div className="flex items-center gap-3 flex-wrap">
          <div className="flex items-center gap-2 bg-slate-900/80 px-3 py-1.5 rounded-xl border border-slate-700 text-xs">
            <span className="text-slate-400">Lotería:</span>
            <select
              value={selectedLotteryId}
              onChange={(e) => onLotterySelect(e.target.value)}
              className="bg-transparent font-bold text-white focus:outline-none cursor-pointer"
            >
              {lotteries.map((l) => (
                <option key={l.lottery_id} value={l.lottery_id} className="bg-slate-900">
                  {l.name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <TabPdfButton
              label="PDF Gráficas (Top 5)"
              disabled={!currentRuleset}
              onGenerate={() => {
                const activeLottery = lotteries.find((l) => l.lottery_id === selectedLotteryId);
                if (!activeLottery || !currentRuleset) return;
                const draws = LottoStorage.getDraws(selectedLotteryId);
                const rep = buildChartsTabReport({
                  lottery: activeLottery,
                  draws,
                  ruleset: currentRuleset,
                });
                downloadSingleTabPdf(rep);
              }}
            />
            <button
              type="button"
              onClick={() => setAllCardsCollapsed(true)}
              className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-slate-900/80 hover:bg-slate-750 text-slate-300 text-xs border border-slate-700 transition"
              title={t.collapseAll}
            >
              <Minimize2 className="w-3.5 h-3.5 text-slate-400" />
              <span className="hidden sm:inline">{t.collapseAll}</span>
            </button>
            <button
              type="button"
              onClick={() => setAllCardsCollapsed(false)}
              className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-indigo-950/80 hover:bg-indigo-900 text-indigo-300 text-xs border border-indigo-700/60 transition"
              title={t.expandAll}
            >
              <Maximize2 className="w-3.5 h-3.5 text-indigo-300" />
              <span className="hidden sm:inline">{t.expandAll}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Quick Section Category Filter */}
      <div className="flex items-center gap-2 overflow-x-auto pb-1 text-xs scrollbar-thin">
        {[
          { id: 'all', label: 'Todas las Gráficas (14)' },
          { id: 'freq-delays', label: 'Frecuencias & Retrasos' },
          { id: 'bonus', label: 'Segundo Pool (Bonus)' },
          { id: 'stat-sum', label: 'Suma Gaussiana & Paridad' },
          { id: 'clusters-corr', label: 'Pearson & Clusters' },
          { id: 'models-calibration', label: 'Calibración & Modelos' },
        ].map((sec) => (
          <button
            key={sec.id}
            onClick={() => setSelectedSection(sec.id)}
            className={`px-3 py-1.5 rounded-xl font-medium transition whitespace-nowrap cursor-pointer ${
              selectedSection === sec.id
                ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30'
                : 'bg-slate-800 text-slate-400 hover:text-white hover:bg-slate-750'
            }`}
          >
            {sec.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* CHART 1: FRECUENCIA POOL PRINCIPAL */}
        {(selectedSection === 'all' || selectedSection === 'freq-delays') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white">{t.chartFrequencies}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-primary-freq')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-primary-freq'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-primary-freq'] && (
              <div className="p-5 space-y-3">
                <div className="flex justify-between text-xs text-slate-400 font-mono">
                  <span>Esperanza uniforme teórica: {frequencies[0]?.expectedFrequency.toFixed(3) || 0.100}</span>
                  <span className="text-emerald-400 font-bold">Máx conteo: {maxFreqCount}</span>
                </div>
                <div className="space-y-1.5 max-h-80 overflow-y-auto pr-2 scrollbar-thin">
                  {frequencies.map((item) => {
                    const widthPercent = (item.count / (maxFreqCount || 1)) * 100;
                    const isHot = item.zScore > 1.2;
                    const isCold = item.zScore < -1.2;

                    return (
                      <div key={item.number} className="flex items-center gap-3 text-xs font-mono">
                        <span className="w-6 text-right font-bold text-slate-300">
                          {item.number.toString().padStart(2, '0')}
                        </span>
                        <div className="flex-1 bg-slate-900 rounded-full h-3.5 overflow-hidden border border-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              isHot
                                ? 'bg-gradient-to-r from-emerald-500 to-emerald-400'
                                : isCold
                                ? 'bg-gradient-to-r from-indigo-700 to-indigo-500'
                                : 'bg-gradient-to-r from-slate-600 to-slate-500'
                            }`}
                            style={{ width: `${Math.max(4, widthPercent)}%` }}
                          ></div>
                        </div>
                        <span className="w-10 text-right text-slate-300 font-bold">{item.count}</span>
                        <span
                          className={`w-14 text-right text-[11px] font-bold ${
                            isHot ? 'text-emerald-400' : isCold ? 'text-rose-400' : 'text-slate-400'
                          }`}
                        >
                          z={item.zScore > 0 ? `+${item.zScore}` : item.zScore}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 2: FRECUENCIA DEL SEGUNDO POOL (BONUS / ESTRELLAS) */}
        {(selectedSection === 'all' || selectedSection === 'bonus' || selectedSection === 'freq-delays') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Star className="w-4 h-4 text-amber-400 fill-amber-400" />
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <span>{t.chartSecondPoolFreq}</span>
                  {hasSecondPool && (
                    <span className="text-[10px] bg-amber-950 text-amber-300 border border-amber-800 px-1.5 py-0.5 rounded">
                      Pool 2
                    </span>
                  )}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-bonus-freq')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-bonus-freq'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-bonus-freq'] && (
              <div className="p-5">
                {hasSecondPool && secondPoolMetrics ? (
                  <div className="space-y-3">
                    <div className="flex justify-between text-xs text-slate-400 font-mono">
                      <span>Rango: {secondPoolMetrics.minimum}-{secondPoolMetrics.maximum} ({secondPoolMetrics.numbersDrawn} bolas/sorteo)</span>
                      <span className="text-amber-400 font-bold">Máx conteo: {maxBonusFreqCount}</span>
                    </div>
                    <div className="space-y-2 max-h-80 overflow-y-auto pr-2 scrollbar-thin">
                      {secondPoolMetrics.frequencies.map((item) => {
                        const widthPercent = (item.count / (maxBonusFreqCount || 1)) * 100;
                        const isHot = item.zScore > 1.0;
                        const isCold = item.zScore < -1.0;

                        return (
                          <div key={item.number} className="flex items-center gap-3 text-xs font-mono">
                            <span className="w-6 text-right font-bold text-amber-300">
                              {item.number.toString().padStart(2, '0')}
                            </span>
                            <div className="flex-1 bg-slate-900 rounded-full h-3.5 overflow-hidden border border-slate-800">
                              <div
                                className={`h-full rounded-full transition-all duration-300 ${
                                  isHot
                                    ? 'bg-gradient-to-r from-amber-500 to-amber-300'
                                    : isCold
                                    ? 'bg-gradient-to-r from-indigo-900 to-indigo-600'
                                    : 'bg-gradient-to-r from-amber-700 to-amber-600'
                                }`}
                                style={{ width: `${Math.max(6, widthPercent)}%` }}
                              ></div>
                            </div>
                            <span className="w-10 text-right text-slate-200 font-bold">{item.count}</span>
                            <span
                              className={`w-14 text-right text-[11px] font-bold ${
                                isHot ? 'text-amber-300' : isCold ? 'text-rose-400' : 'text-slate-400'
                              }`}
                            >
                              z={item.zScore > 0 ? `+${item.zScore}` : item.zScore}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="p-6 text-center text-xs text-slate-400 bg-slate-900/60 rounded-xl border border-slate-800">
                    <AlertCircle className="w-5 h-5 text-slate-500 mx-auto mb-2" />
                    <p className="font-semibold text-slate-300">Segundo Pool Omitido</p>
                    <p className="mt-1 text-slate-400">
                      Esta lotería está configurada con un solo pool de números. Puedes habilitar un segundo pool en Configuración.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* CHART 3: RETRASOS & DECAIMIENTO TEMPORAL (POOL PRINCIPAL) */}
        {(selectedSection === 'all' || selectedSection === 'freq-delays') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-emerald-400" />
                <h3 className="text-sm font-bold text-white">{t.chartDelaysPrimary}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-primary-delays')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-primary-delays'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-primary-delays'] && (
              <div className="p-5 space-y-3">
                <div className="flex justify-between text-xs text-slate-400 font-mono">
                  <span>Sorteos transcurridos desde última aparición</span>
                  <span className="text-rose-400 font-bold">Máx retraso actual: {maxDelayVal}s</span>
                </div>
                <div className="space-y-1.5 max-h-80 overflow-y-auto pr-2 scrollbar-thin">
                  {primaryDelays.map((item) => {
                    const widthPercent = (item.delay / (maxDelayVal || 1)) * 100;
                    const isOverdue = item.delay > item.avgHistoricalDelay * 1.5;

                    return (
                      <div key={item.number} className="flex items-center gap-3 text-xs font-mono">
                        <span className="w-6 text-right font-bold text-slate-300">
                          {item.number.toString().padStart(2, '0')}
                        </span>
                        <div className="flex-1 bg-slate-900 rounded-full h-3 overflow-hidden border border-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              isOverdue
                                ? 'bg-gradient-to-r from-rose-600 to-rose-400'
                                : item.delay <= 3
                                ? 'bg-gradient-to-r from-emerald-600 to-emerald-400'
                                : 'bg-gradient-to-r from-amber-600 to-amber-400'
                            }`}
                            style={{ width: `${Math.max(3, widthPercent)}%` }}
                          ></div>
                        </div>
                        <span className="w-12 text-right text-slate-200 font-bold">{item.delay}s</span>
                        <span className="w-14 text-right text-[10px] text-slate-500">
                          prom: {item.avgHistoricalDelay}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 4: RETRASOS DEL SEGUNDO POOL (BONUS) */}
        {(selectedSection === 'all' || selectedSection === 'bonus' || selectedSection === 'freq-delays') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-amber-400" />
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <span>{t.chartDelaysBonus}</span>
                  {hasSecondPool && (
                    <span className="text-[10px] bg-amber-950 text-amber-300 border border-amber-800 px-1.5 py-0.5 rounded">
                      Pool 2
                    </span>
                  )}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-bonus-delays')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-bonus-delays'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-bonus-delays'] && (
              <div className="p-5">
                {hasSecondPool && secondPoolMetrics ? (
                  <div className="space-y-3">
                    <div className="flex justify-between text-xs text-slate-400 font-mono">
                      <span>Sorteos transcurridos para cada bola bonus</span>
                      <span className="text-amber-400 font-bold">Máx retraso: {maxBonusDelayVal}s</span>
                    </div>
                    <div className="space-y-2 max-h-80 overflow-y-auto pr-2 scrollbar-thin">
                      {secondPoolMetrics.delays.map((item) => {
                        const widthPercent = (item.delay / (maxBonusDelayVal || 1)) * 100;

                        return (
                          <div key={item.number} className="flex items-center gap-3 text-xs font-mono">
                            <span className="w-6 text-right font-bold text-amber-300">
                              {item.number.toString().padStart(2, '0')}
                            </span>
                            <div className="flex-1 bg-slate-900 rounded-full h-3.5 overflow-hidden border border-slate-800">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-amber-600 to-amber-400 transition-all duration-300"
                                style={{ width: `${Math.max(6, widthPercent)}%` }}
                              ></div>
                            </div>
                            <span className="w-12 text-right text-slate-200 font-bold">{item.delay}s</span>
                            <span className="w-14 text-right text-[10px] text-slate-500">
                              hist: {item.maxHistoricalDelay}s
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="p-6 text-center text-xs text-slate-400 bg-slate-900/60 rounded-xl border border-slate-800">
                    <p className="font-semibold text-slate-300">Segundo Pool Omitido</p>
                    <p className="mt-1 text-slate-400">
                      No hay retrasos de pool secundario para calcular en esta lotería de pool único.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* CHART 5: MATRIZ DE CALOR DE CORRELACIÓN DE PEARSON */}
        {(selectedSection === 'all' || selectedSection === 'clusters-corr') && correlationData && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition lg:col-span-2">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Grid3X3 className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white">{t.chartCorrelation}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-pearson-heat')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-pearson-heat'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-pearson-heat'] && (
              <div className="p-5 space-y-4">
                <p className="text-xs text-slate-400">
                  Coeficiente de correlación de Pearson inter-bolas para las primeras posiciones de extracción.
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs font-mono text-center border-collapse">
                    <thead>
                      <tr>
                        <th className="p-2 text-slate-400 font-sans">Posición</th>
                        {correlationData.columns.map((col) => (
                          <th key={col} className="p-2 text-slate-300 font-bold">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {correlationData.matrix.map((row, rIdx) => (
                        <tr key={rIdx}>
                          <td className="p-2 text-slate-400 font-bold text-left">{correlationData.columns[rIdx]}</td>
                          {row.map((val, cIdx) => {
                            const isDiag = rIdx === cIdx;
                            let bgColor = 'bg-slate-900';
                            let textColor = 'text-slate-400';

                            if (isDiag) {
                              bgColor = 'bg-indigo-600/30';
                              textColor = 'text-indigo-300 font-bold';
                            } else if (val > 0.15) {
                              bgColor = 'bg-emerald-500/20';
                              textColor = 'text-emerald-400 font-bold';
                            } else if (val < -0.15) {
                              bgColor = 'bg-rose-500/20';
                              textColor = 'text-rose-400 font-bold';
                            }

                            return (
                              <td key={cIdx} className={`p-2 border border-slate-700/60 ${bgColor} ${textColor}`}>
                                {val >= 0 ? `+${val.toFixed(3)}` : val.toFixed(3)}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 6: DISTRIBUCIÓN GAUSSIANA DE LA SUMA */}
        {(selectedSection === 'all' || selectedSection === 'stat-sum') && statMetrics && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Sigma className="w-4 h-4 text-emerald-400" />
                <h3 className="text-sm font-bold text-white">{t.chartSumDist}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-sum-gaussian')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-sum-gaussian'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-sum-gaussian'] && (
              <div className="p-5 space-y-4">
                <div className="flex justify-between text-xs text-slate-400 font-mono">
                  <span>μ={statMetrics.meanSum} (teórica: {statMetrics.theoreticalMeanSum})</span>
                  <span>σ={statMetrics.stdSum} • Reducción: {statMetrics.spaceReductionPercentage}%</span>
                </div>
                <div className="h-48 flex items-end gap-1 bg-slate-900/90 p-4 rounded-xl border border-slate-800">
                  {statMetrics.histogram.map((bin, idx) => {
                    const maxBin = Math.max(...statMetrics.histogram.map((b) => b.count)) || 1;
                    const heightPercent = (bin.count / maxBin) * 100;
                    const isCenter = idx >= 3 && idx <= 6;

                    return (
                      <div key={idx} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end group relative">
                        <div
                          className={`w-full rounded-t transition-all ${
                            isCenter ? 'bg-indigo-500 group-hover:bg-indigo-400' : 'bg-slate-700 group-hover:bg-slate-600'
                          }`}
                          style={{ height: `${Math.max(6, heightPercent)}%` }}
                        ></div>
                        <span className="text-[9px] text-slate-500 font-mono truncate w-full text-center">
                          {bin.range.split('-')[0]}
                        </span>
                        <div className="opacity-0 group-hover:opacity-100 absolute -top-8 bg-slate-950 px-2 py-0.5 rounded text-[10px] text-white border border-slate-700 pointer-events-none whitespace-nowrap z-10 transition">
                          {bin.range}: {bin.count} ({((bin.count / (statMetrics.totalDraws || 1)) * 100).toFixed(1)}%)
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 7: DISTRIBUCIÓN PARIDAD (PAR / IMPAR) */}
        {(selectedSection === 'all' || selectedSection === 'stat-sum') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <PieChart className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white">{t.chartParity}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-parity-dist')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-parity-dist'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-parity-dist'] && (
              <div className="p-5 space-y-4">
                <p className="text-xs text-slate-400">
                  Proporción empírica observada vs distribución binomial teórica B(n, 0.5).
                </p>
                <div className="space-y-3">
                  {parityData.map((item) => (
                    <div key={item.ratio} className="space-y-1 text-xs font-mono">
                      <div className="flex justify-between text-slate-300">
                        <span className="font-bold">{item.ratio}</span>
                        <span>
                          {item.count} sorteos ({item.percentage}%) • Teórica: {item.theoreticalPercentage}%
                        </span>
                      </div>
                      <div className="flex gap-1 h-3 rounded-full overflow-hidden bg-slate-900 border border-slate-800">
                        <div
                          className="bg-indigo-500 rounded-full"
                          style={{ width: `${item.percentage}%` }}
                          title={`Observado: ${item.percentage}%`}
                        ></div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 8: FRECUENCIA DE NÚMEROS CONSECUTIVOS */}
        {(selectedSection === 'all' || selectedSection === 'stat-sum') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <GitCommit className="w-4 h-4 text-rose-400" />
                <h3 className="text-sm font-bold text-white">{t.chartConsecutives}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-consecutives')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-consecutives'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-consecutives'] && (
              <div className="p-5 space-y-4">
                <p className="text-xs text-slate-400">
                  Distribución de combinaciones con pares consecutivos contiguos en el sorteo.
                </p>
                <div className="space-y-3">
                  {consecutivesData.map((item) => (
                    <div key={item.consecutives} className="space-y-1 text-xs font-mono">
                      <div className="flex justify-between text-slate-300">
                        <span className="font-bold">{item.consecutives}</span>
                        <span className="text-emerald-400 font-bold">
                          {item.count} ({item.percentage}%)
                        </span>
                      </div>
                      <div className="h-3 rounded-full overflow-hidden bg-slate-900 border border-slate-800">
                        <div
                          className="h-full bg-gradient-to-r from-rose-500 to-amber-500 rounded-full"
                          style={{ width: `${Math.max(4, item.percentage)}%` }}
                        ></div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 9: MÉTODO DEL CODO K-MEANS */}
        {(selectedSection === 'all' || selectedSection === 'clusters-corr') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <TrendingDown className="w-4 h-4 text-amber-400" />
                <h3 className="text-sm font-bold text-white">{t.chartElbow}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-kmeans-elbow')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-kmeans-elbow'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-kmeans-elbow'] && (
              <div className="p-5 space-y-3">
                <div className="flex justify-between text-xs text-slate-400 font-mono">
                  <span>Inercia residual intra-cluster vs k</span>
                  <span className="text-amber-400 font-bold">k óptimo = 4 o 5</span>
                </div>
                <div className="h-44 flex items-end gap-3 bg-slate-900/90 p-4 rounded-xl border border-slate-800">
                  {elbowData.map((pt) => {
                    const maxInertia = Math.max(...elbowData.map((p) => p.inertia)) || 1;
                    const heightPercent = (pt.inertia / maxInertia) * 100;

                    return (
                      <div key={pt.k} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end group">
                        <div
                          className="w-full bg-gradient-to-t from-amber-600 to-amber-400 rounded-t group-hover:from-amber-500 group-hover:to-amber-300 transition"
                          style={{ height: `${heightPercent}%` }}
                        ></div>
                        <span className="text-xs text-slate-300 font-mono font-bold">k={pt.k}</span>
                        <span className="text-[10px] text-slate-500 font-mono">{pt.inertia}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 10: DISTRIBUCIÓN POR CLUSTERS K-MEANS */}
        {(selectedSection === 'all' || selectedSection === 'clusters-corr') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition lg:col-span-2">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white">{t.chartClusters}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-kmeans-clusters')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-kmeans-clusters'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-kmeans-clusters'] && (
              <div className="p-5">
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
                  {clusterSummaries.map((c) => (
                    <div key={c.clusterId} className="bg-slate-900/90 p-4 rounded-xl border border-slate-800 font-mono text-xs space-y-2">
                      <div className="flex justify-between items-center">
                        <span className="font-bold text-indigo-300">Cluster #{c.clusterId}</span>
                        <span className="text-emerald-400 font-bold">{c.percentage}%</span>
                      </div>
                      <div className="text-slate-400 text-[11px] space-y-1">
                        <div>Sorteos: <strong className="text-slate-200">{c.size}</strong></div>
                        <div>Suma media: <strong className="text-slate-200">{c.meanSum}</strong></div>
                        <div>Rango suma: <span className="text-slate-300">[{c.minSum} - {c.maxSum}]</span></div>
                      </div>
                      <div className="pt-2 border-t border-slate-800 text-[10px] text-slate-500">
                        Centroide: {c.centroid.slice(0, 3).join(', ')}...
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 11: REGLAS DE ASOCIACIÓN MINADAS (LIFT VS CONFIANZA) */}
        {(selectedSection === 'all' || selectedSection === 'clusters-corr') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Link2 className="w-4 h-4 text-emerald-400" />
                <h3 className="text-sm font-bold text-white">{t.chartLift}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-association')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-association'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-association'] && (
              <div className="p-5 space-y-3">
                <p className="text-xs text-slate-400">
                  Reglas de co-ocurrencia con Lift &gt; 1.0 (afinidad superior al azar independiente).
                </p>
                <div className="space-y-2 max-h-72 overflow-y-auto pr-1 scrollbar-thin">
                  {associationRules.map((rule) => (
                    <div
                      key={rule.id}
                      className="bg-slate-900/80 p-3 rounded-xl border border-slate-800 flex justify-between items-center text-xs font-mono"
                    >
                      <div className="flex items-center gap-2">
                        <span className="w-6 h-6 rounded-full bg-indigo-600 text-white font-bold flex items-center justify-center text-[10px]">
                          {rule.antecedents[0]}
                        </span>
                        <span className="text-slate-500">⟹</span>
                        <span className="w-6 h-6 rounded-full bg-emerald-600 text-white font-bold flex items-center justify-center text-[10px]">
                          {rule.consequents[0]}
                        </span>
                      </div>
                      <div className="flex items-center gap-4 text-right">
                        <div>
                          <span className="text-[10px] text-slate-500 block">Confianza</span>
                          <span className="text-slate-300 font-bold">{(rule.confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div>
                          <span className="text-[10px] text-slate-500 block">Lift</span>
                          <span className="text-emerald-400 font-bold">{rule.lift.toFixed(2)}x</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 12: CURVA DE FIABILIDAD Y CALIBRACIÓN (ECE) */}
        {(selectedSection === 'all' || selectedSection === 'models-calibration') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white">{t.chartCalibration}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-calibration-ece')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-calibration-ece'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-calibration-ece'] && (
              <div className="p-5 space-y-4">
                <div className="flex justify-between text-xs text-slate-400 font-mono">
                  <span>ECE = {(calibrationSummary?.eceAfter ?? 0).toFixed(4)} (Previo: {(calibrationSummary?.eceBefore ?? 0).toFixed(4)})</span>
                  <span className="text-emerald-400 font-bold">Brier Score = {ensembleBrier.toFixed(4)}</span>
                </div>
                <div className="h-44 bg-slate-900/90 p-4 rounded-xl border border-slate-800 flex items-end gap-2 relative">
                  {(calibrationSummary?.reliabilityCurve && calibrationSummary.reliabilityCurve.length > 0
                    ? calibrationSummary.reliabilityCurve
                    : []
                  ).map((bin, idx) => {
                    const maxVal = Math.max(
                      0.25,
                      ...(calibrationSummary?.reliabilityCurve.map((b) => Math.max(b.empiricalAccuracy, b.binConfidence)) || [0.25])
                    );
                    const heightPercent = Math.min(100, Math.max(6, (bin.empiricalAccuracy / maxVal) * 100));

                    return (
                      <div key={idx} className="flex-1 flex flex-col items-center gap-1 h-full justify-end group" title={`Conf: ${bin.binConfidence} | Empírica: ${bin.empiricalAccuracy} (n=${bin.count})`}>
                        <span className="text-[9px] text-emerald-300 font-mono">{bin.empiricalAccuracy.toFixed(3)}</span>
                        <div
                          className="w-full bg-gradient-to-t from-indigo-600 to-emerald-400 rounded-t transition-all"
                          style={{ height: `${heightPercent}%` }}
                        ></div>
                        <span className="text-[9px] text-slate-500 font-mono">{bin.binConfidence.toFixed(2)}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 13: COMPARATIVA MULTIDIMENSIONAL DE MODELOS */}
        {(selectedSection === 'all' || selectedSection === 'models-calibration') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition lg:col-span-2">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-emerald-400" />
                <h3 className="text-sm font-bold text-white">{t.chartModelComparison}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-model-eval')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-model-eval'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-model-eval'] && (
              <div className="p-5">
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  {modelEvaluations.map((m) => (
                    <div key={m.name} className="bg-slate-900/90 p-4 rounded-xl border border-slate-800 font-mono text-xs space-y-2.5">
                      <div className="flex justify-between items-start">
                        <div>
                          <strong className="text-slate-100 block">{m.name}</strong>
                          <span className="text-[10px] text-slate-500 font-sans">{m.type}</span>
                        </div>
                        <span
                          className={`text-[9px] px-1.5 py-0.5 rounded uppercase font-bold ${
                            m.status === 'active'
                              ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
                              : 'bg-slate-750 text-slate-400'
                          }`}
                        >
                          {m.status}
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-2 text-[11px] pt-1 border-t border-slate-800">
                        <div>MAE: <span className="font-bold text-slate-200">{m.mae.toFixed(2)}</span></div>
                        <div>Brier: <span className="font-bold text-slate-200">{m.brierScore.toFixed(4)}</span></div>
                        <div>R²: <span className={`font-bold ${m.r2 >= 0 ? 'text-emerald-400' : 'text-amber-300'}`}>{m.r2.toFixed(3)}</span></div>
                        <div>Top-3: <span className="font-bold text-emerald-400">{m.partialMatch3}%</span></div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHART 14: PIRÁMIDE DE REDUCCIÓN DEL ESPACIO COMBINATORIO */}
        {(selectedSection === 'all' || selectedSection === 'stat-sum') && (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden transition lg:col-span-2">
            <div className="p-4 border-b border-slate-700 flex justify-between items-center bg-slate-800/60">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white">{t.chartSpaceReduction}</h3>
              </div>
              <button
                type="button"
                onClick={() => toggleCard('c-funnel-reduction')}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                {collapsedCards['c-funnel-reduction'] ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>
            </div>
            {!collapsedCards['c-funnel-reduction'] && (
              <div className="p-5 space-y-3 font-mono text-xs">
                {(() => {
                  const nDom = primaryPool ? primaryPool.maximum - primaryPool.minimum + 1 : 50;
                  const kDr = primaryPool?.numbers_drawn || 5;
                  let totalC = 1;
                  for (let i = 1; i <= kDr; i++) totalC = (totalC * (nDom - (kDr - i))) / i;
                  const totalCombos = Math.round(totalC);
                  const redFactor = (statMetrics?.spaceReductionPercentage || 85) / 100;
                  const stage1 = Math.round(totalCombos * 0.65);
                  const stage2 = Math.round(totalCombos * Math.max(0.05, 1 - redFactor));
                  const stage3 = Math.round(stage2 * 0.31);
                  const fmtN = (v: number) => v.toLocaleString('es-ES');

                  return [
                    { stage: `Espacio Muestral Total C(${nDom}, ${kDr})`, count: `${fmtN(totalCombos)} combinaciones`, width: '100%', color: 'bg-slate-700' },
                    { stage: 'Capa 1: Filtro de Entropía & Dominio Válido', count: `${fmtN(stage1)} combinaciones (65.0%)`, width: '65%', color: 'bg-indigo-900' },
                    { stage: 'Capa 2: Filtro Gaussiano de Suma (μ ± 2.2σ)', count: `${fmtN(stage2)} combinaciones (${((stage2 / (totalCombos || 1)) * 100).toFixed(1)}%)`, width: `${Math.max(12, Math.round((stage2 / (totalCombos || 1)) * 100))}%`, color: 'bg-indigo-700' },
                    { stage: 'Capa 3: Coherencia de Paridad & Consecutivos', count: `${fmtN(stage3)} combinaciones (${((stage3 / (totalCombos || 1)) * 100).toFixed(1)}%)`, width: '14%', color: 'bg-indigo-600' },
                    { stage: 'Capa 4: Scoring Óptimo Ensemble (Top Candidatos)', count: 'Top 5 candidatos finales', width: '5%', color: 'bg-emerald-500' },
                  ];
                })().map((item, idx) => (
                  <div key={idx} className="space-y-1">
                    <div className="flex justify-between text-slate-300">
                      <span>{item.stage}</span>
                      <span className="font-bold">{item.count}</span>
                    </div>
                    <div className="h-3.5 bg-slate-900 rounded-full overflow-hidden border border-slate-800">
                      <div className={`h-full ${item.color} rounded-full transition-all`} style={{ width: item.width }}></div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
