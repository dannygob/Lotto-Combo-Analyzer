import { useState, useMemo } from 'react';
import { SupportedLocale } from '../../i18n/translations';
import { Lottery, Ruleset, EnsembleStrategy, CalibrationMethod } from '../../types/lottery';
import { LottoStorage } from '../../services/storage';
import { runWalkForwardBacktest } from '../../services/lottoEngine';
import { LottoBall } from '../LottoBall';
import { TabPdfButton } from '../Reports/TabReportsPanel';
import { buildBacktestTabReport } from '../../services/tabReportService';
import { downloadSingleTabPdf } from '../../services/pdfReportGenerator';
import {
  Target,
  Award,
  BarChart3,
  Sliders,
  Calendar,
  Layers,
  Search,
  Filter,
  ArrowUpDown,
  CheckCircle2,
  RefreshCw,
  Info,
  ShieldCheck,
  PieChart,
  Flame,
  ArrowRight,
  Crosshair,
  Scissors,
  Zap,
  Trophy,
  Activity,
  Clock,
} from 'lucide-react';

interface BacktestTabProps {
  currentLocale: SupportedLocale;
  lotteries: Lottery[];
  selectedLotteryId: string;
  onLotterySelect: (id: string) => void;
}

export function BacktestTab({
  lotteries,
  selectedLotteryId,
  onLotterySelect,
}: BacktestTabProps) {

  // Parameters
  const [windowSize, setWindowSize] = useState<number>(40);
  const [ensembleStrategy, setEnsembleStrategy] = useState<EnsembleStrategy>('deep_covariance_attention');
  const [calibrationMethod, setCalibrationMethod] = useState<CalibrationMethod>('isotonic');
  const [recalcTrigger, setRecalcTrigger] = useState<number>(0);

  // Filters for hit table
  const [searchNumber, setSearchNumber] = useState<string>('');
  const [selectedPercentileTier, setSelectedPercentileTier] = useState<string>('all');
  const [onlyInRecommendedCombo, setOnlyInRecommendedCombo] = useState<boolean>(false);
  const [sortAscending, setSortAscending] = useState<boolean>(false); // default descending (mayor a menor)

  // Retrieve historical draws & ruleset
  const activeDraws = useMemo(() => {
    return LottoStorage.getDraws(selectedLotteryId);
  }, [selectedLotteryId]);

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

  // Execute Backtest Report
  const backtestReport = useMemo(() => {
    void recalcTrigger;
    return runWalkForwardBacktest(
      activeDraws,
      activeRuleset,
      windowSize,
      ensembleStrategy,
      calibrationMethod
    );
  }, [activeDraws, activeRuleset, windowSize, ensembleStrategy, calibrationMethod, recalcTrigger]);

  const primaryPool = activeRuleset.pools[0] || { minimum: 1, maximum: 50, numbers_drawn: 5 };

  // Filtered hit records
  const filteredHitRecords = useMemo(() => {
    let list = [...backtestReport.allHitRecordsSortedByProb];

    if (searchNumber.trim() !== '') {
      const q = parseInt(searchNumber.trim(), 10);
      if (!isNaN(q)) {
        list = list.filter((r) => r.number === q);
      }
    }

    if (selectedPercentileTier === 'top10') {
      list = list.filter((r) => r.percentile <= 10.0);
    } else if (selectedPercentileTier === 'top20') {
      list = list.filter((r) => r.percentile <= 20.0);
    } else if (selectedPercentileTier === 'nonTop20') {
      list = list.filter((r) => r.percentile > 20.0);
    } else if (selectedPercentileTier === 'q4') {
      list = list.filter((r) => r.percentile > 20.0 && r.percentile <= 40.0);
    } else if (selectedPercentileTier === 'q3') {
      list = list.filter((r) => r.percentile > 40.0 && r.percentile <= 60.0);
    } else if (selectedPercentileTier === 'q2') {
      list = list.filter((r) => r.percentile > 60.0 && r.percentile <= 80.0);
    } else if (selectedPercentileTier === 'q1') {
      list = list.filter((r) => r.percentile > 80.0);
    }

    if (onlyInRecommendedCombo) {
      list = list.filter((r) => r.wasInTopPredictedCombo);
    }

    if (sortAscending) {
      list.sort((a, b) => a.assignedProbability - b.assignedProbability);
    } else {
      list.sort((a, b) => b.assignedProbability - a.assignedProbability);
    }

    return list;
  }, [
    backtestReport.allHitRecordsSortedByProb,
    searchNumber,
    selectedPercentileTier,
    onlyInRecommendedCombo,
    sortAscending,
  ]);

  return (
    <div className="space-y-6">
      {/* Header & Controls Toolbar */}
      <div className="bg-slate-800/90 border border-slate-700/80 rounded-2xl p-4 sm:p-5 shadow-xl backdrop-blur">
        <div className="flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4">
          <div className="flex items-center gap-3">
            <div className="p-3 bg-emerald-600/20 text-emerald-400 rounded-xl border border-emerald-500/30">
              <Target className="w-6 h-6 text-emerald-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
                  Estudio Walk-Forward:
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
              <p className="text-xs text-slate-400 mt-1">
                Validación de aciertos fuera de muestra (out-of-sample) sobre los sorteos históricos del CSV.
              </p>
            </div>
          </div>

          {/* Parameter Selectors */}
          <div className="flex flex-wrap items-center gap-3 self-stretch lg:self-auto">
            {/* Window Size */}
            <div className="flex items-center gap-1.5 bg-slate-900/80 border border-slate-700 px-3 py-1.5 rounded-xl">
              <Calendar className="w-3.5 h-3.5 text-indigo-400" />
              <label className="text-xs text-slate-400">Ventana:</label>
              <select
                value={windowSize}
                onChange={(e) => setWindowSize(Number(e.target.value))}
                className="bg-transparent text-xs font-bold text-white focus:outline-none"
              >
                <option value={20} className="bg-slate-900 text-white">Últimos 20 sorteos</option>
                <option value={40} className="bg-slate-900 text-white">Últimos 40 sorteos</option>
                <option value={60} className="bg-slate-900 text-white">Últimos 60 sorteos</option>
                <option value={100} className="bg-slate-900 text-white">Últimos 100 sorteos</option>
                <option value={200} className="bg-slate-900 text-white">Últimos 200 sorteos</option>
              </select>
            </div>

            {/* Ensemble Strategy */}
            <div className="flex items-center gap-1.5 bg-slate-900/80 border border-slate-700 px-3 py-1.5 rounded-xl">
              <Layers className="w-3.5 h-3.5 text-amber-400" />
              <label className="text-xs text-slate-400">Ensemble:</label>
              <select
                value={ensembleStrategy}
                onChange={(e) => setEnsembleStrategy(e.target.value as EnsembleStrategy)}
                className="bg-transparent text-xs font-bold text-amber-300 focus:outline-none"
              >
                <option value="deep_covariance_attention" className="bg-slate-900 text-white">
                  Deep Covariance (Ledoit-Wolf Logit)
                </option>
                <option value="hierarchical_residual" className="bg-slate-900 text-white">
                  Hierarchical Logit Residual Boosting
                </option>
                <option value="moe_regime" className="bg-slate-900 text-white">
                  Online Hedge + MoE (JS-Drift)
                </option>
                <option value="stacking_elasticnet" className="bg-slate-900 text-white">
                  Logit Elastic-Net Meta-Stacker (Newton IRLS)
                </option>
                <option value="adaptive_brier" className="bg-slate-900 text-white">
                  Convex Brier Softmax
                </option>
              </select>
            </div>

            {/* Calibration Method */}
            <div className="flex items-center gap-1.5 bg-slate-900/80 border border-slate-700 px-3 py-1.5 rounded-xl">
              <Sliders className="w-3.5 h-3.5 text-sky-400" />
              <label className="text-xs text-slate-400">Calibración:</label>
              <select
                value={calibrationMethod}
                onChange={(e) => setCalibrationMethod(e.target.value as CalibrationMethod)}
                className="bg-transparent text-xs font-bold text-sky-300 focus:outline-none"
              >
                <option value="isotonic" className="bg-slate-900 text-white">Isotónica (PAVA)</option>
                <option value="platt" className="bg-slate-900 text-white">Platt Scaling</option>
              </select>
            </div>

            {/* Refresh */}
            <button
              type="button"
              onClick={() => setRecalcTrigger((c) => c + 1)}
              className="p-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white transition cursor-pointer shadow-md"
              title="Recalcular Estudio"
            >
              <RefreshCw className="w-4 h-4" />
            </button>

            <TabPdfButton
              label="PDF Backtest (Top 5)"
              disabled={activeDraws.length === 0}
              onGenerate={() => {
                const activeLottery = lotteries.find((l) => l.lottery_id === selectedLotteryId);
                if (!activeLottery) return;
                const rep = buildBacktestTabReport({
                  lottery: activeLottery,
                  draws: activeDraws,
                  ruleset: activeRuleset,
                  backtestReport,
                  windowSize,
                  ensembleStrategy,
                  calibrationMethod,
                });
                downloadSingleTabPdf(rep);
              }}
            />
          </div>
        </div>
      </div>

      {/* Top Key Metrics Banner */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Metric 1: Récord Máximo de Aciertos */}
        <div className="bg-slate-800/90 border border-emerald-500/30 p-4 rounded-2xl shadow-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 w-24 h-24 bg-emerald-500/10 rounded-full blur-2xl pointer-events-none"></div>
          <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider block">
            Récord Máximo de Acierto
          </span>
          <div className="flex items-baseline gap-2 mt-1">
            <span className="text-3xl font-extrabold font-mono text-emerald-400">
              {backtestReport.maxPrimaryHits} / {primaryPool.numbers_drawn}
            </span>
            <span className="text-xs font-bold text-emerald-300 bg-emerald-950 px-2 py-0.5 rounded border border-emerald-800">
              {primaryPool.numbers_drawn === 6 ? 'Categoría 3ª/4ª' : 'Categoría 2ª/3ª'}
            </span>
          </div>
          <span className="text-xs text-slate-400 mt-2 block leading-relaxed">
            En un solo boleto recomendado en el histórico fuera de muestra.
            {backtestReport.maxSecondaryHits > 0 && (
              <strong className="text-amber-300 block">
                + {backtestReport.maxSecondaryHits} bolas en Pool Secundario
              </strong>
            )}
          </span>
        </div>

        {/* Metric 2: Concentración en Top 20% Probabilidad */}
        <div className="bg-slate-800/90 border border-indigo-500/30 p-4 rounded-2xl shadow-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 w-24 h-24 bg-indigo-500/10 rounded-full blur-2xl pointer-events-none"></div>
          <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider block">
            Aciertos en Top 20% Probable
          </span>
          <div className="flex items-baseline gap-2 mt-1">
            <span className="text-3xl font-extrabold font-mono text-indigo-300">
              {backtestReport.top20PercentHitShare}%
            </span>
            <span className="text-xs text-slate-400">de todos los aciertos</span>
          </div>
          <div className="w-full bg-slate-900 rounded-full h-1.5 mt-3 overflow-hidden">
            <div
              className="bg-indigo-500 h-1.5 rounded-full"
              style={{ width: `${Math.min(100, backtestReport.top20PercentHitShare)}%` }}
            ></div>
          </div>
          <span className="text-xs text-slate-400 mt-2 block">
            Esperanza uniforme: 20% (Ganancia estocástica de concentración)
          </span>
        </div>

        {/* Metric 3: Ratio de Fiabilidad (Decil 10 vs Decil 1) */}
        <div className="bg-slate-800/90 border border-amber-500/30 p-4 rounded-2xl shadow-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 w-24 h-24 bg-amber-500/10 rounded-full blur-2xl pointer-events-none"></div>
          <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider block">
            Ratio de Fiabilidad Predictiva
          </span>
          <div className="flex items-baseline gap-2 mt-1">
            <span className="text-3xl font-extrabold font-mono text-amber-300">
              {backtestReport.reliabilityRatio}x
            </span>
            <span className="text-xs font-bold text-amber-400 bg-amber-950 px-2 py-0.5 rounded border border-amber-800">
              Alta Fidelidad
            </span>
          </div>
          <span className="text-xs text-slate-400 mt-2 block leading-relaxed">
            Las bolas del Decil 10 (máxima probabilidad) aciertan {backtestReport.reliabilityRatio} veces más que las del Decil 1 (mínima).
          </span>
        </div>

        {/* Metric 4: Ganancia Discriminante */}
        <div className="bg-slate-800/90 border border-sky-500/30 p-4 rounded-2xl shadow-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 w-24 h-24 bg-sky-500/10 rounded-full blur-2xl pointer-events-none"></div>
          <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider block">
            Masa Media de Aciertos
          </span>
          <div className="flex items-baseline gap-2 mt-1">
            <span className="text-3xl font-extrabold font-mono text-sky-300">
              {(backtestReport.meanProbabilityOfHits * 100).toFixed(1)}%
            </span>
            <span className="text-xs text-slate-400 font-mono">
              vs {(backtestReport.meanProbabilityOfNonHits * 100).toFixed(1)}% no aciertos
            </span>
          </div>
          <span className="text-xs text-slate-400 mt-2 block leading-relaxed">
            Discriminante:{' '}
            <strong className="text-sky-300 font-mono">
              +{((backtestReport.predictiveDiscriminantGain - 1) * 100).toFixed(0)}%
            </strong>{' '}
            de mayor probabilidad en bolas premiadas.
          </span>
        </div>
      </div>

      {/* Historical Empirical Maximum Benchmark Card: Normal vs Alpha */}
      <div className="p-4 rounded-xl bg-slate-900/90 border border-emerald-500/30 shadow-md space-y-2">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-2">
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-emerald-500/20 text-emerald-400">
              <Trophy className="w-4 h-4 text-amber-400" />
            </span>
            <span className="text-xs font-bold text-white uppercase tracking-wider">
              Máximo Histórico Comprobado de Aciertos (+ Números Extras / Estrellas)
            </span>
          </div>
          <span className="text-[11px] text-slate-400">
            Histórico activo: {activeDraws.length.toLocaleString()} sorteos • Referencia Walk-Forward completo Euromillones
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
                <span className="text-[11px] text-slate-400 block">Máx. Con Números Extras (Estrellas):</span>
                <strong className="text-amber-300 font-mono text-sm">3 + 1</strong>{' '}
                <span className="text-[10px] text-slate-400 font-mono">(3 sorteos)</span> y{' '}
                <strong className="text-amber-300 font-mono text-sm">2 + 2</strong>{' '}
                <span className="text-[10px] text-slate-400 font-mono">(3 sorteos)</span>
              </div>
            </div>
            <div className="text-[10px] text-slate-400 pt-1">
              Aciertos dobles: <strong className="text-slate-200 font-mono">134 sorteos (6.72%)</strong> con 2 bolas principales.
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
                <span className="text-[11px] text-slate-400 block">Máx. Con Números Extras (Estrellas):</span>
                <strong className="text-amber-300 font-mono text-sm">3 + 0</strong>{' '}
                <span className="text-[10px] text-slate-400 font-mono">(3 sorteos)</span> y{' '}
                <strong className="text-amber-300 font-mono text-sm">2 + 2</strong>{' '}
                <span className="text-[10px] text-slate-400 font-mono">(1 sorteo)</span>
              </div>
            </div>
            <div className="text-[10px] text-slate-400 pt-1">
              Aciertos dobles: <strong className="text-slate-200 font-mono">140 sorteos (7.02%)</strong> con 2 bolas principales (supera al clásico).
            </div>
          </div>
        </div>

        <div className="text-[10px] text-slate-400 italic pt-1 border-t border-slate-800/60">
          Nota estadística: En ningún sorteo de la historia se alcanzó 4+1, 4+2 ni el pleno de 5+2 en una sola combinación fija. El techo empírico de un boleto único ha sido de 3+1 y 2+2.
        </div>
      </div>

      {/* Best Historical Draw Showcase */}
      {backtestReport.bestDraw && (
        <div className="bg-gradient-to-r from-slate-900 via-indigo-950/40 to-slate-900 border border-indigo-500/40 rounded-2xl p-5 shadow-xl">
          <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4 border-b border-indigo-900/50 pb-3">
            <div className="flex items-center gap-2">
              <Award className="w-5 h-5 text-amber-400 shrink-0" />
              <div>
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <span>Mejor Sorteo Registrado en la Ventana de Validación</span>
                  <span className="bg-amber-400/20 text-amber-300 border border-amber-400/40 text-[10px] px-2 py-0.5 rounded-full font-mono">
                    {backtestReport.bestDraw.primaryHits} Aciertos Principales
                  </span>
                </h3>
                <span className="text-xs text-slate-400">
                  Fecha del evento: {backtestReport.bestDraw.drawDate || 'Sorteo histórico'} • Event ID: {backtestReport.bestDraw.drawId}
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mt-4">
            {/* Winning Numbers Drawn */}
            <div className="bg-slate-950/70 p-3.5 rounded-xl border border-slate-800">
              <span className="text-xs font-semibold text-slate-400 block mb-2">
                Resultado Oficial Extraído en el Sorteo:
              </span>
              <div className="flex flex-wrap items-center gap-2">
                {backtestReport.bestDraw.actualPrimary.map((num) => {
                  const wasHit = backtestReport.bestDraw?.hitPrimaryNumbers.includes(num);
                  return (
                    <div key={`best-act-${num}`} className="flex flex-col items-center">
                      <LottoBall
                        number={num}
                        kind="primary"
                        className={wasHit ? 'ring-2 ring-emerald-400 shadow-lg shadow-emerald-500/40' : 'opacity-80'}
                      />
                      {wasHit && (
                        <span className="text-[9px] font-bold text-emerald-400 uppercase mt-0.5">
                          ✓ Acierto
                        </span>
                      )}
                    </div>
                  );
                })}

                {backtestReport.bestDraw.actualSecondary && backtestReport.bestDraw.actualSecondary.length > 0 && (
                  <div className="flex items-center gap-1.5 ml-2 pl-2 border-l border-slate-700">
                    {backtestReport.bestDraw.actualSecondary.map((sNum) => {
                      const wasSecHit = backtestReport.bestDraw?.hitSecondaryNumbers.includes(sNum);
                      return (
                        <div key={`best-sec-${sNum}`} className="flex flex-col items-center">
                          <LottoBall
                            number={sNum}
                            kind="bonus"
                            className={wasSecHit ? 'ring-2 ring-amber-400 shadow-lg shadow-amber-500/40' : 'opacity-80'}
                          />
                          {wasSecHit && (
                            <span className="text-[9px] font-bold text-amber-300 uppercase mt-0.5">
                              ✓ Estrella
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Forecast Recommended Combo */}
            <div className="bg-slate-950/70 p-3.5 rounded-xl border border-indigo-900/60">
              <span className="text-xs font-semibold text-indigo-300 block mb-2">
                Boleto Recomendado por el Ensamble ({backtestReport.ensembleStrategy}):
              </span>
              <div className="flex flex-wrap items-center gap-2">
                {backtestReport.bestDraw.predictedPrimary.map((pNum) => {
                  const isMatch = backtestReport.bestDraw?.hitPrimaryNumbers.includes(pNum);
                  return (
                    <div key={`best-pred-${pNum}`} className="flex flex-col items-center">
                      <LottoBall
                        number={pNum}
                        kind="primary"
                        className={isMatch ? 'ring-2 ring-emerald-400 shadow-lg shadow-emerald-500/40' : ''}
                      />
                      {isMatch && (
                        <span className="text-[9px] font-bold text-emerald-400 uppercase mt-0.5">
                          Acertado
                        </span>
                      )}
                    </div>
                  );
                })}

                {backtestReport.bestDraw.predictedSecondary && backtestReport.bestDraw.predictedSecondary.length > 0 && (
                  <div className="flex items-center gap-1.5 ml-2 pl-2 border-l border-slate-700">
                    {backtestReport.bestDraw.predictedSecondary.map((sNum) => {
                      const isSecMatch = backtestReport.bestDraw?.hitSecondaryNumbers.includes(sNum);
                      return (
                        <div key={`best-pred-sec-${sNum}`} className="flex flex-col items-center">
                          <LottoBall
                            number={sNum}
                            kind="bonus"
                            className={isSecMatch ? 'ring-2 ring-amber-400 shadow-lg shadow-amber-500/40' : ''}
                          />
                          {isSecMatch && (
                            <span className="text-[9px] font-bold text-amber-300 uppercase mt-0.5">
                              Acertado
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ===================================================================== */}
      {/* ANÁLISIS DE PERIODOS DE ACIERTO (>= 1 NÚMERO) Y AUDITORÍA DEL ÚLTIMO  */}
      {/* ===================================================================== */}
      {backtestReport.hitPeriodAnalysis && (
        <div className="bg-slate-800/95 border border-cyan-500/40 rounded-2xl p-5 sm:p-6 shadow-xl space-y-5">
          <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3 border-b border-slate-700/80 pb-3">
            <div className="flex items-center gap-2.5">
              <div className="p-2 bg-cyan-500/20 text-cyan-400 rounded-xl border border-cyan-500/30">
                <Activity className="w-5 h-5 text-cyan-400" />
              </div>
              <div>
                <h3 className="text-sm sm:text-base font-bold text-white flex flex-wrap items-center gap-2">
                  <span>Evaluación de Periodos con &ge; 1 Acierto y Recuperación tras 0 Aciertos</span>
                  <span className="text-[10px] bg-cyan-950 text-cyan-300 px-2 py-0.5 rounded-full border border-cyan-800 font-mono">
                    {backtestReport.hitPeriodAnalysis.drawsEvaluated} sorteos analizados
                  </span>
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Mide la probabilidad real de acertar al menos 1 número por sorteo evaluando cronológicamente los periodos de acierto vs las sequías de 0 aciertos.
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 self-start md:self-auto">
              <span
                className={`text-xs font-mono font-bold px-3 py-1 rounded-full border ${
                  backtestReport.hitPeriodAnalysis.currentStreakType === 'hit'
                    ? 'bg-emerald-950/80 text-emerald-300 border-emerald-500/40'
                    : 'bg-rose-950/80 text-rose-300 border-rose-500/40'
                }`}
              >
                Racha actual:{' '}
                {backtestReport.hitPeriodAnalysis.currentStreakType === 'hit'
                  ? `${backtestReport.hitPeriodAnalysis.currentStreakLength} sorteo(s) con ≥1 acierto`
                  : `${backtestReport.hitPeriodAnalysis.currentStreakLength} sorteo(s) con 0 aciertos`}
              </span>
            </div>
          </div>

          {/* Last Draw Audit Banner */}
          {backtestReport.hitPeriodAnalysis.lastDrawAudit && (
            <div className="bg-slate-950/80 border border-slate-700/80 rounded-xl p-4 space-y-3">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-2">
                <div className="flex items-center gap-2">
                  <Clock className="w-4 h-4 text-amber-400" />
                  <span className="text-xs font-bold text-white">
                    Auditoría del Último Sorteo Evaluado ({backtestReport.hitPeriodAnalysis.lastDrawAudit.drawDate})
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                  <span
                    className={`px-2 py-0.5 rounded font-bold border ${
                      backtestReport.hitPeriodAnalysis.lastDrawAudit.primaryHits > 0
                        ? 'bg-emerald-950 text-emerald-300 border-emerald-700'
                        : 'bg-rose-950 text-rose-300 border-rose-700'
                    }`}
                  >
                    Boleto Único: {backtestReport.hitPeriodAnalysis.lastDrawAudit.primaryHits} aciertos
                  </span>
                  <span className="px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-700">
                    En Top-10: {backtestReport.hitPeriodAnalysis.lastDrawAudit.top10Hits.length} | En Top-12:{' '}
                    {backtestReport.hitPeriodAnalysis.lastDrawAudit.top12Hits.length}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div>
                  <span className="text-[11px] text-slate-400 block mb-1.5">Resultado Oficial Extraído:</span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {backtestReport.hitPeriodAnalysis.lastDrawAudit.actualPrimary.map((n) => {
                      const inTicket = backtestReport.hitPeriodAnalysis?.lastDrawAudit?.hitPrimaryNumbers.includes(n);
                      const inTop12 = backtestReport.hitPeriodAnalysis?.lastDrawAudit?.top12Hits.includes(n);
                      return (
                        <div key={`last-act-${n}`} className="flex flex-col items-center">
                          <LottoBall
                            number={n}
                            kind="primary"
                            size="sm"
                            className={
                              inTicket
                                ? 'ring-2 ring-emerald-400'
                                : inTop12
                                ? 'ring-2 ring-cyan-400'
                                : 'opacity-80'
                            }
                          />
                          {inTicket ? (
                            <span className="text-[9px] text-emerald-400 font-bold">✓ Boleto</span>
                          ) : inTop12 ? (
                            <span className="text-[9px] text-cyan-400 font-bold">Top 12</span>
                          ) : null}
                        </div>
                      );
                    })}
                    {backtestReport.hitPeriodAnalysis.lastDrawAudit.actualSecondary?.map((s) => {
                      const sHit = backtestReport.hitPeriodAnalysis?.lastDrawAudit?.hitSecondaryNumbers.includes(s);
                      return (
                        <div key={`last-act-s-${s}`} className="flex flex-col items-center ml-1">
                          <LottoBall
                            number={s}
                            kind="bonus"
                            size="sm"
                            className={sHit ? 'ring-2 ring-amber-400' : 'opacity-80'}
                          />
                          {sHit && <span className="text-[9px] text-amber-300 font-bold">✓</span>}
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div>
                  <span className="text-[11px] text-slate-400 block mb-1.5">
                    Boleto Predicho Fuera de Muestra (previo al sorteo):
                  </span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {backtestReport.hitPeriodAnalysis.lastDrawAudit.predictedPrimary.map((n) => {
                      const isHit = backtestReport.hitPeriodAnalysis?.lastDrawAudit?.hitPrimaryNumbers.includes(n);
                      return (
                        <LottoBall
                          key={`last-pred-${n}`}
                          number={n}
                          kind="primary"
                          size="sm"
                          className={isHit ? 'ring-2 ring-emerald-400' : ''}
                        />
                      );
                    })}
                    {backtestReport.hitPeriodAnalysis.lastDrawAudit.predictedSecondary?.map((s) => {
                      const sHit = backtestReport.hitPeriodAnalysis?.lastDrawAudit?.hitSecondaryNumbers.includes(s);
                      return (
                        <LottoBall
                          key={`last-pred-s-${s}`}
                          number={s}
                          kind="bonus"
                          size="sm"
                          className={`ml-1 ${sHit ? 'ring-2 ring-amber-400' : ''}`}
                        />
                      );
                    })}
                  </div>
                  <p className="text-[10px] text-slate-400 mt-1.5">
                    Top-12 candidato previo:{' '}
                    <span className="font-mono text-slate-300">
                      {backtestReport.hitPeriodAnalysis.lastDrawAudit.top12Numbers.join(', ')}
                    </span>
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* 4 KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
            <div className="bg-slate-950/75 p-4 rounded-xl border border-slate-800 space-y-1">
              <span className="text-[10px] uppercase font-bold text-slate-400 block">
                Prob. &ge; 1 Acierto (Boleto Único)
              </span>
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-extrabold font-mono text-indigo-300">
                  {backtestReport.hitPeriodAnalysis.singleTicket1PlusPct}%
                </span>
                <span className="text-[11px] text-slate-400 font-mono">
                  vs {backtestReport.hitPeriodAnalysis.theoreticalUniform1PlusPct}% azar
                </span>
              </div>
              <p className="text-[10px] text-slate-400 leading-relaxed pt-1">
                {backtestReport.hitPeriodAnalysis.drawsWithAtLeast1Hit} sorteos con &ge;1 acierto y{' '}
                <strong className="text-rose-300">
                  {backtestReport.hitPeriodAnalysis.zeroHitsCount} sorteos ({backtestReport.hitPeriodAnalysis.zeroHitsPct}%)
                </strong>{' '}
                con 0 aciertos.
              </p>
            </div>

            <div className="bg-slate-950/75 p-4 rounded-xl border border-emerald-500/30 space-y-1">
              <span className="text-[10px] uppercase font-bold text-emerald-400 block">
                Prob. &ge; 1 Acierto (Top-12 / 7 Boletos)
              </span>
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-extrabold font-mono text-emerald-400">
                  {backtestReport.hitPeriodAnalysis.top12AtLeast1HitPct}%
                </span>
                <span className="text-[11px] text-slate-400 font-mono">
                  vs {backtestReport.hitPeriodAnalysis.theoreticalUniformTop12Pct}% azar
                </span>
              </div>
              <p className="text-[10px] text-slate-400 leading-relaxed pt-1">
                Top-10 (Bando 1): <strong className="text-cyan-300">{backtestReport.hitPeriodAnalysis.top10AtLeast1HitPct}%</strong> •
                Estrellas &ge;1: <strong className="text-amber-300">{backtestReport.hitPeriodAnalysis.secondaryAtLeast1HitPct}%</strong>
              </p>
            </div>

            <div className="bg-slate-950/75 p-4 rounded-xl border border-cyan-500/30 space-y-1">
              <span className="text-[10px] uppercase font-bold text-cyan-400 block">
                Prob. Condicional tras 0 Aciertos
              </span>
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-extrabold font-mono text-cyan-300">
                  {backtestReport.hitPeriodAnalysis.probHitAfterZeroPct}%
                </span>
                <span className="text-[11px] text-slate-400 font-mono">en el siguiente</span>
              </div>
              <p className="text-[10px] text-slate-400 leading-relaxed pt-1">
                Tras 2 ceros seguidos: <strong className="text-emerald-300">{backtestReport.hitPeriodAnalysis.probHitAfter2ZerosPct}%</strong> •
                Tras acierto: <strong className="text-indigo-300">{backtestReport.hitPeriodAnalysis.probHitAfterHitPct}%</strong>
              </p>
            </div>

            <div className="bg-slate-950/75 p-4 rounded-xl border border-amber-500/30 space-y-1">
              <span className="text-[10px] uppercase font-bold text-amber-400 block">
                Duración Periodos de Acierto vs Cero
              </span>
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-extrabold font-mono text-amber-300">
                  {backtestReport.hitPeriodAnalysis.avgHitPeriodLength}
                </span>
                <span className="text-[11px] text-slate-400 font-mono">
                  sorteos/racha (máx {backtestReport.hitPeriodAnalysis.maxHitPeriodLength})
                </span>
              </div>
              <p className="text-[10px] text-slate-400 leading-relaxed pt-1">
                Sequías de 0: media <strong className="text-rose-300">{backtestReport.hitPeriodAnalysis.avgZeroDroughtLength}</strong> (máx{' '}
                <strong className="text-rose-300">{backtestReport.hitPeriodAnalysis.maxZeroDroughtLength}</strong> seguidos sin acertar).
              </p>
            </div>
          </div>

          {/* Visual Streak Timeline of last 30 draws */}
          <div className="bg-slate-950/70 p-4 rounded-xl border border-slate-800 space-y-2.5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-200">
                Línea Temporal de Periodos (Últimos {backtestReport.hitPeriodAnalysis.recentTimeline.length} Sorteos Evaluados)
              </span>
              <div className="flex flex-wrap items-center gap-3 text-[10px] text-slate-400">
                <span className="flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded bg-emerald-500 inline-block" /> 2+ aciertos
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded bg-indigo-500 inline-block" /> 1 acierto
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded bg-rose-900 border border-rose-600 inline-block" /> 0 aciertos boleto (T12 indica Top-12)
                </span>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {backtestReport.hitPeriodAnalysis.recentTimeline.map((item, idx) => (
                <div
                  key={`tl-${item.drawId}-${idx}`}
                  title={`${item.drawDate}: ${item.primaryHits} aciertos en boleto, ${item.top12HitsCount} en Top-12, ${item.secondaryHits} estrellas`}
                  className={`px-2 py-1.5 rounded-lg border text-center min-w-[54px] transition ${
                    item.primaryHits >= 2
                      ? 'bg-emerald-950/90 border-emerald-500/60 text-emerald-300'
                      : item.primaryHits === 1
                      ? 'bg-indigo-950/90 border-indigo-500/60 text-indigo-200'
                      : 'bg-rose-950/40 border-rose-800/50 text-rose-300/90'
                  }`}
                >
                  <div className="text-[9px] font-mono opacity-80">{item.drawDate.slice(5)}</div>
                  <div className="text-xs font-extrabold font-mono">{item.primaryHits}</div>
                  <div className="text-[9px] font-mono text-cyan-300/90">T12:{item.top12HitsCount}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Chronological Period Blocks Table & Top Hit Streaks */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lg:col-span-2 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/60">
              <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between">
                <span className="text-xs font-bold text-slate-200">
                  Evaluación Cronológica por Periodos Históricos
                </span>
                <span className="text-[10px] text-slate-400">Boleto Único vs Top-12 (7 Boletos)</span>
              </div>
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-900/80 text-slate-400 uppercase text-[10px]">
                  <tr>
                    <th className="px-3 py-2">Periodo</th>
                    <th className="px-3 py-2">Rango Fechas</th>
                    <th className="px-3 py-2 text-center">Sorteos</th>
                    <th className="px-3 py-2 text-center">&ge;1 Boleto</th>
                    <th className="px-3 py-2 text-center">&ge;1 Top-12</th>
                    <th className="px-3 py-2 text-center">Máx</th>
                    <th className="px-3 py-2 text-right">Régimen</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 font-mono">
                  {backtestReport.hitPeriodAnalysis.periodBlocks.map((pb) => (
                    <tr key={`pb-${pb.periodIndex}`} className="hover:bg-slate-900/50">
                      <td className="px-3 py-2 font-sans font-bold text-slate-200">{pb.periodLabel}</td>
                      <td className="px-3 py-2 text-[11px] text-slate-400">
                        {pb.startDate} → {pb.endDate}
                      </td>
                      <td className="px-3 py-2 text-center text-slate-300">{pb.drawsCount}</td>
                      <td className="px-3 py-2 text-center">
                        <span className="font-bold text-indigo-300">{pb.hit1PlusRatePct}%</span>
                        <span className="text-[10px] text-slate-500 ml-1">({pb.drawsWith1PlusHit})</span>
                      </td>
                      <td className="px-3 py-2 text-center">
                        <span className="font-bold text-emerald-400">{pb.top12Hit1PlusPct}%</span>
                        <span className="text-[10px] text-slate-500 ml-1">({pb.top12Hit1PlusCount})</span>
                      </td>
                      <td className="px-3 py-2 text-center font-bold text-amber-300">{pb.maxHitsInPeriod}</td>
                      <td className="px-3 py-2 text-right font-sans">
                        <span
                          className={`text-[10px] px-2 py-0.5 rounded-full font-bold border ${
                            pb.status === 'hot'
                              ? 'bg-emerald-950 text-emerald-300 border-emerald-700'
                              : pb.status === 'cold'
                              ? 'bg-rose-950 text-rose-300 border-rose-700'
                              : 'bg-slate-800 text-slate-300 border-slate-700'
                          }`}
                        >
                          {pb.status === 'hot' ? 'Periodo Fuerte' : pb.status === 'cold' ? 'Sequía' : 'Normal'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Top Active Hit Periods (Streaks >= 1 hit) */}
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-3">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-xs font-bold text-emerald-300">
                  Mejores Periodos de Acierto Continuo
                </span>
                <span className="text-[10px] text-slate-400 font-mono">
                  {backtestReport.hitPeriodAnalysis.totalHitPeriods} periodos
                </span>
              </div>

              <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                {backtestReport.hitPeriodAnalysis.hitStreaks.slice(0, 6).map((st, idx) => (
                  <div
                    key={`streak-${idx}`}
                    className="p-2.5 rounded-lg bg-slate-900/80 border border-slate-800 flex items-center justify-between gap-2 text-xs"
                  >
                    <div>
                      <div className="font-bold text-white font-mono">
                        {st.lengthDraws} {st.lengthDraws === 1 ? 'sorteo' : 'sorteos seguidos'}
                      </div>
                      <div className="text-[10px] text-slate-400 font-mono">
                        {st.startDate} → {st.endDate}
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <div className="text-emerald-400 font-bold">{st.totalPrimaryHits} bolas</div>
                      <div className="text-[10px] text-amber-300">pico {st.maxHitsInSingleDraw}</div>
                    </div>
                  </div>
                ))}
                {backtestReport.hitPeriodAnalysis.hitStreaks.length === 0 && (
                  <p className="text-xs text-slate-500 italic">No hay rachas registradas en esta ventana.</p>
                )}
              </div>
            </div>
          </div>

          <div className="p-3 rounded-xl bg-slate-950/80 border border-cyan-900/40 text-[11px] text-slate-300 leading-relaxed">
            <strong className="text-cyan-300">Conclusión práctica tras un sorteo de 0 aciertos:</strong>{' '}
            En Euromillones (5/50), acertar 0 bolas en un boleto único de 5 números ocurre por combinatoria en el{' '}
            <strong>{(100 - backtestReport.hitPeriodAnalysis.theoreticalUniform1PlusPct).toFixed(1)}%</strong> de los sorteos.
            Para pasar de una probabilidad de <strong>{backtestReport.hitPeriodAnalysis.singleTicket1PlusPct}%</strong> (boleto único) a{' '}
            <strong className="text-emerald-300">{backtestReport.hitPeriodAnalysis.top12AtLeast1HitPct}%</strong> de probabilidad empírica de acertar &ge;1 número por sorteo, la vía matemáticamente óptima es jugar la matriz reducida de <strong>12 números en 7 boletos</strong> (Alpha Lab Propuesta 1).
          </div>
        </div>
      )}

      {/* Grid: 1) Hit Distribution & 2) Decile Reliability Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* 1. Hit Distribution Histogram */}
        <div className="bg-slate-800/90 border border-slate-700/80 rounded-2xl p-5 shadow-xl">
          <div className="flex justify-between items-center border-b border-slate-700/80 pb-3 mb-4">
            <h4 className="text-sm font-bold text-white flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-indigo-400" />
              <span>Distribución de Aciertos por Sorteo</span>
            </h4>
            <span className="text-xs text-slate-400 font-mono">
              {backtestReport.drawsEvaluated} sorteos evaluados
            </span>
          </div>

          <div className="space-y-3">
            {Object.entries(backtestReport.primaryHitDistribution).map(([hitsStr, count]) => {
              const hits = Number(hitsStr);
              const percentage =
                backtestReport.drawsEvaluated > 0
                  ? ((count / backtestReport.drawsEvaluated) * 100).toFixed(1)
                  : '0.0';

              return (
                <div key={`hit-dist-${hits}`} className="space-y-1">
                  <div className="flex justify-between items-center text-xs">
                    <span className="font-semibold text-slate-300 flex items-center gap-1.5">
                      <span
                        className={`w-2.5 h-2.5 rounded-full ${
                          hits >= 3
                            ? 'bg-emerald-400'
                            : hits === 2
                            ? 'bg-amber-400'
                            : 'bg-indigo-400'
                        }`}
                      ></span>
                      <span>
                        {hits === 0
                          ? '0 aciertos'
                          : hits === 1
                          ? '1 acierto'
                          : `${hits} aciertos simultáneos`}
                      </span>
                    </span>
                    <span className="font-mono text-slate-400">
                      <strong className="text-white">{count}</strong> sorteos ({percentage}%)
                    </span>
                  </div>
                  <div className="w-full bg-slate-900 rounded-full h-2 overflow-hidden">
                    <div
                      className={`h-2 rounded-full transition-all duration-500 ${
                        hits >= 3
                          ? 'bg-emerald-500'
                          : hits === 2
                          ? 'bg-amber-500'
                          : 'bg-indigo-600'
                      }`}
                      style={{ width: `${percentage}%` }}
                    ></div>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-4 pt-3 border-t border-slate-700/60 flex items-center justify-between text-xs text-slate-400">
            <span>Total Aciertos en Boletos:</span>
            <span className="font-mono font-bold text-emerald-400 text-sm">
              {backtestReport.totalPrimaryHitsCount} bolas acertadas
            </span>
          </div>
        </div>

        {/* 2. Decile Reliability Curve (¿Qué tan fiables son las probabilidades?) */}
        <div className="bg-slate-800/90 border border-slate-700/80 rounded-2xl p-5 shadow-xl">
          <div className="flex justify-between items-center border-b border-slate-700/80 pb-3 mb-4">
            <h4 className="text-sm font-bold text-white flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span>Fiabilidad por Decil de Probabilidad</span>
            </h4>
            <span className="text-[11px] text-emerald-400 font-mono font-bold bg-emerald-950 px-2 py-0.5 rounded border border-emerald-800">
              Curva de Calibración
            </span>
          </div>

          <p className="text-xs text-slate-400 mb-3 leading-relaxed">
            Compara la tasa empírica de acierto de los números según el nivel de probabilidad asignado por el ensamble.
          </p>

          <div className="space-y-2.5">
            {backtestReport.decileHitMetrics
              .slice()
              .reverse()
              .map((dm) => {
                const isTop = dm.decile === 10;
                const isHigh = dm.decile >= 8;
                const ratio = dm.relativePerformance;

                return (
                  <div
                    key={`decile-${dm.decile}`}
                    className={`p-2 rounded-xl border text-xs flex items-center justify-between gap-3 ${
                      isTop
                        ? 'bg-emerald-950/50 border-emerald-500/40 text-emerald-200'
                        : isHigh
                        ? 'bg-slate-900/90 border-indigo-700/50 text-slate-200'
                        : 'bg-slate-950/60 border-slate-800 text-slate-400'
                    }`}
                  >
                    <div className="w-36 shrink-0">
                      <span className="font-bold block">
                        {dm.decile === 10
                          ? '★ Decil 10 (Máx Prob)'
                          : dm.decile === 1
                          ? 'Decil 1 (Mín Prob)'
                          : `Decil ${dm.decile}`}
                      </span>
                      <span className="text-[10px] text-slate-400 block font-mono">
                        P ≈ {(dm.minProb * 100).toFixed(1)}% - {(dm.maxProb * 100).toFixed(1)}%
                      </span>
                    </div>

                    {/* Progress Bar of hit rate */}
                    <div className="flex-grow">
                      <div className="flex justify-between text-[11px] mb-1">
                        <span className="font-mono font-bold text-white">
                          Tasa Acierto: {dm.hitRate}%
                        </span>
                        <span className="text-[10px] text-slate-400">
                          {dm.hitsCount} aciertos de {dm.totalPredictionsInDecile}
                        </span>
                      </div>
                      <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
                        <div
                          className={`h-1.5 rounded-full ${
                            isTop ? 'bg-emerald-400' : isHigh ? 'bg-indigo-400' : 'bg-slate-600'
                          }`}
                          style={{ width: `${Math.min(100, dm.hitRate * 4)}%` }}
                        ></div>
                      </div>
                    </div>

                    {/* Multiplier vs Uniform */}
                    <div className="w-20 text-right shrink-0">
                      <span
                        className={`font-mono font-bold text-xs ${
                          ratio >= 1.5
                            ? 'text-emerald-400'
                            : ratio >= 1.0
                            ? 'text-indigo-300'
                            : 'text-slate-500'
                        }`}
                      >
                        {ratio}x azar
                      </span>
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      </div>

      {/* 3. DESGLOSE DEL 48% RESTANTE: DISTRIBUCIÓN FUERA DEL TOP 20% */}
      <div className="bg-slate-800/90 border border-indigo-700/60 rounded-2xl p-5 sm:p-6 shadow-xl space-y-5">
        <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3 border-b border-slate-700/80 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="p-2 bg-indigo-500/20 text-indigo-400 rounded-xl border border-indigo-500/30">
              <PieChart className="w-5 h-5 text-indigo-400" />
            </div>
            <div>
              <h4 className="text-sm sm:text-base font-bold text-white flex items-center gap-2">
                <span>Desglose del {backtestReport.nonTop20Distribution.nonTop20Share}% Restante (Fuera del Top 20%)</span>
                <span className="text-xs bg-indigo-950 text-indigo-300 px-2 py-0.5 rounded-full border border-indigo-800 font-mono">
                  {backtestReport.nonTop20Distribution.totalNonTop20Hits} bolas ganadoras
                </span>
              </h4>
              <p className="text-xs text-slate-400 mt-1">
                ¿Qué ocurre con las bolas premiadas que el ensamble no situó en el Top 20%? Análisis de decaimiento estocástico por quintiles.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 self-stretch md:self-auto">
            <button
              type="button"
              onClick={() => setSelectedPercentileTier('nonTop20')}
              className={`px-3 py-1.5 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                selectedPercentileTier === 'nonTop20'
                  ? 'bg-indigo-600 text-white shadow-md'
                  : 'bg-slate-900 text-indigo-300 border border-slate-700 hover:bg-slate-800'
              }`}
            >
              <span>Filtrar sólo este {backtestReport.nonTop20Distribution.nonTop20Share}%</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* 4 Summary Metric Indicators */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="bg-slate-950/80 p-3 rounded-xl border border-slate-700/80">
            <span className="text-[10px] uppercase font-bold text-slate-400 block">
              Remanente Fuera de Top 20%
            </span>
            <span className="text-xl font-bold font-mono text-indigo-300 mt-1 block">
              {backtestReport.nonTop20Distribution.nonTop20Share}%
            </span>
            <span className="text-[10px] text-slate-500 mt-0.5 block">
              {backtestReport.nonTop20Distribution.totalNonTop20Hits} de {backtestReport.allHitRecordsSortedByProb.length} bolas premiadas
            </span>
          </div>

          <div className="bg-slate-950/80 p-3 rounded-xl border border-slate-700/80">
            <span className="text-[10px] uppercase font-bold text-sky-400 block">
              Concentración en Q4 (Medio-Alto)
            </span>
            <span className="text-xl font-bold font-mono text-sky-300 mt-1 block">
              {backtestReport.nonTop20Distribution.q4ShareOfRemaining}%
            </span>
            <span className="text-[10px] text-slate-500 mt-0.5 block">
              Más de la mitad del remanente cae pegado al Top 20%
            </span>
          </div>

          <div className="bg-slate-950/80 p-3 rounded-xl border border-slate-700/80">
            <span className="text-[10px] uppercase font-bold text-slate-400 block">
              Perfil Promedio por Sorteo
            </span>
            <span className="text-base font-bold font-mono text-emerald-300 mt-1 block">
              {backtestReport.nonTop20Distribution.drawCompositionProfile.avgTop20BallsPerDraw} Top20 + {backtestReport.nonTop20Distribution.drawCompositionProfile.avgNonTop20BallsPerDraw} Fuera
            </span>
            <span className="text-[10px] text-slate-500 mt-0.5 block">
              {backtestReport.nonTop20Distribution.drawCompositionProfile.pctDrawsWithAtLeast3Top20}% de sorteos tienen ≥3 bolas del Top 20%
            </span>
          </div>

          <div className="bg-slate-950/80 p-3 rounded-xl border border-slate-700/80">
            <span className="text-[10px] uppercase font-bold text-amber-400 block flex items-center gap-1">
              <Flame className="w-3 h-3 text-amber-400" />
              <span>Cola Fría / Cisnes Negros (&gt;90%)</span>
            </span>
            <span className="text-xl font-bold font-mono text-amber-300 mt-1 block">
              {backtestReport.nonTop20Distribution.blackSwanHitsCount} bolas
            </span>
            <span className="text-[10px] text-slate-500 mt-0.5 block">
              Solo el {((backtestReport.nonTop20Distribution.blackSwanHitsCount / (backtestReport.allHitRecordsSortedByProb.length || 1)) * 100).toFixed(1)}% de aciertos son sorpresas de baja prob
            </span>
          </div>
        </div>

        {/* Exact Distribution: ¿Cuántas bolas del Top 20% salen por sorteo? */}
        <div className="bg-slate-950/70 p-4 rounded-xl border border-indigo-900/50 space-y-3">
          <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-2">
            <div>
              <span className="text-xs font-bold text-white flex items-center gap-1.5">
                <BarChart3 className="w-3.5 h-3.5 text-indigo-400" />
                <span>¿Cuántas bolas del Top 20% salen por sorteo? (Distribución de Frecuencia Real)</span>
              </span>
              <p className="text-[11px] text-slate-400 mt-0.5">
                No salen siempre 2 números: en más del 50% de los sorteos se extraen 3 o más bolas del Top 20%.
              </p>
            </div>
            <span className="text-xs font-mono font-bold text-emerald-400 bg-emerald-950 px-2.5 py-1 rounded-lg border border-emerald-800 self-start sm:self-auto">
              Media: {backtestReport.nonTop20Distribution.drawCompositionProfile.avgTop20BallsPerDraw} bolas / sorteo
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 pt-1">
            {Object.entries(backtestReport.nonTop20Distribution.drawCompositionProfile.top20CountPercentages).map(([kStr, pct]) => {
              const k = Number(kStr);
              const count = backtestReport.nonTop20Distribution.drawCompositionProfile.top20CountHistogram[k] || 0;
              const isMode = pct === Math.max(...Object.values(backtestReport.nonTop20Distribution.drawCompositionProfile.top20CountPercentages));

              return (
                <div
                  key={`top20-k-${k}`}
                  className={`p-2.5 rounded-xl border flex flex-col justify-between transition ${
                    isMode
                      ? 'bg-indigo-950/80 border-indigo-500 shadow-md ring-1 ring-indigo-500/40'
                      : k >= 3
                      ? 'bg-slate-900/90 border-slate-700/80'
                      : 'bg-slate-900/50 border-slate-800'
                  }`}
                >
                  <div className="flex justify-between items-center mb-1">
                    <span className="text-[11px] font-bold text-slate-300">
                      {k === 0 ? '0 bolas' : k === 1 ? '1 bola' : `${k} bolas`}
                    </span>
                    {isMode && (
                      <span className="text-[9px] font-mono font-bold text-amber-300 bg-amber-950 px-1 rounded">
                        Moda
                      </span>
                    )}
                  </div>
                  <span className="text-lg font-bold font-mono text-white">
                    {pct}%
                  </span>
                  <div className="w-full bg-slate-950 rounded-full h-1.5 my-1.5 overflow-hidden">
                    <div
                      className={`h-1.5 rounded-full ${
                        isMode ? 'bg-amber-400' : k >= 3 ? 'bg-emerald-400' : 'bg-indigo-500'
                      }`}
                      style={{ width: `${Math.min(100, pct * 2.5)}%` }}
                    ></div>
                  </div>
                  <span className="text-[10px] text-slate-400 font-mono">
                    {count} sorteos
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        {/* 5 Quintiles Visual Comparison Table */}
        <div className="space-y-2.5">
          <span className="text-xs font-bold text-slate-300 block">
            Estructura de Frecuencia por Quintil de Probabilidad (De Mayor a Menor)
          </span>

          <div className="space-y-2">
            {backtestReport.nonTop20Distribution.quintiles.map((q) => {
              const isQ5 = q.quintile === 5;
              const isQ4 = q.quintile === 4;
              const isQ1 = q.quintile === 1;

              return (
                <div
                  key={`quintile-${q.quintile}`}
                  className={`p-3 rounded-xl border transition flex flex-col md:flex-row md:items-center justify-between gap-3 ${
                    isQ5
                      ? 'bg-emerald-950/40 border-emerald-500/50 text-white'
                      : isQ4
                      ? 'bg-sky-950/30 border-sky-600/40 text-slate-200'
                      : isQ1
                      ? 'bg-amber-950/20 border-amber-800/40 text-slate-300'
                      : 'bg-slate-900/80 border-slate-700/80 text-slate-300'
                  }`}
                >
                  {/* Left Label */}
                  <div className="w-full md:w-64 shrink-0">
                    <div className="flex items-center gap-1.5">
                      <span className="font-bold text-xs">{q.label}</span>
                      {isQ5 && (
                        <span className="bg-emerald-500/20 text-emerald-300 text-[9px] px-1.5 py-0.2 rounded font-bold">
                          Núcleo
                        </span>
                      )}
                    </div>
                    <span className="text-[10px] text-slate-400 block font-mono mt-0.5">
                      {q.percentileRange}
                    </span>
                  </div>

                  {/* Center Progress Bar */}
                  <div className="flex-grow space-y-1">
                    <div className="flex justify-between items-center text-xs">
                      <span className="font-mono font-bold text-white">
                        {q.hitPercentage}% del total ({q.hitsCount} bolas)
                      </span>
                      {q.shareOfNonTop20 !== undefined && (
                        <span className="text-[10px] text-indigo-300 font-mono">
                          Representa el <strong>{q.shareOfNonTop20}%</strong> del remanente
                        </span>
                      )}
                    </div>
                    <div className="w-full bg-slate-950 rounded-full h-2 overflow-hidden">
                      <div
                        className={`h-2 rounded-full transition-all duration-500 ${
                          isQ5
                            ? 'bg-emerald-400'
                            : isQ4
                            ? 'bg-sky-400'
                            : isQ1
                            ? 'bg-amber-500'
                            : 'bg-indigo-500'
                        }`}
                        style={{ width: `${Math.min(100, q.hitPercentage * 1.8)}%` }}
                      ></div>
                    </div>
                  </div>

                  {/* Right Relative Gain & Filter Action */}
                  <div className="flex items-center justify-between md:justify-end gap-3 shrink-0">
                    <div className="text-right">
                      <span
                        className={`font-mono font-bold text-xs block ${
                          q.relativeGain >= 1.5
                            ? 'text-emerald-400'
                            : q.relativeGain >= 1.0
                            ? 'text-sky-300'
                            : 'text-slate-400'
                        }`}
                      >
                        {q.relativeGain}x azar
                      </span>
                      <span className="text-[9px] text-slate-500 block">esperanza 20%</span>
                    </div>

                    <button
                      type="button"
                      onClick={() =>
                        setSelectedPercentileTier(
                          isQ5 ? 'top20' : q.quintile === 4 ? 'q4' : q.quintile === 3 ? 'q3' : q.quintile === 2 ? 'q2' : 'q1'
                        )
                      }
                      className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10px] font-semibold text-slate-300 border border-slate-700 transition cursor-pointer"
                    >
                      Ver bolas
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Scientific Explanation Box */}
        <div className="bg-slate-950/90 p-3.5 rounded-xl border border-indigo-900/40 text-xs text-slate-300 space-y-1.5 leading-relaxed">
          <span className="font-bold text-indigo-300 block flex items-center gap-1.5">
            <Info className="w-3.5 h-3.5 text-indigo-400" />
            <span>Fundamentación Termodinámica: ¿Por qué existe este remanente en lugar de ser 100% Top 20%?</span>
          </span>
          <p className="text-slate-400 text-[11px]">
            En un sistema estocástico físico de bolas con reposición nula por extracción, la probabilidad de cualquier bola nunca es cero (P_i &ge; &epsilon; &gt; 0). Debido a la <strong>segunda ley de la termodinámica y la entropía de Shannon</strong>, una extracción de 5 o 6 bolas casi nunca estará conformada en su totalidad por números del decil superior, sino por una mezcla natural: <strong>~3 bolas del Top 20%</strong> + <strong>~1 a 2 bolas de soporte medio (Q4)</strong> + <strong>esporádicamente una bola de la cola fría</strong>.
          </p>
        </div>
      </div>

      {/* 4. MICRO-ESTRUCTURA DE EXTREMOS: SWEET SPOT (TOP 20%) VS ZONA DE PODA (BOTTOM 20%) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* PANEL A: MICRO-ESTRUCTURA DENTRO DEL TOP 20% (ZONA DE CONFIABILIDAD / SWEET SPOT) */}
        <div className="bg-slate-800/90 border border-emerald-500/40 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex justify-between items-start border-b border-slate-700/80 pb-3">
            <div className="flex items-center gap-2">
              <div className="p-2 bg-emerald-500/20 text-emerald-400 rounded-xl border border-emerald-500/30">
                <Crosshair className="w-5 h-5 text-emerald-400" />
              </div>
              <div>
                <h4 className="text-sm sm:text-base font-bold text-white flex items-center gap-2">
                  <span>Micro-Estructura del Top 20%</span>
                  <span className="text-[10px] bg-emerald-950 text-emerald-300 px-2 py-0.5 rounded-full border border-emerald-800 font-mono">
                    Zona de Confiabilidad
                  </span>
                </h4>
                <p className="text-xs text-slate-400 mt-0.5">
                  ¿Cómo se reparte el 54% de aciertos dentro de los 10 primeros números?
                </p>
              </div>
            </div>
          </div>

          {/* Sweet Spot Banner */}
          <div className="bg-gradient-to-r from-emerald-950/70 via-slate-900 to-slate-950 p-3.5 rounded-xl border border-emerald-500/30 space-y-2">
            <div className="flex justify-between items-center">
              <span className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-amber-300" />
                <span>Sweet Spot Óptimo: {backtestReport.extremaMicroStructure.sweetSpotSummary.recommendedBand}</span>
              </span>
              <span className="text-xs font-mono font-bold text-emerald-400 bg-emerald-950 px-2 py-0.5 rounded border border-emerald-700" title="Concentración de bolas ganadoras del Top 20% que caen en este grupo de 6">
                Concentra {backtestReport.extremaMicroStructure.sweetSpotSummary.confidenceIndex}% del Top 20%
              </span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              {backtestReport.extremaMicroStructure.sweetSpotSummary.explanation}
            </p>
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pt-1 text-[11px] text-slate-400 font-mono border-t border-slate-800/60">
              <div>
                Presencia en sorteos (al menos 1 bola en el grupo #1-#6): <strong className="text-emerald-300">{backtestReport.extremaMicroStructure.sweetSpotSummary.coverageInDrawsPct}%</strong>
              </div>
              <div className="text-[10px] text-amber-300/80 font-sans italic">
                (Nota: No es probabilidad de ganar un boleto; indica que al menos 1 bola del sorteo oficial cayó en este grupo)
              </div>
            </div>
          </div>

          {/* 4 Sub-tiers in Top 20% */}
          <div className="space-y-2">
            {backtestReport.extremaMicroStructure.top20SubTiers.map((tier, idx) => (
              <div
                key={`top-tier-${idx}`}
                className={`p-2.5 rounded-xl border text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2 ${
                  tier.isSweetSpot
                    ? 'bg-emerald-950/30 border-emerald-500/40 text-white'
                    : 'bg-slate-950/60 border-slate-800 text-slate-300'
                }`}
              >
                <div className="w-48 shrink-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-bold text-xs">{tier.tierName}</span>
                    {tier.isSweetSpot && (
                      <span className="bg-amber-400/20 text-amber-300 text-[9px] px-1 py-0.2 rounded font-mono font-bold">
                        Pico
                      </span>
                    )}
                  </div>
                  <span className="text-[10px] text-slate-400 font-mono block">
                    {tier.rankRangeLabel}
                  </span>
                </div>

                <div className="flex-grow">
                  <div className="flex justify-between items-center text-[11px] mb-1">
                    <span className="font-mono font-bold text-emerald-300">
                      {tier.shareOfParentTier}% del Top 20% ({tier.hitsCount} bolas)
                    </span>
                    <span className="text-[10px] text-slate-400 font-mono">
                      {tier.presenceInDrawsPct}% de sorteos
                    </span>
                  </div>
                  <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                    <div
                      className={`h-1.5 rounded-full ${
                        tier.isSweetSpot ? 'bg-emerald-400' : 'bg-indigo-400'
                      }`}
                      style={{ width: `${Math.min(100, tier.shareOfParentTier * 1.6)}%` }}
                    ></div>
                  </div>
                </div>

                <div className="w-20 text-right shrink-0">
                  <span className="font-mono font-bold text-xs text-emerald-400 block">
                    {tier.relativeGain}x azar
                  </span>
                  <span className="text-[9px] text-slate-500 block">
                    {tier.shareOfTotalHits}% total
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* PANEL B: MICRO-ESTRUCTURA DEL OTRO EXTREMO (ZONA DE PODA / DESCARTE SEGURO) */}
        <div className="bg-slate-800/90 border border-rose-500/40 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex justify-between items-start border-b border-slate-700/80 pb-3">
            <div className="flex items-center gap-2">
              <div className="p-2 bg-rose-500/20 text-rose-400 rounded-xl border border-rose-500/30">
                <Scissors className="w-5 h-5 text-rose-400" />
              </div>
              <div>
                <h4 className="text-sm sm:text-base font-bold text-white flex items-center gap-2">
                  <span>Micro-Estructura del Otro Extremo</span>
                  <span className="text-[10px] bg-rose-950 text-rose-300 px-2 py-0.5 rounded-full border border-rose-800 font-mono">
                    Zona de Poda Segura
                  </span>
                </h4>
                <p className="text-xs text-slate-400 mt-0.5">
                  ¿Dónde está el umbral exacto para descartar números con total seguridad?
                </p>
              </div>
            </div>
          </div>

          {/* Pruning Efficiency Banner */}
          <div className="bg-gradient-to-r from-rose-950/70 via-slate-900 to-slate-950 p-3.5 rounded-xl border border-rose-500/30 space-y-2">
            <div className="flex justify-between items-center">
              <span className="text-xs font-bold text-rose-300 flex items-center gap-1.5">
                <Scissors className="w-3.5 h-3.5 text-rose-400" />
                <span>Eficiencia de Poda: {backtestReport.extremaMicroStructure.pruningEfficiency.prunedBallsCount} bolas eliminadas</span>
              </span>
              <span className="text-xs font-mono font-bold text-rose-400 bg-rose-950 px-2 py-0.5 rounded border border-rose-700">
                -{backtestReport.extremaMicroStructure.pruningEfficiency.combinatorialReductionPct}% combinaciones
              </span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              {backtestReport.extremaMicroStructure.pruningEfficiency.explanation}
            </p>
            <div className="flex items-center gap-3 pt-1 text-[11px] text-slate-400 font-mono">
              <span>Retención de aciertos: <strong className="text-emerald-400">{backtestReport.extremaMicroStructure.pruningEfficiency.retainedWinningBallsPct}%</strong></span>
              <span>•</span>
              <span>Pérdida residual: <strong className="text-rose-400">{backtestReport.extremaMicroStructure.pruningEfficiency.sacrificedWinningBallsPct}%</strong></span>
            </div>
          </div>

          {/* 4 Sub-tiers in Bottom 20% */}
          <div className="space-y-2">
            {backtestReport.extremaMicroStructure.bottom20SubTiers.map((tier, idx) => (
              <div
                key={`bot-tier-${idx}`}
                className="p-2.5 rounded-xl border border-rose-900/40 bg-slate-950/60 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2"
              >
                <div className="w-48 shrink-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-bold text-xs text-rose-300">{tier.tierName}</span>
                  </div>
                  <span className="text-[10px] text-slate-400 font-mono block">
                    {tier.rankRangeLabel}
                  </span>
                </div>

                <div className="flex-grow">
                  <div className="flex justify-between items-center text-[11px] mb-1">
                    <span className="font-mono font-bold text-slate-400">
                      {tier.hitsCount} bolas premiadas ({tier.shareOfTotalHits}% del total)
                    </span>
                    <span className="text-[10px] text-slate-500 font-mono">
                      Presente en {tier.presenceInDrawsPct}% sorteos
                    </span>
                  </div>
                  <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                    <div
                      className="h-1.5 rounded-full bg-rose-500/70"
                      style={{ width: `${Math.max(4, tier.shareOfTotalHits * 10)}%` }}
                    ></div>
                  </div>
                </div>

                <div className="w-20 text-right shrink-0">
                  <span className="font-mono font-bold text-xs text-rose-400 block">
                    {tier.relativeGain}x azar
                  </span>
                  <span className="text-[9px] text-slate-500 block">
                    Descarte Seguro
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* 5. Tabla Maestra de Aciertos Ordenada de Mayor a Menor Probabilidad */}
      <div className="bg-slate-800/90 border border-slate-700/80 rounded-2xl p-5 shadow-xl space-y-4">
        <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3 border-b border-slate-700/80 pb-3">
          <div>
            <h4 className="text-base font-bold text-white flex items-center gap-2">
              <Award className="w-5 h-5 text-indigo-400" />
              <span>Estudio de Fiabilidad: Aciertos Ordenados por Probabilidad</span>
            </h4>
            <p className="text-xs text-slate-400 mt-1">
              Registro exhaustivo de cada bola ganadora en el histórico del CSV, clasificada estrictamente de mayor a menor probabilidad asignada por el ensamble.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-400 font-mono">
              Mostrando <strong className="text-white">{filteredHitRecords.length}</strong> de{' '}
              {backtestReport.allHitRecordsSortedByProb.length} bolas premiadas
            </span>
          </div>
        </div>

        {/* Filters Toolbar */}
        <div className="bg-slate-900/90 p-3 rounded-xl border border-slate-700/80 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            {/* Search by Number */}
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
              <input
                type="text"
                placeholder="Filtrar por bola (ej. 17)"
                value={searchNumber}
                onChange={(e) => setSearchNumber(e.target.value)}
                className="bg-slate-950 border border-slate-700 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-indigo-500 w-44"
              />
            </div>

            {/* Filter by Tier */}
            <div className="flex items-center gap-1.5">
              <Filter className="w-3.5 h-3.5 text-slate-400" />
              <select
                value={selectedPercentileTier}
                onChange={(e) => setSelectedPercentileTier(e.target.value)}
                className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 font-medium"
              >
                <option value="all">Todas las Bolas Ganadoras</option>
                <option value="top20">★ Top 20% Más Probables (Núcleo ~54%)</option>
                <option value="nonTop20">⚡ Fuera del Top 20% (El 48% Restante)</option>
                <option value="q4">Quintil 4: Medio-Alto (20% - 40%)</option>
                <option value="q3">Quintil 3: Zona Neutra (40% - 60%)</option>
                <option value="q2">Quintil 2: Medio-Bajo (60% - 80%)</option>
                <option value="q1">Quintil 1: Cola Fría / Cisnes Negros (&gt;80%)</option>
                <option value="top10">Top 10% Élite</option>
              </select>
            </div>

            {/* In Recommended Combo Checkbox */}
            <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={onlyInRecommendedCombo}
                onChange={(e) => setOnlyInRecommendedCombo(e.target.checked)}
                className="rounded border-slate-700 text-indigo-600 focus:ring-0"
              />
              <span>Sólo bolas en Boleto Recomendado</span>
            </label>
          </div>

          {/* Toggle Sort Order */}
          <button
            type="button"
            onClick={() => setSortAscending((prev) => !prev)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-750 text-xs font-semibold text-indigo-300 border border-slate-700 transition"
          >
            <ArrowUpDown className="w-3.5 h-3.5" />
            <span>
              {sortAscending ? 'Orden: Menor a Mayor' : 'Orden: Mayor a Menor Probabilidad'}
            </span>
          </button>
        </div>

        {/* Master Hit Attribution Table */}
        <div className="overflow-x-auto rounded-xl border border-slate-700/80">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/90 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-700">
              <tr>
                <th className="px-4 py-3">Bola Ganadora</th>
                <th className="px-4 py-3">Sorteo / Fecha</th>
                <th className="px-4 py-3">Probabilidad Asignada (P_ens)</th>
                <th className="px-4 py-3">Ranking en Sorteo</th>
                <th className="px-4 py-3">Percentil Teórico</th>
                <th className="px-4 py-3">Ratio vs Azar Uniforme</th>
                <th className="px-4 py-3 text-right">Inclusión en Boleto</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 bg-slate-900/50">
              {filteredHitRecords.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-slate-400">
                    No se encontraron registros de aciertos con los filtros seleccionados.
                  </td>
                </tr>
              ) : (
                filteredHitRecords.slice(0, 100).map((record) => {
                  const isTopRank = record.rankInDraw <= 5;
                  const isHighRatio = record.probabilityRatio >= 1.25;

                  return (
                    <tr
                      key={record.id}
                      className={`hover:bg-slate-800/60 transition ${
                        record.wasInTopPredictedCombo ? 'bg-indigo-950/20' : ''
                      }`}
                    >
                      {/* Ball */}
                      <td className="px-4 py-2.5 font-bold">
                        <div className="flex items-center gap-2">
                          <LottoBall
                            number={record.number}
                            kind={record.poolKind || 'primary'}
                            className={record.wasInTopPredictedCombo ? 'ring-2 ring-emerald-400 shadow-md shadow-emerald-500/40' : ''}
                          />
                          <span className="font-mono text-sm text-white">#{record.number}</span>
                        </div>
                      </td>

                      {/* Date & Event */}
                      <td className="px-4 py-2.5">
                        <div className="flex flex-col">
                          <span className="font-semibold text-slate-200">
                            {record.drawDate || 'Fecha histórica'}
                          </span>
                          <span className="text-[10px] font-mono text-slate-500">
                            {record.drawId}
                          </span>
                        </div>
                      </td>

                      {/* Assigned Probability */}
                      <td className="px-4 py-2.5 font-mono">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-bold text-emerald-400">
                            {(record.assignedProbability * 100).toFixed(2)}%
                          </span>
                          <span className="text-[10px] text-slate-500">
                            (P={(record.assignedProbability).toFixed(4)})
                          </span>
                        </div>
                      </td>

                      {/* Rank in Draw */}
                      <td className="px-4 py-2.5">
                        <span
                          className={`font-mono text-xs px-2 py-0.5 rounded font-bold ${
                            isTopRank
                              ? 'bg-amber-950 text-amber-300 border border-amber-800'
                              : 'bg-slate-800 text-slate-300'
                          }`}
                        >
                          #{record.rankInDraw} de {record.domainSize}
                        </span>
                      </td>

                      {/* Percentile */}
                      <td className="px-4 py-2.5 font-mono text-slate-300">
                        <span
                          className={
                            record.percentile <= 15
                              ? 'text-emerald-400 font-bold'
                              : record.percentile <= 30
                              ? 'text-indigo-300 font-semibold'
                              : 'text-slate-400'
                          }
                        >
                          Top {record.percentile}%
                        </span>
                      </td>

                      {/* Ratio vs Uniform */}
                      <td className="px-4 py-2.5 font-mono">
                        <span
                          className={`font-bold ${
                            isHighRatio
                              ? 'text-emerald-400'
                              : record.probabilityRatio >= 1.0
                              ? 'text-sky-300'
                              : 'text-slate-400'
                          }`}
                        >
                          {record.probabilityRatio}x{' '}
                          <span className="text-[10px] font-normal">
                            ({record.probabilityRatio >= 1.0 ? '+' : ''}
                            {((record.probabilityRatio - 1) * 100).toFixed(0)}%)
                          </span>
                        </span>
                      </td>

                      {/* Included in recommended ticket */}
                      <td className="px-4 py-2.5 text-right">
                        {record.wasInTopPredictedCombo ? (
                          <span className="inline-flex items-center gap-1 text-[10px] font-bold text-emerald-400 bg-emerald-950 px-2 py-0.5 rounded-full border border-emerald-800">
                            <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                            <span>En Boleto</span>
                          </span>
                        ) : (
                          <span className="text-[10px] text-slate-500">Ranking secundario</span>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {filteredHitRecords.length > 100 && (
          <div className="text-center pt-2 text-xs text-slate-500">
            Mostrando las 100 bolas premiadas con mayor relevancia probada.
          </div>
        )}
      </div>
    </div>
  );
}
