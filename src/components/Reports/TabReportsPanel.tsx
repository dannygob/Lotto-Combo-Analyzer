import React, { useEffect, useState } from 'react';
import type {
  CalibrationMethod,
  Draw,
  EnsembleStrategy,
  FullPipelineExecutionResult,
  Lottery,
  PredictionResult,
  Ruleset,
} from '../../types/lottery';
import {
  TAB_REPORT_META,
  TabReportData,
  TabReportId,
  buildAlphaLabTabReport,
  buildBacktestTabReport,
  buildChartsTabReport,
  buildDashboardTabReport,
  buildHistoryTabReport,
  buildMasterReportBundle,
  buildNeuralNetTabReport,
} from '../../services/tabReportService';
import { downloadMasterPdf, downloadSingleTabPdf } from '../../services/pdfReportGenerator';
import { LottoBall } from '../LottoBall';
import {
  ChevronDown,
  ChevronUp,
  Download,
  FileDown,
  FileText,
  FolderDown,
  RefreshCw,
} from 'lucide-react';

const TAB_ORDER: TabReportId[] = ['dashboard', 'alpha_lab', 'neural_net', 'backtest', 'charts', 'history'];

interface TabReportsPanelProps {
  lottery: Lottery | undefined;
  draws: Draw[];
  ruleset: Ruleset;
  dashboardPrediction: PredictionResult | null;
  dashboardPipeline: FullPipelineExecutionResult | null;
  calibrationMethod: CalibrationMethod;
  ensembleStrategy: EnsembleStrategy;
  onNavigateTab: (tab: string) => void;
}

export const TabReportsPanel: React.FC<TabReportsPanelProps> = ({
  lottery,
  draws,
  ruleset,
  dashboardPrediction,
  dashboardPipeline,
  calibrationMethod,
  ensembleStrategy,
  onNavigateTab,
}) => {
  const [expanded, setExpanded] = useState<boolean>(true);
  const [activePreviewTab, setActivePreviewTab] = useState<TabReportId>('dashboard');
  const [reportsCache, setReportsCache] = useState<Partial<Record<TabReportId, TabReportData>>>({});
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Reset cache when lottery or draws count changes
  useEffect(() => {
    setReportsCache({});
  }, [lottery?.lottery_id, draws.length, ruleset.version]);

  // Sync dashboard report immediately once DashboardTab finishes computing prediction & pipeline
  useEffect(() => {
    if (!lottery || draws.length === 0 || !dashboardPrediction || !dashboardPipeline) return;
    const dash = buildDashboardTabReport({
      lottery,
      draws,
      ruleset,
      prediction: dashboardPrediction,
      pipelineResult: dashboardPipeline,
      calibrationMethod,
      ensembleStrategy,
    });
    setReportsCache((prev) => ({ ...prev, dashboard: dash }));
  }, [lottery?.lottery_id, draws.length, ruleset.version, dashboardPrediction, dashboardPipeline, calibrationMethod, ensembleStrategy]);

  // Lazy-build tabs strictly when selected or requested
  const ensureTabReport = async (tabId: TabReportId): Promise<TabReportData | null> => {
    if (!lottery || draws.length === 0) return null;

    if (reportsCache[tabId]) return reportsCache[tabId] || null;

    if (tabId === 'dashboard') {
      const rep = buildDashboardTabReport({
        lottery,
        draws,
        ruleset,
        prediction: dashboardPrediction,
        pipelineResult: dashboardPipeline,
        calibrationMethod,
        ensembleStrategy,
      });
      setReportsCache((p) => ({ ...p, dashboard: rep }));
      return rep;
    }
    if (tabId === 'alpha_lab') {
      const rep = buildAlphaLabTabReport({ lottery, draws, ruleset });
      setReportsCache((p) => ({ ...p, alpha_lab: rep }));
      return rep;
    }
    if (tabId === 'charts') {
      const rep = buildChartsTabReport({ lottery, draws, ruleset });
      setReportsCache((p) => ({ ...p, charts: rep }));
      return rep;
    }
    if (tabId === 'history') {
      const rep = buildHistoryTabReport({ lottery, draws, ruleset });
      setReportsCache((p) => ({ ...p, history: rep }));
      return rep;
    }
    if (tabId === 'backtest') {
      const rep = buildBacktestTabReport({ lottery, draws, ruleset });
      setReportsCache((p) => ({ ...p, backtest: rep }));
      return rep;
    }
    if (tabId === 'neural_net') {
      const rep = await buildNeuralNetTabReport({ lottery, draws, ruleset });
      setReportsCache((p) => ({ ...p, neural_net: rep }));
      return rep;
    }
    return null;
  };

  useEffect(() => {
    if (!expanded || !lottery || draws.length === 0) return;
    if (activePreviewTab === 'dashboard' && (!dashboardPrediction || !dashboardPipeline)) return;
    if (!reportsCache[activePreviewTab]) {
      let active = true;
      setIsGenerating(true);
      setStatusMessage(`Calculando reporte de ${TAB_REPORT_META[activePreviewTab].shortTitle}...`);
      const timer = setTimeout(() => {
        ensureTabReport(activePreviewTab)
          .catch(() => {
            // ignore
          })
          .finally(() => {
            if (active) {
              setIsGenerating(false);
              setStatusMessage(null);
            }
          });
      }, 0);
      return () => {
        active = false;
        clearTimeout(timer);
      };
    }
  }, [activePreviewTab, expanded, lottery?.lottery_id, draws.length, dashboardPrediction, dashboardPipeline, reportsCache]);

  const handleDownloadSingleTab = async (tabId: TabReportId) => {
    if (!lottery || draws.length === 0 || isGenerating) return;
    setIsGenerating(true);
    setStatusMessage(`Generando PDF de ${TAB_REPORT_META[tabId].shortTitle}...`);
    try {
      const report = await ensureTabReport(tabId);
      if (report) {
        downloadSingleTabPdf(report);
        setStatusMessage(`PDF descargado: ${TAB_REPORT_META[tabId].shortTitle} (Top 5 opciones).`);
      }
    } finally {
      setIsGenerating(false);
    }
  };

  const handleDownloadMasterPdf = async () => {
    if (!lottery || draws.length === 0 || isGenerating) return;
    setIsGenerating(true);
    try {
      const bundle = await buildMasterReportBundle({
        lottery,
        draws,
        ruleset,
        cachedTabs: reportsCache,
        dashboardPrediction,
        dashboardPipeline,
        calibrationMethod,
        ensembleStrategy,
        onProgress: (msg) => setStatusMessage(msg),
      });
      const updatedMap: Partial<Record<TabReportId, TabReportData>> = {};
      bundle.tabs.forEach((t) => {
        updatedMap[t.tabId] = t;
      });
      setReportsCache((p) => ({ ...p, ...updatedMap }));
      downloadMasterPdf(bundle);
      setStatusMessage(
        `Reporte PDF Completo descargado (${bundle.tabs.length + 1} páginas: Resumen Maestro + 5 opciones por pestaña).`
      );
    } finally {
      setIsGenerating(false);
    }
  };

  const handleDownloadAllSeparatePdfs = async () => {
    if (!lottery || draws.length === 0 || isGenerating) return;
    setIsGenerating(true);
    try {
      const bundle = await buildMasterReportBundle({
        lottery,
        draws,
        ruleset,
        cachedTabs: reportsCache,
        dashboardPrediction,
        dashboardPipeline,
        calibrationMethod,
        ensembleStrategy,
        onProgress: (msg) => setStatusMessage(msg),
      });
      const updatedMap: Partial<Record<TabReportId, TabReportData>> = {};
      bundle.tabs.forEach((t) => {
        updatedMap[t.tabId] = t;
      });
      setReportsCache((p) => ({ ...p, ...updatedMap }));
      for (const tabReport of bundle.tabs) {
        downloadSingleTabPdf(tabReport);
      }
      setStatusMessage(`Descargados ${bundle.tabs.length} PDFs individuales (uno por cada pestaña).`);
    } finally {
      setIsGenerating(false);
    }
  };

  if (!lottery || draws.length === 0) return null;

  const activeReport = reportsCache[activePreviewTab] || null;

  return (
    <section className="bg-slate-800 border border-slate-700 rounded-2xl shadow-xl overflow-hidden">
      {/* Header Bar */}
      <div className="p-4 sm:p-5 border-b border-slate-700/80 flex flex-col xl:flex-row justify-between items-start xl:items-center gap-4 bg-slate-800/70">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-indigo-600 text-white shrink-0">
            <FileText className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-base font-bold text-white">
              Centro de Reportes PDF por Pestaña (Mejor Resultado y Top 5 Opciones)
            </h3>
            <p className="text-xs text-slate-400">
              {lottery.name} · {draws.length.toLocaleString('es-ES')} sorteos · Exporta el reporte maestro o un PDF individual por pestaña
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 w-full xl:w-auto justify-end">
          <button
            type="button"
            disabled={isGenerating}
            onClick={handleDownloadMasterPdf}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold transition cursor-pointer whitespace-nowrap shrink-0"
          >
            {isGenerating ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
            <span>PDF Completo (Todas las Pestañas)</span>
          </button>

          <button
            type="button"
            disabled={isGenerating}
            onClick={handleDownloadAllSeparatePdfs}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-medium border border-slate-600 transition cursor-pointer whitespace-nowrap shrink-0"
            title="Descarga un archivo PDF independiente por cada pestaña"
          >
            <FolderDown className="w-3.5 h-3.5 text-amber-400" />
            <span>6 PDFs Separados</span>
          </button>

          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-slate-900/80 hover:bg-slate-700 text-slate-300 text-xs border border-slate-700 transition cursor-pointer whitespace-nowrap shrink-0"
          >
            <span>{expanded ? 'Ocultar vista' : 'Ver Top 5 por pestaña'}</span>
            {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {statusMessage && (
        <div className="px-5 py-2.5 bg-slate-900/90 border-b border-slate-700/80 text-xs text-indigo-300 flex items-center gap-2">
          {isGenerating && <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0" />}
          <span>{statusMessage}</span>
        </div>
      )}

      {expanded && (
        <div className="p-4 sm:p-6 space-y-5">
          {/* Segmented Tab Switcher */}
          <div className="flex flex-wrap items-center gap-1.5 p-1.5 bg-slate-900/90 rounded-xl border border-slate-700/80">
            {TAB_ORDER.map((tabId, idx) => {
              const isSelected = activePreviewTab === tabId;
              const meta = TAB_REPORT_META[tabId];
              return (
                <button
                  key={tabId}
                  type="button"
                  onClick={() => setActivePreviewTab(tabId)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer whitespace-nowrap shrink-0 ${
                    isSelected
                      ? 'bg-indigo-600 text-white font-semibold'
                      : 'text-slate-400 hover:text-white hover:bg-slate-800'
                  }`}
                >
                  {idx + 1}. {meta.shortTitle}
                </button>
              );
            })}
          </div>

          {/* Active Tab Report Preview */}
          {activeReport ? (
            <div className="space-y-4">
              {/* Highlight #1 + Tab Download CTA */}
              <div className="p-4 sm:p-5 rounded-xl bg-slate-900/80 border border-slate-700 flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4">
                <div className="space-y-2.5 flex-1">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    <span className="font-semibold text-indigo-300">{activeReport.tabTitle}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono tabular-nums">{activeReport.rulesetLabel}</span>
                  </div>

                  <div className="text-sm font-bold text-white">{activeReport.bestHeadline}</div>

                  {activeReport.bestOption && (
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      {activeReport.bestOption.primaryNumbers.map((n) => (
                        <LottoBall key={n} number={n} kind="primary" size="md" />
                      ))}
                      {activeReport.bestOption.bonusNumbers && activeReport.bestOption.bonusNumbers.length > 0 && (
                        <>
                          <span className="text-xs font-bold text-amber-400 mx-0.5">+</span>
                          {activeReport.bestOption.bonusNumbers.map((b) => (
                            <LottoBall key={`b-${b}`} number={b} kind="bonus" size="md" />
                          ))}
                        </>
                      )}
                      {activeReport.bestOption.complementaryNumber !== undefined && (
                        <LottoBall number={`C${activeReport.bestOption.complementaryNumber}`} kind="supplementary" size="sm" />
                      )}
                      {activeReport.bestOption.reintegro !== undefined && (
                        <LottoBall number={`R${activeReport.bestOption.reintegro}`} kind="reintegro" size="sm" />
                      )}
                    </div>
                  )}

                  <p className="text-xs text-slate-400 leading-relaxed">{activeReport.bestSummary}</p>
                </div>

                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => handleDownloadSingleTab(activeReport.tabId)}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-semibold transition cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <FileDown className="w-4 h-4" />
                    <span>Descargar PDF Pestaña</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateTab(activeReport.tabId)}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs border border-slate-600 transition cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <span>Abrir Pestaña</span>
                  </button>
                </div>
              </div>

              {/* Metrics Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                {activeReport.metrics.slice(0, 6).map((m) => (
                  <div
                    key={m.label}
                    className="p-3 rounded-xl bg-slate-900/60 border border-slate-700/70 space-y-1"
                  >
                    <div className="text-[11px] text-slate-400 truncate">{m.label}</div>
                    <div className="text-sm font-bold text-white font-mono tabular-nums truncate">
                      {m.value}
                    </div>
                    {m.hint && (
                      <div className="text-[11px] text-slate-500 font-mono tabular-nums truncate">
                        {m.hint}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              {/* Top 5 Options Table */}
              <div className="overflow-x-auto rounded-xl border border-slate-700/80">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="bg-slate-900 text-slate-400 border-b border-slate-700/80">
                      <th className="py-2.5 px-3 font-semibold">#</th>
                      <th className="py-2.5 px-3 font-semibold">Opción / Estrategia</th>
                      <th className="py-2.5 px-3 font-semibold">Combinación Recomendada</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Suma / Paridad</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Métrica</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Prob. / Conf.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 bg-slate-900/40">
                    {activeReport.options.slice(0, 5).map((opt) => (
                      <tr key={opt.rank} className="hover:bg-slate-800/60 transition-colors">
                        <td className="py-2.5 px-3 font-mono font-bold text-indigo-300 tabular-nums">
                          #{opt.rank}
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="font-semibold text-slate-100">{opt.label}</div>
                          {opt.detailNote && (
                            <div className="text-[11px] text-slate-400 mt-0.5">{opt.detailNote}</div>
                          )}
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {opt.primaryNumbers.map((n) => (
                              <LottoBall key={n} number={n} kind="primary" size="sm" />
                            ))}
                            {opt.bonusNumbers && opt.bonusNumbers.length > 0 && (
                              <>
                                <span className="text-[11px] font-bold text-amber-400">+</span>
                                {opt.bonusNumbers.map((b) => (
                                  <LottoBall key={`opt-b-${b}`} number={b} kind="bonus" size="sm" />
                                ))}
                              </>
                            )}
                            {opt.complementaryNumber !== undefined && (
                              <LottoBall number={`C${opt.complementaryNumber}`} kind="supplementary" size="sm" />
                            )}
                            {opt.reintegro !== undefined && (
                              <LottoBall number={`R${opt.reintegro}`} kind="reintegro" size="sm" />
                            )}
                          </div>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-200 whitespace-nowrap">
                          <div>S={opt.sum}</div>
                          <div className="text-[11px] text-slate-400">{opt.parity}</div>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums whitespace-nowrap">
                          <div className="text-[10px] text-slate-400">{opt.scoreLabel}</div>
                          <div className="font-bold text-emerald-300">{opt.scoreValue}</div>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums whitespace-nowrap">
                          <div className="text-[10px] text-slate-400">{opt.probabilityLabel}</div>
                          <div className="font-semibold text-indigo-300">{opt.probabilityValue}</div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="p-8 text-center text-xs text-slate-400 flex items-center justify-center gap-2">
              <RefreshCw className="w-4 h-4 animate-spin text-indigo-400" />
              <span>Calculando las 5 mejores opciones de la pestaña...</span>
            </div>
          )}
        </div>
      )}
    </section>
  );
};

interface TabPdfButtonProps {
  label?: string;
  onGenerate: () => void | Promise<void>;
  disabled?: boolean;
}

export const TabPdfButton: React.FC<TabPdfButtonProps> = ({
  label = 'PDF Top 5',
  onGenerate,
  disabled = false,
}) => {
  const [busy, setBusy] = useState(false);

  const handleClick = async () => {
    if (busy || disabled) return;
    setBusy(true);
    try {
      await onGenerate();
    } finally {
      setBusy(false);
    }
  };

  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={busy || disabled}
      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-semibold transition cursor-pointer whitespace-nowrap shrink-0"
      title="Descargar reporte PDF con el mejor resultado y las 5 mejores opciones de esta pestaña"
    >
      {busy ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <FileDown className="w-3.5 h-3.5" />}
      <span>{busy ? 'Generando...' : label}</span>
    </button>
  );
};
