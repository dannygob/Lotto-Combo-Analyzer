import React, { useState } from 'react';
import {
  FullPipelineExecutionResult,
  PipelinePoolExecution,
  CalibrationMethod,
  EnsembleStrategy,
} from '../../types/lottery';
import { SupportedLocale, translations } from '../../i18n/translations';
import { LottoBall } from '../LottoBall';
import {
  ArrowRight,
  BrainCircuit,
  Sliders,
  CheckCircle,
  AlertTriangle,
  Layers,
  Sparkles,
  Scale,
  ShieldCheck,
  FileText,
  Download,
  Star,
  Activity,
  Cpu,
  RefreshCw,
  Info,
  Zap,
  TrendingUp,
} from 'lucide-react';

interface StochasticPipelineViewProps {
  currentLocale: SupportedLocale;
  pipelineResult: FullPipelineExecutionResult;
  calibrationMethod: CalibrationMethod;
  onChangeCalibrationMethod: (method: CalibrationMethod) => void;
  ensembleStrategy: EnsembleStrategy;
  onChangeEnsembleStrategy: (strategy: EnsembleStrategy) => void;
  onRerunPipeline: () => void;
}

export const StochasticPipelineView: React.FC<StochasticPipelineViewProps> = ({
  currentLocale,
  pipelineResult,
  calibrationMethod,
  onChangeCalibrationMethod,
  ensembleStrategy,
  onChangeEnsembleStrategy,
  onRerunPipeline,
}) => {
  const t = translations[currentLocale];
  const [activeStep, setActiveStep] = useState<number>(2); // Default to Step 2 (7 Models)
  const [selectedPoolTab, setSelectedPoolTab] = useState<'primary' | 'secondary' | 'complementary' | 'reintegro'>('primary');
  const [selectedModelId, setSelectedModelId] = useState<string>('transformer');

  const hasSecondary = Boolean(pipelineResult.secondaryExecution);
  const hasComp = Boolean(pipelineResult.complementaryExecution);
  const hasReintegro = Boolean(pipelineResult.reintegroExecution);

  let currentPoolExec: PipelinePoolExecution = pipelineResult.primaryExecution;
  if (selectedPoolTab === 'secondary' && pipelineResult.secondaryExecution) {
    currentPoolExec = pipelineResult.secondaryExecution;
  } else if (selectedPoolTab === 'complementary' && pipelineResult.complementaryExecution) {
    currentPoolExec = pipelineResult.complementaryExecution;
  } else if (selectedPoolTab === 'reintegro' && pipelineResult.reintegroExecution) {
    currentPoolExec = pipelineResult.reintegroExecution;
  }

  const selectedModel =
    currentPoolExec.step2Models.find((m) => m.id === selectedModelId) || currentPoolExec.step2Models[0];

  const handleExportJson = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(pipelineResult, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', dataStr);
    downloadAnchor.setAttribute('download', `lotto_pipeline_report_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const handleExportTxt = () => {
    const textReport = `========================================================
LOTTO-COMBO-ANALYZER RESEARCH FRAMEWORK
PIPELINE DE PREDICCIÓN ESTOCÁSTICA (6 PASOS)
========================================================
Fecha de ejecución: ${pipelineResult.timestamp}
ID de Lotería: ${pipelineResult.lotteryId}
Método de Calibración: ${calibrationMethod.toUpperCase()}

1. COMBINACIÓN ÓPTIMA RECOMENDADA
--------------------------------------------------------
Bolas Principales: ${pipelineResult.combinedRecommendedCombo.primary.join(', ')}
${pipelineResult.combinedRecommendedCombo.bonus ? `Bolas Bonus / Estrellas: ${pipelineResult.combinedRecommendedCombo.bonus.join(', ')}` : 'Segundo pool no configurado'}
Probabilidad Conjunta: ${pipelineResult.combinedRecommendedCombo.jointProbability}
Confianza del Ensamble: ${pipelineResult.combinedRecommendedCombo.jointConfidence}%

2. RESUMEN POOL PRINCIPAL
--------------------------------------------------------
Deriva Estocástica: ${currentPoolExec.step1Features.driftDetected ? 'DETECTADA' : 'NO DETECTADA'} (JS = ${currentPoolExec.step1Features.driftScore})
Régimen: ${currentPoolExec.step1Features.entropyRegime}
Muestras Analizadas: ${currentPoolExec.step1Features.sampleSize} sorteos

3. RENDIMIENTO DE LOS 7 MODELOS INDIVIDUALES
--------------------------------------------------------
${currentPoolExec.step2Models.map(m => `* ${m.name} [${m.type}]:
  Peso Ensamble: ${(m.weight * 100).toFixed(1)}% | Brier: ${m.brierScore} | Log-Loss: ${m.logLoss} | Acc: ${(m.accuracy * 100).toFixed(1)}% | ECE: ${m.ece}
  Top Bolas: ${m.topNumbers.join(', ')}`).join('\n\n')}

4. FILTROS & REDUCCIÓN DEL ESPACIO MUESTRAL
--------------------------------------------------------
Candidatos evaluados: ${currentPoolExec.step4Funnel.initialCandidates}
Pasan límites & rango: ${currentPoolExec.step4Funnel.passedBounds}
Pasan filtro Gaussiano de suma: ${currentPoolExec.step4Funnel.passedGaussianSum}
Pasan paridad: ${currentPoolExec.step4Funnel.passedParity}
Pasan consecutivos: ${currentPoolExec.step4Funnel.passedConsecutives}
Candidatos óptimos validados: ${currentPoolExec.step4Funnel.finalCandidates}
Porcentaje de reducción: ${currentPoolExec.step4Funnel.reductionRate}%

5. CALIBRACIÓN DE PROBABILIDADES
--------------------------------------------------------
ECE previo: ${currentPoolExec.step5Calibration.eceBefore}
ECE calibrado: ${currentPoolExec.step5Calibration.eceAfter} (Mejora: ${currentPoolExec.step5Calibration.calibrationGain}%)
Brier Score calibrado: ${currentPoolExec.step5Calibration.brierAfter}
========================================================`;

    const blob = new Blob([textReport], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', url);
    downloadAnchor.setAttribute('download', `lotto_pipeline_report_${Date.now()}.txt`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const stepsList = [
    { num: 1, title: t.pipelineTabStep1, icon: Activity },
    { num: 2, title: t.pipelineTabStep2, icon: Cpu },
    { num: 3, title: t.pipelineTabStep3, icon: Layers },
    { num: 4, title: t.pipelineTabStep4, icon: Scale },
    { num: 5, title: t.pipelineTabStep5, icon: ShieldCheck },
    { num: 6, title: t.pipelineTabStep6, icon: FileText },
  ];

  return (
    <div className="bg-slate-850 border border-slate-700/80 rounded-2xl p-4 sm:p-6 shadow-2xl space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4 pb-4 border-b border-slate-700">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 bg-indigo-500/20 text-indigo-400 rounded-lg border border-indigo-500/30">
              <BrainCircuit className="w-5 h-5" />
            </span>
            <h3 className="text-lg font-bold text-white tracking-tight">
              {t.pipelineSectionTitle}
            </h3>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            {t.pipelineSectionSubtitle}
          </p>
        </div>

        {/* Global Controls: Pool Selector & Calibration Selector & Re-run */}
        <div className="flex flex-wrap items-center gap-3">
          {/* Pool Selector Tabs */}
          {(hasSecondary || hasComp || hasReintegro) && (
            <div className="flex bg-slate-900 p-1 rounded-xl border border-slate-700 text-xs">
              <button
                type="button"
                onClick={() => setSelectedPoolTab('primary')}
                className={`px-3 py-1.5 rounded-lg font-bold transition flex items-center gap-1.5 ${
                  selectedPoolTab === 'primary'
                    ? 'bg-indigo-600 text-white shadow-md'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <span>{t.pool1Label}</span>
              </button>
              {hasSecondary && (
                <button
                  type="button"
                  onClick={() => setSelectedPoolTab('secondary')}
                  className={`px-3 py-1.5 rounded-lg font-bold transition flex items-center gap-1.5 ${
                    selectedPoolTab === 'secondary'
                      ? 'bg-amber-600 text-white shadow-md'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Star className="w-3 h-3 fill-amber-300 text-amber-300" />
                  <span>{t.pool2Label}</span>
                </button>
              )}
              {hasComp && (
                <button
                  type="button"
                  onClick={() => setSelectedPoolTab('complementary')}
                  className={`px-3 py-1.5 rounded-lg font-bold transition flex items-center gap-1.5 ${
                    selectedPoolTab === 'complementary'
                      ? 'bg-emerald-600 text-white shadow-md'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <span>C: Complementario</span>
                </button>
              )}
              {hasReintegro && (
                <button
                  type="button"
                  onClick={() => setSelectedPoolTab('reintegro')}
                  className={`px-3 py-1.5 rounded-lg font-bold transition flex items-center gap-1.5 ${
                    selectedPoolTab === 'reintegro'
                      ? 'bg-rose-600 text-white shadow-md'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <span>R: Reintegro</span>
                </button>
              )}
            </div>
          )}

          {/* Calibration Selector */}
          <div className="flex items-center gap-2 bg-slate-900 px-3 py-1.5 rounded-xl border border-slate-700 text-xs">
            <span className="text-slate-400 font-medium">{t.calibrationMethodLabel}</span>
            <select
              value={calibrationMethod}
              onChange={(e) => onChangeCalibrationMethod(e.target.value as CalibrationMethod)}
              className="bg-slate-800 text-indigo-300 font-bold border border-slate-600 rounded px-2 py-0.5 focus:outline-none"
            >
              <option value="isotonic">{t.calibIsotonic}</option>
              <option value="platt">{t.calibPlatt}</option>
            </select>
          </div>

          <button
            type="button"
            onClick={onRerunPipeline}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-bold text-xs shadow-lg shadow-indigo-600/30 transition"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{t.runPredictionBtn}</span>
          </button>
        </div>
      </div>

      {/* Recommended Output Highlight Banner */}
      <div className="bg-gradient-to-r from-indigo-950/80 via-slate-900 to-amber-950/60 border border-indigo-700/60 rounded-xl p-4 sm:p-5 flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
        <div>
          <span className="text-[10px] uppercase font-mono tracking-wider font-bold bg-indigo-500/20 text-indigo-300 px-2.5 py-1 rounded-full border border-indigo-500/40">
            {t.pipelineStepOut}
          </span>
          <h4 className="text-sm font-bold text-slate-200 mt-2">
            {t.recommendedComboLabel}
          </h4>
          <div className="flex flex-wrap items-center gap-3 mt-2">
            <div className="flex items-center gap-1.5">
              {pipelineResult.combinedRecommendedCombo.primary.map((num) => (
                <LottoBall key={`rec-p-${num}`} number={num} variant="primary" size="md" />
              ))}
            </div>
            {pipelineResult.combinedRecommendedCombo.complementary !== undefined && (
              <>
                <span className="text-slate-500 font-bold">+</span>
                <div className="flex items-center gap-1.5">
                  <LottoBall number={pipelineResult.combinedRecommendedCombo.complementary} variant="supplementary" size="md" />
                  <span className="text-[10px] uppercase font-bold text-emerald-400 bg-emerald-950/80 px-1.5 py-0.5 rounded border border-emerald-800">
                    C
                  </span>
                </div>
              </>
            )}
            {pipelineResult.combinedRecommendedCombo.reintegro !== undefined && (
              <>
                <span className="text-slate-500 font-bold">+</span>
                <div className="flex items-center gap-1.5">
                  <LottoBall number={pipelineResult.combinedRecommendedCombo.reintegro} variant="reintegro" size="md" />
                  <span className="text-[10px] uppercase font-bold text-rose-400 bg-rose-950/80 px-1.5 py-0.5 rounded border border-rose-800">
                    R
                  </span>
                </div>
              </>
            )}
            {pipelineResult.combinedRecommendedCombo.bonus && pipelineResult.combinedRecommendedCombo.reintegro === undefined && (
              <>
                <span className="text-slate-500 font-bold">+</span>
                <div className="flex items-center gap-1.5">
                  {pipelineResult.combinedRecommendedCombo.bonus.map((bNum) => (
                    <LottoBall key={`rec-b-${bNum}`} number={bNum} variant="bonus" size="md" />
                  ))}
                  <span className="text-[10px] uppercase font-bold text-amber-400 bg-amber-950/80 px-2 py-0.5 rounded border border-amber-800">
                    Bonus
                  </span>
                </div>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 self-stretch md:self-center border-t md:border-t-0 md:border-l border-slate-700/80 pt-3 md:pt-0 md:pl-5">
          <div className="text-center px-2">
            <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.jointConfidenceLabel}</span>
            <span className="text-xl font-black text-emerald-400 font-mono">
              {pipelineResult.combinedRecommendedCombo.jointConfidence}%
            </span>
          </div>
          <div className="text-center px-2">
            <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.jointProbabilityLabel}</span>
            <span className="text-xs font-bold text-indigo-300 font-mono">
              {pipelineResult.combinedRecommendedCombo.jointProbability}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleExportJson}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs border border-slate-600 transition"
              title={t.exportReportJson}
            >
              <Download className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={handleExportTxt}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs border border-slate-600 transition"
              title={t.exportReportTxt}
            >
              <FileText className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Interactive 6-Stage Stepper Buttons */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
        {stepsList.map((step) => {
          const Icon = step.icon;
          const isSelected = activeStep === step.num;
          return (
            <button
              key={step.num}
              type="button"
              onClick={() => setActiveStep(step.num)}
              className={`p-3 rounded-xl border text-left transition flex flex-col justify-between ${
                isSelected
                  ? 'bg-indigo-600/20 border-indigo-500 shadow-lg shadow-indigo-600/20 text-white'
                  : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <span className={`text-[10px] font-bold font-mono px-2 py-0.5 rounded-full ${
                  isSelected ? 'bg-indigo-600 text-white' : 'bg-slate-800 text-slate-400'
                }`}>
                  0{step.num}
                </span>
                <Icon className={`w-4 h-4 ${isSelected ? 'text-indigo-400' : 'text-slate-500'}`} />
              </div>
              <span className="text-xs font-bold truncate">{step.title}</span>
            </button>
          );
        })}
      </div>

      {/* STEP CONTENT CONTAINER */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 sm:p-5">
        {/* STEP 1: FEATURE ENGINEERING & DRIFT */}
        {activeStep === 1 && (
          <div className="space-y-4">
            <div className="flex justify-between items-start border-b border-slate-800 pb-3">
              <div>
                <h4 className="text-sm font-bold text-white flex items-center gap-2">
                  <Activity className="w-4 h-4 text-indigo-400" />
                  <span>{t.pipelineStep1Name}</span>
                </h4>
                <p className="text-xs text-slate-400 mt-1">{t.pipelineStep1Desc}</p>
              </div>
              <div>
                {currentPoolExec.step1Features.driftDetected ? (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-amber-500/20 text-amber-300 border border-amber-500/40">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
                    {t.driftDetectedBadge}
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                    <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                    {t.driftNotDetectedBadge}
                  </span>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.driftScoreLabel}</span>
                <span className="text-lg font-mono font-bold text-indigo-300">
                  {currentPoolExec.step1Features.driftScore}
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">Umbral de deriva: &gt; 0.045</span>
              </div>
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.entropyRegimeLabel}</span>
                <span className="text-sm font-bold text-amber-300">
                  {currentPoolExec.step1Features.entropyRegime}
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">Segmentación JS</span>
              </div>
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.sampleWindowLabel}</span>
                <span className="text-lg font-mono font-bold text-white">
                  {currentPoolExec.step1Features.sampleSize} sorteos
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">
                  Índices: [{currentPoolExec.step1Features.startIndex} - {currentPoolExec.step1Features.endIndex}]
                </span>
              </div>
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">Retorno Medio Esperado</span>
                <span className="text-lg font-mono font-bold text-indigo-300">
                  {currentPoolExec.step1Features.averageReturnDraws} sorteos
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">P_return = K / N</span>
              </div>
            </div>

            {/* Quick density preview */}
            <div className="bg-slate-800/40 p-3 rounded-lg border border-slate-800">
              <span className="text-xs font-bold text-slate-300 block mb-2">
                Densidad Temporal d_i(t) con Decaimiento Exponencial (Top 10 Números con mayor inercia)
              </span>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                {Object.entries(currentPoolExec.step1Features.temporalDensities)
                  .sort(([, a], [, b]) => b - a)
                  .slice(0, 10)
                  .map(([num, dens]) => (
                    <div key={`dens-${num}`} className="flex items-center justify-between bg-slate-850 px-2.5 py-1.5 rounded border border-slate-700/50">
                      <span className="font-bold text-indigo-300 font-mono">Bola {num}:</span>
                      <span className="font-mono text-xs text-white">{dens}</span>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}

        {/* STEP 2: MODEL PREDICTION (7 MODELOS INDIVIDUALES) */}
        {activeStep === 2 && (
          <div className="space-y-4">
            <div className="border-b border-slate-800 pb-3">
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Cpu className="w-4 h-4 text-indigo-400" />
                <span>{t.pipelineStep2Name}</span>
              </h4>
              <p className="text-xs text-slate-400 mt-1">{t.pipelineStep2Desc}</p>
            </div>

            {/* Horizontal 7 Models Selector Bar */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-7 gap-2">
              {currentPoolExec.step2Models.map((model) => {
                const isModelSelected = selectedModelId === model.id;
                return (
                  <button
                    key={model.id}
                    type="button"
                    onClick={() => setSelectedModelId(model.id)}
                    className={`p-2.5 rounded-xl border text-left transition flex flex-col justify-between ${
                      isModelSelected
                        ? 'bg-indigo-600/30 border-indigo-500 text-white shadow-md'
                        : 'bg-slate-800/60 border-slate-700/80 text-slate-400 hover:text-slate-200 hover:border-slate-600'
                    }`}
                  >
                    <div>
                      <div className="flex justify-between items-center mb-1">
                        <span className="text-[10px] font-mono font-bold text-indigo-300">
                          {(model.weight * 100).toFixed(0)}% peso
                        </span>
                        <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-900 text-slate-400 font-mono">
                          B={model.brierScore}
                        </span>
                      </div>
                      <h5 className="text-xs font-bold leading-tight line-clamp-2">
                        {model.name}
                      </h5>
                    </div>
                    <span className="text-[10px] text-slate-500 mt-2 truncate">
                      {model.type}
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Selected Model Deep Dive Card */}
            {selectedModel && (
              <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-4 space-y-4">
                <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3 border-b border-slate-700/80 pb-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <h5 className="text-base font-bold text-white">{selectedModel.name}</h5>
                      <span className="text-xs font-mono font-bold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 px-2 py-0.5 rounded">
                        {selectedModel.type}
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1">{selectedModel.description}</p>
                  </div>
                  <div className="flex items-center gap-3">
                    <div className="text-right">
                      <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.modelWeightLabel}</span>
                      <span className="text-base font-mono font-black text-indigo-400">
                        {(selectedModel.weight * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                </div>

                {/* Model Predictions (Top Balls) */}
                <div>
                  <span className="text-xs font-bold text-slate-300 block mb-2">
                    {t.modelTopPicks}
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    {selectedModel.topNumbers.map((num) => (
                      <div key={`m-top-${num}`} className="flex items-center gap-1.5 bg-slate-900 px-3 py-1.5 rounded-xl border border-slate-700">
                        <LottoBall number={num} variant="primary" size="sm" />
                        <span className="text-xs font-mono font-bold text-indigo-300">
                          P = {selectedModel.probabilities[num]}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Model Metrics Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.modelAccuracyLabel}</span>
                    <span className="text-sm font-mono font-bold text-emerald-400">
                      {(selectedModel.accuracy * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.modelLogLossLabel}</span>
                    <span className="text-sm font-mono font-bold text-indigo-300">{selectedModel.logLoss}</span>
                  </div>
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.modelBrierLabel}</span>
                    <span className="text-sm font-mono font-bold text-amber-300">{selectedModel.brierScore}</span>
                  </div>
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.modelEceLabel}</span>
                    <span className="text-sm font-mono font-bold text-slate-200">{selectedModel.ece}</span>
                  </div>
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">MAE</span>
                    <span className="text-sm font-mono font-bold text-slate-200">{selectedModel.mae}</span>
                  </div>
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">RMSE</span>
                    <span className="text-sm font-mono font-bold text-slate-200">{selectedModel.rmse}</span>
                  </div>
                  <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">R² Score</span>
                    <span className="text-sm font-mono font-bold text-amber-300">{selectedModel.r2}</span>
                  </div>
                </div>

                {selectedModel.trainingDiagnostics && (
                  <div className="bg-slate-900/60 border border-emerald-900/50 rounded-lg px-3 py-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] font-mono text-slate-300">
                    <span className="text-emerald-400 font-sans font-semibold">
                      Entrenamiento real: {selectedModel.trainingDiagnostics.algorithm}
                    </span>
                    <span>Muestras: <strong className="text-white">{selectedModel.trainingDiagnostics.trainSamples}</strong></span>
                    <span>Parámetros: <strong className="text-white">{selectedModel.trainingDiagnostics.paramCount}</strong></span>
                    <span>Épocas/Árboles: <strong className="text-white">{selectedModel.trainingDiagnostics.iterationsOrTrees}</strong></span>
                    <span>Train Log-Loss: <strong className="text-indigo-300">{selectedModel.trainingDiagnostics.trainLogLoss.toFixed(4)}</strong></span>
                    <span>Fit: <strong className="text-slate-200">{selectedModel.trainingDiagnostics.fitTimeMs} ms</strong></span>
                  </div>
                )}

                {/* R2 Ceiling Banner & Step 3 Ensemble Link */}
                <div className="bg-indigo-950/40 border border-indigo-700/60 p-3.5 rounded-xl flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
                  <div className="flex items-start gap-2.5">
                    <TrendingUp className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <div className="text-xs">
                      <span className="font-bold text-slate-200 block">
                        Evaluación Individual: R² = {selectedModel.r2.toFixed(3)} ({selectedModel.name})
                      </span>
                      <span className="text-slate-400 block mt-0.5 leading-relaxed text-[11px]">
                        El mejor modelo individual en este pool alcanza Brier Skill R² ={' '}
                        <strong className="text-amber-300">
                          {Math.max(...currentPoolExec.step2Models.map((m) => m.r2)).toFixed(3)}
                        </strong>{' '}
                        (en sorteos aleatorios legítimos R² oscila cerca de 0.00). En el{' '}
                        <strong className="text-indigo-300">Paso 3 (Ensemble)</strong> combinamos las 7 arquitecturas sobre este pool logrando Brier ={' '}
                        <strong className="text-emerald-300">
                          {currentPoolExec.step3Ensemble.brierScore.toFixed(4)}
                        </strong>{' '}
                        (R² = {currentPoolExec.step3Ensemble.r2Score.toFixed(3)}).
                      </span>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setActiveStep(3)}
                    className="shrink-0 bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs px-3.5 py-1.5 rounded-lg transition flex items-center gap-1.5 shadow-md shadow-indigo-600/30"
                  >
                    <span>Ver Ensambles (Paso 3)</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* STEP 3: ENSEMBLE AVANZADO & COMPARATIVA R² */}
        {activeStep === 3 && (
          <div className="space-y-5">
            <div className="border-b border-slate-800 pb-3 flex flex-col md:flex-row md:items-center justify-between gap-3">
              <div>
                <h4 className="text-sm font-bold text-white flex items-center gap-2">
                  <Layers className="w-4 h-4 text-indigo-400" />
                  <span>{t.pipelineStep3Name}</span>
                </h4>
                <p className="text-xs text-slate-400 mt-1">{t.pipelineStep3Desc}</p>
              </div>

              {/* Current R2 Badge */}
              <div className="flex items-center gap-2 bg-slate-900 border border-slate-700 px-3 py-1.5 rounded-xl self-start md:self-auto">
                <TrendingUp className="w-4 h-4 text-emerald-400" />
                <span className="text-xs text-slate-300 font-medium">R² Actual:</span>
                <span className="font-mono text-sm font-bold text-emerald-400">
                  {currentPoolExec.step3Ensemble.r2Score.toFixed(3)}
                </span>
                <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded border ${currentPoolExec.step3Ensemble.r2Gain >= 0 ? 'text-emerald-300 bg-emerald-950 border-emerald-800' : 'text-amber-300 bg-amber-950 border-amber-800'}`}>
                  {currentPoolExec.step3Ensemble.r2Gain >= 0 ? '+' : ''}{currentPoolExec.step3Ensemble.r2Gain}% Brier vs Base
                </span>
              </div>
            </div>

            {/* Strategy Selector Tabs */}
            <div className="bg-slate-900/90 p-3 rounded-xl border border-slate-700 space-y-2">
              <span className="text-xs font-bold text-slate-300 flex items-center gap-1.5">
                <Sliders className="w-3.5 h-3.5 text-indigo-400" />
                {t.ensembleStrategyLabel}
              </span>

              {(() => {
                const sm = currentPoolExec.step3Ensemble.allStrategyMetrics;
                const fmtBadge = (k: EnsembleStrategy) => {
                  const m = sm?.[k];
                  if (!m) return 'OOS';
                  return `R²=${m.r2Score.toFixed(4)} • B=${m.brierScore.toFixed(5)}`;
                };
                return (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-2">
                    {/* 1. Deep Covariance & Attention */}
                    <button
                      type="button"
                      onClick={() => onChangeEnsembleStrategy('deep_covariance_attention')}
                      className={`p-3 rounded-xl border text-left transition relative flex flex-col justify-between ${
                        ensembleStrategy === 'deep_covariance_attention'
                          ? 'bg-indigo-950/90 border-indigo-500 shadow-lg shadow-indigo-500/20 ring-1 ring-indigo-500/50'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div>
                        <div className="flex justify-between items-start mb-1 gap-1">
                          <span className="text-[10px] font-mono font-bold text-amber-300 bg-amber-950/80 px-1.5 py-0.5 rounded border border-amber-700/60 flex items-center gap-1">
                            <Sparkles className="w-3 h-3 fill-amber-300 text-amber-300 shrink-0" />
                            {fmtBadge('deep_covariance_attention')}
                          </span>
                          <BrainCircuit className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                        </div>
                        <strong className="text-xs text-white block">Deep Covariance & Logit Shrinkage</strong>
                        <span className="text-[11px] text-slate-400 block mt-1">
                          Inversión Ledoit-Wolf 7×7 en espacio log-odds con contracción anti-varianza.
                        </span>
                      </div>
                      <span className="text-[10px] text-amber-300 font-mono mt-2 block font-semibold">
                        Covarianza 7×7 Calibrada
                      </span>
                    </button>

                    {/* 2. Hierarchical Residual Boosting */}
                    <button
                      type="button"
                      onClick={() => onChangeEnsembleStrategy('hierarchical_residual')}
                      className={`p-3 rounded-xl border text-left transition relative flex flex-col justify-between ${
                        ensembleStrategy === 'hierarchical_residual'
                          ? 'bg-indigo-950/80 border-indigo-500 shadow-lg shadow-indigo-500/10'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div>
                        <div className="flex justify-between items-start mb-1 gap-1">
                          <span className="text-[10px] font-mono font-bold text-emerald-400 bg-emerald-950 px-1.5 py-0.5 rounded border border-emerald-800">
                            {fmtBadge('hierarchical_residual')}
                          </span>
                          <Sparkles className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                        </div>
                        <strong className="text-xs text-white block">Hierarchical Logit Residual Boosting</strong>
                        <span className="text-[11px] text-slate-400 block mt-1">
                          Cascada calibrada en 3 etapas por pesos OOS: prior estacionario + señal residual.
                        </span>
                      </div>
                      <span className="text-[10px] text-indigo-300 font-mono mt-2 block font-semibold">
                        Boosting Multiescala
                      </span>
                    </button>

                    {/* 3. Mixture of Experts */}
                    <button
                      type="button"
                      onClick={() => onChangeEnsembleStrategy('moe_regime')}
                      className={`p-3 rounded-xl border text-left transition relative flex flex-col justify-between ${
                        ensembleStrategy === 'moe_regime'
                          ? 'bg-indigo-950/80 border-indigo-500 shadow-lg shadow-indigo-500/10'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div>
                        <div className="flex justify-between items-start mb-1 gap-1">
                          <span className="text-[10px] font-mono font-bold text-sky-400 bg-sky-950 px-1.5 py-0.5 rounded border border-sky-800">
                            {fmtBadge('moe_regime')}
                          </span>
                          <Activity className="w-3.5 h-3.5 text-sky-300 shrink-0" />
                        </div>
                        <strong className="text-xs text-white block">Online Hedge + MoE (JS-Drift)</strong>
                        <span className="text-[11px] text-slate-400 block mt-1">
                          Pesos multiplicativos causales paso a paso con compuerta Jensen-Shannon.
                        </span>
                      </div>
                      <span className="text-[10px] text-sky-300 font-mono mt-2 block font-semibold">
                        Hedge Secuencial Online
                      </span>
                    </button>

                    {/* 4. Super Learner Stacking */}
                    <button
                      type="button"
                      onClick={() => onChangeEnsembleStrategy('stacking_elasticnet')}
                      className={`p-3 rounded-xl border text-left transition relative flex flex-col justify-between ${
                        ensembleStrategy === 'stacking_elasticnet'
                          ? 'bg-indigo-950/80 border-indigo-500 shadow-lg shadow-indigo-500/10'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div>
                        <div className="flex justify-between items-start mb-1 gap-1">
                          <span className="text-[10px] font-mono font-bold text-indigo-300 bg-indigo-950 px-1.5 py-0.5 rounded border border-indigo-800">
                            {fmtBadge('stacking_elasticnet')}
                          </span>
                          <Cpu className="w-3.5 h-3.5 text-indigo-300 shrink-0" />
                        </div>
                        <strong className="text-xs text-white block">Logit Elastic-Net Meta-Stacker</strong>
                        <span className="text-[11px] text-slate-400 block mt-1">
                          Meta-regresión logística no-negativa Newton IRLS L1/L2 con shrinkage CV en logits.
                        </span>
                      </div>
                      <span className="text-[10px] text-indigo-300 font-mono mt-2 block font-semibold">
                        Meta-Learner Newton IRLS L1/L2
                      </span>
                    </button>

                    {/* 5. Adaptive Convex Brier */}
                    <button
                      type="button"
                      onClick={() => onChangeEnsembleStrategy('adaptive_brier')}
                      className={`p-3 rounded-xl border text-left transition relative flex flex-col justify-between ${
                        ensembleStrategy === 'adaptive_brier'
                          ? 'bg-indigo-950/80 border-indigo-500 shadow-lg shadow-indigo-500/10'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div>
                        <div className="flex justify-between items-start mb-1 gap-1">
                          <span className="text-[10px] font-mono font-bold text-slate-400 bg-slate-900 px-1.5 py-0.5 rounded border border-slate-800">
                            {fmtBadge('adaptive_brier')}
                          </span>
                          <Scale className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                        </div>
                        <strong className="text-xs text-white block">Ensamble Convexo Brier Softmax</strong>
                        <span className="text-[11px] text-slate-400 block mt-1">
                          Ponderación exponencial estándar proporcional al inverso de Brier.
                        </span>
                      </div>
                      <span className="text-[10px] text-slate-400 font-mono mt-2 block font-semibold">
                        Línea Base Empírica
                      </span>
                    </button>
                  </div>
                );
              })()}
            </div>

            {/* Active Strategy Detailed Metrics Card */}
            <div className="bg-slate-800/90 p-4 rounded-xl border border-indigo-700/60 space-y-4">
              <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3 border-b border-slate-700/80 pb-3">
                <div>
                  <h5 className="text-sm font-bold text-white flex items-center gap-2">
                    <Zap className="w-4 h-4 text-amber-400" />
                    <span>{currentPoolExec.step3Ensemble.strategyName}</span>
                  </h5>
                  <p className="text-xs text-slate-300 mt-0.5 leading-relaxed">
                    {currentPoolExec.step3Ensemble.strategyDescription}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <div className="bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">R² Score</span>
                    <span className="text-base font-mono font-bold text-emerald-400">
                      {currentPoolExec.step3Ensemble.r2Score.toFixed(4)}
                    </span>
                  </div>
                  <div className="bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">RMSE</span>
                    <span className="text-base font-mono font-bold text-slate-200">
                      {currentPoolExec.step3Ensemble.rmse.toFixed(2)}
                    </span>
                  </div>
                  <div className="bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800 text-center">
                    <span className="text-[10px] uppercase text-slate-400 font-bold block">Log-Loss</span>
                    <span className="text-base font-mono font-bold text-indigo-300">
                      {currentPoolExec.step3Ensemble.logLoss.toFixed(3)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Mathematical Formulation */}
              <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2">
                <span className="text-xs text-slate-400 flex items-center gap-1.5 font-medium">
                  <Info className="w-3.5 h-3.5 text-indigo-400" />
                  <span>{t.metaFormulaLabel}</span>
                </span>
                <code className="text-xs text-emerald-300 font-mono bg-slate-900 px-2 py-1 rounded border border-slate-700">
                  {currentPoolExec.step3Ensemble.metaModelSummary}
                </code>
              </div>

              {/* Two columns: Model Weights + Fused Preview */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
                {/* Dynamic Weights Visualization */}
                <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800 space-y-3">
                  <h5 className="text-xs font-bold text-slate-300 flex items-center justify-between">
                    <span>Distribución de Pesos de los 7 Modelos:</span>
                    <span className="text-[10px] text-slate-500 font-mono">Σ w_k = 1.0</span>
                  </h5>
                  <div className="space-y-2">
                    {currentPoolExec.step2Models.map((m) => {
                      const weightVal = currentPoolExec.step3Ensemble.weights[m.id] || m.weight || 0;
                      return (
                        <div key={`ens-w-${m.id}`} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className="text-slate-300 font-medium truncate">{m.name}</span>
                            <span className="font-mono text-indigo-300 font-bold">
                              {(weightVal * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="w-full bg-slate-950 rounded-full h-2 overflow-hidden border border-slate-800">
                            <div
                              className="bg-gradient-to-r from-indigo-500 to-indigo-400 h-2 rounded-full transition-all duration-500"
                              style={{ width: `${Math.min(100, weightVal * 100 * 3.2)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Fused Probabilities Preview */}
                <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800 flex flex-col justify-between">
                  <div>
                    <h5 className="text-xs font-bold text-slate-300 mb-2">
                      Métricas de Fusión Fused ({currentPoolExec.step3Ensemble.effectiveParameters} Modelos):
                    </h5>
                    <div className="grid grid-cols-3 gap-2.5 mt-3">
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
                        <span className="text-[10px] uppercase text-slate-400 font-bold block">
                          Entropía del Ensamble
                        </span>
                        <span className="text-lg font-mono font-bold text-indigo-300">
                          {currentPoolExec.step3Ensemble.ensembleEntropy}
                        </span>
                      </div>
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
                        <span className="text-[10px] uppercase text-slate-400 font-bold block">
                          MAE Calibrado
                        </span>
                        <span className="text-lg font-mono font-bold text-emerald-400">
                          {currentPoolExec.step3Ensemble.mae.toFixed(2)}
                        </span>
                      </div>
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
                        <span className="text-[10px] uppercase text-slate-400 font-bold block">
                          Alpha (α CV)
                        </span>
                        <span className="text-lg font-mono font-bold text-amber-300">
                          {(currentPoolExec.step3Ensemble.shrinkageAlpha ?? 1.0).toFixed(2)}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="mt-4 pt-3 border-t border-slate-800">
                    <span className="text-xs font-bold text-slate-300 block mb-2">
                      Top 6 Números con Mayor Probabilidad Fused:
                    </span>
                    <div className="flex flex-wrap gap-2">
                      {Object.entries(currentPoolExec.step3Ensemble.fusedProbabilities)
                        .sort(([, a], [, b]) => b - a)
                        .slice(0, 6)
                        .map(([num, prob]) => (
                          <div
                            key={`fused-${num}`}
                            className="flex items-center gap-1.5 bg-slate-950 px-2.5 py-1 rounded-lg border border-slate-700"
                          >
                            <LottoBall number={Number(num)} variant="primary" size="sm" />
                            <span className="font-mono text-xs text-indigo-300 font-bold">{prob}</span>
                          </div>
                        ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* STEP 4: FILTRADO MULTI-ETAPA (FUNNEL) */}
        {activeStep === 4 && (
          <div className="space-y-4">
            <div className="border-b border-slate-800 pb-3">
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Scale className="w-4 h-4 text-indigo-400" />
                <span>{t.pipelineStep4Name}</span>
              </h4>
              <p className="text-xs text-slate-400 mt-1">{t.pipelineStep4Desc}</p>
            </div>

            {/* Reduction Funnel */}
            <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 space-y-3">
              <div className="flex justify-between items-center">
                <span className="text-xs font-bold text-slate-300">
                  Embudo de Filtrado Combinatorio (Funnel de Restricciones):
                </span>
                <span className="text-xs font-mono font-bold text-emerald-400 bg-emerald-950/60 border border-emerald-800 px-2.5 py-1 rounded-full">
                  {t.spaceReductionLabel} {currentPoolExec.step4Funnel.reductionRate}%
                </span>
              </div>

              <div className="space-y-2.5">
                {[
                  { label: t.filterFunnelTested, count: currentPoolExec.step4Funnel.initialCandidates, pct: 100 },
                  { label: t.filterFunnelBounds, count: currentPoolExec.step4Funnel.passedBounds, pct: (currentPoolExec.step4Funnel.passedBounds / currentPoolExec.step4Funnel.initialCandidates) * 100 },
                  { label: t.filterFunnelSum, count: currentPoolExec.step4Funnel.passedGaussianSum, pct: (currentPoolExec.step4Funnel.passedGaussianSum / currentPoolExec.step4Funnel.initialCandidates) * 100 },
                  { label: t.filterFunnelParity, count: currentPoolExec.step4Funnel.passedParity, pct: (currentPoolExec.step4Funnel.passedParity / currentPoolExec.step4Funnel.initialCandidates) * 100 },
                  { label: t.filterFunnelConsec, count: currentPoolExec.step4Funnel.passedConsecutives, pct: (currentPoolExec.step4Funnel.passedConsecutives / currentPoolExec.step4Funnel.initialCandidates) * 100 },
                  { label: t.filterFunnelFinal, count: currentPoolExec.step4Funnel.finalCandidates, pct: (currentPoolExec.step4Funnel.finalCandidates / currentPoolExec.step4Funnel.initialCandidates) * 100 },
                ].map((stage, idx) => (
                  <div key={`stage-${idx}`} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300 font-medium">{stage.label}</span>
                      <span className="font-mono text-indigo-300 font-bold">
                        {stage.count} ({stage.pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="w-full bg-slate-900 rounded-full h-2.5 overflow-hidden">
                      <div
                        className={`h-2.5 rounded-full transition-all duration-500 ${
                          idx === 5 ? 'bg-emerald-500' : 'bg-indigo-600'
                        }`}
                        style={{ width: `${Math.max(4, stage.pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* STEP 5: CALIBRACIÓN DE PROBABILIDADES */}
        {activeStep === 5 && (
          <div className="space-y-4">
            <div className="border-b border-slate-800 pb-3 flex justify-between items-start">
              <div>
                <h4 className="text-sm font-bold text-white flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-indigo-400" />
                  <span>{t.pipelineStep5Name}</span>
                </h4>
                <p className="text-xs text-slate-400 mt-1">{t.pipelineStep5Desc}</p>
              </div>
              <span className="text-xs font-mono font-bold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 px-2.5 py-1 rounded-full">
                {calibrationMethod === 'isotonic' ? t.calibIsotonic : t.calibPlatt}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.eceBeforeLabel}</span>
                <span className="text-lg font-mono font-bold text-slate-300">
                  {currentPoolExec.step5Calibration.eceBefore}
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">Sin calibrar</span>
              </div>
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.eceAfterLabel}</span>
                <span className="text-lg font-mono font-bold text-emerald-400">
                  {currentPoolExec.step5Calibration.eceAfter}
                </span>
                <span className="text-[10px] text-emerald-500/80 block mt-0.5">Optimizado</span>
              </div>
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.brierAfterLabel}</span>
                <span className="text-lg font-mono font-bold text-indigo-300">
                  {currentPoolExec.step5Calibration.brierAfter}
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">Pérdida cuadrática</span>
              </div>
              <div className="bg-slate-800/80 p-3 rounded-lg border border-slate-700/80">
                <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.eceImprovement}</span>
                <span className="text-lg font-mono font-bold text-emerald-400">
                  +{currentPoolExec.step5Calibration.calibrationGain}%
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5">Reducción de error</span>
              </div>
            </div>

            {/* Reliability Diagram */}
            <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 space-y-3">
              <span className="text-xs font-bold text-slate-300 block">
                Diagrama de Fiabilidad (Binned Confidence vs Empirical Accuracy):
              </span>
              <div className="grid grid-cols-5 sm:grid-cols-10 gap-2">
                {currentPoolExec.step5Calibration.reliabilityCurve.map((bin, i) => (
                  <div key={`rel-bin-${i}`} className="bg-slate-900 p-2 rounded border border-slate-800 text-center">
                    <span className="text-[9px] font-mono text-slate-400 block">Bin {i + 1}</span>
                    <span className="text-xs font-mono font-bold text-indigo-300 block my-1">
                      {bin.empiricalAccuracy}
                    </span>
                    <span className="text-[9px] font-mono text-slate-500 block">
                      c: {bin.binConfidence}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* STEP 6: REPORTE FINAL */}
        {activeStep === 6 && (
          <div className="space-y-4">
            <div className="border-b border-slate-800 pb-3">
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <FileText className="w-4 h-4 text-indigo-400" />
                <span>{t.pipelineStep6Name}</span>
              </h4>
              <p className="text-xs text-slate-400 mt-1">{t.pipelineStep6Desc}</p>
            </div>

            <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 space-y-4">
              <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
                <div>
                  <span className="text-xs font-bold text-slate-400">Combinación Seleccionada ({currentPoolExec.poolId}):</span>
                  <div className="flex items-center gap-2 mt-2">
                    {currentPoolExec.step6Report.recommendedPrimaryNumbers.map((num) => (
                      <LottoBall key={`s6-rec-${num}`} number={num} variant={selectedPoolTab === 'secondary' ? 'bonus' : 'primary'} size="md" />
                    ))}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleExportJson}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-indigo-300 border border-slate-700 text-xs font-bold transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>{t.exportReportJson}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleExportTxt}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-indigo-300 border border-slate-700 text-xs font-bold transition"
                  >
                    <FileText className="w-3.5 h-3.5" />
                    <span>{t.exportReportTxt}</span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="bg-slate-900 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.jointConfidenceLabel}</span>
                  <span className="text-base font-mono font-bold text-emerald-400">
                    {currentPoolExec.step6Report.confidenceScore}%
                  </span>
                </div>
                <div className="bg-slate-900 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.jointProbabilityLabel}</span>
                  <span className="text-base font-mono font-bold text-indigo-300">
                    {currentPoolExec.step6Report.overallProbability}
                  </span>
                </div>
                <div className="bg-slate-900 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.expectedValueLabel}</span>
                  <span className="text-base font-mono font-bold text-white">
                    {currentPoolExec.step6Report.expectedValue}
                  </span>
                </div>
                <div className="bg-slate-900 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-[10px] uppercase text-slate-400 font-bold block">{t.entropyIndexLabel}</span>
                  <span className="text-base font-mono font-bold text-amber-300">
                    {currentPoolExec.step6Report.entropyIndex}
                  </span>
                </div>
              </div>

              <div className="bg-slate-900/90 p-3 rounded-lg border border-slate-800 text-xs font-mono text-slate-300 leading-relaxed">
                {currentPoolExec.step6Report.summary}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
