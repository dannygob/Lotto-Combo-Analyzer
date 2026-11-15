import React, { useState, useEffect } from 'react';
import { Lottery, Ruleset, CsvInspectionResult, Draw, CsvSchemaProfile, Pool } from '../../types/lottery';
import { SupportedLocale, translations } from '../../i18n/translations';
import { LottoStorage } from '../../services/storage';
import { inspectCsvContent } from '../../services/lottoEngine';
import { syncEuromillonesLive, fetchRemoteCustomCsv } from '../../services/syncService';
import { sampleCsvRaw, sampleEjemplo6Csv, sample5Plus2Csv, samplePrimitivaCsv, sampleEuromillonesCsv } from '../../data/initialData';
import Papa from 'papaparse';
import {
  Settings,
  PlusCircle,
  Edit2,
  Trash2,
  Sliders,
  UploadCloud,
  FileText,
  CheckCircle2,
  AlertTriangle,
  Sparkles,
  Download,
  FileSpreadsheet,
  Star,
  RefreshCw,
  Globe,
} from 'lucide-react';

interface ConfigTabProps {
  currentLocale: SupportedLocale;
  lotteries: Lottery[];
  selectedLotteryId: string;
  onLotterySelect: (id: string) => void;
  onLotteriesChange: () => void;
}

export const ConfigTab: React.FC<ConfigTabProps> = ({
  currentLocale,
  lotteries,
  selectedLotteryId,
  onLotterySelect,
  onLotteriesChange,
}) => {
  const t = translations[currentLocale];

  // 1. Lottery Registry State
  const [lotteryName, setLotteryName] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [lotteryFeedback, setLotteryFeedback] = useState<string | null>(null);
  const [lotteryToDelete, setLotteryToDelete] = useState<Lottery | null>(null);
  const [confirmResetDefaults, setConfirmResetDefaults] = useState<boolean>(false);
  const [bannerMessage, setBannerMessage] = useState<{ text: string; type: 'success' | 'error' | 'info' } | null>(null);

  // 2. Ruleset / Format State (Pool 1 & Pool 2)
  const [availableRulesets, setAvailableRulesets] = useState<Ruleset[]>([]);
  const [selectedRulesetVersion, setSelectedRulesetVersion] = useState<string>('');
  const [editingRulesetVersion, setEditingRulesetVersion] = useState<string | null>(null);
  const [formatMin, setFormatMin] = useState<number>(1);
  const [formatMax, setFormatMax] = useState<number>(50);
  const [formatCount, setFormatCount] = useState<number>(5);
  const [formatEffectiveFrom, setFormatEffectiveFrom] = useState<string>('2020-01-01');
  const [formatConfirmed, setFormatConfirmed] = useState<boolean>(false);
  const [showNewFormatSetup, setShowNewFormatSetup] = useState<boolean>(false);

  // Second Pool State (Bonus / Stars / Supplementary)
  const [enableSecondPool, setEnableSecondPool] = useState<boolean>(false);
  const [secondPoolMin, setSecondPoolMin] = useState<number>(1);
  const [secondPoolMax, setSecondPoolMax] = useState<number>(10);
  const [secondPoolCount, setSecondPoolCount] = useState<number>(2);

  // 3. CSV Ingestion State
  const [csvRawText, setCsvRawText] = useState<string>('');
  const [filename, setFilename] = useState<string>('');
  const [inspection, setInspection] = useState<CsvInspectionResult | null>(null);
  const [columnRoles, setColumnRoles] = useState<Record<string, string>>({});
  const [chronologyConfirmed, setChronologyConfirmed] = useState<boolean>(false);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [importFeedback, setImportFeedback] = useState<string | null>(null);
  const [remoteCsvUrl, setRemoteCsvUrl] = useState<string>('');
  const [isAutoSyncing, setIsAutoSyncing] = useState<boolean>(false);

  const showBanner = (text: string, type: 'success' | 'error' | 'info' = 'info') => {
    setBannerMessage({ text, type });
    setTimeout(() => {
      setBannerMessage((cur) => (cur?.text === text ? null : cur));
    }, 6000);
  };

  useEffect(() => {
    if (selectedLotteryId) {
      const rules = LottoStorage.getRulesets(selectedLotteryId);
      setAvailableRulesets(rules);
      if (rules.length > 0) {
        const topRule = rules[0];
        setSelectedRulesetVersion(topRule.version);
        setShowNewFormatSetup(false);
        setEditingRulesetVersion(null);
        const p1 = topRule.pools[0];
        if (p1) {
          setFormatMin(p1.minimum);
          setFormatMax(p1.maximum);
          setFormatCount(p1.numbers_drawn);
        }
        if (topRule.pools.length > 1) {
          setEnableSecondPool(true);
          const p2 = topRule.pools[1];
          setSecondPoolMin(p2.minimum);
          setSecondPoolMax(p2.maximum);
          setSecondPoolCount(p2.numbers_drawn);
        } else {
          setEnableSecondPool(false);
        }
      } else {
        setSelectedRulesetVersion('');
        setShowNewFormatSetup(true);
        setEditingRulesetVersion(null);
      }
    }
  }, [selectedLotteryId]);

  // Handle Lottery Save
  const handleLotterySubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!lotteryName.trim()) return;

    const saved = LottoStorage.saveLottery(lotteryName.trim(), editingId);
    setLotteryName('');
    setEditingId(null);
    const feedback = editingId ? `Lotería actualizada: ${saved.name}` : `¡Lotería registrada! ID: ${saved.lottery_id}`;
    setLotteryFeedback(feedback);
    showBanner(feedback, 'success');
    setTimeout(() => setLotteryFeedback(null), 4000);
    onLotteriesChange();
  };

  const startEdit = (lottery: Lottery) => {
    setEditingId(lottery.lottery_id);
    setLotteryName(lottery.name);
  };

  const cancelEdit = () => {
    setEditingId(null);
    setLotteryName('');
  };

  const promptDelete = (lottery: Lottery) => {
    setLotteryToDelete(lottery);
  };

  const confirmDeleteLottery = async () => {
    if (!lotteryToDelete) return;
    const deletedName = lotteryToDelete.name;
    LottoStorage.deleteLottery(lotteryToDelete.lottery_id);
    if (editingId === lotteryToDelete.lottery_id) cancelEdit();
    setLotteryToDelete(null);
    onLotteriesChange();
    await LottoStorage.flushPendingSync();
    showBanner(`Lotería "${deletedName}" eliminada permanentemente.`, 'info');
  };

  const handleConfirmResetDefaults = async () => {
    await LottoStorage.resetToDefaults();
    setConfirmResetDefaults(false);
    cancelEdit();
    onLotteriesChange();
    showBanner('Loterías e históricos iniciales restaurados correctamente.', 'success');
  };

  const startEditFormat = (ruleset: Ruleset) => {
    setEditingRulesetVersion(ruleset.version);
    setFormatEffectiveFrom(ruleset.effective_from);
    setFormatConfirmed(true);
    const p1 = ruleset.pools[0];
    if (p1) {
      setFormatMin(p1.minimum);
      setFormatMax(p1.maximum);
      setFormatCount(p1.numbers_drawn);
    }
    if (ruleset.pools.length > 1) {
      setEnableSecondPool(true);
      const p2 = ruleset.pools[1];
      setSecondPoolMin(p2.minimum);
      setSecondPoolMax(p2.maximum);
      setSecondPoolCount(p2.numbers_drawn);
    } else {
      setEnableSecondPool(false);
    }
    setShowNewFormatSetup(true);
  };

  // Handle Save Format
  const handleSaveFormat = (asNewVersion: boolean = false) => {
    if (!selectedLotteryId) {
      showBanner('Selecciona una lotería primero.', 'error');
      return;
    }
    if (!formatConfirmed) {
      showBanner('Por favor confirma la casilla: "Confirmo que estos parámetros corresponden a la regulación oficial del sorteo".', 'error');
      return;
    }
    if (formatMin >= formatMax) {
      showBanner('El número mínimo debe ser menor que el número máximo.', 'error');
      return;
    }
    if (formatCount <= 0 || formatCount > (formatMax - formatMin + 1)) {
      showBanner(`La cantidad de bolas sorteadas (${formatCount}) excede el rango válido [${formatMin}-${formatMax}].`, 'error');
      return;
    }

    const nextVerNum =
      availableRulesets.reduce((highest, r) => {
        const match = /^v(\d+)$/i.exec(r.version);
        return match ? Math.max(highest, Number(match[1])) : highest;
      }, 0) + 1;

    const targetVersion =
      asNewVersion || !editingRulesetVersion
        ? `v${nextVerNum}`
        : editingRulesetVersion;

    const pools: Pool[] = [
      {
        pool_id: 'main',
        kind: 'primary',
        minimum: formatMin,
        maximum: formatMax,
        numbers_drawn: formatCount,
        allow_replacement: false,
      },
    ];

    if (enableSecondPool) {
      pools.push({
        pool_id: 'bonus',
        kind: 'bonus',
        minimum: secondPoolMin,
        maximum: secondPoolMax,
        numbers_drawn: secondPoolCount,
        allow_replacement: false,
      });
    }

    const newRuleset: Ruleset = {
      lottery_id: selectedLotteryId,
      version: targetVersion,
      effective_from: formatEffectiveFrom || '2020-01-01',
      pools,
    };

    LottoStorage.saveRuleset(newRuleset);
    const updatedRules = LottoStorage.getRulesets(selectedLotteryId);
    setAvailableRulesets(updatedRules);
    setSelectedRulesetVersion(targetVersion);
    setEditingRulesetVersion(null);
    setShowNewFormatSetup(false);
    showBanner(`¡Formato ${targetVersion} guardado y aplicado! Todas las pestañas se han actualizado a ${formatCount} bolas [${formatMin}-${formatMax}].`, 'success');
    onLotteriesChange();
  };

  // CSV Inspection & Ingestion
  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setFilename(file.name);

    const reader = new FileReader();
    reader.onload = (event) => {
      const content = event.target?.result as string;
      setCsvRawText(content);
      runInspection(content, file.name);
    };
    reader.readAsText(file);
  };

  const handleLoadDemoCsv = () => {
    setFilename('lotto_history.csv (5/50)');
    setCsvRawText(sampleCsvRaw);
    runInspection(sampleCsvRaw, 'lotto_history.csv');
    if (lotteries.some((l) => l.lottery_id === 'power_lotto_5_50')) {
      onLotterySelect('power_lotto_5_50');
    }
  };

  const handleLoadEjemplo6Csv = () => {
    setFilename('ejemplo_lotto_6_50.csv (6/50)');
    setCsvRawText(sampleEjemplo6Csv);
    runInspection(sampleEjemplo6Csv, 'ejemplo_lotto_6_50.csv');
    if (lotteries.some((l) => l.lottery_id === 'ejemplo')) {
      onLotterySelect('ejemplo');
    }
  };

  const handleLoad5Plus2Csv = () => {
    setFilename('lotto_5_plus_2.csv (5/50 + 2/10)');
    setCsvRawText(sample5Plus2Csv);
    runInspection(sample5Plus2Csv, 'lotto_5_plus_2.csv');
    if (lotteries.some((l) => l.lottery_id === 'demo-5-de-50')) {
      onLotterySelect('demo-5-de-50');
    }
  };

  const handleLoadPrimitivaCsv = () => {
    setFilename('primitiva_history.csv (6/49 + C + R)');
    setCsvRawText(samplePrimitivaCsv);
    runInspection(samplePrimitivaCsv, 'primitiva_history.csv');
    if (lotteries.some((l) => l.lottery_id === 'la_primitiva')) {
      onLotterySelect('la_primitiva');
    }
  };

  const handleLoadEuromillonesCsv = () => {
    setFilename('euromillones_history.csv (5/50 + 2/12 Estrellas)');
    setCsvRawText(sampleEuromillonesCsv);
    runInspection(sampleEuromillonesCsv, 'euromillones_history.csv');
    if (lotteries.some((l) => l.lottery_id === 'euromillones')) {
      onLotterySelect('euromillones');
    }
  };

  const handleAutoSyncEuromillones = async () => {
    if (!LottoStorage.hasLottery('euromillones')) {
      showBanner('La lotería "Euromillones" fue eliminada. Usa "Restaurar iniciales" si deseas volver a añadirla.', 'info');
      return;
    }
    setIsAutoSyncing(true);
    try {
      const res = await syncEuromillonesLive({ skipIfDeleted: true });
      if (lotteries.some((l) => l.lottery_id === 'euromillones')) {
        onLotterySelect('euromillones');
      }
      setFilename('euromillones_actualizado.csv');
      setCsvRawText(res.csvContent);
      runInspection(res.csvContent, 'euromillones_actualizado.csv');
      const msg =
        res.addedCount > 0
          ? `¡Sincronizado en vivo (${res.source})! +${res.addedCount} sorteos nuevos añadidos hasta ${res.latestDraw?.draw_date || ''}.`
          : `Euromillones sincronizado hasta ${res.latestDraw?.draw_date || ''} (${res.totalDraws} sorteos).`;
      showBanner(msg, 'success');
      onLotteriesChange();
    } catch (err) {
      showBanner(
        `Error al sincronizar Euromillones: ${err instanceof Error ? err.message : 'Error de red'}`,
        'error'
      );
    } finally {
      setIsAutoSyncing(false);
    }
  };

  const handleFetchCustomRemoteCsv = async () => {
    if (!remoteCsvUrl.trim()) {
      showBanner('Introduce la URL directa de un archivo .CSV válido.', 'error');
      return;
    }
    setIsAutoSyncing(true);
    try {
      const res = await fetchRemoteCustomCsv(remoteCsvUrl.trim());
      setFilename('remote_synced.csv');
      setCsvRawText(res.csvContent);
      runInspection(res.csvContent, 'remote_synced.csv');
      showBanner(`CSV remoto descargado (${res.linesCount} líneas). Revisa las columnas abajo y pulsa Confirmar e Importar.`, 'success');
    } catch (err) {
      showBanner(
        `Error al descargar CSV remoto: ${err instanceof Error ? err.message : 'URL inaccesible'}`,
        'error'
      );
    } finally {
      setIsAutoSyncing(false);
    }
  };

  const handleDownloadCsv = (content: string, downloadName: string) => {
    const blob = new Blob([content], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', downloadName);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const runInspection = (content: string, name: string) => {
    try {
      const insp = inspectCsvContent(content, name);
      setInspection(insp);

      if (insp.suggested_format) {
        setFormatMin(insp.suggested_format.minimum);
        setFormatMax(insp.suggested_format.maximum);
        setFormatCount(insp.suggested_format.numbers_drawn);
      }
      if (insp.earliest_draw_date) {
        setFormatEffectiveFrom(insp.earliest_draw_date);
      }

      const roles: Record<string, string> = {};
      for (const col of insp.columns) {
        const colLower = col.toLowerCase().trim();
        if (colLower === 'vacio' || colLower === '' || colLower.startsWith('unnamed') || colLower === 'empty') {
          roles[col] = 'ignore';
        } else if (insp.date_columns.includes(col) || colLower === 'fecha' || colLower.includes('date')) {
          roles[col] = 'date';
        } else if (insp.event_id_columns.includes(col)) {
          roles[col] = 'event-id';
        } else if (colLower.includes('comp') || colLower === 'c.' || colLower === 'c') {
          roles[col] = 'pool:complementario';
        } else if (colLower.includes('reintegro') || colLower === 'r.' || colLower === 'r') {
          roles[col] = 'pool:reintegro';
        } else if (
          colLower.includes('estrella') ||
          colLower.includes('bonus') ||
          colLower.includes('star') ||
          colLower.includes('clave')
        ) {
          roles[col] = 'pool:bonus';
        } else if (colLower.includes('joker')) {
          roles[col] = 'attribute';
        } else if (insp.number_columns.includes(col)) {
          roles[col] = 'pool:main';
        } else {
          roles[col] = 'attribute';
        }
      }
      setColumnRoles(roles);
      setImportFeedback(`Archivo "${name}" analizado con éxito (${insp.rows} filas detectadas).`);
    } catch (err: any) {
      setImportFeedback(`Error al analizar CSV: ${err.message}`);
    }
  };

  const handleImportCsv = () => {
    if (!csvRawText || !selectedLotteryId) {
      showBanner('Selecciona una lotería y carga un archivo CSV.', 'error');
      return;
    }

    const currentRules = availableRulesets.find((r) => r.version === selectedRulesetVersion) || availableRulesets[0];
    if (!currentRules) {
      showBanner('Configura o selecciona un formato de juego para esta lotería.', 'error');
      return;
    }

    setIsProcessing(true);
    try {
      const parsed = Papa.parse<Record<string, any>>(csvRawText, {
        header: true,
        skipEmptyLines: true,
        dynamicTyping: true,
      });

      const rows = parsed.data;
      const drawsToAdd: Draw[] = [];

      const mainCols = Object.entries(columnRoles)
        .filter(([_, role]) => role === 'pool:main')
        .map(([col]) => col);

      const bonusCols = Object.entries(columnRoles)
        .filter(([_, role]) => role === 'pool:bonus')
        .map(([col]) => col);

      const compCols = Object.entries(columnRoles)
        .filter(([_, role]) => role === 'pool:complementario' || role === 'pool:supplementary')
        .map(([col]) => col);

      const reintegroCols = Object.entries(columnRoles)
        .filter(([_, role]) => role === 'pool:reintegro')
        .map(([col]) => col);

      const attrCols = Object.entries(columnRoles)
        .filter(([_, role]) => role === 'attribute')
        .map(([col]) => col);

      const dateCol = Object.entries(columnRoles).find(([_, role]) => role === 'date')?.[0];
      const eventIdCol = Object.entries(columnRoles).find(([_, role]) => role === 'event-id')?.[0];
      const baseDate = new Date();

      for (let i = 0; i < rows.length; i++) {
        const row = rows[i];
        const eventId = eventIdCol && row[eventIdCol] != null ? String(row[eventIdCol]) : String(i + 1);

        let drawDate: string;
        if (dateCol && row[dateCol]) {
          const rawD = String(row[dateCol]);
          if (rawD.includes('/')) {
            const p = rawD.split('/');
            if (p.length === 3) {
              drawDate = `${p[2]}-${p[1].padStart(2, '0')}-${p[0].padStart(2, '0')}`;
            } else {
              drawDate = rawD;
            }
          } else {
            drawDate = rawD;
          }
        } else {
          const d = new Date(baseDate.getTime() - (rows.length - i) * 3.5 * 86400000);
          drawDate = d.toISOString().split('T')[0];
        }

        const mainNums: number[] = [];
        for (const c of mainCols) {
          const val = parseInt(String(row[c]), 10);
          if (!isNaN(val)) mainNums.push(val);
        }

        const bonusNums: number[] = [];
        for (const c of bonusCols) {
          const val = parseInt(String(row[c]), 10);
          if (!isNaN(val)) bonusNums.push(val);
        }

        const compNums: number[] = [];
        for (const c of compCols) {
          const val = parseInt(String(row[c]), 10);
          if (!isNaN(val)) compNums.push(val);
        }

        const reintegroNums: number[] = [];
        for (const c of reintegroCols) {
          const val = parseInt(String(row[c]), 10);
          if (!isNaN(val)) reintegroNums.push(val);
        }

        const poolNumbers: Record<string, number[]> = {
          main: mainNums.sort((a, b) => a - b),
        };
        if (bonusNums.length > 0) {
          const sortedBonus = bonusNums.sort((a, b) => a - b);
          poolNumbers['bonus'] = sortedBonus;
          poolNumbers['estrellas'] = sortedBonus;
          poolNumbers['stars'] = sortedBonus;
        }
        if (compNums.length > 0) {
          poolNumbers['complementario'] = compNums;
          if (!poolNumbers['supplementary']) {
            poolNumbers['supplementary'] = compNums;
          }
        }
        if (reintegroNums.length > 0) {
          poolNumbers['reintegro'] = reintegroNums;
          if (!poolNumbers['bonus']) {
            poolNumbers['bonus'] = reintegroNums;
          }
        }

        const attributes: Record<string, any> = {};
        for (const ac of attrCols) {
          if (row[ac] != null) attributes[ac.toLowerCase()] = row[ac];
        }

        drawsToAdd.push({
          draw_id: `${selectedLotteryId}_draw_${eventId}_${i}`,
          lottery_id: selectedLotteryId,
          ruleset_version: currentRules.version,
          draw_date: drawDate,
          event_id: eventId,
          pool_numbers: poolNumbers,
          attributes: Object.keys(attributes).length > 0 ? attributes : undefined,
        });
      }

      LottoStorage.addDraws(selectedLotteryId, drawsToAdd);

      const schemaProfile: CsvSchemaProfile = {
        lottery_id: selectedLotteryId,
        ruleset_version: currentRules.version,
        pool_columns: {
          main: mainCols,
          ...(bonusCols.length > 0 ? { bonus: bonusCols } : {}),
          ...(compCols.length > 0 ? { complementario: compCols } : {}),
          ...(reintegroCols.length > 0 ? { reintegro: reintegroCols } : {}),
        },
        date_column: dateCol || null,
        event_id_column: eventIdCol || null,
        session_column: null,
        draw_time_column: null,
        allowed_attribute_columns: attrCols,
        ignored_columns: [],
        chronological_order_confirmed: chronologyConfirmed,
      };
      LottoStorage.saveCsvProfile(schemaProfile);

      const lotteryName = lotteries.find((l) => l.lottery_id === selectedLotteryId)?.name || selectedLotteryId;
      const successMsg = `¡Éxito! Se importaron ${drawsToAdd.length} sorteos para "${lotteryName}". Todas las pestañas se han sincronizado.`;
      showBanner(successMsg, 'success');
      setImportFeedback(successMsg);
      setCsvRawText('');
      setInspection(null);
      onLotteriesChange();
    } catch (err: any) {
      showBanner(`Error durante la importación: ${err.message}`, 'error');
      setImportFeedback(`Error durante la importación: ${err.message}`);
    } finally {
      setIsProcessing(false);
    }
  };

  const hasDateColumn = Object.values(columnRoles).includes('date');

  return (
    <div className="space-y-8">
      {/* GLOBAL BANNER NOTIFICATION */}
      {bannerMessage && (
        <div
          className={`p-4 rounded-xl border flex items-center justify-between shadow-lg transition-all ${
            bannerMessage.type === 'success'
              ? 'bg-emerald-950/80 border-emerald-500/50 text-emerald-200'
              : bannerMessage.type === 'error'
              ? 'bg-red-950/80 border-red-500/50 text-red-200'
              : 'bg-indigo-950/80 border-indigo-500/50 text-indigo-200'
          }`}
        >
          <div className="flex items-center gap-3">
            {bannerMessage.type === 'success' ? (
              <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
            ) : bannerMessage.type === 'error' ? (
              <AlertTriangle className="w-5 h-5 text-red-400 shrink-0" />
            ) : (
              <Sparkles className="w-5 h-5 text-indigo-400 shrink-0" />
            )}
            <span className="text-xs font-medium">{bannerMessage.text}</span>
          </div>
          <button
            type="button"
            onClick={() => setBannerMessage(null)}
            className="text-xs px-2 py-1 rounded hover:bg-white/10 transition text-slate-300 ml-3 cursor-pointer"
          >
            ✕
          </button>
        </div>
      )}

      {/* CONFIRM DELETE MODAL */}
      {lotteryToDelete && (
        <div className="bg-red-950/90 border border-red-700 p-4 rounded-xl shadow-xl flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 text-xs text-red-200">
            <AlertTriangle className="w-5 h-5 text-red-400 shrink-0" />
            <span>
              ¿Estás seguro de que deseas eliminar permanentemente la lotería{' '}
              <strong className="text-white font-bold">{lotteryToDelete.name}</strong> y todos sus sorteos?
            </span>
          </div>
          <div className="flex items-center gap-2 self-end sm:self-auto">
            <button
              type="button"
              onClick={confirmDeleteLottery}
              className="px-3 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white font-semibold text-xs transition cursor-pointer"
            >
              Sí, eliminar
            </button>
            <button
              type="button"
              onClick={() => setLotteryToDelete(null)}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs transition cursor-pointer"
            >
              Cancelar
            </button>
          </div>
        </div>
      )}

      {/* SECCIÓN 1: REGISTRO Y GESTIÓN DE LOTERÍAS */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl space-y-6">
        <div className="flex items-center gap-2 border-b border-slate-700 pb-3">
          <Settings className="w-5 h-5 text-indigo-400" />
          <h3 className="text-base font-bold text-indigo-300">{t.configLotteriesSection}</h3>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Form Create/Edit */}
          <form onSubmit={handleLotterySubmit} className="space-y-4 bg-slate-900/60 p-5 rounded-xl border border-slate-800">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              {editingId ? t.editLottery : t.registerNewLottery}
            </h4>

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Nombre Oficial:</label>
              <input
                type="text"
                placeholder="Ej. Power Lotto National 5/50"
                value={lotteryName}
                onChange={(e) => setLotteryName(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500 font-medium"
              />
            </div>

            <div className="flex items-center gap-2">
              <button
                type="submit"
                className="bg-indigo-600 hover:bg-indigo-500 text-white font-medium px-4 py-2 rounded-lg text-xs transition flex items-center gap-1.5 shadow-md shadow-indigo-600/30 cursor-pointer"
              >
                <PlusCircle className="w-3.5 h-3.5" />
                <span>{editingId ? t.saveChanges : t.saveLottery}</span>
              </button>
              {editingId && (
                <button
                  type="button"
                  onClick={cancelEdit}
                  className="bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-2 rounded-lg text-xs transition cursor-pointer"
                >
                  {t.cancel}
                </button>
              )}
            </div>

            {lotteryFeedback && (
              <div className="text-xs text-emerald-400 bg-emerald-950/40 p-2.5 rounded-lg border border-emerald-800">
                {lotteryFeedback}
              </div>
            )}
          </form>

          {/* List of Lotteries */}
          <div className="space-y-2.5 max-h-60 overflow-y-auto pr-1">
            <div className="flex items-center justify-between gap-2 mb-2">
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                Loterías Registradas ({lotteries.length})
              </h4>
              <button
                type="button"
                onClick={() => setConfirmResetDefaults(true)}
                className="text-[11px] text-slate-400 hover:text-indigo-300 underline cursor-pointer"
                title="Restaurar manualmente las loterías iniciales de ejemplo"
              >
                Restaurar iniciales
              </button>
            </div>
            {confirmResetDefaults && (
              <div className="p-3 rounded-xl bg-amber-950/60 border border-amber-600/50 text-xs text-amber-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-2">
                <span>¿Restaurar las loterías y sorteos iniciales de fábrica?</span>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleConfirmResetDefaults}
                    className="px-2.5 py-1 rounded bg-amber-600 hover:bg-amber-500 text-white font-semibold cursor-pointer"
                  >
                    Restaurar
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmResetDefaults(false)}
                    className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                  >
                    Cancelar
                  </button>
                </div>
              </div>
            )}
            {lotteries.length === 0 ? (
              <div className="p-4 rounded-xl border border-dashed border-slate-700 text-xs text-slate-400 text-center">
                No hay loterías registradas. Crea una nueva a la izquierda o pulsa &ldquo;Restaurar iniciales&rdquo;.
              </div>
            ) : (
              lotteries.map((l) => {
                const d = LottoStorage.getDraws(l.lottery_id);
                const isSelected = l.lottery_id === selectedLotteryId;

              return (
                <div
                  key={l.lottery_id}
                  className={`p-3 rounded-xl border flex justify-between items-center text-xs transition ${
                    isSelected ? 'bg-indigo-950/70 border-indigo-500' : 'bg-slate-900/70 border-slate-800'
                  }`}
                >
                  <div>
                    <span className="font-bold text-white block">{l.name}</span>
                    <span className="text-[10px] text-slate-400 font-mono">
                      {d.length} sorteos • ID: {l.lottery_id}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onLotterySelect(l.lottery_id)}
                      className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-300 text-[11px] cursor-pointer"
                    >
                      Seleccionar
                    </button>
                    <button
                      type="button"
                      onClick={() => startEdit(l)}
                      className="p-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                      title="Editar"
                    >
                      <Edit2 className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => promptDelete(l)}
                      className="p-1 rounded bg-red-950/80 hover:bg-red-900 text-red-300 cursor-pointer"
                      title="Eliminar"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
              })
            )}
          </div>
        </div>
      </div>

      {/* SECCIÓN 2: FORMATO DEL SORTEO & REGLAS DEL JUEGO (POOL 1 & POOL 2) */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl space-y-6">
        <div className="flex items-center gap-2 border-b border-slate-700 pb-3">
          <Sliders className="w-5 h-5 text-indigo-400" />
          <h3 className="text-base font-bold text-indigo-300">{t.configFormatSection}</h3>
        </div>

        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-300">
              Lotería activa para configurar:{' '}
              <strong className="text-indigo-400">
                {lotteries.find((l) => l.lottery_id === selectedLotteryId)?.name || selectedLotteryId}
              </strong>
            </span>
            <div className="flex items-center gap-3">
              {availableRulesets.length > 0 && !showNewFormatSetup && (
                <button
                  type="button"
                  onClick={() => startEditFormat(availableRulesets[0])}
                  className="text-xs text-emerald-400 hover:text-emerald-300 underline cursor-pointer"
                >
                  Editar formato actual ({availableRulesets[0].version})
                </button>
              )}
              {availableRulesets.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setShowNewFormatSetup(!showNewFormatSetup);
                    setEditingRulesetVersion(null);
                  }}
                  className="text-xs text-indigo-400 hover:text-indigo-300 underline cursor-pointer"
                >
                  {showNewFormatSetup ? 'Ver formatos guardados' : '+ Crear nuevo formato'}
                </button>
              )}
            </div>
          </div>

          {!showNewFormatSetup && availableRulesets.length > 0 ? (
            <div className="bg-slate-900/70 p-4 rounded-xl border border-slate-800">
              <span className="text-xs text-slate-400 block mb-2">Formatos configurados para esta lotería:</span>
              <div className="space-y-2">
                {availableRulesets.map((r) => (
                  <div key={r.version} className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex justify-between items-center text-xs">
                    <div>
                      <div className="flex items-center gap-2">
                        <strong className="text-indigo-300 font-mono">Formato {r.version}</strong>
                        {r.version === selectedRulesetVersion && (
                          <span className="text-[10px] bg-emerald-950 text-emerald-300 border border-emerald-800 px-1.5 py-0.5 rounded font-bold">Activo</span>
                        )}
                      </div>
                      <span className="text-slate-400 block text-[11px] mt-0.5">
                        {r.pools.map((p) => `${p.numbers_drawn} bolas [${p.minimum}-${p.maximum}] (${p.pool_id})`).join(' + ')}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] text-slate-500 font-mono">Desde {r.effective_from}</span>
                      <button
                        type="button"
                        onClick={() => startEditFormat(r)}
                        className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-300 text-xs flex items-center gap-1 cursor-pointer"
                      >
                        <Edit2 className="w-3 h-3" />
                        <span>Editar</span>
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="bg-slate-900/80 p-5 rounded-xl border border-indigo-700/60 space-y-5">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-bold uppercase tracking-wider text-indigo-300">
                  {editingRulesetVersion
                    ? `Modificar Parámetros de ${editingRulesetVersion}`
                    : 'Parámetros del Pool Principal (Pool 1)'}
                </h4>
                {editingRulesetVersion && (
                  <span className="text-[11px] text-amber-400 bg-amber-950/60 px-2 py-0.5 rounded border border-amber-800">
                    Editando versión existente
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                <div>
                  <label className="block text-xs text-slate-300 mb-1">{t.lowestValidNumber}</label>
                  <input
                    type="number"
                    value={formatMin}
                    onChange={(e) => setFormatMin(parseInt(e.target.value, 10) || 0)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                  />
                </div>
                <div>
                  <label className="block text-xs text-slate-300 mb-1">{t.highestValidNumber}</label>
                  <input
                    type="number"
                    value={formatMax}
                    onChange={(e) => setFormatMax(parseInt(e.target.value, 10) || 1)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                  />
                </div>
                <div>
                  <label className="block text-xs text-slate-300 mb-1">{t.numbersPerDraw}</label>
                  <input
                    type="number"
                    value={formatCount}
                    onChange={(e) => setFormatCount(parseInt(e.target.value, 10) || 1)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                  />
                </div>
                <div>
                  <label className="block text-xs text-slate-300 mb-1">{t.effectiveFrom}</label>
                  <input
                    type="date"
                    value={formatEffectiveFrom}
                    onChange={(e) => setFormatEffectiveFrom(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                  />
                </div>
              </div>

              {/* SECOND POOL CONFIGURATION TOGGLE */}
              <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 space-y-4">
                <label className="flex items-center gap-2 text-xs font-bold text-amber-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enableSecondPool}
                    onChange={(e) => setEnableSecondPool(e.target.checked)}
                    className="rounded border-slate-700 text-amber-500 focus:ring-amber-500"
                  />
                  <Star className="w-4 h-4 fill-amber-400" />
                  <span>{t.enableSecondPool}</span>
                </label>

                {enableSecondPool && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2 border-t border-slate-850">
                    <div>
                      <label className="block text-xs text-slate-300 mb-1">{t.secondPoolMin}</label>
                      <input
                        type="number"
                        value={secondPoolMin}
                        onChange={(e) => setSecondPoolMin(parseInt(e.target.value, 10) || 1)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-300 mb-1">{t.secondPoolMax}</label>
                      <input
                        type="number"
                        value={secondPoolMax}
                        onChange={(e) => setSecondPoolMax(parseInt(e.target.value, 10) || 1)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-300 mb-1">{t.secondPoolCount}</label>
                      <input
                        type="number"
                        value={secondPoolCount}
                        onChange={(e) => setSecondPoolCount(parseInt(e.target.value, 10) || 1)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                      />
                    </div>
                  </div>
                )}
              </div>

              <label className="flex items-start gap-2.5 text-xs text-slate-300 cursor-pointer pt-2">
                <input
                  type="checkbox"
                  checked={formatConfirmed}
                  onChange={(e) => setFormatConfirmed(e.target.checked)}
                  className="mt-0.5 rounded border-slate-700 text-indigo-600 focus:ring-indigo-500"
                />
                <span>{t.rulesConfirmedCheckbox}</span>
              </label>

              <div className="flex flex-wrap items-center gap-3 pt-2">
                <button
                  type="button"
                  onClick={() => handleSaveFormat(false)}
                  className="bg-indigo-600 hover:bg-indigo-500 text-white font-medium px-4 py-2 rounded-lg text-xs transition shadow-md shadow-indigo-600/30 flex items-center gap-1.5 cursor-pointer"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>
                    {editingRulesetVersion
                      ? `Guardar cambios en ${editingRulesetVersion}`
                      : 'Guardar cambios del formato'}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => handleSaveFormat(true)}
                  className="bg-emerald-600 hover:bg-emerald-500 text-white font-medium px-4 py-2 rounded-lg text-xs transition shadow-md shadow-emerald-600/30 flex items-center gap-1.5 cursor-pointer"
                >
                  <PlusCircle className="w-3.5 h-3.5" />
                  <span>Guardar como nueva versión (v{availableRulesets.length + 1})</span>
                </button>

                {availableRulesets.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setShowNewFormatSetup(false);
                      setEditingRulesetVersion(null);
                    }}
                    className="bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-2 rounded-lg text-xs transition cursor-pointer"
                  >
                    Cancelar
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* SECCIÓN 3: SELECCIÓN E INGESTA DE ARCHIVOS CSV */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl space-y-6">
        <div className="flex items-center gap-2 border-b border-slate-700 pb-3">
          <UploadCloud className="w-5 h-5 text-indigo-400" />
          <h3 className="text-base font-bold text-indigo-300">{t.configCsvSection}</h3>
        </div>

        <div className="space-y-4">
          <div className="space-y-3">
            {/* Live Auto-Sync Panel */}
            <div className="bg-gradient-to-r from-emerald-950/50 via-slate-900 to-indigo-950/40 p-4 rounded-xl border border-emerald-500/40 space-y-3">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <span className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                    <Globe className="w-4 h-4 text-emerald-400" />
                    <span>Actualización Automática en Vivo (API Oficial + Respaldo CSV)</span>
                  </span>
                  <p className="text-[11px] text-slate-400 mt-0.5">
                    Sincroniza automáticamente los últimos sorteos publicados de Euromillones (sin CORS) o carga cualquier URL CSV externa.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleAutoSyncEuromillones}
                    disabled={isAutoSyncing}
                    className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-semibold px-3.5 py-2 rounded-lg text-xs transition flex items-center gap-1.5 shadow-md shadow-emerald-600/20 cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${isAutoSyncing ? 'animate-spin' : ''}`} />
                    <span>{isAutoSyncing ? 'Sincronizando...' : 'Sincronizar Euromillones Hoy'}</span>
                  </button>
                  <a
                    href="/api/sync/euromillones/download"
                    download="euromillones_actualizado.csv"
                    className="bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 font-medium px-3 py-2 rounded-lg text-xs transition flex items-center gap-1.5"
                  >
                    <Download className="w-3.5 h-3.5 text-emerald-400" />
                    <span>Descargar CSV Actualizado</span>
                  </a>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row gap-2 pt-2 border-t border-slate-800/80">
                <input
                  type="url"
                  value={remoteCsvUrl}
                  onChange={(e) => setRemoteCsvUrl(e.target.value)}
                  placeholder="Opcional: URL directa de otro archivo .CSV (ej. https://.../loteria.csv)"
                  className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500"
                />
                <button
                  type="button"
                  onClick={handleFetchCustomRemoteCsv}
                  disabled={isAutoSyncing || !remoteCsvUrl.trim()}
                  className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-medium px-3.5 py-1.5 rounded-lg text-xs transition cursor-pointer shrink-0"
                >
                  Cargar desde URL
                </button>
              </div>
            </div>

            <div className="space-y-2">
              <label className="block text-xs font-semibold text-slate-300">
                O selecciona archivo histórico local (.CSV):
              </label>
              <input
                type="file"
                accept=".csv"
                onChange={handleFileChange}
                className="w-full text-xs text-slate-400 file:mr-3 file:py-2 file:px-3.5 file:rounded-lg file:border-0 file:text-xs file:font-semibold file:bg-indigo-600 file:text-white hover:file:bg-indigo-500 cursor-pointer"
              />
            </div>

            {/* Quick-load & Download datasets from the repository */}
            <div className="bg-slate-900/60 p-4 rounded-xl border border-slate-700/70 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-300 flex items-center gap-1.5">
                  <FileSpreadsheet className="w-4 h-4 text-emerald-400" />
                  Conjuntos de Datos del Repositorio (Ejemplos Reales)
                </span>
                <span className="text-[10px] text-slate-500 font-mono">1-clic carga o descarga</span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-3">
                {/* Dataset 1: 5 bolas (lotto_history.csv) */}
                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex flex-col justify-between gap-2.5">
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-indigo-300 font-mono">lotto_history.csv</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800">5 / 50</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">
                      1,580 sorteos históricos reales del repositorio (5 números de 1 a 50).
                    </p>
                  </div>
                  <div className="flex items-center gap-2 pt-1 border-t border-slate-900">
                    <button
                      type="button"
                      onClick={handleLoadDemoCsv}
                      className="flex-1 bg-indigo-600 hover:bg-indigo-500 text-white font-medium py-1.5 px-2 rounded-lg text-xs transition flex items-center justify-center gap-1"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-amber-300" />
                      <span>{t.loadDemoCsv}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDownloadCsv(sampleCsvRaw, 'lotto_history.csv')}
                      className="bg-slate-800 hover:bg-slate-700 text-slate-300 py-1.5 px-2 rounded-lg text-xs transition flex items-center gap-1"
                      title="Descargar archivo CSV"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>CSV</span>
                    </button>
                  </div>
                </div>

                {/* Dataset 2: 6 bolas (ejemplo 6 de 50) */}
                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex flex-col justify-between gap-2.5">
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-emerald-300 font-mono">ejemplo_lotto_6_50.csv</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">6 / 50</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">
                      200 sorteos (6 números de 1 a 50) diseñado para la lotería 'ejemplo' de la BD.
                    </p>
                  </div>
                  <div className="flex items-center gap-2 pt-1 border-t border-slate-900">
                    <button
                      type="button"
                      onClick={handleLoadEjemplo6Csv}
                      className="flex-1 bg-emerald-600 hover:bg-emerald-500 text-white font-medium py-1.5 px-2 rounded-lg text-xs transition flex items-center justify-center gap-1"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-amber-300" />
                      <span>{t.loadEjemplo6Csv}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDownloadCsv(sampleEjemplo6Csv, 'ejemplo_lotto_6_50.csv')}
                      className="bg-slate-800 hover:bg-slate-700 text-slate-300 py-1.5 px-2 rounded-lg text-xs transition flex items-center gap-1"
                      title="Descargar archivo CSV"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>CSV</span>
                    </button>
                  </div>
                </div>

                {/* Dataset 3: 5+2 bolas (5/50 + 2/10 bonus) */}
                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex flex-col justify-between gap-2.5">
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-amber-300 font-mono">lotto_5_plus_2.csv</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-800">5+2 Demo</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">
                      250 sorteos con 5 bolas principales + 2 estrellas bonus (Euro/Powerball format).
                    </p>
                  </div>
                  <div className="flex items-center gap-2 pt-1 border-t border-slate-900">
                    <button
                      type="button"
                      onClick={handleLoad5Plus2Csv}
                      className="flex-1 bg-amber-600 hover:bg-amber-500 text-white font-medium py-1.5 px-2 rounded-lg text-xs transition flex items-center justify-center gap-1"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-white" />
                      <span>{t.load5Plus2Csv}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDownloadCsv(sample5Plus2Csv, 'lotto_5_plus_2.csv')}
                      className="bg-slate-800 hover:bg-slate-700 text-slate-300 py-1.5 px-2 rounded-lg text-xs transition flex items-center gap-1"
                      title="Descargar archivo CSV"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>CSV</span>
                    </button>
                  </div>
                </div>

                {/* Dataset 4: La Primitiva (6/49 + Complementario + Reintegro + Joker) */}
                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex flex-col justify-between gap-2.5">
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-rose-300 font-mono">primitiva_history.csv</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800">6/49+C+R</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">
                      1,652 sorteos oficiales (2013-2026): 6 bolas (1-49) + Complementario + Reintegro + Joker.
                    </p>
                  </div>
                  <div className="flex items-center gap-2 pt-1 border-t border-slate-900">
                    <button
                      type="button"
                      onClick={handleLoadPrimitivaCsv}
                      className="flex-1 bg-rose-600 hover:bg-rose-500 text-white font-medium py-1.5 px-2 rounded-lg text-xs transition flex items-center justify-center gap-1"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-white" />
                      <span>{t.loadPrimitivaCsv}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDownloadCsv(samplePrimitivaCsv, 'primitiva_history.csv')}
                      className="bg-slate-800 hover:bg-slate-700 text-slate-300 py-1.5 px-2 rounded-lg text-xs transition flex items-center gap-1"
                      title="Descargar archivo CSV"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>CSV</span>
                    </button>
                  </div>
                </div>

                {/* Dataset 5: Euromillones Oficial (5/50 + 2/12 Estrellas) */}
                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 flex flex-col justify-between gap-2.5">
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-sky-300 font-mono">euromillones_history.csv</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-800">5/50+2⭐</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">
                      1,995 sorteos oficiales (2004-2026): 5 bolas (1-50) + 2 Estrellas (1-12).
                    </p>
                  </div>
                  <div className="flex items-center gap-2 pt-1 border-t border-slate-900">
                    <button
                      type="button"
                      onClick={handleLoadEuromillonesCsv}
                      className="flex-1 bg-sky-600 hover:bg-sky-500 text-white font-medium py-1.5 px-2 rounded-lg text-xs transition flex items-center justify-center gap-1"
                    >
                      <Star className="w-3.5 h-3.5 text-yellow-300 fill-yellow-300" />
                      <span>{t.loadEuromillonesCsv}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDownloadCsv(sampleEuromillonesCsv, 'euromillones_history.csv')}
                      className="bg-slate-800 hover:bg-slate-700 text-slate-300 py-1.5 px-2 rounded-lg text-xs transition flex items-center gap-1"
                      title="Descargar archivo CSV"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>CSV</span>
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Inspection and Column Mapping */}
          {inspection && (
            <div className="bg-slate-900/80 p-5 rounded-xl border border-slate-700 space-y-4 mt-4">
              <h4 className="text-xs font-bold uppercase tracking-wider text-indigo-300">
                Mapeo de Columnas ({inspection.rows} sorteos detectados en "{filename}")
              </h4>

              <div className="space-y-2">
                {inspection.columns.map((column) => (
                  <div
                    key={column}
                    className="grid grid-cols-1 sm:grid-cols-2 gap-2 items-center bg-slate-950 p-2.5 rounded-lg border border-slate-800"
                  >
                    <div className="flex items-center gap-2">
                      <FileText className="w-3.5 h-3.5 text-indigo-400" />
                      <span className="text-xs font-mono text-slate-300">{column}</span>
                    </div>
                    <select
                      value={columnRoles[column] || 'attribute'}
                      onChange={(e) =>
                        setColumnRoles((prev) => ({ ...prev, [column]: e.target.value }))
                      }
                      className="bg-slate-900 border border-slate-700 rounded px-2.5 py-1 text-xs text-slate-200"
                    >
                      <option value="pool:main">Número sorteado (Pool Principal 1)</option>
                      <option value="pool:complementario">Número Complementario (C: 1-49)</option>
                      <option value="pool:reintegro">Número Reintegro (R: 0-9)</option>
                      <option value="pool:bonus">Número sorteado (Pool 2: Bonus / Estrellas)</option>
                      <option value="date">Fecha del sorteo</option>
                      <option value="event-id">Número o ID del sorteo</option>
                      <option value="attribute">Dato adicional / Joker (guardar en registro)</option>
                      <option value="ignore">Ignorar columna</option>
                    </select>
                  </div>
                ))}
              </div>

              {!hasDateColumn && (
                <label className="flex items-start gap-2 text-xs text-amber-300 bg-amber-950/40 p-3 rounded-lg border border-amber-900/60 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={chronologyConfirmed}
                    onChange={(e) => setChronologyConfirmed(e.target.checked)}
                    className="mt-0.5 rounded border-amber-700 text-amber-500"
                  />
                  <span>El archivo no incluye columna de fecha. Confirmo orden cronológico estricto.</span>
                </label>
              )}

              <button
                type="button"
                onClick={handleImportCsv}
                disabled={isProcessing}
                className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-medium px-5 py-2.5 rounded-lg text-xs transition shadow-md shadow-emerald-600/30 flex items-center gap-2"
              >
                <UploadCloud className="w-4 h-4" />
                <span>{isProcessing ? 'Procesando...' : t.importCsvBtn}</span>
              </button>
            </div>
          )}

          {importFeedback && (
            <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 font-mono text-xs text-slate-300 whitespace-pre-wrap">
              {importFeedback}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
