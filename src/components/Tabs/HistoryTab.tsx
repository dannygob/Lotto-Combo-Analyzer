import React, { useState, useEffect } from 'react';
import { Lottery, Draw } from '../../types/lottery';
import { SupportedLocale, translations } from '../../i18n/translations';
import { LottoStorage } from '../../services/storage';
import { syncEuromillonesLive, getLastEuromillonesSyncInfo } from '../../services/syncService';
import { LottoBall } from '../LottoBall';
import { TabPdfButton } from '../Reports/TabReportsPanel';
import { buildHistoryTabReport } from '../../services/tabReportService';
import { downloadSingleTabPdf } from '../../services/pdfReportGenerator';
import {
  Search,
  ChevronLeft,
  ChevronRight,
  Download,
  ArrowUpDown,
  FileSpreadsheet,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';

interface HistoryTabProps {
  currentLocale: SupportedLocale;
  lotteries: Lottery[];
  selectedLotteryId: string;
  onLotterySelect: (id: string) => void;
}

export const HistoryTab: React.FC<HistoryTabProps> = ({
  currentLocale,
  lotteries,
  selectedLotteryId,
  onLotterySelect,
}) => {
  const t = translations[currentLocale];
  const [draws, setDraws] = useState<Draw[]>([]);
  const [searchTerm, setSearchTerm] = useState('');
  const [sortOrder, setSortOrder] = useState<'newest' | 'oldest' | 'sum-high' | 'sum-low'>('newest');
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [selectedDraw, setSelectedDraw] = useState<Draw | null>(null);
  const [isSyncing, setIsSyncing] = useState(false);
  const [syncMessage, setSyncMessage] = useState<{ text: string; type: 'success' | 'error' } | null>(null);

  useEffect(() => {
    if (selectedLotteryId) {
      const d = LottoStorage.getDraws(selectedLotteryId);
      setDraws(d);
      setCurrentPage(1);
      setSelectedDraw(d.length > 0 ? d[d.length - 1] : null);
    } else {
      setDraws([]);
      setSelectedDraw(null);
    }
  }, [selectedLotteryId]);

  const handleAutoSyncEuromillones = async () => {
    if (!LottoStorage.hasLottery('euromillones')) {
      setSyncMessage({
        type: 'error',
        text: 'La lotería "Euromillones" fue eliminada. Puedes restaurarla desde Configuración > Restaurar iniciales.',
      });
      return;
    }
    setIsSyncing(true);
    setSyncMessage(null);
    try {
      const res = await syncEuromillonesLive({ skipIfDeleted: true });
      if (selectedLotteryId !== 'euromillones') {
        onLotterySelect('euromillones');
      }
      const updated = LottoStorage.getDraws('euromillones');
      setDraws(updated);
      setSelectedDraw(updated.length > 0 ? updated[updated.length - 1] : null);
      setSyncMessage({
        type: 'success',
        text:
          res.addedCount > 0
            ? `¡Actualizado! Se agregaron ${res.addedCount} sorteos nuevos (último: ${res.latestDraw?.draw_date || ''}). Total: ${updated.length} sorteos.`
            : `El histórico ya está al día (${res.latestDraw?.draw_date || 'actualizado'}). Fuente: ${res.source}. Total: ${updated.length} sorteos.`,
      });
    } catch (err) {
      setSyncMessage({
        type: 'error',
        text: `No se pudo sincronizar en vivo: ${err instanceof Error ? err.message : 'Error de red'}`,
      });
    } finally {
      setIsSyncing(false);
    }
  };

  // Filtering & Sorting
  const filteredDraws = draws
    .filter((d) => {
      const term = searchTerm.trim().toLowerCase();
      if (!term) return true;
      const matchesEvent = d.event_id?.toLowerCase().includes(term);
      const matchesDate = d.draw_date?.includes(term);
      const allNums = [
        ...(d.pool_numbers['main'] || []),
        ...(d.pool_numbers['bonus'] || []),
      ];
      const matchesNum = allNums.some((n) => String(n) === term);
      return matchesEvent || matchesDate || matchesNum;
    })
    .sort((a, b) => {
      const sumA = (a.pool_numbers['main'] || []).reduce((acc, n) => acc + n, 0);
      const sumB = (b.pool_numbers['main'] || []).reduce((acc, n) => acc + n, 0);

      if (sortOrder === 'newest') {
        return (b.draw_date || '').localeCompare(a.draw_date || '') || Number(b.event_id) - Number(a.event_id);
      }
      if (sortOrder === 'oldest') {
        return (a.draw_date || '').localeCompare(b.draw_date || '') || Number(a.event_id) - Number(b.event_id);
      }
      if (sortOrder === 'sum-high') return sumB - sumA;
      if (sortOrder === 'sum-low') return sumA - sumB;
      return 0;
    });

  const totalPages = Math.max(1, Math.ceil(filteredDraws.length / pageSize));
  const displayedDraws = filteredDraws.slice((currentPage - 1) * pageSize, currentPage * pageSize);

  const exportCsv = () => {
    if (filteredDraws.length === 0) return;
    const hasBonus = filteredDraws.some((d) => (d.pool_numbers['bonus'] || []).length > 0);
    const hasComp = filteredDraws.some((d) => (d.pool_numbers['complementario'] || []).length > 0);
    const firstMainLen = (filteredDraws[0].pool_numbers['main'] || []).length || 5;
    const firstBonusLen = (filteredDraws[0].pool_numbers['bonus'] || []).length;

    const mainHeaders = Array.from({ length: firstMainLen }, (_, idx) => `Bola ${idx + 1}`);
    const extraHeaders: string[] = [];
    if (hasComp) extraHeaders.push('Complementario');
    if (hasBonus) {
      for (let i = 0; i < Math.max(1, firstBonusLen); i++) {
        extraHeaders.push(selectedLotteryId === 'euromillones' ? `Estrella ${i + 1}` : `Extra ${i + 1}`);
      }
    }

    const headers = ['Fecha', ...mainHeaders, ...extraHeaders, 'Suma'];
    const rows = filteredDraws.map((d) => {
      const m = d.pool_numbers['main'] || [];
      const sum = m.reduce((acc, n) => acc + n, 0);
      const extras: (number | string)[] = [];
      if (hasComp) extras.push(d.pool_numbers['complementario']?.[0] ?? '');
      if (hasBonus) {
        const b = d.pool_numbers['bonus'] || [];
        for (let i = 0; i < Math.max(1, firstBonusLen); i++) {
          extras.push(b[i] ?? '');
        }
      }
      return [d.draw_date, ...m, ...extras, sum].join(',');
    });
    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `${selectedLotteryId}_historial_actualizado.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const syncInfo = getLastEuromillonesSyncInfo();

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl space-y-4">
        <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
          <div>
            <h2 className="text-xl font-bold text-white flex items-center gap-2">
              <FileSpreadsheet className="w-6 h-6 text-indigo-400" />
              <span>{t.historyTitle}</span>
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              {draws.length} {t.totalRegisteredDraws} • Filtros dinámicos, sincronización en vivo y exportación
              {selectedLotteryId === 'euromillones' && syncInfo.syncedAt && (
                <span className="ml-2 text-emerald-400 font-mono">
                  (Última sincro: {new Date(syncInfo.syncedAt).toLocaleString()})
                </span>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 w-full md:w-auto">
            <select
              value={selectedLotteryId}
              onChange={(e) => onLotterySelect(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3.5 py-2 text-xs text-white focus:outline-none focus:border-indigo-500 font-medium"
            >
              {lotteries.map((l) => (
                <option key={l.lottery_id} value={l.lottery_id}>
                  {l.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={handleAutoSyncEuromillones}
              disabled={isSyncing}
              className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-semibold px-3.5 py-2 rounded-lg text-xs transition flex items-center gap-1.5 shadow-md shadow-emerald-600/20 cursor-pointer"
              title="Descarga los últimos sorteos oficiales de Euromillones automáticamente y actualiza el CSV"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isSyncing ? 'animate-spin' : ''}`} />
              <span>{isSyncing ? 'Sincronizando...' : 'Actualizar CSV Euromillones'}</span>
            </button>

            <button
              type="button"
              onClick={exportCsv}
              disabled={filteredDraws.length === 0}
              className="bg-slate-700 hover:bg-slate-600 disabled:opacity-40 text-white font-medium px-4 py-2 rounded-lg text-xs transition flex items-center gap-1.5 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{t.exportCsv}</span>
            </button>

            <TabPdfButton
              label="PDF Historial (Top 5)"
              disabled={draws.length === 0}
              onGenerate={() => {
                const activeLottery = lotteries.find((l) => l.lottery_id === selectedLotteryId);
                if (!activeLottery) return;
                const rules = LottoStorage.getRulesets(selectedLotteryId);
                const activeRuleset = rules[0] || {
                  lottery_id: selectedLotteryId,
                  version: 'v1',
                  effective_from: '2020-01-01',
                  pools: [{ pool_id: 'main', kind: 'primary', minimum: 1, maximum: 50, numbers_drawn: 5, allow_replacement: false }],
                };
                const rep = buildHistoryTabReport({
                  lottery: activeLottery,
                  draws,
                  ruleset: activeRuleset,
                });
                downloadSingleTabPdf(rep);
              }}
            />
          </div>
        </div>

        {syncMessage && (
          <div
            className={`p-3 rounded-xl border text-xs flex items-center gap-2 ${
              syncMessage.type === 'success'
                ? 'bg-emerald-950/60 border-emerald-500/40 text-emerald-200'
                : 'bg-rose-950/60 border-rose-500/40 text-rose-200'
            }`}
          >
            {syncMessage.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            ) : (
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            )}
            <span>{syncMessage.text}</span>
          </div>
        )}
      </div>

      {/* Main Container: Inspector & History Table */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Draw Inspector Details Card */}
        {selectedDraw && (
          <div className="lg:col-span-1 bg-slate-800 border border-slate-700 rounded-2xl p-5 shadow-xl space-y-4 self-start">
            <div className="flex items-center justify-between border-b border-slate-700/80 pb-3">
              <span className="text-xs font-bold uppercase tracking-wider text-indigo-400">
                {t.drawInspector}
              </span>
              <span className="text-xs font-mono font-bold text-white bg-indigo-950 px-2 py-0.5 rounded border border-indigo-700">
                #{selectedDraw.event_id}
              </span>
            </div>

            <div className="space-y-3 font-mono text-xs">
              <div className="flex justify-between text-slate-300">
                <span className="text-slate-500">Fecha:</span>
                <span className="font-semibold text-slate-100">{selectedDraw.draw_date}</span>
              </div>

              <div>
                <span className="text-slate-500 block mb-1.5">Bolas Sorteador Principal:</span>
                <div className="flex flex-wrap gap-1.5">
                  {(selectedDraw.pool_numbers['main'] || []).map((n) => (
                    <LottoBall key={n} number={n} kind="primary" size="sm" />
                  ))}
                </div>
              </div>

              {(selectedDraw.pool_numbers['complementario'] || []).length > 0 && (
                <div>
                  <span className="text-slate-500 block mb-1.5">Complementario (C):</span>
                  <div className="flex items-center gap-1.5">
                    {selectedDraw.pool_numbers['complementario'].map((n) => (
                      <LottoBall key={`c-${n}`} number={n} kind="supplementary" size="sm" />
                    ))}
                    <span className="text-[10px] uppercase font-bold text-emerald-400 bg-emerald-950/80 px-1.5 py-0.5 rounded border border-emerald-800">
                      C
                    </span>
                  </div>
                </div>
              )}

              {(selectedDraw.pool_numbers['reintegro'] || []).length > 0 && (
                <div>
                  <span className="text-slate-500 block mb-1.5">Reintegro (R):</span>
                  <div className="flex items-center gap-1.5">
                    {selectedDraw.pool_numbers['reintegro'].map((n) => (
                      <LottoBall key={`r-${n}`} number={n} kind="reintegro" size="sm" />
                    ))}
                    <span className="text-[10px] uppercase font-bold text-rose-400 bg-rose-950/80 px-1.5 py-0.5 rounded border border-rose-800">
                      R
                    </span>
                  </div>
                </div>
              )}

              {selectedDraw.attributes?.joker && (
                <div className="flex justify-between text-slate-300">
                  <span className="text-slate-500">Joker:</span>
                  <span className="font-semibold text-amber-300 font-mono tracking-wider">{selectedDraw.attributes.joker}</span>
                </div>
              )}

              {(selectedDraw.pool_numbers['bonus'] || []).length > 0 && !(selectedDraw.pool_numbers['reintegro']?.length) && (
                <div>
                  <span className="text-slate-500 block mb-1.5">Bolas Suplementarias:</span>
                  <div className="flex flex-wrap gap-1.5">
                    {selectedDraw.pool_numbers['bonus'].map((n) => (
                      <LottoBall key={n} number={n} kind="bonus" size="sm" />
                    ))}
                  </div>
                </div>
              )}

              {/* Calculated properties */}
              {(() => {
                const nums = selectedDraw.pool_numbers['main'] || [];
                const sum = nums.reduce((a, b) => a + b, 0);
                const evens = nums.filter((n) => n % 2 === 0).length;
                const odds = nums.length - evens;
                const min = Math.min(...nums, 0);
                const max = Math.max(...nums, 0);

                return (
                  <div className="pt-3 border-t border-slate-700/60 space-y-2">
                    <div className="flex justify-between">
                      <span className="text-slate-500">Suma total:</span>
                      <strong className="text-indigo-300">{sum}</strong>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Razón Par / Impar:</span>
                      <span className="text-slate-200">
                        {evens} pares / {odds} impares
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Rango (Max - Min):</span>
                      <span className="text-slate-200">{max - min}</span>
                    </div>
                  </div>
                );
              })()}
            </div>
          </div>
        )}

        {/* Draws Table */}
        <div className={`${selectedDraw ? 'lg:col-span-3' : 'lg:col-span-4'} bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl space-y-4`}>
          {/* Search & Sort Toolbars */}
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
            <div className="relative w-full sm:w-72">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => {
                  setSearchTerm(e.target.value);
                  setCurrentPage(1);
                }}
                placeholder={t.searchHistoryPlaceholder}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg pl-9 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-indigo-500"
              />
            </div>

            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1.5 text-xs bg-slate-900 border border-slate-700 px-2.5 py-1 rounded-lg">
                <ArrowUpDown className="w-3.5 h-3.5 text-slate-400" />
                <select
                  value={sortOrder}
                  onChange={(e: any) => setSortOrder(e.target.value)}
                  className="bg-transparent text-slate-200 text-xs outline-none cursor-pointer"
                >
                  <option value="newest">Más recientes primero</option>
                  <option value="oldest">Más antiguos primero</option>
                  <option value="sum-high">Mayor suma primero</option>
                  <option value="sum-low">Menor suma primero</option>
                </select>
              </div>

              <select
                value={pageSize}
                onChange={(e) => {
                  setPageSize(parseInt(e.target.value, 10));
                  setCurrentPage(1);
                }}
                className="bg-slate-900 border border-slate-700 text-slate-200 text-xs rounded-lg px-2 py-1 outline-none"
              >
                <option value={20}>20 filas</option>
                <option value={50}>50 filas</option>
                <option value={100}>100 filas</option>
              </select>
            </div>
          </div>

          {/* Table */}
          {displayedDraws.length === 0 ? (
            <p className="text-slate-500 text-sm italic py-8 text-center">
              No se encontraron sorteos que coincidan con los criterios de búsqueda.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-700 text-slate-400 font-semibold bg-slate-900/50">
                    <th className="py-2.5 px-3"># Sorteo</th>
                    <th className="py-2.5 px-3">Fecha</th>
                    <th className="py-2.5 px-3">Bolas Sorteador Principal</th>
                    <th className="py-2.5 px-3 text-right">Suma</th>
                    <th className="py-2.5 px-3 text-right">Par / Impar</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 font-mono">
                  {displayedDraws.map((d) => {
                    const mainNums = d.pool_numbers['main'] || [];
                    const bonusNums = d.pool_numbers['bonus'] || [];
                    const sum = mainNums.reduce((a, b) => a + b, 0);
                    const evens = mainNums.filter((n) => n % 2 === 0).length;
                    const odds = mainNums.length - evens;
                    const isSelected = selectedDraw?.draw_id === d.draw_id;

                    return (
                      <tr
                        key={d.draw_id}
                        onClick={() => setSelectedDraw(d)}
                        className={`cursor-pointer transition ${
                          isSelected ? 'bg-indigo-950/60' : 'hover:bg-slate-750/50'
                        }`}
                      >
                        <td className="py-2.5 px-3 font-bold text-indigo-400">#{d.event_id}</td>
                        <td className="py-2.5 px-3 text-slate-400">{d.draw_date}</td>
                        <td className="py-2.5 px-3">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            {mainNums.map((num, idx) => (
                              <LottoBall key={`m-${idx}`} number={num} kind="primary" size="sm" />
                            ))}
                            {d.pool_numbers['complementario']?.length > 0 && (
                              <div className="flex items-center gap-1 pl-2 border-l border-slate-750 ml-1">
                                {d.pool_numbers['complementario'].map((num, idx) => (
                                  <LottoBall key={`c-${idx}`} number={num} kind="supplementary" size="sm" />
                                ))}
                                <span className="text-[9px] uppercase font-bold text-emerald-400 bg-emerald-950 px-1 py-0.5 rounded border border-emerald-800">
                                  C
                                </span>
                              </div>
                            )}
                            {d.pool_numbers['reintegro']?.length > 0 && (
                              <div className="flex items-center gap-1 pl-1.5 border-l border-slate-750 ml-1">
                                {d.pool_numbers['reintegro'].map((num, idx) => (
                                  <LottoBall key={`r-${idx}`} number={num} kind="reintegro" size="sm" />
                                ))}
                                <span className="text-[9px] uppercase font-bold text-rose-400 bg-rose-950 px-1 py-0.5 rounded border border-rose-800">
                                  R
                                </span>
                              </div>
                            )}
                            {bonusNums.length > 0 && !d.pool_numbers['reintegro']?.length && (
                              <div className="flex items-center gap-1 pl-2 border-l border-slate-700 ml-1">
                                {bonusNums.map((num, idx) => (
                                  <LottoBall key={`b-${idx}`} number={num} kind="bonus" size="sm" />
                                ))}
                              </div>
                            )}
                          </div>
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-200 font-bold">{sum}</td>
                        <td className="py-2.5 px-3 text-right text-slate-400">
                          {evens}P / {odds}I
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="flex justify-between items-center pt-3 border-t border-slate-700/60 text-xs text-slate-400">
              <span>
                Página {currentPage} de {totalPages} ({filteredDraws.length} resultados)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={currentPage <= 1}
                  onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                  className="p-1.5 rounded-md bg-slate-700 hover:bg-slate-600 disabled:opacity-40 text-white transition cursor-pointer"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  disabled={currentPage >= totalPages}
                  onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                  className="p-1.5 rounded-md bg-slate-700 hover:bg-slate-600 disabled:opacity-40 text-white transition cursor-pointer"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
