import { useState, useEffect } from 'react';
import { SupportedLocale, translations } from './i18n/translations';
import { Lottery } from './types/lottery';
import { LottoStorage } from './services/storage';
import { syncEuromillonesLive } from './services/syncService';
import { Navbar } from './components/Navbar';
import { DashboardTab } from './components/Tabs/DashboardTab';
import { ChartsTab } from './components/Tabs/ChartsTab';
import { HistoryTab } from './components/Tabs/HistoryTab';
import { BacktestTab } from './components/Tabs/BacktestTab';
import { AlphaLabTab } from './components/Tabs/AlphaLabTab';
import { NeuralNetTab } from './components/Tabs/NeuralNetTab';
import { ConfigTab } from './components/Tabs/ConfigTab';
import { Sparkles, BarChart3, FileSpreadsheet, Settings, Target, FlaskConical, Network, RefreshCw, CheckCircle2 } from 'lucide-react';

export function App() {
  const [currentLocale, setCurrentLocale] = useState<SupportedLocale>('es');
  const [activeTab, setActiveTab] = useState<string>('dashboard');
  const [lotteries, setLotteries] = useState<Lottery[]>([]);
  const [selectedLotteryId, setSelectedLotteryId] = useState<string>('');
  const [isHydrating, setIsHydrating] = useState<boolean>(true);

  const [storageRevision, setStorageRevision] = useState<number>(0);
  const [syncNotice, setSyncNotice] = useState<string | null>(null);
  const [isAutoSyncing, setIsAutoSyncing] = useState<boolean>(false);

  const t = translations[currentLocale];

  const handleSelectLottery = (id: string) => {
    setSelectedLotteryId(id);
    LottoStorage.setSelectedLotteryId(id);
  };

  const syncLotteriesFromStorage = () => {
    const list = LottoStorage.getLotteries();
    setLotteries(list);
    if (list.length === 0) {
      setSelectedLotteryId('');
      LottoStorage.setSelectedLotteryId('');
      return;
    }
    const persistedSelected = LottoStorage.getSelectedLotteryId();
    const targetId = list.some((l) => l.lottery_id === selectedLotteryId)
      ? selectedLotteryId
      : list.some((l) => l.lottery_id === persistedSelected)
      ? persistedSelected
      : list[0].lottery_id;
    setSelectedLotteryId(targetId);
    LottoStorage.setSelectedLotteryId(targetId);
  };

  useEffect(() => {
    let mounted = true;

    (async () => {
      await LottoStorage.hydrateFromServer();
      if (!mounted) return;

      const list = LottoStorage.getLotteries();
      setLotteries(list);
      const initialId = LottoStorage.getSelectedLotteryId();
      setSelectedLotteryId(initialId);
      setIsHydrating(false);

      // Auto-sync Euromillones live draws ONLY if Euromillones has NOT been deleted by the user
      if (!LottoStorage.hasLottery('euromillones')) {
        return;
      }

      try {
        setIsAutoSyncing(true);
        const res = await syncEuromillonesLive({ skipIfDeleted: true });
        if (!mounted) return;
        if (res.addedCount > 0) {
          setStorageRevision((r) => r + 1);
          setSyncNotice(
            `CSV de Euromillones actualizado automáticamente: +${res.addedCount} sorteo(s) nuevo(s) (último: ${res.latestDraw?.draw_date || 'hoy'}).`
          );
        }
      } catch {
        // Silent fallback to persisted dataset if offline
      } finally {
        if (mounted) setIsAutoSyncing(false);
      }
    })();

    return () => {
      mounted = false;
    };
  }, []);

  const handleStorageOrRulesChange = () => {
    syncLotteriesFromStorage();
    setStorageRevision((r) => r + 1);
  };

  const tabs = [
    { id: 'dashboard', label: t.tabDashboard, icon: Sparkles },
    { id: 'alpha_lab', label: t.tabAlphaLab || '🧪 Alpha Lab', icon: FlaskConical },
    { id: 'neural_net', label: t.tabNeuralNet || '🧠 Red Neuronal (Ciclos & Ruido)', icon: Network },
    { id: 'backtest', label: t.tabBacktest, icon: Target },
    { id: 'charts', label: t.chartFrequencies ? t.tabCharts : '📈 Gráficas', icon: BarChart3 },
    { id: 'history', label: t.tabHistory, icon: FileSpreadsheet },
    { id: 'config', label: t.tabConfig, icon: Settings },
  ];

  return (
    <div className="bg-slate-900 text-slate-100 min-h-screen font-sans antialiased flex flex-col selection:bg-indigo-500 selection:text-white">
      {/* Top Navigation Header */}
      <Navbar currentLocale={currentLocale} onLocaleChange={setCurrentLocale} />

      {/* Main Application Container */}
      <main className="max-w-7xl mx-auto px-4 py-8 flex-grow w-full">
        {/* Background Live Sync Notification */}
        {(syncNotice || isAutoSyncing) && (
          <div className="mb-4 px-4 py-2.5 rounded-xl bg-emerald-950/70 border border-emerald-500/40 text-emerald-200 text-xs flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {isAutoSyncing ? (
                <RefreshCw className="w-4 h-4 text-emerald-400 animate-spin shrink-0" />
              ) : (
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              )}
              <span>
                {isAutoSyncing
                  ? 'Sincronizando resultados oficiales más recientes de Euromillones...'
                  : syncNotice}
              </span>
            </div>
            {syncNotice && (
              <button
                type="button"
                onClick={() => setSyncNotice(null)}
                className="text-emerald-300 hover:text-white px-2 py-0.5 rounded hover:bg-white/10 transition cursor-pointer"
              >
                ✕
              </button>
            )}
          </div>
        )}

        {/* Tab Navigation */}
        <div className="flex space-x-2 border-b border-slate-700/80 mb-8 overflow-x-auto pb-2 scrollbar-thin">
          {tabs.map((tab) => {
            const isActive = activeTab === tab.id;
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-4 py-2.5 font-medium text-sm rounded-xl transition whitespace-nowrap cursor-pointer flex items-center gap-2 ${
                  isActive
                    ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/30 font-semibold'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800'
                }`}
              >
                <Icon className={`w-4 h-4 ${isActive ? 'text-amber-300' : 'text-slate-400'}`} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {isHydrating ? (
          <div className="bg-slate-800/80 border border-slate-700 rounded-2xl p-10 text-center text-sm text-slate-300 flex items-center justify-center gap-3">
            <RefreshCw className="w-4 h-4 animate-spin text-indigo-400" />
            <span>Cargando datos persistidos...</span>
          </div>
        ) : lotteries.length === 0 && activeTab !== 'config' ? (
          <div className="bg-slate-800 border border-slate-700 rounded-2xl p-10 text-center space-y-4">
            <p className="text-slate-300 text-sm">
              No hay loterías activas registradas. Crea una nueva lotería o restaura las iniciales desde Configuración.
            </p>
            <button
              type="button"
              onClick={() => setActiveTab('config')}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold transition cursor-pointer"
            >
              Ir a Configuración
            </button>
          </div>
        ) : (
          <>
            {/* Dynamic Tab Views */}
            {activeTab === 'dashboard' && (
              <DashboardTab
                key={`dash_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
                onNavigateTab={setActiveTab}
              />
            )}

            {activeTab === 'charts' && (
              <ChartsTab
                key={`charts_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
              />
            )}

            {activeTab === 'alpha_lab' && (
              <AlphaLabTab
                key={`alpha_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
              />
            )}

            {activeTab === 'neural_net' && (
              <NeuralNetTab
                key={`neural_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
              />
            )}

            {activeTab === 'backtest' && (
              <BacktestTab
                key={`backtest_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
              />
            )}

            {activeTab === 'history' && (
              <HistoryTab
                key={`history_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
              />
            )}

            {activeTab === 'config' && (
              <ConfigTab
                key={`config_${selectedLotteryId}_${storageRevision}`}
                currentLocale={currentLocale}
                lotteries={lotteries}
                selectedLotteryId={selectedLotteryId}
                onLotterySelect={handleSelectLottery}
                onLotteriesChange={handleStorageOrRulesChange}
              />
            )}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800 py-4 text-center text-xs text-slate-500 bg-slate-950/60">
        {t.footerNote}
      </footer>
    </div>
  );
}

export default App;
