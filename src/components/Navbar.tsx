import React from 'react';
import { SupportedLocale, translations } from '../i18n/translations';
import { Activity, Globe } from 'lucide-react';

interface NavbarProps {
  currentLocale: SupportedLocale;
  onLocaleChange: (locale: SupportedLocale) => void;
}

export const Navbar: React.FC<NavbarProps> = ({ currentLocale, onLocaleChange }) => {
  const t = translations[currentLocale];

  return (
    <header className="border-b border-slate-700 bg-slate-800/80 backdrop-blur sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 py-3 sm:py-4 flex flex-col md:flex-row justify-between items-center gap-4">
        {/* Brand */}
        <div className="flex items-center space-x-3">
          <div className="bg-indigo-600 p-2 rounded-xl text-white font-bold text-2xl shadow-lg shadow-indigo-600/30 flex items-center justify-center">
            🧬
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
              {t.appTitle}
              <span className="text-xs font-semibold px-2 py-0.5 rounded bg-indigo-900/60 text-indigo-300 border border-indigo-700/50">
                v1.1
              </span>
            </h1>
            <p className="text-xs text-slate-400">{t.subtitle}</p>
          </div>
        </div>

        {/* Status indicator and Language Switcher */}
        <div className="flex items-center flex-wrap gap-3">
          <div className="flex items-center space-x-2 bg-slate-900/80 px-3 py-1.5 rounded-full text-xs border border-slate-700 shadow-inner">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse"></span>
            <Activity className="w-3.5 h-3.5 text-emerald-400" />
            <span className="text-slate-300 font-medium">{t.apiStatus}</span>
          </div>

          <div className="flex items-center space-x-1.5 bg-slate-900/80 px-2 py-1 rounded-lg border border-slate-700 text-xs">
            <Globe className="w-3.5 h-3.5 text-indigo-400 ml-1" />
            {(['es', 'en', 'fr', 'de'] as SupportedLocale[]).map((loc) => (
              <button
                key={loc}
                onClick={() => onLocaleChange(loc)}
                className={`px-2 py-0.5 rounded font-medium uppercase text-[11px] transition ${
                  currentLocale === loc
                    ? 'bg-indigo-600 text-white font-bold'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
                }`}
              >
                {loc}
              </button>
            ))}
          </div>
        </div>
      </div>
    </header>
  );
};
