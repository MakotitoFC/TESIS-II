import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  Droplets,
  FileText,
  Globe,
  Home,
  Moon,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
} from 'lucide-react';
import { apiFetch, apiJson, recordUiAudit } from './api';
import { ChatbotWidget } from './components/ChatbotWidget';
import { Lang, TRANSLATIONS, Theme } from './i18n';
import { AuditPage } from './pages/AuditPage';
import { DashboardPage } from './pages/DashboardPage';
import { DataPage } from './pages/DataPage';
import { EvalPage, ExplainPage, InferPage, ReportPage, TrainPage, TunePage } from './pages/MLPages';
import { SimPage } from './pages/SimPage';

const VALID_ROUTES = ['/', '/data', '/train', '/eval', '/explain', '/infer', '/tune', '/sim', '/report', '/audit'];

export const App: React.FC = () => {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem('ap03_theme') === 'dark' ? 'dark' : 'light'));
  const [lang, setLang] = useState<Lang>(() => (localStorage.getItem('ap03_lang') === 'en' ? 'en' : 'es'));
  const [route, setRoute] = useState<string>(() => {
    const p = window.location.pathname;
    return VALID_ROUTES.includes(p) ? p : '/';
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('ap03_theme', theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang;
    localStorage.setItem('ap03_lang', lang);
  }, [lang]);

  useEffect(() => {
    const onPop = () => {
      const p = window.location.pathname;
      setRoute(VALID_ROUTES.includes(p) ? p : '/');
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const navigate = (nextRoute: string) => {
    const target = VALID_ROUTES.includes(nextRoute) ? nextRoute : '/';
    if (target !== route) {
      window.history.pushState({}, '', target);
      setRoute(target);
      recordUiAudit('PAGE_VIEW', 'ui', `Navigate to ${target}`, { route: target });
    }
  };

  const startTrainingFromChat = async (model: string) => {
    const datasets = await apiFetch<Array<{ id: number }>>('/api/datasets');
    if (!datasets.length) throw new Error(lang === 'es' ? 'Primero carga un conjunto de datos.' : 'Load a dataset first.');
    await apiJson('/train/start', 'POST', {
      dataset_id: datasets[0].id,
      model,
      depth: 'sm_10',
      quick: true,
    });
    navigate('/train');
  };

  const changeTheme = (nextTheme: Theme, actor = 'usuario') => {
    setTheme(nextTheme);
    recordUiAudit('THEME_CHANGE', 'ui', `Theme switched to ${nextTheme}`, { theme: nextTheme }, actor);
  };

  const changeLang = (nextLang: Lang, actor = 'usuario') => {
    setLang(nextLang);
    recordUiAudit('LANG_CHANGE', 'ui', `Language switched to ${nextLang}`, { language: nextLang }, actor);
  };

  const t = TRANSLATIONS[lang];

  const navItems = [
    { path: '/', label: t.nav.dashboard, icon: <Home size={16} /> },
    { path: '/data', label: t.nav.data, icon: <Database size={16} /> },
    { path: '/train', label: t.nav.train, icon: <Cpu size={16} /> },
    { path: '/eval', label: t.nav.eval, icon: <BarChart3 size={16} /> },
    { path: '/explain', label: t.nav.explain, icon: <Sparkles size={16} /> },
    { path: '/infer', label: t.nav.infer, icon: <Activity size={16} /> },
    { path: '/tune', label: t.nav.tune, icon: <Sliders size={16} /> },
    { path: '/sim', label: t.nav.sim, icon: <Droplets size={16} /> },
    { path: '/report', label: t.nav.report, icon: <FileText size={16} /> },
    { path: '/audit', label: t.nav.audit, icon: <ShieldCheck size={16} /> },
  ];

  const renderPage = () => {
    switch (route) {
      case '/data': return <DataPage lang={lang} />;
      case '/train': return <TrainPage lang={lang} />;
      case '/eval': return <EvalPage lang={lang} />;
      case '/explain': return <ExplainPage lang={lang} />;
      case '/infer': return <InferPage lang={lang} />;
      case '/tune': return <TunePage lang={lang} />;
      case '/sim': return <SimPage lang={lang} />;
      case '/report': return <ReportPage lang={lang} />;
      case '/audit': return <AuditPage lang={lang} />;
      default: return <DashboardPage lang={lang} onNavigate={navigate} />;
    }
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-box">
          <div className="brand-title">{t.brand}</div>
          <div className="brand-sub">{t.subtitle}</div>
        </div>
        {navItems.map((item) => (
          <button
            key={item.path}
            type="button"
            className={`nav-btn ${route === item.path ? 'active' : ''}`}
            onClick={() => navigate(item.path)}
          >
            {item.icon}
            <span>{item.label}</span>
          </button>
        ))}
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ fontWeight: 600, fontSize: '0.95rem', color: 'var(--text-muted)' }}>
            {navItems.find((n) => n.path === route)?.label}
          </div>

          <div className="topbar-controls">
            {/* Switch Modo Claro / Oscuro */}
            <div className="switch-group" title={t.controls.themeLabel}>
              <Sun size={15} />
              <span style={{ fontSize: '0.78rem' }}>{t.controls.light}</span>
              <button
                type="button"
                role="switch"
                aria-checked={theme === 'dark'}
                aria-label={t.controls.themeLabel}
                className={`toggle-switch ${theme === 'dark' ? 'on' : ''}`}
                onClick={() => changeTheme(theme === 'dark' ? 'light' : 'dark')}
              >
                <span className="toggle-knob" />
              </button>
              <span style={{ fontSize: '0.78rem' }}>{t.controls.dark}</span>
              <Moon size={15} />
            </div>

            {/* Switch Bilingüe ES / EN */}
            <div className="switch-group" title={t.controls.langLabel}>
              <Globe size={15} />
              <button
                type="button"
                className={`lang-pill ${lang === 'es' ? 'active' : ''}`}
                onClick={() => changeLang('es')}
              >
                {t.controls.spanish}
              </button>
              <button
                type="button"
                className={`lang-pill ${lang === 'en' ? 'active' : ''}`}
                onClick={() => changeLang('en')}
              >
                {t.controls.english}
              </button>
            </div>
          </div>
        </header>

        <main className="content">{renderPage()}</main>
      </div>

      <ChatbotWidget
        lang={lang}
        theme={theme}
        currentRoute={route}
        onSetTheme={changeTheme}
        onSetLang={changeLang}
        onNavigate={navigate}
        onStartTraining={startTrainingFromChat}
      />
    </div>
  );
};
