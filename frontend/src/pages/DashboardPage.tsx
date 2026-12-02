import React, { useEffect, useState } from 'react';
import { Database, Activity, Cpu, HardDrive, ShieldCheck } from 'lucide-react';
import { apiFetch, apiJson } from '../api';
import { Lang, TRANSLATIONS } from '../i18n';

interface Props {
  lang: Lang;
  onNavigate: (route: string) => void;
}

export const DashboardPage: React.FC<Props> = ({ lang, onNavigate }) => {
  const t = TRANSLATIONS[lang].dashboard;
  const [ov, setOv] = useState<any>(null);
  const [msg, setMsg] = useState<string>('');
  const [err, setErr] = useState<string>('');
  const [loadingSample, setLoadingSample] = useState(false);

  const load = () => {
    apiFetch('/api/overview').then(setOv).catch((e) => setErr(e.message));
  };

  useEffect(() => {
    load();
    const id = setInterval(load, 8000);
    return () => clearInterval(id);
  }, []);

  const loadSample = async () => {
    setLoadingSample(true);
    setMsg('');
    setErr('');
    try {
      const r = await apiJson('/api/sample-dataset/load', 'POST');
      setMsg(`${t.sampleLoaded} (#${r.id})`);
      load();
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoadingSample(false);
    }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      <p style={{ color: 'var(--text-muted)', marginBottom: '1rem' }}>{t.lead}</p>
      <div className="warn-banner">{t.provenanceNote}</div>

      {err && <div className="err-banner">{err}</div>}
      {msg && <div className="good-banner" style={{ marginBottom: '1rem' }}>{msg}</div>}

      {ov && (
        <>
          <h3>{t.healthTitle}</h3>
          <div className="grid-cards">
            <div className="stat-card">
              <div className="stat-label"><HardDrive size={14} style={{ verticalAlign: 'middle' }} /> {t.ramApp}</div>
              <div className="stat-value">{ov.health.app_ram_mb} MB</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">{t.ramSys}</div>
              <div className="stat-value">{ov.health.system_ram_used_pct}%</div>
            </div>
            <div className="stat-card">
              <div className="stat-label"><Cpu size={14} style={{ verticalAlign: 'middle' }} /> {t.cpu}</div>
              <div className="stat-value">{ov.health.cpu_pct}%</div>
            </div>
            <div className="stat-card">
              <div className="stat-label"><Database size={14} style={{ verticalAlign: 'middle' }} /> {t.dbEngine}</div>
              <div className="stat-value" style={{ fontSize: '1.15rem', textTransform: 'uppercase' }}>
                {ov.database.engine}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label"><Activity size={14} style={{ verticalAlign: 'middle' }} /> {t.jobStatus}</div>
              <div className="stat-value" style={{ fontSize: '1.1rem' }}>
                {ov.health.job || t.idle}
              </div>
            </div>
          </div>

          <h3>{t.countsTitle}</h3>
          <div className="grid-cards">
            <div className="stat-card"><div className="stat-label">{t.datasets}</div><div className="stat-value">{ov.counts.datasets}</div></div>
            <div className="stat-card"><div className="stat-label">{t.trains}</div><div className="stat-value">{ov.counts.trains}</div></div>
            <div className="stat-card"><div className="stat-label">{t.evals}</div><div className="stat-value">{ov.counts.evals}</div></div>
            <div className="stat-card"><div className="stat-label">{t.sims}</div><div className="stat-value">{ov.counts.sims}</div></div>
            <div className="stat-card"><div className="stat-label">{t.reports}</div><div className="stat-value">{ov.counts.reports}</div></div>
            <div className="stat-card"><div className="stat-label"><ShieldCheck size={14} style={{ verticalAlign: 'middle' }} /> {t.auditLogs}</div><div className="stat-value">{ov.counts.audit_logs}</div></div>
          </div>
        </>
      )}

      <div className="card">
        <h3>{t.quickActions}</h3>
        <div className="row">
          <button type="button" className="btn btn-primary" onClick={loadSample} disabled={loadingSample}>
            {t.loadSampleBtn}
          </button>
          <button type="button" className="btn" onClick={() => onNavigate('/sim')}>
            {t.openSim}
          </button>
          <button type="button" className="btn" onClick={() => onNavigate('/audit')}>
            {t.openAudit}
          </button>
        </div>
      </div>
    </div>
  );
};
