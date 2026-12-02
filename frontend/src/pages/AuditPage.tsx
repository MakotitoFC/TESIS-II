import React, { useEffect, useState } from 'react';
import { Download, RefreshCw } from 'lucide-react';
import { API_BASE, apiFetch } from '../api';
import { Lang, TRANSLATIONS } from '../i18n';

export const AuditPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].audit;
  const [items, setItems] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [summary, setSummary] = useState<any>({ by_module: {}, by_status: {} });
  const [moduleFilter, setModuleFilter] = useState('');
  const [actorFilter, setActorFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [search, setSearch] = useState('');
  const [err, setErr] = useState('');

  const buildQuery = () => {
    const p = new URLSearchParams();
    if (moduleFilter) p.set('module', moduleFilter);
    if (actorFilter) p.set('actor', actorFilter);
    if (statusFilter) p.set('status', statusFilter);
    if (search.trim()) p.set('q', search.trim());
    return p.toString();
  };

  const load = async () => {
    setErr('');
    try {
      const q = buildQuery();
      const res = await apiFetch<any>(`/api/audit?limit=150${q ? `&${q}` : ''}`);
      setItems(res.items || []);
      setTotal(res.total || 0);
      setSummary(res.summary || { by_module: {}, by_status: {} });
    } catch (e: any) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    load();
  }, [moduleFilter, actorFilter, statusFilter]);

  const exportUrl = (fmt: 'csv' | 'json') => {
    const q = buildQuery();
    return `${API_BASE}/api/audit/export?fmt=${fmt}${q ? `&${q}` : ''}`;
  };

  return (
    <div>
      <h1>{t.title}</h1>
      <p style={{ color: 'var(--text-muted)', marginBottom: '1rem' }}>{t.subtitle}</p>
      {err && <div className="err-banner">{err}</div>}

      <div className="card">
        <div className="row" style={{ justifyContent: 'space-between', marginBottom: '0.8rem' }}>
          <div className="row">
            <span className="badge">{t.totalEvents}: {total}</span>
            {Object.entries(summary.by_module || {}).slice(0, 6).map(([m, c]) => (
              <span key={m} className="badge">{m}: {String(c)}</span>
            ))}
          </div>
          <div className="row">
            <button type="button" className="btn" onClick={load}><RefreshCw size={14} /> {t.refresh}</button>
            <a className="btn" href={exportUrl('csv')}><Download size={14} /> {t.exportCsv}</a>
            <a className="btn" href={exportUrl('json')}><Download size={14} /> {t.exportJson}</a>
          </div>
        </div>

        <div className="row" style={{ marginBottom: '0.85rem' }}>
          <label>
            {t.filterModule}{' '}
            <select value={moduleFilter} onChange={(e) => setModuleFilter(e.target.value)}>
              <option value="">{t.all}</option>
              {['ui', 'chatbot', 'data', 'train', 'eval', 'explain', 'infer', 'tune', 'sim', 'report', 'streamlit'].map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
          <label>
            {t.filterActor}{' '}
            <select value={actorFilter} onChange={(e) => setActorFilter(e.target.value)}>
              <option value="">{t.all}</option>
              <option value="usuario">usuario</option>
              <option value="chatbot">chatbot</option>
              <option value="streamlit">streamlit</option>
              <option value="system">system</option>
            </select>
          </label>
          <label>
            {t.filterStatus}{' '}
            <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
              <option value="">{t.all}</option>
              <option value="ok">ok</option>
              <option value="error">error</option>
            </select>
          </label>
          <form
            className="row"
            onSubmit={(e) => {
              e.preventDefault();
              load();
            }}
          >
            <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder={t.search} size={26} />
          </form>
        </div>

        {items.length === 0 ? (
          <p style={{ color: 'var(--text-muted)' }}>{t.empty}</p>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table>
              <thead>
                <tr>
                  <th>{t.cols.id}</th>
                  <th>{t.cols.time}</th>
                  <th>{t.cols.actor}</th>
                  <th>{t.cols.action}</th>
                  <th>{t.cols.module}</th>
                  <th>{t.cols.status}</th>
                  <th>{t.cols.summary}</th>
                </tr>
              </thead>
              <tbody>
                {items.map((it) => (
                  <tr key={it.id}>
                    <td>#{it.id}</td>
                    <td style={{ whiteSpace: 'nowrap' }}>{it.timestamp}</td>
                    <td><code>{it.actor}</code></td>
                    <td><b>{it.action}</b></td>
                    <td><span className="badge">{it.module}</span></td>
                    <td><span className={`badge ${it.status === 'ok' ? 'ok' : 'error'}`}>{it.status}</span></td>
                    <td>{it.summary || it.path || '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
