import React, { useEffect, useState } from 'react';
import { API_BASE, apiFetch, apiJson } from '../api';
import { SimpleLineChart } from '../components/SimpleChart';
import { Lang, TRANSLATIONS } from '../i18n';

export const DataPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].data;
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<any>(null);
  const [stats, setStats] = useState<any>(null);
  const [cleaning, setCleaning] = useState<any>(null);
  const [series, setSeries] = useState<any>(null);
  const [varName, setVarName] = useState('sm_10');
  const [file, setFile] = useState<File | null>(null);
  const [nasa, setNasa] = useState({ lat: '-35.0', lon: '-71.2', start: '20240101', end: '20240331', station: 'EST-1' });
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);

  const loadList = async () => {
    try {
      const ds = await apiFetch<any[]>('/api/datasets');
      setDatasets(ds);
      if (ds.length && !selectedId) setSelectedId(ds[0].id);
    } catch (e: any) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    loadList();
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setErr('');
    apiFetch(`/api/datasets/${selectedId}`)
      .then((d) => {
        setDetail(d);
        const st = d.stations?.[0]?.code;
        if (st) {
          apiFetch(`/data/${selectedId}/series?station=${encodeURIComponent(st)}&var=${varName}&max_points=400`)
            .then(setSeries)
            .catch(() => setSeries(null));
        }
      })
      .catch((e) => setErr(e.message));
    apiFetch(`/data/${selectedId}/stats`).then(setStats).catch(() => setStats(null));
    apiFetch(`/data/${selectedId}/cleaning`).then(setCleaning).catch(() => setCleaning(null));
  }, [selectedId, varName]);

  const uploadFile = async () => {
    if (!file) return;
    setBusy(true);
    setErr('');
    try {
      const r = await fetch(`${API_BASE}/data/upload?name=${encodeURIComponent(file.name)}`, {
        method: 'PUT',
        body: file,
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || 'Upload error');
      await loadList();
      setSelectedId(j.id);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  const runAction = async (path: string, body?: unknown) => {
    setBusy(true);
    setErr('');
    try {
      const j = await apiJson<any>(path, 'POST', body);
      await loadList();
      if (j.id) setSelectedId(j.id);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}

      <div className="card">
        <h3>{t.uploadTitle}</h3>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>{t.uploadHint}</p>
        <div className="row" style={{ marginTop: '0.6rem' }}>
          <input type="file" accept=".csv,.parquet" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          <button type="button" className="btn btn-primary" disabled={busy || !file} onClick={uploadFile}>
            {t.uploadBtn}
          </button>
        </div>

        {t.synthWarn && <div className="warn-banner" style={{ marginTop: '0.9rem' }}>{t.synthWarn}</div>}
        <div className="row">
          <button type="button" className="btn btn-primary" disabled={busy} onClick={() => runAction('/api/sample-dataset/load')}>
            {t.sampleBtn}
          </button>
          <button type="button" className="btn" disabled={busy} onClick={() => runAction('/data/synthetic')}>
            {t.synthBtn}
          </button>
        </div>

        <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: '1rem 0' }} />
        <h3>{t.nasaTitle}</h3>
        <div className="row">
          <input value={nasa.lat} onChange={(e) => setNasa({ ...nasa, lat: e.target.value })} placeholder="lat" size={7} />
          <input value={nasa.lon} onChange={(e) => setNasa({ ...nasa, lon: e.target.value })} placeholder="lon" size={7} />
          <input value={nasa.start} onChange={(e) => setNasa({ ...nasa, start: e.target.value })} placeholder="YYYYMMDD" size={9} />
          <input value={nasa.end} onChange={(e) => setNasa({ ...nasa, end: e.target.value })} placeholder="YYYYMMDD" size={9} />
          <input value={nasa.station} onChange={(e) => setNasa({ ...nasa, station: e.target.value })} placeholder="station" size={9} />
          <button
            type="button"
            className="btn"
            disabled={busy}
            onClick={() => runAction('/data/nasa', { ...nasa, lat: Number(nasa.lat), lon: Number(nasa.lon) })}
          >
            {t.nasaBtn}
          </button>
        </div>
      </div>

      <div className="card">
        <h3>{t.datasetsTitle}</h3>
        {datasets.length === 0 ? (
          <p style={{ color: 'var(--text-muted)' }}>{t.noData}</p>
        ) : (
          <table>
            <thead>
              <tr><th>ID</th><th>Name</th><th>Source</th><th>Rows</th><th>Created</th></tr>
            </thead>
            <tbody>
              {datasets.map((d) => (
                <tr
                  key={d.id}
                  onClick={() => setSelectedId(d.id)}
                  style={{ cursor: 'pointer', background: selectedId === d.id ? 'var(--primary-soft)' : undefined }}
                >
                  <td>#{d.id}</td>
                  <td><b>{d.name}</b></td>
                  <td>{d.source}</td>
                  <td>{d.rows}</td>
                  <td>{d.created_at}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {detail && (
        <div className="card">
          <h3>{t.detailTitle}: #{detail.dataset.id} · {detail.dataset.name}</h3>
          <div className="row" style={{ marginBottom: '0.6rem' }}>
            <span className="badge">{detail.dataset.source}</span>
            <span className="badge">{detail.dataset.rows} rows</span>
            <select value={varName} onChange={(e) => setVarName(e.target.value)}>
              {['sm_10', 'sm_30', 'sm_60', 'T2M', 'RH2M', 'PRECTOT', 'SWDOWN'].map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </div>
          {series?.y && (
            <SimpleLineChart
              title={`${t.series}: ${varName} (${detail.stations?.[0]?.code || ''})`}
              lines={[{ label: varName, color: 'var(--primary)', values: series.y }]}
            />
          )}
          {stats?.describe && (
            <div style={{ marginTop: '0.9rem' }}>
              <h3>{t.stats}</h3>
              <pre className="log-box">{JSON.stringify(stats.describe, null, 2)}</pre>
            </div>
          )}
          {cleaning && (
            <div style={{ marginTop: '0.9rem' }}>
              <h3>{t.cleaning}</h3>
              <pre className="log-box">{JSON.stringify(cleaning, null, 2)}</pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
