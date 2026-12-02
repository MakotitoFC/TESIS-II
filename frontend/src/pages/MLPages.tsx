import React, { useEffect, useState } from 'react';
import { API_BASE, apiFetch, apiJson, subscribeJobEvents } from '../api';
import { Lang, TRANSLATIONS } from '../i18n';

export const TrainPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].train;
  const [datasets, setDatasets] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [dsId, setDsId] = useState<number>(0);
  const [model, setModel] = useState('rf');
  const [depth, setDepth] = useState('sm_10');
  const [quick, setQuick] = useState(true);
  const [logs, setLogs] = useState<string[]>([]);
  const [selected, setSelected] = useState<any>(null);
  const [err, setErr] = useState('');

  const load = async () => {
    const [ds, r] = await Promise.all([apiFetch<any[]>('/api/datasets'), apiFetch<any[]>('/train/runs')]);
    setDatasets(ds);
    setRuns(r);
    if (ds.length && !dsId) setDsId(ds[0].id);
  };
  useEffect(() => { load().catch(() => {}); }, []);

  const start = async () => {
    setErr('');
    setLogs([]);
    try {
      const r = await apiJson<any>('/train/start', 'POST', { dataset_id: dsId, model, depth, quick });
      subscribeJobEvents(
        r.job_id,
        (line) => setLogs((p) => [...p, line]),
        () => { load().catch(() => {}); }
      );
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}
      <div className="card">
        <div className="row">
          <label>{t.dataset} <select value={dsId} onChange={(e) => setDsId(Number(e.target.value))}>{datasets.map((d) => <option key={d.id} value={d.id}>#{d.id} {d.name}</option>)}</select></label>
          <label>{t.model} <select value={model} onChange={(e) => setModel(e.target.value)}><option value="rf">Random Forest</option><option value="xgb">XGBoost</option><option value="lstm">LSTM</option><option value="lstm_attn">LSTM-Attention</option></select></label>
          <label>{t.depth} <select value={depth} onChange={(e) => setDepth(e.target.value)}><option value="sm_10">sm_10</option><option value="sm_30">sm_30</option><option value="sm_60">sm_60</option></select></label>
          <label><input type="checkbox" checked={quick} onChange={(e) => setQuick(e.target.checked)} /> {t.quick}</label>
          <button type="button" className="btn btn-primary" disabled={!dsId} onClick={start}>{t.start}</button>
          <button type="button" className="btn" onClick={() => apiJson('/jobs/cancel/current', 'POST')}>{t.cancel}</button>
        </div>
        {logs.length > 0 && <pre className="log-box" style={{ marginTop: '0.8rem' }}>{logs.join('\n')}</pre>}
      </div>
      <div className="card">
        <h3>{t.runs}</h3>
        <table>
          <thead><tr><th>ID</th><th>Model</th><th>Status</th><th>RAM (MB)</th><th>Started</th></tr></thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.id} style={{ cursor: 'pointer' }} onClick={() => apiFetch(`/train/runs/${r.id}`).then(setSelected).catch(() => {})}>
                <td><code>{r.id}</code></td><td>{r.model}</td><td><span className={`badge ${r.status === 'done' ? 'ok' : ''}`}>{r.status}</span></td><td>{r.peak_ram_mb ?? '–'}</td><td>{r.started_at}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {selected && <div className="card"><pre className="log-box">{JSON.stringify(selected, null, 2)}</pre></div>}
    </div>
  );
};

export const EvalPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].eval;
  const [trainRuns, setTrainRuns] = useState<any[]>([]);
  const [evalRuns, setEvalRuns] = useState<any[]>([]);
  const [picked, setPicked] = useState<string[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState('');

  const load = async () => {
    const [tr, ev] = await Promise.all([apiFetch<any[]>('/train/runs'), apiFetch<any[]>('/api/eval/runs')]);
    setTrainRuns(tr.filter((x) => x.status === 'done'));
    setEvalRuns(ev);
  };
  useEffect(() => { load().catch(() => {}); }, []);

  const start = async () => {
    setErr('');
    setLogs([]);
    try {
      const r = await apiJson<any>('/eval/start', 'POST', { run_ids: picked });
      subscribeJobEvents(r.job_id, (l) => setLogs((p) => [...p, l]), () => {
        load().catch(() => {});
        apiFetch(`/eval/runs/${r.eval_id}`).then(setRes).catch(() => {});
      });
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}
      <div className="card">
        <p>{t.selectRuns}</p>
        <div className="row" style={{ margin: '0.6rem 0' }}>
          {trainRuns.map((r) => (
            <label key={r.id}>
              <input
                type="checkbox"
                checked={picked.includes(r.id)}
                onChange={(e) => setPicked((p) => (e.target.checked ? [...p, r.id] : p.filter((x) => x !== r.id)))}
              /> {r.id} ({r.model})
            </label>
          ))}
        </div>
        <button type="button" className="btn btn-primary" disabled={picked.length === 0} onClick={start}>{t.start}</button>
        {logs.length > 0 && <pre className="log-box" style={{ marginTop: '0.8rem' }}>{logs.join('\n')}</pre>}
      </div>
      <div className="card">
        <h3>{t.results}</h3>
        <div className="row">
          {evalRuns.map((e) => (
            <button key={e.id} type="button" className="btn" onClick={() => apiFetch(`/eval/runs/${e.id}`).then(setRes)}>
              #{e.id} ({e.models?.join(', ')})
            </button>
          ))}
        </div>
        {res && <pre className="log-box" style={{ marginTop: '0.8rem' }}>{JSON.stringify(res, null, 2)}</pre>}
      </div>
    </div>
  );
};

export const ExplainPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].explain;
  const [runs, setRuns] = useState<any[]>([]);
  const [exps, setExps] = useState<any[]>([]);
  const [runId, setRunId] = useState('');
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState('');

  const load = async () => {
    const [tr, ex] = await Promise.all([apiFetch<any[]>('/train/runs'), apiFetch<any[]>('/api/explain/runs')]);
    const done = tr.filter((x) => x.status === 'done');
    setRuns(done);
    setExps(ex);
    if (done.length && !runId) setRunId(done[0].id);
  };
  useEffect(() => { load().catch(() => {}); }, []);

  const start = async () => {
    setErr('');
    try {
      const r = await apiJson<any>('/explain/start', 'POST', { run_id: runId });
      subscribeJobEvents(r.job_id, () => {}, () => {
        load().catch(() => {});
        apiFetch(`/explain/runs/${r.explain_id}`).then(setRes).catch(() => {});
      });
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}
      <div className="card">
        <div className="row">
          <label>{t.selectRun} <select value={runId} onChange={(e) => setRunId(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.id} ({r.model})</option>)}</select></label>
          <button type="button" className="btn btn-primary" disabled={!runId} onClick={start}>{t.start}</button>
        </div>
      </div>
      <div className="card">
        <h3>{t.results}</h3>
        <div className="row">
          {exps.map((x) => (
            <button key={x.id} type="button" className="btn" onClick={() => apiFetch(`/explain/runs/${x.id}`).then(setRes)}>
              #{x.id} ({x.model})
            </button>
          ))}
        </div>
        {res && <pre className="log-box" style={{ marginTop: '0.8rem' }}>{JSON.stringify(res, null, 2)}</pre>}
      </div>
    </div>
  );
};

export const InferPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].infer;
  const [runs, setRuns] = useState<any[]>([]);
  const [runId, setRunId] = useState('');
  const [rowsJson, setRowsJson] = useState('');
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState('');

  const load = async () => {
    const r = await apiFetch<any[]>('/infer/runs');
    setRuns(r);
    if (r.length && !runId) setRunId(r[0].id);
  };
  useEffect(() => { load().catch(() => {}); }, []);

  const prep = async () => {
    setErr('');
    try {
      const r = await apiJson<any>('/infer/prepare', 'POST', { run_id: runId });
      subscribeJobEvents(r.job_id, () => {}, () => load().catch(() => {}));
    } catch (e: any) { setErr(e.message); }
  };

  const loadSample = async () => {
    setErr('');
    try {
      const r = await apiFetch<any>(`/infer/sample?run_id=${encodeURIComponent(runId)}`);
      setRowsJson(JSON.stringify(r.rows, null, 2));
    } catch (e: any) { setErr(e.message); }
  };

  const predict = async () => {
    setErr('');
    try {
      const rows = JSON.parse(rowsJson);
      const r = await apiJson('/infer/predict', 'POST', { run_id: runId, rows });
      setRes(r);
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}
      <div className="card">
        <div className="row">
          <label>{t.runs} <select value={runId} onChange={(e) => setRunId(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.id} ({r.model}) {r.prepared ? '✓' : ''}</option>)}</select></label>
          <button type="button" className="btn" disabled={!runId} onClick={prep}>{t.prepare}</button>
          <button type="button" className="btn" disabled={!runId} onClick={loadSample}>{t.loadSample}</button>
          <button type="button" className="btn btn-primary" disabled={!runId || !rowsJson} onClick={predict}>{t.predict}</button>
        </div>
        <textarea
          rows={6}
          style={{ width: '100%', marginTop: '0.7rem', fontFamily: 'monospace' }}
          value={rowsJson}
          onChange={(e) => setRowsJson(e.target.value)}
          placeholder='[{"timestamp": "...", "sm_10": 0.25, ...}]'
        />
      </div>
      {res && <div className="card"><h3>{t.result}</h3><pre className="log-box">{JSON.stringify(res, null, 2)}</pre></div>}
    </div>
  );
};

export const TunePage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].tune;
  const [datasets, setDatasets] = useState<any[]>([]);
  const [studies, setStudies] = useState<any[]>([]);
  const [dsId, setDsId] = useState(0);
  const [model, setModel] = useState('rf');
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState('');

  const load = async () => {
    const [ds, st] = await Promise.all([apiFetch<any[]>('/api/datasets'), apiFetch<any[]>('/tune/runs')]);
    setDatasets(ds);
    setStudies(st);
    if (ds.length && !dsId) setDsId(ds[0].id);
  };
  useEffect(() => { load().catch(() => {}); }, []);

  const start = async () => {
    setErr('');
    try {
      const r = await apiJson<any>('/tune/start', 'POST', { dataset_id: dsId, model, quick: true });
      subscribeJobEvents(r.job_id, () => {}, () => {
        load().catch(() => {});
        apiFetch(`/tune/runs/${r.tune_id}`).then(setRes).catch(() => {});
      });
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}
      <div className="card">
        <div className="row">
          <select value={dsId} onChange={(e) => setDsId(Number(e.target.value))}>{datasets.map((d) => <option key={d.id} value={d.id}>#{d.id} {d.name}</option>)}</select>
          <select value={model} onChange={(e) => setModel(e.target.value)}><option value="rf">RF</option><option value="xgb">XGB</option><option value="lstm">LSTM</option></select>
          <button type="button" className="btn btn-primary" disabled={!dsId} onClick={start}>{t.start}</button>
        </div>
      </div>
      <div className="card">
        <h3>{t.runs}</h3>
        <div className="row">
          {studies.map((s) => (
            <button key={s.id} type="button" className="btn" onClick={() => apiFetch(`/tune/runs/${s.id}`).then(setRes)}>
              #{s.id} ({s.model}, {s.status})
            </button>
          ))}
        </div>
        {res && <pre className="log-box" style={{ marginTop: '0.8rem' }}>{JSON.stringify(res, null, 2)}</pre>}
      </div>
    </div>
  );
};

export const ReportPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].report;
  const [data, setData] = useState<any>(null);
  const [evalId, setEvalId] = useState('');
  const [simIds, setSimIds] = useState<string[]>([]);
  const [err, setErr] = useState('');

  const load = () => apiFetch('/api/report/runs').then(setData).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);

  const start = async () => {
    setErr('');
    try {
      const r = await apiJson<any>('/report/start', 'POST', {
        eval_id: evalId || null,
        sim_ids: simIds,
        formats: ['docx', 'pdf', 'xlsx'],
      });
      subscribeJobEvents(r.job_id, () => {}, () => load());
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div>
      <h1>{t.title}</h1>
      {err && <div className="err-banner">{err}</div>}
      {data && (
        <>
          <div className="card">
            <div className="row" style={{ marginBottom: '0.6rem' }}>
              <label>{t.evalOpt} <select value={evalId} onChange={(e) => setEvalId(e.target.value)}><option value="">--</option>{data.evals.map((e: any) => <option key={e.id} value={e.id}>#{e.id} ({e.models})</option>)}</select></label>
            </div>
            <div className="row" style={{ marginBottom: '0.7rem' }}>
              <span>{t.simOpt}:</span>
              {data.sims.map((s: any) => (
                <label key={s.id}>
                  <input type="checkbox" checked={simIds.includes(s.id)} onChange={(e) => setSimIds((p) => (e.target.checked ? [...p, s.id] : p.filter((x) => x !== s.id)))} /> #{s.id} ({s.site})
                </label>
              ))}
            </div>
            <button type="button" className="btn btn-primary" disabled={!evalId && simIds.length === 0} onClick={start}>{t.generate}</button>
          </div>
          <div className="card">
            <h3>{t.generated}</h3>
            {data.reports.map((rep: any) => (
              <div key={rep.id} style={{ padding: '0.45rem 0', borderBottom: '1px solid var(--border)' }}>
                <b>#{rep.id}</b> ·{' '}
                {(rep.files || []).map((f: string) => (
                  <a key={f} href={`${API_BASE}/report/file/${rep.id}/${f}`} target="_blank" rel="noreferrer" style={{ marginRight: '0.75rem', color: 'var(--primary)' }}>
                    {f}
                  </a>
                ))}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
