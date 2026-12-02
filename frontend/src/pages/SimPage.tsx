import React, { useEffect, useState } from 'react';
import { apiFetch, apiJson, subscribeJobEvents } from '../api';
import { SimpleLineChart } from '../components/SimpleChart';
import { Lang, TRANSLATIONS } from '../i18n';

const STRAT_COLORS: Record<string, string> = {
  calendario: '#94a3b8',
  umbral: '#f59e0b',
  etc100: '#0284c7',
  mpc: '#ea580c',
  mpc_lstm: '#c026d3',
  xgb_ga: '#10b981',
};

export const SimPage: React.FC<{ lang: Lang }> = ({ lang }) => {
  const t = TRANSLATIONS[lang].sim;
  const [datasets, setDatasets] = useState<any[]>([]);
  const [sites, setSites] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [src, setSrc] = useState<'om' | 'ds'>('om');
  const [name, setName] = useState('Sitio 1');
  const [lat, setLat] = useState('-14.1');
  const [lon, setLon] = useState('-75.7');
  const [crop, setCrop] = useState('tomate');
  const [startDate, setStartDate] = useState('2024-01-01');
  const [dsId, setDsId] = useState<number>(0);
  const [station, setStation] = useState('SINT-1');
  const [useSg, setUseSg] = useState(false);
  const [sand, setSand] = useState('40');
  const [clay, setClay] = useState('20');
  const [om, setOm] = useState('1.5');
  const [siteId, setSiteId] = useState('');
  const [climates, setClimates] = useState<string[]>(['normal', 'arido']);
  const [quotas, setQuotas] = useState<number[]>([1.0, 0.6]);
  const [hybrids, setHybrids] = useState<string[]>([]);
  const [mpcMode, setMpcMode] = useState('fast');
  const [logs, setLogs] = useState<string[]>([]);
  const [res, setRes] = useState<any>(null);
  const [scnIdx, setScnIdx] = useState(0);
  const [err, setErr] = useState('');
  const [info, setInfo] = useState('');

  const loadAll = async () => {
    const [ds, st, rn] = await Promise.all([
      apiFetch<any[]>('/api/datasets'),
      apiFetch<any[]>('/sim/sites'),
      apiFetch<any[]>('/sim/runs'),
    ]);
    setDatasets(ds);
    setSites(st);
    setRuns(rn);
    if (ds.length && !dsId) setDsId(ds[0].id);
    if (st.length && !siteId) setSiteId(st[0].site_id);
  };

  useEffect(() => {
    loadAll().catch(() => {});
  }, []);

  const createSite = async () => {
    setErr('');
    setInfo('');
    const soil = useSg ? { om: Number(om) || 1.5 } : { sand: Number(sand), clay: Number(clay), om: Number(om) || 1.5 };
    const base = { name, lat: Number(lat), lon: Number(lon), crop, soil, eff: 0.9 };
    try {
      const r = src === 'om'
        ? await apiJson<any>('/sim/site/open_meteo', 'POST', { ...base, start: startDate, tz: 'America/Lima', soilgrids: useSg })
        : await apiJson<any>('/sim/site/dataset', 'POST', { ...base, dataset_id: dsId, station });
      setInfo(`${r.name} · ${r.crop} · TAW ${r.taw_mm} mm · RAW ${r.raw_mm} mm`);
      await loadAll();
      setSiteId(r.site_id);
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const runSim = async () => {
    setErr('');
    setLogs([]);
    const scenarios: any[] = [];
    climates.forEach((c) => quotas.forEach((q) => scenarios.push({ climate: c, quota_factor: q })));
    try {
      const r = await apiJson<any>('/sim/start', 'POST', {
        site_id: siteId,
        scenarios,
        hybrids,
        mpc_mode: mpcMode,
        cal_factor: 1.2,
        seed: 42,
      });
      subscribeJobEvents(
        r.job_id,
        (line) => setLogs((p) => [...p, line]),
        () => {
          loadAll().catch(() => {});
          apiFetch(`/sim/runs/${r.sim_id}`).then((d) => { setRes(d); setScnIdx(0); }).catch(() => {});
        }
      );
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const toggleArr = <T,>(arr: T[], val: T, set: (v: T[]) => void) => {
    set(arr.includes(val) ? arr.filter((x) => x !== val) : [...arr, val]);
  };

  const scn = res?.scenarios?.[scnIdx];
  const strats: string[] = res?.strategies || (scn ? Object.keys(scn.strategies || {}) : []);

  const cumLines = scn
    ? strats.map((k) => {
        const vals = (scn.daily?.[k]?.riego || []) as number[];
        const cum: number[] = [];
        vals.forEach((v) => cum.push((cum[cum.length - 1] || 0) + v));
        return { label: k, color: STRAT_COLORS[k] || '#64748b', values: cum };
      })
    : [];

  const thetaLines = scn
    ? strats.map((k) => ({
        label: k,
        color: STRAT_COLORS[k] || '#64748b',
        values: (scn.detail72_theta?.[k] || []) as number[],
      }))
    : [];

  return (
    <div>
      <h1>{t.title}</h1>
      <div className="warn-banner">{t.warn}</div>
      {err && <div className="err-banner">{err}</div>}

      <div className="card">
        <h3>{t.step1}</h3>
        <div className="row" style={{ marginBottom: '0.6rem' }}>
          <label>{t.source} <select value={src} onChange={(e) => setSrc(e.target.value as 'om' | 'ds')}><option value="om">{t.openMeteo}</option><option value="ds">{t.appDataset}</option></select></label>
          <label>{t.name} <input value={name} onChange={(e) => setName(e.target.value)} size={12} /></label>
          <label>Lat <input value={lat} onChange={(e) => setLat(e.target.value)} size={7} /></label>
          <label>Lon <input value={lon} onChange={(e) => setLon(e.target.value)} size={7} /></label>
          <label>{t.crop} <select value={crop} onChange={(e) => setCrop(e.target.value)}>{['tomate', 'maiz', 'papa', 'pimiento'].map((c) => <option key={c} value={c}>{c}</option>)}</select></label>
        </div>
        <div className="row" style={{ marginBottom: '0.6rem' }}>
          {src === 'om' ? (
            <>
              <label>Start <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} /></label>
              <label><input type="checkbox" checked={useSg} onChange={(e) => setUseSg(e.target.checked)} /> {t.soilgrids}</label>
            </>
          ) : (
            <>
              <label>Dataset <select value={dsId} onChange={(e) => setDsId(Number(e.target.value))}>{datasets.map((d) => <option key={d.id} value={d.id}>#{d.id} {d.name}</option>)}</select></label>
              <label>Station <input value={station} onChange={(e) => setStation(e.target.value)} size={10} /></label>
            </>
          )}
          {!useSg && (
            <>
              <label>{t.sand} <input value={sand} onChange={(e) => setSand(e.target.value)} size={4} /></label>
              <label>{t.clay} <input value={clay} onChange={(e) => setClay(e.target.value)} size={4} /></label>
            </>
          )}
          <label>{t.om} <input value={om} onChange={(e) => setOm(e.target.value)} size={4} /></label>
          <button type="button" className="btn btn-primary" onClick={createSite}>{t.createSite}</button>
        </div>
        {info && <div className="good-banner">{info}</div>}
      </div>

      <div className="card">
        <h3>{t.step2}</h3>
        <div className="row" style={{ marginBottom: '0.6rem' }}>
          <label>{t.site} <select value={siteId} onChange={(e) => setSiteId(e.target.value)}>{sites.map((s) => <option key={s.site_id} value={s.site_id}>{s.name} · {s.crop} · {s.source}</option>)}</select></label>
          <label>{t.mpcMode} <select value={mpcMode} onChange={(e) => setMpcMode(e.target.value)}><option value="fast">fast</option><option value="light">light</option><option value="paper">paper</option></select></label>
        </div>
        <div className="row" style={{ marginBottom: '0.6rem' }}>
          <span>{t.climates}:</span>
          {['normal', 'seco', 'humedo', 'ola_calor', 'mas2c', 'arido'].map((c) => (
            <label key={c}><input type="checkbox" checked={climates.includes(c)} onChange={() => toggleArr(climates, c, setClimates)} /> {c}</label>
          ))}
        </div>
        <div className="row" style={{ marginBottom: '0.6rem' }}>
          <span>{t.quotas}:</span>
          {[1.0, 0.8, 0.6].map((q) => (
            <label key={q}><input type="checkbox" checked={quotas.includes(q)} onChange={() => toggleArr(quotas, q, setQuotas)} /> {Math.round(q * 100)}%</label>
          ))}
          <span>{t.hybrids}:</span>
          {['xgb_ga', 'mpc_lstm'].map((h) => (
            <label key={h}><input type="checkbox" checked={hybrids.includes(h)} onChange={() => toggleArr(hybrids, h, setHybrids)} /> {h}</label>
          ))}
        </div>
        <button type="button" className="btn btn-primary" disabled={!siteId || climates.length === 0 || quotas.length === 0} onClick={runSim}>
          {t.simulate}
        </button>
        {logs.length > 0 && <pre className="log-box" style={{ marginTop: '0.7rem' }}>{logs.join('\n')}</pre>}
      </div>

      {res && scn && (
        <div className="card">
          <h3>{t.results} <span className="badge">{res.provenance}</span></h3>
          <div className="row" style={{ marginBottom: '0.7rem' }}>
            <label>{t.scenario} <select value={scnIdx} onChange={(e) => setScnIdx(Number(e.target.value))}>{res.scenarios.map((s: any, i: number) => <option key={i} value={i}>{s.name}</option>)}</select></label>
          </div>
          <table>
            <thead>
              <tr><th>Strategy</th><th>Irrigation (mm)</th><th>ETc (mm)</th><th>Percolation (mm)</th><th>Rel. Yield</th><th>Stress h</th></tr>
            </thead>
            <tbody>
              {strats.map((k) => {
                const st = scn.strategies?.[k];
                if (!st) return null;
                return (
                  <tr key={k}>
                    <td><b>{k}</b></td>
                    <td>{Number(st.riego_mm).toFixed(1)}</td>
                    <td>{Number(st.etc_mm).toFixed(1)}</td>
                    <td>{Number(st.percolacion_mm).toFixed(1)}</td>
                    <td>{Number(st.rendimiento_relativo).toFixed(3)}</td>
                    <td>{st.horas_estres_severo}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div className="row" style={{ marginTop: '0.8rem' }}>
            <div className="col"><SimpleLineChart title={t.cumChart} lines={cumLines} /></div>
            <div className="col">
              <SimpleLineChart
                title={t.thetaChart}
                lines={thetaLines}
                hLines={res.limits ? [
                  { label: 'CC', value: res.limits.cc, color: '#10b981' },
                  { label: 'MAD', value: res.limits.mad, color: '#ef4444' },
                  { label: 'PMP', value: res.limits.pmp, color: '#64748b' },
                ] : []}
              />
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <h3>{t.runs}</h3>
        <div className="row">
          {runs.map((r) => (
            <button key={r.id} type="button" className="btn" onClick={() => apiFetch(`/sim/runs/${r.id}`).then((d) => { setRes(d); setScnIdx(0); })}>
              #{r.id} · {r.site} ({r.crop})
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
