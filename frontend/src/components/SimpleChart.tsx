import React from 'react';

export interface SeriesLine {
  label: string;
  color: string;
  values: number[];
  dashed?: boolean;
}

interface LineChartProps {
  title: string;
  lines: SeriesLine[];
  xLabels?: string[];
  height?: number;
  hLines?: { label: string; value: number; color: string }[];
}

export const SimpleLineChart: React.FC<LineChartProps> = ({
  title,
  lines,
  height = 220,
  hLines = [],
}) => {
  const validLines = lines.filter((l) => l.values.length > 1);
  if (validLines.length === 0) return null;

  const width = 640;
  const padL = 48;
  const padR = 14;
  const padT = 16;
  const padB = 24;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const allVals = [
    ...validLines.flatMap((l) => l.values.filter((v) => Number.isFinite(v))),
    ...hLines.map((h) => h.value),
  ];
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = maxV - minV || 1;
  const nMax = Math.max(...validLines.map((l) => l.values.length));

  const xOf = (i: number, len: number) => padL + (i / Math.max(len - 1, 1)) * innerW;
  const yOf = (v: number) => padT + innerH - ((v - minV) / span) * innerH;

  return (
    <div style={{ marginTop: '0.6rem' }}>
      <div style={{ fontWeight: 600, fontSize: '0.85rem', marginBottom: '0.35rem' }}>{title}</div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <line x1={padL} y1={padT} x2={padL} y2={height - padB} stroke="var(--border)" />
        <line x1={padL} y1={height - padB} x2={width - padR} y2={height - padB} stroke="var(--border)" />
        <text x={4} y={padT + 8} fontSize="10" fill="var(--text-muted)">{maxV.toFixed(2)}</text>
        <text x={4} y={height - padB} fontSize="10" fill="var(--text-muted)">{minV.toFixed(2)}</text>
        <text x={padL} y={height - 6} fontSize="10" fill="var(--text-muted)">0</text>
        <text x={width - padR - 24} y={height - 6} fontSize="10" fill="var(--text-muted)">{nMax}</text>

        {hLines.map((h) => {
          const y = yOf(h.value);
          return (
            <g key={h.label}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke={h.color} strokeDasharray="4 4" strokeWidth="1.3" />
              <text x={width - padR - 55} y={Math.max(12, y - 3)} fontSize="9.5" fill={h.color}>
                {h.label}
              </text>
            </g>
          );
        })}

        {validLines.map((line) => {
          const pts = line.values
            .map((v, i) => (Number.isFinite(v) ? `${xOf(i, line.values.length).toFixed(1)},${yOf(v).toFixed(1)}` : null))
            .filter(Boolean)
            .join(' ');
          return (
            <polyline
              key={line.label}
              fill="none"
              stroke={line.color}
              strokeWidth="2"
              strokeDasharray={line.dashed ? '5 3' : undefined}
              points={pts}
            />
          );
        })}
      </svg>
      <div className="row" style={{ gap: '0.75rem', marginTop: '0.25rem', fontSize: '0.76rem' }}>
        {validLines.map((l) => (
          <span key={l.label} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
            <span style={{ width: 12, height: 3, background: l.color, display: 'inline-block' }} />
            {l.label}
          </span>
        ))}
      </div>
    </div>
  );
};
