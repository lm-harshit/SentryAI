import { useEffect, useState } from 'react';
import {
  CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts';
import { getDriveHistory } from './services/api';

const smartSeries = [
  ['smart_5_raw', 'SMART 5', '#4ade80', 5],
  ['smart_197_raw', 'SMART 197', '#f59e0b', 3],
  ['smart_198_raw', 'SMART 198', '#ef4444', 1.5],
];
const historyTick = { fontSize: 10, fill: '#9ca3af' };
const historyTooltip = {
  contentStyle: { background: '#0a100c', borderColor: '#374151', color: '#e5e7eb' },
  labelStyle: { color: '#e5e7eb' },
};

export function ObservationFlags({ prediction }) {
  if (!prediction?.deterioration?.severe && prediction?.actual_failure !== 1) return null;

  return (
    <ul className="space-y-1 text-xs">
      {prediction.deterioration?.severe && (
        <li className="text-amber-400">Severe Deterioration Detected</li>
      )}
      {prediction.actual_failure === 1 && (
        <li className="text-red-400">Recorded Historical Failure</li>
      )}
    </ul>
  );
}

const formatValue = (value, digits) =>
  value == null ? '—' : digits === undefined ? value : value.toFixed(digits);

const formatChange = (value, digits) =>
  value > 0 ? `+${formatValue(value, digits)}` : formatValue(value, digits);

export function DriveEvidence({ prediction }) {
  const evidence = prediction.deterioration;
  if (!evidence) return null;

  return (
    <section className="rounded-xl border border-white/[0.07] p-4 mb-6 space-y-3 text-xs">
      <h3 className="text-[9px] tracking-widest text-gray-500">DETERIORATION EVIDENCE</h3>
      <ObservationFlags prediction={prediction} />
      {prediction.actual_failure === 1 && (
        <p className="text-gray-400">Backblaze recorded a failure on {prediction.telemetry_date}.</p>
      )}
      <p className="text-gray-400">
        {evidence.previous_date
          ? `${evidence.previous_date} (${evidence.previous_severity}) → ${prediction.telemetry_date} (${prediction.severity})`
          : 'No earlier observation is available for this drive in this replay.'}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-gray-300">
          <thead className="text-gray-500">
            <tr>
              {['Measurement', 'Previous', 'Current', 'Change'].map((label) => (
                <th key={label} scope="col" className="pr-3 pb-2">{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.values(evidence.smart_changes).map(({ label, previous, current, change }) => (
              <tr key={label} className="border-t border-white/[0.07]">
                <th scope="row" className="py-2 pr-3 font-normal">{label}</th>
                <td>{formatValue(previous)}</td>
                <td>{formatValue(current)}</td>
                <td>{formatChange(change)}</td>
              </tr>
            ))}
            <tr className="border-t border-white/[0.07]">
              <th scope="row" className="py-2 pr-3 font-normal">Anomaly score</th>
              <td>{formatValue(evidence.previous_score, 6)}</td>
              <td>{formatValue(prediction.anomaly_score, 6)}</td>
              <td>{formatChange(evidence.score_change, 6)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      {evidence.indicators.length > 0 && (
        <ul className="list-disc pl-4 text-gray-300">
          {evidence.indicators.map((indicator) => <li key={indicator}>{indicator}</li>)}
        </ul>
      )}
      <p className="text-gray-400">
        The experimental rule flags a rise in at least one tracked SMART value together with an anomaly score drop of 0.05 or more.
        Its ability to predict failure has not been validated.
      </p>
      <p className="text-gray-300">{evidence.recommendation}</p>
    </section>
  );
}

export function DriveHistory({ prediction }) {
  const [history, setHistory] = useState(null);
  const [error, setError] = useState(false);
  const hasScope = Boolean(prediction.simulation_session && prediction.serial_number && prediction.telemetry_date);

  useEffect(() => {
    if (!hasScope) return;
    const controller = new AbortController();
    getDriveHistory(prediction, controller.signal)
      .then(({ data }) => setHistory(data.predictions))
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => controller.abort();
  }, [hasScope, prediction]);

  if (!hasScope) return null;
  return (
    <section className="rounded-xl border border-white/[0.07] p-4 mb-6 space-y-3 text-xs">
      <h3 className="text-[9px] tracking-widest text-gray-500">DRIVE HISTORY IN THIS REPLAY</h3>
      {error && <p className="text-red-400">Unable to load drive history.</p>}
      {!error && !history && <p className="text-gray-400">Loading drive history…</p>}
      {history?.length === 0 && <p className="text-gray-400">No drive history is available.</p>}
      {history?.length > 0 && (
        <>
          <p className="text-gray-400">Anomaly score · Warning −0.05 · Critical −0.15</p>
          <ResponsiveContainer width="100%" height={135}>
            <LineChart data={history} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
              <CartesianGrid stroke="#ffffff10" />
              <XAxis dataKey="telemetry_date" tickFormatter={(date) => date.slice(5)} tick={historyTick} />
              <YAxis
                width={52}
                domain={[(min) => Math.min(min, -0.15), (max) => Math.max(max, -0.05)]}
                tick={historyTick}
                tickFormatter={(score) => score.toFixed(2)}
              />
              <Tooltip {...historyTooltip} formatter={(score) => score.toFixed(4)} />
              <ReferenceLine y={-0.05} stroke="#f59e0b" strokeDasharray="3 3" />
              <ReferenceLine y={-0.15} stroke="#ef4444" strokeDasharray="3 3" />
              <Line dataKey="anomaly_score" name="Anomaly score" stroke="#4ade80" isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
          <p className="flex gap-4">
            {smartSeries.map(([key, name, color]) => <span key={key} style={{ color }}>{name}</span>)}
          </p>
          <ResponsiveContainer width="100%" height={135}>
            <LineChart data={history} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
              <CartesianGrid stroke="#ffffff10" />
              <XAxis dataKey="telemetry_date" tickFormatter={(date) => date.slice(5)} tick={historyTick} />
              <YAxis width={52} tick={historyTick} />
              <Tooltip {...historyTooltip} />
              {/* Draw broader traces first so coincident values retain all three colors. */}
              {smartSeries.map(([key, name, color, width]) => (
                <Line
                  key={key}
                  dataKey={`telemetry.${key}`}
                  name={name}
                  stroke={color}
                  strokeWidth={width}
                  dot={{ r: 1 + width / 2, strokeWidth: 0, fill: color }}
                  activeDot={{ r: 3 + width / 2, strokeWidth: 0, fill: color }}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
          <ol className="max-h-40 overflow-y-auto space-y-1 text-gray-400">
            {history.map((item) => (
              <li key={item.prediction_id} className="border-t border-white/[0.07] py-1">
                {item.telemetry_date} · {item.severity}
                <ObservationFlags prediction={item} />
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}
