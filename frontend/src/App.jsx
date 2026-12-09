
import { useEffect, useMemo, useState } from 'react';
import {
  Activity, Cpu, HardDrive, LayoutDashboard,
  AlertTriangle, CheckCircle2, RefreshCw,
  ShieldCheck, Radio, Database, ArrowUpRight,
  Terminal, Zap, Server, Search, X,
  Clock, Filter, ChevronDown, Eye
} from 'lucide-react';

import {
  AreaChart, Area, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell
} from 'recharts';

import { getPredictions } from './services/api';
import { DriveEvidence, DriveHistory, ObservationFlags } from './DriveEvidence';

const SMART_FIELDS = [
  ['SMART 5', 'smart_5_raw'],
  ['SMART 9', 'smart_9_raw'],
  ['SMART 12', 'smart_12_raw'],
  ['SMART 194', 'smart_194_raw'],
  ['SMART 197', 'smart_197_raw'],
  ['SMART 198', 'smart_198_raw'],
  ['SMART 199', 'smart_199_raw'],
  ['SMART 193', 'smart_193_raw'],
];

// Existing Isolation Forest anomaly threshold.
// Keep this consistent with the backend model.
const ANOMALY_THRESHOLD = -0.05;

// Provisional operational severity boundary.
// Validate this against holdout evaluation data.
const CRITICAL_THRESHOLD = -0.15;

function formatDate(value) {
  if (!value) return 'Timestamp unavailable';

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return 'Invalid timestamp';
  }

  return date.toLocaleString();
}

// Derive three operational severity levels.
// The original binary model prediction is preserved.
function getSeverity(item) {
  if (!item) return 'Waiting';

  if (item.severity) return item.severity;

  const score = Number(item.anomaly_score);

  if (!Number.isFinite(score)) return 'Unknown';

  if (score < CRITICAL_THRESHOLD) return 'Critical';
  if (score < ANOMALY_THRESHOLD) return 'Warning';
  return 'Normal';
}

function getSeverityColor(severity) {
  if (severity === 'Critical') return '#ef4444';
  if (severity === 'Warning') return '#f59e0b';
  if (severity === 'Normal') return '#4ade80';

  return '#6b7280';
}

function App() {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedPrediction, setSelectedPrediction] = useState(null);

  const [searchTerm, setSearchTerm] = useState('');
  const [filterStatus, setFilterStatus] = useState('all');
  const [sortOrder, setSortOrder] = useState('newest');

  // Fetch prediction history from FastAPI.
  const loadPredictions = async (showLoading = false) => {
    try {
      if (showLoading) setLoading(true);
      setError('');

      const response = await getPredictions(100);
      setPredictions(response.data.predictions || []);
    } catch (err) {
      setError(
        'Unable to retrieve telemetry records. Check whether the backend is running.'
      );
    } finally {
      if (showLoading) setLoading(false);
    }
  };

  // Initial fetch and automatic refresh every 2 seconds.
  useEffect(() => {
    let active = true;

    const refreshPredictions = async (showLoading = false) => {
      try {
        if (showLoading && active) setLoading(true);

        const response = await getPredictions(100);

        if (active) {
          setPredictions(response.data.predictions || []);
          setError('');
        }
      } catch (err) {
        if (active) {
          setError(
            'Unable to retrieve telemetry records. Check whether the backend is running.'
          );
        }
      } finally {
        if (active && showLoading) {
          setLoading(false);
        }
      }
    };

    refreshPredictions(true);

    const interval = setInterval(() => {
      refreshPredictions(false);
    }, 2000);

    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  // Close modal using Escape and prevent background scrolling.
  useEffect(() => {
    if (!selectedPrediction) return;

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        setSelectedPrediction(null);
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    document.body.style.overflow = 'hidden';

    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = '';
    };
  }, [selectedPrediction]);

  // Three-level severity counts.
  const normalCount = predictions.filter(
    item => getSeverity(item) === 'Normal'
  ).length;

  const warningCount = predictions.filter(
    item => getSeverity(item) === 'Warning'
  ).length;

  const criticalCount = predictions.filter(
    item => getSeverity(item) === 'Critical'
  ).length;

  const anomalyCount = warningCount + criticalCount;

  // Get the latest prediction for each of the six simulated nodes.
  const nodeLatest = useMemo(() => {
    const latestByNode = {};

    const sorted = [...predictions].sort(
      (a, b) =>
        new Date(b.created_at || 0) -
        new Date(a.created_at || 0)
    );

    sorted.forEach((item) => {
      if (item.node_id && !latestByNode[item.node_id]) {
        latestByNode[item.node_id] = item;
      }
    });

    return Array.from({ length: 6 }, (_, index) => {
      const nodeId = `NODE-0${index + 1}`;

      return {
        nodeId,
        prediction: latestByNode[nodeId] || null,
      };
    });
  }, [predictions]);

  // Three-category prediction distribution.
  const distributionData = [
    { name: 'Normal', value: normalCount, color: '#4ade80' },
    { name: 'Warning', value: warningCount, color: '#f59e0b' },
    { name: 'Critical', value: criticalCount, color: '#ef4444' },
  ];

  // Anomaly score chart with severity-colored points.
  const chartData = [...predictions]
    .reverse()
    .map((item, index) => {
      const severity = getSeverity(item);

      return {
        name: `#${index + 1}`,
        score: Number(item.anomaly_score),
        severity,
        color: getSeverityColor(severity),
      };
    });

  // Search, severity filtering, and sorting.
  const filteredPredictions = useMemo(() => {
    let result = predictions.filter((item) => {
      const search = searchTerm.toLowerCase();
      const severity = getSeverity(item);

      const matchesSearch =
        String(item.prediction_id || '')
          .toLowerCase()
          .includes(search) ||
        String(item.status || '')
          .toLowerCase()
          .includes(search) ||
        String(item.node_id || '')
          .toLowerCase()
          .includes(search) ||
        String(item.serial_number || '')
          .toLowerCase()
          .includes(search) ||
        severity.toLowerCase().includes(search);

      const matchesStatus =
        filterStatus === 'all' ||
        severity.toLowerCase() === filterStatus;

      return matchesSearch && matchesStatus;
    });

    result = [...result].sort((a, b) => {
      const dateA = new Date(a.created_at || 0).getTime();
      const dateB = new Date(b.created_at || 0).getTime();

      return sortOrder === 'newest'
        ? dateB - dateA
        : dateA - dateB;
    });

    return result;
  }, [predictions, searchTerm, filterStatus, sortOrder]);

  const apiConnected = !loading && !error;

  return (
    <div className="min-h-screen bg-[#050806] text-white flex font-mono">

      {/* SIDEBAR */}
      <aside className="hidden lg:flex w-[250px] shrink-0 flex-col bg-[#080d09] border-r border-white/[0.06] p-6">

        <a href="#overview" className="flex items-center gap-3 mb-14">
          <div className="w-10 h-10 rounded-xl bg-green-400/10 border border-green-400/30 flex items-center justify-center shadow-[0_0_25px_rgba(74,222,128,0.12)]">
            <Activity className="text-green-400" size={22} />
          </div>

          <div>
            <h1 className="text-xl font-bold tracking-[3px]">
              SENTRY<span className="text-green-400">AI</span>
            </h1>
            <p className="text-[9px] tracking-[3px] text-gray-600">
              INTELLIGENCE PLATFORM
            </p>
          </div>
        </a>

        <p className="text-[9px] tracking-[3px] text-gray-600 mb-4">
          CONTROL CENTER
        </p>

        <nav className="space-y-2">
          <NavItem icon={<LayoutDashboard size={17} />} label="Overview" href="#overview" active />
          <NavItem icon={<HardDrive size={17} />} label="Drive Monitor" href="#nodes" />
          <NavItem icon={<ShieldCheck size={17} />} label="Anomaly Analysis" href="#analytics" />
          <NavItem icon={<Database size={17} />} label="Data Records" href="#records" />
        </nav>

        <div className="mt-auto">
          <div className="rounded-xl border border-green-900/40 bg-green-400/[0.04] p-4">
            <div className="flex items-center gap-2 mb-3">
              <span className={`w-2 h-2 rounded-full ${apiConnected ? 'bg-green-400 animate-pulse' : 'bg-amber-400'}`} />
              <span className={`text-[10px] tracking-widest ${apiConnected ? 'text-green-400' : 'text-amber-400'}`}>
                {apiConnected ? 'API CONNECTED' : 'CHECK CONNECTION'}
              </span>
            </div>

            <p className="text-[10px] text-gray-600 leading-relaxed">
              Predictive hardware intelligence powered by Isolation Forest.
            </p>
          </div>

          <p className="text-[9px] text-gray-700 mt-6 tracking-widest">
            SENTRYAI // CORE V1.0
          </p>
        </div>
      </aside>

      {/* MAIN */}
      <main className="flex-1 min-w-0 relative overflow-hidden">

        <div className="absolute top-0 right-0 w-[500px] h-[400px] bg-green-500/[0.045] blur-[120px] pointer-events-none" />

        <div className="relative z-10 p-5 md:p-8 xl:p-10 max-w-[1600px] mx-auto">

          {/* HEADER */}
          <header id="overview" className="flex flex-wrap justify-between items-center gap-5 mb-9">

            <div>
              <div className="flex items-center gap-2 text-[9px] text-gray-600 tracking-[3px] mb-3">
                <span>WORKSPACE</span>
                <span>/</span>
                <span className="text-green-500">OVERVIEW</span>
              </div>

              <h2 className="text-2xl md:text-3xl font-bold tracking-wide">
                Infrastructure <span className="text-green-400">Overview</span>
              </h2>

              <p className="text-xs text-gray-500 mt-2">
                Hardware intelligence and anomaly monitoring
              </p>
            </div>

            <div className="flex items-center gap-3">
              <div className="hidden sm:flex items-center gap-2 px-3 py-2 rounded-lg border border-green-900/40 bg-green-400/[0.04]">
                <Radio size={14} className={apiConnected ? 'text-green-400' : 'text-amber-400'} />
                <span className="text-[9px] tracking-widest text-green-400">
                  {apiConnected ? 'API AVAILABLE' : loading ? 'CONNECTING' : 'CONNECTION ISSUE'}
                </span>
              </div>

              <button
                onClick={() => loadPredictions(true)}
                disabled={loading}
                className="flex items-center gap-2 px-4 py-2.5 rounded-lg bg-green-400 text-black text-xs font-bold hover:bg-green-300 transition disabled:opacity-50"
              >
                <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
                {loading ? 'LOADING' : 'REFRESH'}
              </button>
            </div>
          </header>

          {/* STATUS STRIP */}
          <div className="flex flex-wrap gap-x-7 gap-y-3 mb-8 border-y border-white/[0.06] py-4">
            <Status label="API CONNECTION" active={apiConnected} />
            <Status label="PREDICTION HISTORY" active={apiConnected} />
            <Status label="MODEL INFERENCE" active={apiConnected} />
          </div>

          {/* HERO PANEL */}
          <section className="relative overflow-hidden rounded-2xl border border-green-900/40 bg-gradient-to-br from-[#101b12] via-[#0b110d] to-[#080b09] p-6 md:p-8 mb-7">

            <div className="absolute right-0 top-0 opacity-[0.07]">
              <Cpu size={210} strokeWidth={0.7} />
            </div>

            <div className="relative z-10 flex flex-wrap justify-between items-center gap-8">
              <div>
                <div className="flex items-center gap-2 text-green-400 text-[10px] tracking-[3px] mb-4">
                  <Zap size={14} />
                  PREDICTIVE INTELLIGENCE ENGINE
                </div>

                <h3 className="text-2xl md:text-3xl font-bold max-w-xl leading-tight">
                  Hardware health.
                  <br />
                  <span className="text-green-400">Before failure.</span>
                </h3>

                <p className="text-gray-500 text-xs leading-6 mt-4 max-w-lg">
                  SentryAI analyzes SMART telemetry to identify unusual drive
                  behaviour and surface potential hardware risks.
                </p>
              </div>

              <div className="w-full sm:w-auto min-w-[180px] rounded-xl border border-green-500/20 bg-black/30 p-5">
                <div className="flex items-center gap-2 text-gray-500 text-[9px] tracking-widest mb-4">
                  <Activity size={13} className="text-green-400" />
                  ENGINE STATUS
                </div>

                <div className={`text-xl font-bold ${
                  error ? 'text-red-400' : loading ? 'text-amber-400' : 'text-green-400'
                }`}>
                  {error ? 'OFFLINE' : loading ? 'CHECKING' : 'CONNECTED'}
                </div>

                <p className="text-gray-600 text-[9px] mt-2">
                  {error ? 'CHECK BACKEND SERVICE' : 'PREDICTION API'}
                </p>
              </div>
            </div>
          </section>

          {/* LIVE NODE MONITORING */}
          <section id="nodes" className="mb-7">

            <div className="flex flex-wrap justify-between items-center gap-3 mb-5">
              <div>
                <h3 className="text-sm font-bold tracking-wider">
                  LIVE NODE MONITORING
                </h3>
                <p className="text-[10px] text-gray-600 mt-2">
                  Six simulated data-center nodes // Live SMART telemetry
                </p>
              </div>

              <span className="flex items-center gap-2 text-[9px] tracking-widest text-green-400 border border-green-900/50 rounded-md px-3 py-2">
                <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />
                AUTO REFRESH // 2 SEC
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">

              {nodeLatest.map(({ nodeId, prediction }) => {
                const severity = getSeverity(prediction);
                const severityColor = getSeverityColor(severity);

                return (
                  <div
                    key={nodeId}
                    className={`rounded-2xl border bg-[#0a100c] p-5 transition ${
                      severity === 'Critical'
                        ? 'border-red-500/30 shadow-[0_0_20px_rgba(239,68,68,0.06)]'
                        : severity === 'Warning'
                          ? 'border-amber-500/30 shadow-[0_0_20px_rgba(245,158,11,0.05)]'
                          : 'border-white/[0.07] hover:border-green-500/30'
                    }`}
                  >

                    <div className="flex justify-between items-center mb-5">
                      <div className="flex items-center gap-3">
                        <div className="rounded-lg bg-green-400/10 border border-green-400/20 p-2">
                          <Server size={18} className="text-green-400" />
                        </div>

                        <div>
                          <h4 className="text-xs font-bold">{nodeId}</h4>
                          <p className="text-[9px] text-gray-600 mt-1">
                            DATA CENTER NODE
                          </p>
                        </div>
                      </div>

                      <span
                        className="text-[9px] px-2.5 py-1.5 rounded-full border"
                        style={{
                          color: severityColor,
                          borderColor: `${severityColor}55`,
                          backgroundColor: `${severityColor}12`,
                        }}
                      >
                        {severity.toUpperCase()}
                      </span>
                    </div>

                    <div className="space-y-3">

                      <div className="flex justify-between text-[10px] gap-3">
                        <span className="text-gray-600">DRIVE SERIAL</span>
                        <span className="text-gray-300">
                          {prediction?.serial_number || 'Awaiting data'}
                        </span>
                      </div>

                      <div className="flex justify-between text-[10px] gap-3">
                        <span className="text-gray-600">DRIVE MODEL</span>
                        <span className="text-gray-300 text-right truncate">
                          {prediction?.drive_model || 'Awaiting data'}
                        </span>
                      </div>

                      <div className="border-t border-white/[0.06] pt-4 mt-3">
                        <p className="text-[9px] tracking-widest text-gray-600 mb-2">
                          ANOMALY SCORE
                        </p>

                        <p
                          className="text-2xl font-bold"
                          style={{
                            color: prediction ? severityColor : '#4b5563'
                          }}
                        >
                          {prediction
                            ? Number(prediction.anomaly_score).toFixed(6)
                            : '--'}
                        </p>
                      </div>

                      <div className="flex justify-between items-center text-[9px] pt-2 gap-3">
                        <span className="text-gray-600">
                          LAST TELEMETRY
                        </span>
                        <span className="text-gray-500 text-right">
                          {prediction
                            ? prediction.telemetry_date || formatDate(prediction.created_at)
                            : 'No data received'}
                        </span>
                      </div>

                      <ObservationFlags prediction={prediction} />
                      {prediction && (
                        <button
                          type="button"
                          className="text-[10px] text-green-400 hover:underline"
                          onClick={() => setSelectedPrediction(prediction)}
                        >
                          View details
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}

            </div>
          </section>

          {/* METRICS */}
          <section id="metrics" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-7">

            <MetricCard
              title="TOTAL PREDICTIONS"
              value={predictions.length}
              subtitle="LATEST 100 RECORDS"
              icon={<HardDrive size={19} />}
              accent="green"
            />

            <MetricCard
              title="NORMAL"
              value={normalCount}
              subtitle="NO ANOMALY FLAGGED"
              icon={<CheckCircle2 size={19} />}
              accent="green"
            />

            <MetricCard
              title="WARNING"
              value={warningCount}
              subtitle="ANOMALOUS TELEMETRY"
              icon={<AlertTriangle size={19} />}
              accent="amber"
            />

            <MetricCard
              title="CRITICAL"
              value={criticalCount}
              subtitle="HIGH-SEVERITY ANOMALY"
              icon={<AlertTriangle size={19} />}
              accent="red"
            />

          </section>

          {/* ANALYTICS */}
          <section id="analytics" className="grid grid-cols-1 xl:grid-cols-3 gap-5 mb-7">

            {/* SCORE CHART */}
            <div className="xl:col-span-2 rounded-2xl border border-white/[0.07] bg-[#0a100c] p-5 md:p-6">

              <div className="flex flex-wrap justify-between items-center gap-3 mb-7">
                <div>
                  <h3 className="text-sm font-bold tracking-wider">
                    ANOMALY SCORE ANALYTICS
                  </h3>
                  <p className="text-[10px] text-gray-600 mt-2">
                    Recent model inference scores
                  </p>
                </div>

                <span className="text-[9px] text-green-400 border border-green-900/50 rounded-md px-3 py-2">
                  PREDICTION DATA
                </span>
              </div>

              {chartData.length > 0 ? (
                <div className="h-[230px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>
                      <defs>
                        <linearGradient id="scoreGradient" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#4ade80" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#4ade80" stopOpacity={0} />
                        </linearGradient>
                      </defs>

                      <CartesianGrid stroke="#ffffff0c" vertical={false} />

                      <XAxis
                        dataKey="name"
                        tick={{ fill: '#647568', fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                      />

                      <YAxis
                        tick={{ fill: '#647568', fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                        width={55}
                      />

                      <Tooltip
                        contentStyle={{
                          background: '#101a12',
                          border: '1px solid #285b35',
                          borderRadius: '10px',
                          color: '#fff',
                          fontSize: '11px'
                        }}
                        formatter={(value) => [
                          Number(value).toFixed(6),
                          'Anomaly Score'
                        ]}
                        labelFormatter={(label, payload) => {
                          const point = payload?.[0]?.payload;
                          return point
                            ? `${label} // ${point.severity.toUpperCase()}`
                            : label;
                        }}
                      />

                      <Area
                        type="monotone"
                        dataKey="score"
                        stroke="#4ade80"
                        strokeWidth={2}
                        fill="url(#scoreGradient)"
                        dot={(props) => {
                          const { cx, cy, payload } = props;

                          return (
                            <circle
                              key={payload.name}
                              cx={cx}
                              cy={cy}
                              r={5}
                              fill={payload.color}
                              stroke={payload.color}
                              strokeWidth={2}
                            />
                          );
                        }}
                        activeDot={{ r: 7 }}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="h-[230px] flex items-center justify-center text-xs text-gray-600">
                  {loading ? 'LOADING ANALYTICS...' : 'NO CHART DATA AVAILABLE'}
                </div>
              )}

              <div className="flex flex-wrap gap-5 mt-4 text-[9px] text-gray-500">
                {distributionData.map(item => (
                  <span key={item.name} className="flex items-center gap-2">
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{ backgroundColor: item.color }}
                    />
                    {item.name.toUpperCase()}
                  </span>
                ))}
              </div>

              <p className="text-[9px] text-gray-700 mt-3">
                SCORE TREND // LATEST PREDICTION RECORDS
              </p>
            </div>

            {/* DISTRIBUTION */}
            <div className="rounded-2xl border border-white/[0.07] bg-[#0a100c] p-5 md:p-6">

              <div className="mb-4">
                <h3 className="text-sm font-bold tracking-wider">
                  PREDICTION DISTRIBUTION
                </h3>
                <p className="text-[10px] text-gray-600 mt-2">
                  Normal, Warning and Critical records
                </p>
              </div>

              {predictions.length > 0 ? (
                <>
                  <div className="relative h-[210px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={distributionData}
                          dataKey="value"
                          nameKey="name"
                          cx="50%"
                          cy="50%"
                          innerRadius={58}
                          outerRadius={82}
                          paddingAngle={predictions.length > 0 ? 3 : 0}
                          stroke="none"
                        >
                          {distributionData.map((entry) => (
                            <Cell key={entry.name} fill={entry.color} />
                          ))}
                        </Pie>

                        <Tooltip
                          contentStyle={{
                            background: '#101a12',
                            border: '1px solid #285b35',
                            borderRadius: '10px',
                            color: '#fff',
                            fontSize: '11px'
                          }}
                        />
                      </PieChart>
                    </ResponsiveContainer>

                    <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                      <span className="text-3xl font-bold text-white">
                        {predictions.length}
                      </span>
                      <span className="text-[9px] tracking-widest text-gray-500 mt-1">
                        TOTAL
                      </span>
                    </div>
                  </div>

                  <div className="space-y-4 mt-3">
                    {distributionData.map((item) => (
                      <div key={item.name} className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-full"
                            style={{ backgroundColor: item.color }}
                          />
                          <span className="text-[10px] text-gray-400">
                            {item.name.toUpperCase()}
                          </span>
                        </div>

                        <div className="flex items-center gap-3">
                          <span className="text-xs font-bold text-white">
                            {item.value}
                          </span>
                          <span className="text-[9px] text-gray-600 w-10 text-right">
                            {((item.value / predictions.length) * 100).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="h-[260px] flex flex-col items-center justify-center text-center">
                  <Activity size={28} className="text-gray-700 mb-3" />
                  <p className="text-xs text-gray-500">
                    {loading ? 'LOADING DISTRIBUTION...' : 'NO PREDICTIONS YET'}
                  </p>
                  <p className="text-[9px] text-gray-700 mt-2">
                    Submit telemetry to generate chart data
                  </p>
                </div>
              )}
            </div>
          </section>

          {/* ENGINE INFORMATION */}
          <section className="rounded-2xl border border-white/[0.07] bg-[#0a100c] p-5 md:p-6 mb-7">

            <h3 className="text-sm font-bold tracking-wider mb-2">
              ENGINE INFORMATION
            </h3>

            <p className="text-[10px] text-gray-600 mb-5">
              ML infrastructure details
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-x-6">
              <InfoRow icon={<Cpu size={16} />} label="ML ALGORITHM" value="Isolation Forest" />
              <InfoRow icon={<Server size={16} />} label="API FRAMEWORK" value="FastAPI" />
              <InfoRow icon={<Database size={16} />} label="DATABASE" value="MongoDB" />
              <InfoRow icon={<Activity size={16} />} label="INPUT SOURCE" value="SMART Telemetry" />
            </div>

            <div className="mt-5 rounded-lg bg-green-400/[0.04] border border-green-900/40 p-4">
              <p className="text-[9px] text-gray-500 tracking-widest mb-2">
                INFERENCE RECORDS
              </p>

              <p className="text-2xl text-green-400 font-bold">
                {predictions.length.toString().padStart(2, '0')}
              </p>

              <p className="text-[9px] text-gray-600 mt-1">
                Retrieved from prediction history
              </p>
            </div>
          </section>

          {/* PREDICTION RECORDS */}
          <section id="records" className="rounded-2xl border border-white/[0.07] bg-[#0a100c] overflow-hidden">

            <div className="flex flex-wrap justify-between items-center gap-3 p-5 md:p-6 border-b border-white/[0.06]">
              <div>
                <div className="flex items-center gap-2">
                  <Terminal size={17} className="text-green-400" />
                  <h3 className="text-sm font-bold tracking-wider">
                    RECENT PREDICTION LOGS
                  </h3>
                </div>

                <p className="text-[10px] text-gray-600 mt-2">
                  Recorded hardware telemetry analysis
                </p>
              </div>

              <span className="text-[9px] text-gray-500 border border-white/10 rounded-md px-3 py-2">
                {filteredPredictions.length} / {predictions.length} RECORDS
              </span>
            </div>

            {/* SEARCH AND FILTER CONTROLS */}
            <div className="flex flex-col md:flex-row gap-3 p-5 border-b border-white/[0.05]">

              <div className="relative flex-1">
                <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-600" />
                <input
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Search by node, serial, prediction ID or severity..."
                  className="w-full rounded-lg border border-white/[0.08] bg-black/20 py-3 pl-10 pr-4 text-xs text-white outline-none focus:border-green-500/40 placeholder:text-gray-700"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <div className="relative">
                  <Filter size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-500 pointer-events-none" />
                  <select
                    value={filterStatus}
                    onChange={(e) => setFilterStatus(e.target.value)}
                    className="appearance-none rounded-lg border border-white/[0.08] bg-[#0b110d] py-3 pl-9 pr-9 text-[10px] text-gray-300 outline-none focus:border-green-500/40"
                  >
                    <option value="all">All severities</option>
                    <option value="normal">Normal</option>
                    <option value="warning">Warning</option>
                    <option value="critical">Critical</option>
                  </select>
                  <ChevronDown size={12} className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-500 pointer-events-none" />
                </div>

                <div className="relative">
                  <Clock size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-500 pointer-events-none" />
                  <select
                    value={sortOrder}
                    onChange={(e) => setSortOrder(e.target.value)}
                    className="appearance-none rounded-lg border border-white/[0.08] bg-[#0b110d] py-3 pl-9 pr-9 text-[10px] text-gray-300 outline-none focus:border-green-500/40"
                  >
                    <option value="newest">Newest first</option>
                    <option value="oldest">Oldest first</option>
                  </select>
                  <ChevronDown size={12} className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-500 pointer-events-none" />
                </div>
              </div>
            </div>

            {loading && (
              <div className="p-10 text-center">
                <RefreshCw size={20} className="text-green-400 animate-spin mx-auto mb-3" />
                <p className="text-xs text-green-400">
                  RETRIEVING TELEMETRY RECORDS...
                </p>
              </div>
            )}

            {error && (
              <div className="p-8 text-center">
                <AlertTriangle size={25} className="text-red-400 mx-auto mb-3" />
                <p className="text-xs text-red-400">{error}</p>
                <button
                  onClick={() => loadPredictions(true)}
                  className="mt-4 text-[10px] text-green-400 hover:text-green-300"
                >
                  TRY AGAIN
                </button>
              </div>
            )}

            {!loading && !error && predictions.length === 0 && (
              <div className="p-10 text-center">
                <Database size={25} className="text-gray-700 mx-auto mb-3" />
                <p className="text-xs text-gray-500">
                  NO PREDICTION RECORDS FOUND
                </p>
                <p className="text-[9px] text-gray-700 mt-2">
                  Submit telemetry through the prediction API to create records.
                </p>
              </div>
            )}

            {!loading && !error && predictions.length > 0 && filteredPredictions.length === 0 && (
              <div className="p-10 text-center">
                <Search size={24} className="text-gray-700 mx-auto mb-3" />
                <p className="text-xs text-gray-500">
                  NO MATCHING RECORDS
                </p>
                <button
                  onClick={() => {
                    setSearchTerm('');
                    setFilterStatus('all');
                  }}
                  className="mt-4 text-[10px] text-green-400 hover:text-green-300"
                >
                  CLEAR SEARCH AND FILTERS
                </button>
              </div>
            )}

            {!loading && !error && filteredPredictions.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[700px] text-left">
                  <thead className="bg-white/[0.02] text-[9px] text-gray-600 tracking-widest">
                    <tr>
                      <th className="p-5">NODE</th>
                      <th className="p-5">SEVERITY</th>
                      <th className="p-5">ANOMALY SCORE</th>
                      <th className="p-5">TIMESTAMP</th>
                      <th className="p-5">RECORD ID</th>
                      <th className="p-5">ACTION</th>
                    </tr>
                  </thead>

                  <tbody>
                    {filteredPredictions.map((item) => {
                      const severity = getSeverity(item);
                      const severityColor = getSeverityColor(severity);

                      return (
                        <tr
                          key={item.prediction_id}
                          onClick={() => setSelectedPrediction(item)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setSelectedPrediction(item);
                            }
                          }}
                          tabIndex={0}
                          role="button"
                          aria-label={`View prediction ${item.prediction_id}`}
                          className="border-t border-white/[0.04] hover:bg-green-400/[0.06] focus:bg-green-400/[0.06] focus:outline-none transition cursor-pointer"
                        >
                          <td className="p-5 text-[10px] text-gray-300">
                            {item.node_id || 'N/A'}
                          </td>

                          <td className="p-5">
                            <span
                              className="inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-[9px] border"
                              style={{
                                color: severityColor,
                                borderColor: `${severityColor}55`,
                                backgroundColor: `${severityColor}12`,
                              }}
                            >
                              <span
                                className="w-1.5 h-1.5 rounded-full"
                                style={{ backgroundColor: severityColor }}
                              />
                              {severity.toUpperCase()}
                            </span>
                          </td>

                          <td
                            className="p-5 text-xs"
                            style={{ color: severityColor }}
                          >
                            {Number(item.anomaly_score).toFixed(6)}
                          </td>

                          <td className="p-5 text-[10px] text-gray-500">
                            {formatDate(item.created_at)}
                          </td>

                          <td className="p-5 text-[10px] text-gray-600">
                            {item.prediction_id
                              ? String(item.prediction_id).slice(-8)
                              : 'N/A'}
                          </td>

                          <td className="p-5">
                            <span className="inline-flex items-center gap-2 text-[10px] text-green-400">
                              <Eye size={13} />
                              VIEW
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* FOOTER */}
          <footer className="flex flex-wrap justify-between gap-3 mt-8 text-[9px] text-gray-700 tracking-widest">
            <span>SENTRYAI // HARDWARE INTELLIGENCE</span>
            <span>ISOLATION FOREST // TELEMETRY ENGINE</span>
          </footer>

        </div>
      </main>

      {/* PREDICTION DETAILS MODAL */}
      {selectedPrediction && (() => {
        const severity = getSeverity(selectedPrediction);
        const severityColor = getSeverityColor(severity);

        let interpretation = '';

        if (severity === 'Normal') {
          interpretation =
            'The Isolation Forest model did not flag this telemetry as anomalous. Continue routine monitoring of the drive and its SMART parameters.';
        } else if (severity === 'Warning') {
          interpretation =
            'The model detected anomalous telemetry. This record is classified as Warning and warrants closer monitoring of the drive and its SMART trends.';
        } else if (severity === 'Critical') {
          interpretation =
            'The model detected a strongly anomalous telemetry score. This record is classified as Critical and warrants prompt investigation of the associated drive.';
        } else {
          interpretation =
            'The severity of this prediction could not be determined from the available model output.';
        }

        return (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4"
            onClick={() => setSelectedPrediction(null)}
            role="presentation"
          >
            <div
              className="w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-2xl border border-green-500/20 bg-[#0a100c] p-6 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
              role="dialog"
              aria-modal="true"
              aria-labelledby="prediction-modal-title"
            >
              {/* MODAL HEADER */}
              <div className="flex justify-between items-start mb-6">
                <div>
                  <p className="text-[9px] tracking-[3px] text-green-400 mb-2">
                    SENTRYAI // RECORD INSPECTION
                  </p>
                  <h2 id="prediction-modal-title" className="text-xl font-bold">
                    Prediction Details
                  </h2>
                  <p className="text-[10px] text-gray-500 mt-2 break-all">
                    ID: {selectedPrediction.prediction_id || 'N/A'}
                  </p>
                </div>

                <button
                  onClick={() => setSelectedPrediction(null)}
                  aria-label="Close prediction details"
                  className="text-gray-500 hover:text-white transition p-1"
                >
                  <X size={22} />
                </button>
              </div>

              {/* NODE INFORMATION */}
              <div className="rounded-xl border border-white/[0.07] p-4 mb-6">
                <p className="text-[9px] tracking-widest text-gray-500 mb-3">
                  NODE INFORMATION
                </p>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                  <p className="text-gray-400">
                    NODE: <span className="text-green-400">{selectedPrediction.node_id || 'N/A'}</span>
                  </p>
                  <p className="text-gray-400">
                    SERIAL: <span className="text-white">{selectedPrediction.serial_number || 'N/A'}</span>
                  </p>
                  <p className="text-gray-400">
                    MODEL: <span className="text-white">{selectedPrediction.drive_model || 'N/A'}</span>
                  </p>
                  <p className="text-gray-400">
                    TELEMETRY DATE: <span className="text-white">{selectedPrediction.telemetry_date || 'N/A'}</span>
                  </p>
                </div>
              </div>

              {/* SEVERITY AND SCORE */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-6">
                <div
                  className="rounded-xl border p-4"
                  style={{
                    borderColor: `${severityColor}55`,
                    backgroundColor: `${severityColor}12`,
                  }}
                >
                  <p className="text-[9px] tracking-widest text-gray-500 mb-3">
                    PREDICTION SEVERITY
                  </p>
                  <p
                    className="text-xl font-bold"
                    style={{ color: severityColor }}
                  >
                    {severity.toUpperCase()}
                  </p>
                </div>

                <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                  <p className="text-[9px] tracking-widest text-gray-500 mb-3">
                    ANOMALY SCORE
                  </p>
                  <p className="text-xl font-bold text-white">
                    {Number(selectedPrediction.anomaly_score).toFixed(6)}
                  </p>
                </div>
              </div>

              {/* INTERPRETATION */}
              <div className="rounded-xl border border-white/[0.07] p-4 mb-6">
                <p className="text-[9px] tracking-widest text-gray-500 mb-2">
                  MODEL INTERPRETATION
                </p>
                <p className="text-xs text-gray-300 leading-relaxed">
                  {interpretation}
                </p>
                <p className="text-[9px] text-gray-600 mt-3">
                  An anomaly flag indicates unusual telemetry, not a confirmed hardware failure.
                </p>
              </div>

              <DriveEvidence prediction={selectedPrediction} />
              <DriveHistory key={selectedPrediction.prediction_id} prediction={selectedPrediction} />

              {/* CLASSIFICATION THRESHOLDS */}
              <div className="rounded-xl border border-white/[0.07] p-4 mb-6">
                <p className="text-[9px] tracking-widest text-gray-500 mb-3">
                  OPERATIONAL SEVERITY BOUNDARIES
                </p>

                <div className="space-y-3 text-[10px]">
                  <div className="flex justify-between gap-3">
                    <span className="text-green-400">NORMAL</span>
                    <span className="text-gray-400">Score ≥ -0.05</span>
                  </div>
                  <div className="flex justify-between gap-3">
                    <span className="text-amber-400">WARNING</span>
                    <span className="text-gray-400">-0.15 ≤ score &lt; -0.05</span>
                  </div>
                  <div className="flex justify-between gap-3">
                    <span className="text-red-400">CRITICAL</span>
                    <span className="text-gray-400">Score &lt; -0.15</span>
                  </div>
                </div>

                <p className="text-[9px] text-gray-600 mt-3">
                  The Critical boundary is provisional and requires validation against evaluation data.
                </p>
              </div>

              {/* TIMESTAMP */}
              <div className="rounded-xl border border-white/[0.07] p-4 mb-6">
                <p className="text-[9px] tracking-widest text-gray-500 mb-2">
                  RECORDED AT
                </p>
                <p className="text-xs text-gray-300">
                  {formatDate(selectedPrediction.created_at)}
                </p>
              </div>

              {/* SMART TELEMETRY */}
              <div>
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-xs font-bold tracking-wider">
                    SMART TELEMETRY PARAMETERS
                  </h3>
                  <span className="text-[9px] text-gray-600">
                    {SMART_FIELDS.length} FEATURES
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {SMART_FIELDS.map(([label, key]) => (
                    <div
                      key={key}
                      className="flex justify-between items-center rounded-lg border border-white/[0.06] bg-white/[0.02] p-3"
                    >
                      <span className="text-[10px] text-gray-500">
                        {label}
                      </span>
                      <span className="text-xs font-bold text-green-400">
                        {selectedPrediction.telemetry?.[key] ?? 'N/A'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* CLOSE BUTTON */}
              <button
                onClick={() => setSelectedPrediction(null)}
                className="w-full mt-7 rounded-lg bg-green-400 py-3 text-xs font-bold text-black hover:bg-green-300 transition"
              >
                CLOSE DETAILS
              </button>

              <p className="text-center text-[9px] text-gray-700 mt-3">
                PRESS ESC TO CLOSE
              </p>
            </div>
          </div>
        );
      })()}
    </div>
  );
}

function NavItem({ icon, label, href, active }) {
  return (
    <a
      href={href}
      className={`flex items-center gap-3 rounded-lg p-3 text-xs transition ${
        active
          ? 'bg-green-400/10 text-green-400 border border-green-400/10'
          : 'text-gray-600 hover:text-green-400 hover:bg-white/[0.02]'
      }`}
    >
      {icon}
      {label}
      {active && <ArrowUpRight size={13} className="ml-auto" />}
    </a>
  );
}

function Status({ label, active }) {
  return (
    <div className="flex items-center gap-2 text-[9px] tracking-wider">
      <span className={`w-1.5 h-1.5 rounded-full ${
        active ? 'bg-green-400' : 'bg-red-400'
      }`} />

      <span className={active ? 'text-gray-500' : 'text-red-400'}>
        {label}
      </span>

      <span className={active ? 'text-green-500' : 'text-red-400'}>
        {active ? 'ONLINE' : 'CHECK'}
      </span>
    </div>
  );
}

function MetricCard({ title, value, subtitle, icon, accent }) {
  const isRed = accent === 'red';
  const isAmber = accent === 'amber';

  return (
    <div className="group relative overflow-hidden rounded-2xl border border-white/[0.07] bg-[#0a100c] p-5 md:p-6 hover:border-green-500/30 transition duration-300">

      <div className={`absolute -right-8 -top-8 w-28 h-28 rounded-full blur-[55px] ${
        isRed
          ? 'bg-red-500/10'
          : isAmber
            ? 'bg-amber-400/10'
            : 'bg-green-400/10'
      }`} />

      <div className="relative flex justify-between items-start">
        <p className="text-[9px] tracking-[2px] text-gray-500">
          {title}
        </p>

        <div className={`p-2.5 rounded-xl border ${
          isRed
            ? 'text-red-400 border-red-500/20 bg-red-400/[0.05]'
            : isAmber
              ? 'text-amber-400 border-amber-500/20 bg-amber-400/[0.05]'
              : 'text-green-400 border-green-500/20 bg-green-400/[0.05]'
        }`}>
          {icon}
        </div>
      </div>

      <div className="relative mt-5">
        <h3 className={`text-4xl font-bold tracking-tight ${
          isRed
            ? 'text-red-400'
            : isAmber
              ? 'text-amber-400'
              : 'text-white'
        }`}>
          {value.toString().padStart(2, '0')}
        </h3>

        <p className="text-[9px] tracking-widest text-gray-600 mt-3">
          {subtitle}
        </p>
      </div>
    </div>
  );
}

function InfoRow({ icon, label, value }) {
  return (
    <div className="flex items-center justify-between gap-3 py-3 border-b border-white/[0.05]">
      <div className="flex items-center gap-3 text-gray-500">
        <span className="text-green-500">{icon}</span>
        <span className="text-[9px] tracking-wider">{label}</span>
      </div>

      <span className="text-[10px] text-gray-300">{value}</span>
    </div>
  );
}

export default App;
