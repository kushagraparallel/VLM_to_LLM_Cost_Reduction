import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  BarChart,
  ChartLegend,
  LineChart,
  PATH_COLORS,
  PATH_LABELS,
  StatTile,
  formatCompactNumber,
  formatDuration,
  formatUsd,
} from "./charts";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const PAGE_SIZE = 10;

type PathSummary = {
  provider?: string | null;
  model?: string | null;
  path_seconds?: number | null;
  cost_usd?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  error?: string | null;
};

type RunSummary = {
  run_id: string;
  created_at: string;
  prompt: string;
  direct_vlm: PathSummary;
  structured_pipeline: PathSummary;
  preferred_path: "direct_vlm" | "structured_pipeline" | "tie" | null;
  direct_vlm_rating: number | null;
  structured_pipeline_rating: number | null;
  comment: string | null;
};

type HistoryStats = {
  total_runs: number;
  averages: {
    direct_vlm_seconds: number | null;
    structured_pipeline_seconds: number | null;
    direct_vlm_cost_usd: number | null;
    structured_pipeline_cost_usd: number | null;
    direct_vlm_input_tokens: number | null;
    direct_vlm_output_tokens: number | null;
    structured_pipeline_input_tokens: number | null;
    structured_pipeline_output_tokens: number | null;
  };
  error_counts: { direct_vlm: number; structured_pipeline: number };
  preference_counts: Record<string, number>;
  timeseries: Array<{
    run_id: string;
    created_at: string;
    direct_vlm_seconds: number | null;
    structured_pipeline_seconds: number | null;
    direct_vlm_cost_usd: number | null;
    structured_pipeline_cost_usd: number | null;
  }>;
};

function formatTimestamp(iso: string): string {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export default function History() {
  const [stats, setStats] = useState<HistoryStats | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const [statsResponse, runsResponse] = await Promise.all([
          fetch(API_BASE + "/api/v1/history/stats?limit=200"),
          fetch(API_BASE + `/api/v1/history?limit=${PAGE_SIZE}&offset=${page * PAGE_SIZE}`),
        ]);
        if (!statsResponse.ok || !runsResponse.ok) throw new Error("The history request failed.");
        const statsData: HistoryStats = await statsResponse.json();
        const runsData: { runs: RunSummary[]; total: number } = await runsResponse.json();
        if (cancelled) return;
        setStats(statsData);
        setRuns(runsData.runs);
        setTotal(runsData.total);
      } catch (caught) {
        if (!cancelled) setError(caught instanceof Error ? caught.message : "Unable to reach the API.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [page]);

  const timeseries = stats?.timeseries ?? [];
  const latencyData = timeseries.map((point) => ({
    x: formatTimestamp(point.created_at),
    direct_vlm: point.direct_vlm_seconds,
    structured_pipeline: point.structured_pipeline_seconds,
  }));
  const costData = timeseries.map((point) => ({
    x: formatTimestamp(point.created_at),
    direct_vlm: point.direct_vlm_cost_usd,
    structured_pipeline: point.structured_pipeline_cost_usd,
  }));

  const pathSeries = [
    { key: "direct_vlm", label: PATH_LABELS.direct_vlm, color: PATH_COLORS.direct_vlm },
    { key: "structured_pipeline", label: PATH_LABELS.structured_pipeline, color: PATH_COLORS.structured_pipeline },
  ];

  const preferenceData = (["direct_vlm", "structured_pipeline", "tie", "unrated"] as const).map((key) => ({
    key,
    label: PATH_LABELS[key],
    value: stats?.preference_counts?.[key] ?? 0,
    color: PATH_COLORS[key],
  }));

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <main className="page-shell">
      <header className="topbar">
        <Link className="brand" to="/">
          <span className="brand-mark">V</span>
          <span>Vision Cost Lab</span>
        </Link>
        <nav className="topbar-actions">
          <Link className="nav-button nav-button-active" to="/history">History</Link>
          <span className="status-pill"><span className="status-dot" /> Run history</span>
        </nav>
      </header>

      <section className="hero history-hero">
        <p className="eyebrow">RUN HISTORY · COST &amp; QUALITY OVER TIME</p>
        <h1>Every comparison, tracked</h1>
        <p className="hero-copy">
          Latency, estimated cost, token usage, and human preference across every experiment run so far.
        </p>
      </section>

      {error && <div className="alert error-alert" role="alert">{error}</div>}

      {loading && !stats ? (
        <section className="loading-panel">
          <span className="spinner dark-spinner" />
          <div><strong>Loading history…</strong><p>Fetching past runs and aggregated statistics.</p></div>
        </section>
      ) : stats ? (
        <>
          <section className="stat-tile-row">
            <StatTile label="Total runs" value={stats.total_runs.toLocaleString()} />
            <StatTile
              label="Avg direct VLM cost"
              value={formatUsd(stats.averages.direct_vlm_cost_usd)}
              note="per run"
            />
            <StatTile
              label="Avg structured pipeline cost"
              value={formatUsd(stats.averages.structured_pipeline_cost_usd)}
              note="per run"
            />
            <StatTile
              label="Preferred structured pipeline"
              value={
                stats.total_runs > 0
                  ? Math.round(
                      ((stats.preference_counts.structured_pipeline ?? 0) /
                        Math.max(1, stats.total_runs)) *
                        100,
                    ) + "%"
                  : "—"
              }
              note="of rated runs"
            />
          </section>

          <section className="chart-grid">
            <article className="chart-card">
              <div className="chart-card-title">
                <h3>Average path latency</h3>
                <small>Across every stored run</small>
              </div>
              <BarChart
                data={[
                  {
                    key: "direct_vlm",
                    label: "Direct VLM",
                    value: stats.averages.direct_vlm_seconds,
                    color: PATH_COLORS.direct_vlm,
                  },
                  {
                    key: "structured_pipeline",
                    label: "Structured pipeline",
                    value: stats.averages.structured_pipeline_seconds,
                    color: PATH_COLORS.structured_pipeline,
                  },
                ]}
                valueFormatter={(v) => v.toFixed(2)}
                unit="s"
              />
            </article>

            <article className="chart-card">
              <div className="chart-card-title">
                <h3>Average estimated cost</h3>
                <small>Provider API cost per run</small>
              </div>
              <BarChart
                data={[
                  {
                    key: "direct_vlm",
                    label: "Direct VLM",
                    value: stats.averages.direct_vlm_cost_usd,
                    color: PATH_COLORS.direct_vlm,
                  },
                  {
                    key: "structured_pipeline",
                    label: "Structured pipeline",
                    value: stats.averages.structured_pipeline_cost_usd,
                    color: PATH_COLORS.structured_pipeline,
                  },
                ]}
                valueFormatter={(v) => "$" + v.toFixed(v < 1 ? 6 : 2)}
              />
            </article>

            <article className="chart-card">
              <div className="chart-card-title">
                <h3>Average input tokens</h3>
                <small>Sent to the model per run</small>
              </div>
              <BarChart
                data={[
                  {
                    key: "direct_vlm",
                    label: "Direct VLM",
                    value: stats.averages.direct_vlm_input_tokens,
                    color: PATH_COLORS.direct_vlm,
                  },
                  {
                    key: "structured_pipeline",
                    label: "Structured pipeline",
                    value: stats.averages.structured_pipeline_input_tokens,
                    color: PATH_COLORS.structured_pipeline,
                  },
                ]}
                valueFormatter={(v) => formatCompactNumber(v)}
              />
            </article>

            <article className="chart-card">
              <div className="chart-card-title">
                <h3>Preferred path</h3>
                <small>From submitted human evaluations</small>
              </div>
              <BarChart data={preferenceData} valueFormatter={(v) => v.toFixed(0)} />
            </article>
          </section>

          <section className="chart-grid chart-grid-wide">
            <article className="chart-card chart-card-wide">
              <div className="chart-card-title">
                <h3>Latency over time</h3>
                <small>Most recent {timeseries.length} runs</small>
              </div>
              <ChartLegend series={pathSeries} />
              <LineChart data={latencyData} series={pathSeries} valueFormatter={formatDuration} />
            </article>

            <article className="chart-card chart-card-wide">
              <div className="chart-card-title">
                <h3>Estimated cost over time</h3>
                <small>Most recent {timeseries.length} runs</small>
              </div>
              <ChartLegend series={pathSeries} />
              <LineChart data={costData} series={pathSeries} valueFormatter={formatUsd} />
            </article>
          </section>

          <section className="history-table-section">
            <div className="section-title">
              <div>
                <p className="eyebrow">RUN LOG</p>
                <h2>Past comparisons</h2>
              </div>
              <span className="small-note">{total} run{total === 1 ? "" : "s"} recorded</span>
            </div>
            <div className="history-table-wrap">
              <table className="history-table">
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Prompt</th>
                    <th>Direct VLM</th>
                    <th>Structured pipeline</th>
                    <th>Preferred</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => (
                    <tr key={run.run_id}>
                      <td className="history-table-when">{formatTimestamp(run.created_at)}</td>
                      <td className="history-table-prompt">{run.prompt}</td>
                      <td>
                        {run.direct_vlm.error ? (
                          <span className="history-cell-error">Failed</span>
                        ) : (
                          <>
                            <strong>{formatDuration(run.direct_vlm.path_seconds ?? null)}</strong>
                            <small>{formatUsd(run.direct_vlm.cost_usd ?? null)}</small>
                          </>
                        )}
                      </td>
                      <td>
                        {run.structured_pipeline.error ? (
                          <span className="history-cell-error">Failed</span>
                        ) : (
                          <>
                            <strong>{formatDuration(run.structured_pipeline.path_seconds ?? null)}</strong>
                            <small>{formatUsd(run.structured_pipeline.cost_usd ?? null)}</small>
                          </>
                        )}
                      </td>
                      <td>
                        <span
                          className="history-preference-chip"
                          style={{ color: PATH_COLORS[run.preferred_path ?? "unrated"] }}
                        >
                          {PATH_LABELS[run.preferred_path ?? "unrated"]}
                        </span>
                      </td>
                    </tr>
                  ))}
                  {runs.length === 0 && (
                    <tr>
                      <td colSpan={5} className="history-empty-row">No comparison runs have been recorded yet.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {totalPages > 1 && (
              <div className="history-pagination">
                <button
                  type="button"
                  className="nav-button"
                  disabled={page === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  ← Newer
                </button>
                <span className="small-note">
                  Page {page + 1} of {totalPages}
                </span>
                <button
                  type="button"
                  className="nav-button"
                  disabled={page >= totalPages - 1}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                >
                  Older →
                </button>
              </div>
            )}
          </section>
        </>
      ) : null}

      <footer className="footer">
        <span>Vision Cost Lab · Research prototype</span>
        <span>Statistics are computed from locally stored run records.</span>
      </footer>
    </main>
  );
}
