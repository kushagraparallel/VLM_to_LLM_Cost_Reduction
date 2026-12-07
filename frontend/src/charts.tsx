import { useMemo, useState } from "react";

/** Fixed categorical colors — identity follows the entity everywhere in the
 * history dashboard, never a chart-local palette. Slots 1–3 of the validated
 * default theme (blue/orange/aqua) clear every adjacent + all-pairs CVD gate. */
export const PATH_COLORS = {
  direct_vlm: "#257de0",
  structured_pipeline: "#f47230",
  tie: "#00b894",
  unrated: "#9aa7b1",
} as const;

export const PATH_LABELS: Record<string, string> = {
  direct_vlm: "Direct VLM",
  structured_pipeline: "Structured pipeline",
  tie: "Tie",
  unrated: "Unrated",
};

export function formatCompactNumber(value: number | null): string {
  if (value == null) return "—";
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

export function formatDuration(value: number | null): string {
  return value == null ? "—" : value.toFixed(2) + "s";
}

export function formatUsd(value: number | null): string {
  if (value == null) return "—";
  return "$" + value.toFixed(value < 1 ? 6 : 2);
}

function niceMax(value: number): number {
  if (value <= 0) return 1;
  const magnitude = Math.pow(10, Math.floor(Math.log10(value)));
  const normalized = value / magnitude;
  const step = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  return step * magnitude;
}

function roundedTopBarPath(x: number, yTop: number, width: number, yBase: number, radius: number): string {
  const r = Math.min(radius, width / 2, Math.max(yBase - yTop, 0));
  if (r <= 0) return `M${x},${yBase} L${x},${yTop} L${x + width},${yTop} L${x + width},${yBase} Z`;
  return [
    `M${x},${yBase}`,
    `L${x},${yTop + r}`,
    `Q${x},${yTop} ${x + r},${yTop}`,
    `L${x + width - r},${yTop}`,
    `Q${x + width},${yTop} ${x + width},${yTop + r}`,
    `L${x + width},${yBase}`,
    "Z",
  ].join(" ");
}

export type BarDatum = { key: string; label: string; value: number | null; color: string };

/** A single-series bar chart; color encodes the entity (path), not rank. */
export function BarChart({
  data,
  height = 220,
  valueFormatter = (value: number) => value.toFixed(2),
  unit,
}: {
  data: BarDatum[];
  height?: number;
  valueFormatter?: (value: number) => string;
  unit?: string;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const width = 480;
  const paddingLeft = 46;
  const paddingRight = 14;
  const paddingTop = 28;
  const paddingBottom = 34;
  const plotWidth = width - paddingLeft - paddingRight;
  const plotHeight = height - paddingTop - paddingBottom;

  const values = data.map((d) => d.value ?? 0);
  const maxValue = niceMax(Math.max(...values, 0.0001));
  const barSlot = plotWidth / data.length;
  const barWidth = Math.min(24, barSlot * 0.5);

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((fraction) => fraction * maxValue);

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Bar chart">
        {ticks.map((tick) => {
          const y = paddingTop + plotHeight - (tick / maxValue) * plotHeight;
          return (
            <g key={tick}>
              <line x1={paddingLeft} x2={width - paddingRight} y1={y} y2={y} className="chart-gridline" />
              <text x={paddingLeft - 8} y={y + 3} className="chart-axis-label" textAnchor="end">
                {formatCompactNumber(tick)}
              </text>
            </g>
          );
        })}
        {data.map((item, index) => {
          const value = item.value ?? 0;
          const barHeight = (value / maxValue) * plotHeight;
          const x = paddingLeft + index * barSlot + (barSlot - barWidth) / 2;
          const yTop = paddingTop + plotHeight - barHeight;
          const yBase = paddingTop + plotHeight;
          const isHovered = hovered === item.key;
          return (
            <g
              key={item.key}
              onPointerEnter={() => setHovered(item.key)}
              onPointerLeave={() => setHovered((current) => (current === item.key ? null : current))}
              tabIndex={0}
              onFocus={() => setHovered(item.key)}
              onBlur={() => setHovered((current) => (current === item.key ? null : current))}
            >
              <rect x={x - 6} y={paddingTop} width={barWidth + 12} height={plotHeight} fill="transparent" />
              {item.value != null && (
                <path
                  d={roundedTopBarPath(x, yTop, barWidth, yBase, 4)}
                  fill={item.color}
                  opacity={isHovered ? 1 : 0.92}
                />
              )}
              <text x={x + barWidth / 2} y={yTop - 8} className="chart-bar-value" textAnchor="middle">
                {item.value == null ? "No data" : valueFormatter(value) + (unit ?? "")}
              </text>
              <text x={x + barWidth / 2} y={height - 12} className="chart-axis-label" textAnchor="middle">
                {item.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export type LineSeries = { key: string; label: string; color: string };
export type LinePoint = { x: string } & Record<string, number | null | string>;

/** A multi-series line chart with a shared crosshair + one tooltip for every series. */
export function LineChart({
  data,
  series,
  height = 240,
  valueFormatter = (value: number) => value.toFixed(2),
}: {
  data: LinePoint[];
  series: LineSeries[];
  height?: number;
  valueFormatter?: (value: number) => string;
}) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const width = 640;
  const paddingLeft = 46;
  const paddingRight = 16;
  const paddingTop = 20;
  const paddingBottom = 30;
  const plotWidth = width - paddingLeft - paddingRight;
  const plotHeight = height - paddingTop - paddingBottom;

  const maxValue = useMemo(() => {
    let max = 0;
    for (const point of data) {
      for (const s of series) {
        const value = point[s.key];
        if (typeof value === "number") max = Math.max(max, value);
      }
    }
    return niceMax(max || 1);
  }, [data, series]);

  const xForIndex = (index: number) =>
    data.length <= 1 ? paddingLeft + plotWidth / 2 : paddingLeft + (index / (data.length - 1)) * plotWidth;
  const yForValue = (value: number) => paddingTop + plotHeight - (value / maxValue) * plotHeight;

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((fraction) => fraction * maxValue);

  function handlePointerMove(event: React.PointerEvent<SVGRectElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const relativeX = ((event.clientX - rect.left) / rect.width) * width;
    const fraction = Math.min(1, Math.max(0, (relativeX - paddingLeft) / plotWidth));
    const index = data.length <= 1 ? 0 : Math.round(fraction * (data.length - 1));
    setHoverIndex(Math.min(data.length - 1, Math.max(0, index)));
  }

  const hoveredPoint = hoverIndex != null ? data[hoverIndex] : null;
  const tooltipLeftSide = hoverIndex != null && hoverIndex > data.length / 2;

  if (data.length === 0) {
    return <div className="chart-wrap chart-empty">Not enough runs yet to chart this.</div>;
  }

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Line chart">
        {ticks.map((tick) => {
          const y = yForValue(tick);
          return (
            <g key={tick}>
              <line x1={paddingLeft} x2={width - paddingRight} y1={y} y2={y} className="chart-gridline" />
              <text x={paddingLeft - 8} y={y + 3} className="chart-axis-label" textAnchor="end">
                {formatCompactNumber(tick)}
              </text>
            </g>
          );
        })}

        {series.map((s) => {
          const linePoints = data
            .map((point, index) => {
              const value = point[s.key];
              if (typeof value !== "number") return null;
              return `${xForIndex(index)},${yForValue(value)}`;
            })
            .filter((entry): entry is string => entry !== null);
          if (linePoints.length === 0) return null;
          const lastValue = data[data.length - 1][s.key];
          return (
            <g key={s.key}>
              <polyline
                points={linePoints.join(" ")}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              {typeof lastValue === "number" && (
                <circle
                  cx={xForIndex(data.length - 1)}
                  cy={yForValue(lastValue)}
                  r={4}
                  fill={s.color}
                  stroke="#ffffff"
                  strokeWidth={2}
                />
              )}
            </g>
          );
        })}

        {hoverIndex != null && (
          <line
            x1={xForIndex(hoverIndex)}
            x2={xForIndex(hoverIndex)}
            y1={paddingTop}
            y2={paddingTop + plotHeight}
            className="chart-crosshair"
          />
        )}

        <rect
          x={paddingLeft}
          y={paddingTop}
          width={plotWidth}
          height={plotHeight}
          fill="transparent"
          onPointerMove={handlePointerMove}
          onPointerLeave={() => setHoverIndex(null)}
        />
      </svg>

      {hoveredPoint && (
        <div
          className="chart-tooltip"
          style={{
            left: tooltipLeftSide ? undefined : `${(xForIndex(hoverIndex!) / width) * 100}%`,
            right: tooltipLeftSide ? `${100 - (xForIndex(hoverIndex!) / width) * 100}%` : undefined,
          }}
        >
          <strong>{hoveredPoint.x}</strong>
          {series.map((s) => {
            const value = hoveredPoint[s.key];
            return (
              <div key={s.key} className="chart-tooltip-row">
                <span className="chart-tooltip-key" style={{ background: s.color }} />
                <span>{typeof value === "number" ? valueFormatter(value) : "No data"}</span>
                <small>{s.label}</small>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function ChartLegend({ series }: { series: LineSeries[] }) {
  if (series.length < 2) return null;
  return (
    <div className="chart-legend">
      {series.map((s) => (
        <span className="chart-legend-item" key={s.key}>
          <span className="chart-legend-swatch" style={{ background: s.color }} />
          {s.label}
        </span>
      ))}
    </div>
  );
}

export function StatTile({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="stat-tile">
      <span>{label}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </div>
  );
}
