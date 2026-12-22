/** Components of the design system. High-rate values use the Live* components: they write to the DOM, never re-render. */
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { useLive } from "../core/store";

export function Panel({ title, sub, actions, children, pad, fit, className, id }: {
  title: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; pad?: boolean; fit?: boolean; className?: string; id?: string;
}) {
  return (
    <section className={`panel ${className ?? ""}`} id={id}>
      <header><h2>{title}</h2>{sub && <span className="sub">{sub}</span>}{actions && <div className="act">{actions}</div>}</header>
      <div className={`body ${pad ? "pad" : ""} ${fit ? "fit" : ""}`}>{children}</div>
    </section>
  );
}

export const Empty = ({ title, children }: { title: string; children?: ReactNode }) => (
  <div className="empty"><b>{title}</b>{children && <p>{children}</p>}</div>
);

export function Seg<T extends string | number>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void; label: string;
}) {
  const move = (e: React.KeyboardEvent) => {
    const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    const i = (options.findIndex((o) => o.value === value) + d + options.length) % options.length;
    onChange(options[i].value);
    (e.currentTarget.children[i] as HTMLElement).focus();
  };
  return (
    <div className="seg" role="radiogroup" aria-label={label} onKeyDown={move}>
      {options.map((o) => (
        <button key={String(o.value)} role="radio" aria-checked={o.value === value} tabIndex={o.value === value ? 0 : -1} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export const Switch = ({ on, label, hot, onChange }: { on: boolean; label: string; hot?: string; onChange: (v: boolean) => void }) => (
  <button className="switch" role="switch" aria-checked={on} onClick={() => onChange(!on)}><span className="knob" />{label}{hot && <kbd>{hot}</kbd>}</button>
);

export const Badge = ({ tone, children }: { tone?: "ok" | "warn" | "danger" | "info"; children: ReactNode }) => <span className={`badge ${tone ?? ""}`}>{children}</span>;
export const Cube = ({ i }: { i: number }) => (i >= 0 ? <span className={`cube c${i}`} role="img" aria-label={["red", "green", "blue"][i] + " cube"} /> : null);
export const Bin = ({ i }: { i: number }) => (i >= 0 ? <span className={`bin c${i}`} role="img" aria-label={["red", "green", "blue"][i] + " bin"} /> : null);

/** Tooltip on hover and keyboard focus. */
export function Tip({ text, children }: { text: ReactNode; children: ReactNode }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [at, setAt] = useState<{ x: number; y: number } | null>(null);
  const timer = useRef(0);
  const show = () => {
    timer.current = window.setTimeout(() => {
      const r = ref.current?.firstElementChild?.getBoundingClientRect();
      if (r) setAt({ x: Math.min(Math.max(8, r.left), innerWidth - 270), y: r.bottom + 34 > innerHeight ? r.top - 32 : r.bottom + 6 });
    }, 300);
  };
  const hide = () => { clearTimeout(timer.current); setAt(null); };
  useEffect(() => () => clearTimeout(timer.current), []);
  return (
    <span ref={ref} style={{ display: "contents" }} onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide}>
      {children}{at && <span className="tip" role="tooltip" style={{ left: at.x, top: at.y }}>{text}</span>}
    </span>
  );
}

// ---------------------------------------------------------------------- live values
/** Text that follows a getter at ~15 Hz. `tone` may colour it. */
export function Live({ get, unit, className, tone }: { get: () => string; unit?: string; className?: string; tone?: () => string }) {
  const ref = useRef<HTMLSpanElement>(null), prev = useRef(""), pt = useRef("");
  useLive(() => {
    const e = ref.current;
    if (!e) return;
    const t = get();
    if (t !== prev.current) e.textContent = prev.current = t;
    if (tone) { const c = tone(); if (c !== pt.current) { pt.current = c; e.className = c; } }
  });
  return <span className={`num ${className ?? ""}`}><span ref={ref}>–</span>{unit && <em>{unit}</em>}</span>;
}

export const fmt = (v: number, d = 1) => (Number.isFinite(v) ? (Object.is(+v.toFixed(d), -0) ? (0).toFixed(d) : v.toFixed(d)) : "–");

/** Bar between lo and hi. `center` draws from the middle, `mark` adds a tick (e.g. the command). */
export function LiveBar({ get, lo = 0, hi = 1, center, mark, tone }: {
  get: () => number; lo?: number; hi?: number; center?: boolean; mark?: () => number; tone?: (v: number) => string;
}) {
  const a = useRef<HTMLElement>(null), b = useRef<HTMLElement>(null);
  useLive(() => {
    const u = (v: number) => Math.min(1, Math.max(0, (v - lo) / (hi - lo))), v = get(), x = u(v);
    if (a.current) {
      const z = center ? u(0) : 0;
      a.current.style.left = `${100 * Math.min(z, x)}%`;
      a.current.style.width = `${100 * Math.abs(x - z)}%`;
      if (tone) a.current.style.background = tone(v);
    }
    if (b.current && mark) b.current.style.left = `calc(${100 * u(mark())}% - 1px)`;
  });
  return <div className={`gauge ${center ? "center" : ""}`}><i ref={a} />{mark && <i ref={b} style={{ width: 2, background: "var(--text)" }} />}</div>;
}

/** Effort colour scale shared by every load display (same scale as the twin's heat map). */
export const loadTone = (v: number) => (Math.abs(v) > 0.85 ? "var(--danger)" : Math.abs(v) > 0.5 ? "var(--warn)" : "#7f95ad");

// ---------------------------------------------------------------------- charts
export const INK = ["#e6eaf0", "#3bc8ff", "#f5b942", "#b48cff", "#4fd1b5", "#ff9466"];       // series colours: never the cube colours
const AX = { stroke: "#7a8595", grid: { stroke: "#1a2029", width: 1 }, ticks: { stroke: "#232a35", width: 1, size: 4 }, font: "11px 'JetBrains Mono Variable'" };

export interface Series { label: string; color: string; dash?: number[]; points?: boolean; width?: number }
export interface ChartProps {
  series: Series[]; data: () => [number[], ...(number | null)[][]]; unit?: string; live?: boolean; sync?: string; min?: number; max?: number;
  digits?: number; version?: unknown; xlabel?: (v: number) => string; scatter?: boolean; legend?: boolean; hLine?: () => number | null;
}

/** uPlot wrapper. `live` polls `data()` at 10 Hz; otherwise it redraws when `version` changes. Drag zooms, double-click resets. */
export function Chart({ series, data, unit, live, sync, min, max, digits = 1, version, xlabel, scatter, legend = true, hLine }: ChartProps) {
  const host = useRef<HTMLDivElement>(null), plot = useRef<uPlot | null>(null), leg = useRef<HTMLDivElement>(null);
  const D = useRef(data), zoomed = useRef(false), H = useRef(hLine);
  D.current = data;
  H.current = hLine;
  const key = series.map((s) => s.label + s.color).join("|") + unit;
  useLayoutEffect(() => {
    const el = host.current!;
    const u = new uPlot({
      width: el.clientWidth || 300, height: el.clientHeight || 120, padding: [8, 10, 0, 0],
      cursor: { sync: sync ? { key: sync } : undefined, points: { size: 5 }, drag: { x: true, y: false } },
      scales: { x: { time: false }, y: { range: (_u, a, b) => {
        let lo = min ?? (Number.isFinite(a) ? a : 0), hi = max ?? (Number.isFinite(b) ? b : 1);
        const h = H.current?.();
        if (h != null && max === undefined) hi = Math.max(hi, h);
        if (hi - lo < 1e-6) { lo -= 0.5; hi += 0.5; }
        const p = (hi - lo) * 0.08;
        return [min ?? lo - p, max ?? hi + p];
      } } },
      axes: [{ ...AX, size: 26, values: (_u, v) => v.map((x) => (xlabel ? xlabel(x) : `${+x.toFixed(2)}`)) }, { ...AX, size: 48, values: (_u, v) => v.map((x) => `${+x.toFixed(3)}`) }],
      series: [{}, ...series.map((s) => ({ label: s.label, stroke: s.color, width: scatter ? 0 : s.width ?? 1.5, dash: s.dash, paths: scatter ? () => null : undefined,
        points: { show: !!(scatter || s.points), size: 5, fill: s.color, stroke: s.color } }))],
      hooks: {
        setSelect: [(p) => { if (p.select.width > 4) zoomed.current = true; }],
        draw: [(p) => {
          const h = H.current?.();
          if (h == null) return;
          const y = p.valToPos(h, "y", true), c = p.ctx;
          c.save(); c.strokeStyle = "#ff4d5e"; c.setLineDash([5, 4]); c.lineWidth = devicePixelRatio;
          c.beginPath(); c.moveTo(p.bbox.left, y); c.lineTo(p.bbox.left + p.bbox.width, y); c.stroke(); c.restore();
        }],
        setCursor: [(p) => {
          const i = p.cursor.idx;
          leg.current?.querySelectorAll("b").forEach((b, k) => {
            const a = p.data[k + 1], v = i == null ? a?.[a.length - 1] : a?.[i];
            b.textContent = v == null ? "–" : `${(+v).toFixed(digits)}${unit ? " " + unit : ""}`;
          });
        }],
      },
    }, D.current() as uPlot.AlignedData, el);
    u.over.addEventListener("dblclick", () => { zoomed.current = false; u.setData(D.current() as uPlot.AlignedData); });
    plot.current = u;
    const ro = new ResizeObserver(() => u.setSize({ width: el.clientWidth, height: el.clientHeight }));
    ro.observe(el);
    const draw = () => {
      if (zoomed.current || u.cursor.left! > 0 && !live) return;
      u.setData(D.current() as uPlot.AlignedData);
      if (u.cursor.idx == null) leg.current?.querySelectorAll("b").forEach((b, k) => {
        const a = u.data[k + 1], v = a?.[a.length - 1];
        b.textContent = v == null || Number.isNaN(v) ? "–" : `${(+v).toFixed(digits)}${unit ? " " + unit : ""}`;
      });
    };
    draw();
    const t = live ? setInterval(() => { if (!document.hidden) draw(); }, 100) : 0;
    return () => { clearInterval(t); ro.disconnect(); u.destroy(); plot.current = null; };
  }, [key, sync, live, min, max, scatter]);
  useEffect(() => { if (!live && plot.current && !zoomed.current) plot.current.setData(D.current() as uPlot.AlignedData); }, [version]);
  const save = (url: string, name: string) => { const a = document.createElement("a"); a.href = url; a.download = name; a.click(); };
  const file = series.map((s) => s.label).join(" ").replace(/[^\w]+/g, "_").slice(0, 60).toLowerCase() || "chart", col = (s: Series) => `${s.label}${unit ? ` (${unit})` : ""}`;
  const csv = () => {
    const d = D.current(), rows = (d[0] as number[]).map((x, i) => [x, ...d.slice(1).map((y) => y[i] ?? "")].join(","));
    save(URL.createObjectURL(new Blob([["x", ...series.map((s) => `"${col(s).replaceAll('"', '""')}"`)].join(",") + "\n" + rows.join("\n")], { type: "text/csv" })), `visor_${file}.csv`);
  };
  const png = () => {
    const c = plot.current?.ctx.canvas;
    if (!c) return;
    const r = devicePixelRatio, h = 26 * r, o = document.createElement("canvas"), g = o.getContext("2d")!;
    o.width = c.width; o.height = c.height + h;
    g.fillStyle = "#11151b"; g.fillRect(0, 0, o.width, o.height); g.drawImage(c, 0, h); g.font = `${12 * r}px "Inter Variable", sans-serif`; g.textBaseline = "middle";
    let x = 12 * r;
    for (const s of series) { g.fillStyle = s.color; g.fillRect(x, h / 2 - 1.5 * r, 10 * r, 3 * r); x += 16 * r; g.fillStyle = "#9aa4b2"; g.fillText(col(s), x, h / 2); x += g.measureText(col(s)).width + 18 * r; }
    save(o.toDataURL("image/png"), `visor_${file}.png`);
  };
  return (
    <div className="chart">
      <div className="export"><button className="btn ghost sm" onClick={(e) => { e.stopPropagation(); png(); }} title="Save this chart as a picture">PNG</button><button className="btn ghost sm" onClick={(e) => { e.stopPropagation(); csv(); }} title="Save the values">CSV</button></div>
      {legend && <div className="legend" ref={leg}>{series.map((s) => <span key={s.label}><i style={{ background: s.color }} />{s.label}<b className="num">–</b></span>)}</div>}
      <div className="plot" ref={host} />
    </div>
  );
}

/** Tiny live line without axes. */
export function Spark({ get, color = "#9aa4b2", w = 96, h = 22 }: { get: () => number[]; color?: string; w?: number; h?: number }) {
  const ref = useRef<HTMLCanvasElement>(null), k = useRef(0);
  useLive(() => {
    if (k.current++ % 3) return;
    const c = ref.current;
    if (!c) return;
    const g = c.getContext("2d")!, r = Math.min(2, devicePixelRatio), v = get();
    if (c.width !== w * r) { c.width = w * r; c.height = h * r; }
    g.setTransform(r, 0, 0, r, 0, 0);
    g.clearRect(0, 0, w, h);
    if (v.length < 2) return;
    let lo = Infinity, hi = -Infinity;
    for (const x of v) { if (x < lo) lo = x; if (x > hi) hi = x; }
    const s = hi - lo < 1e-6 ? 1 : hi - lo;
    g.beginPath();
    v.forEach((x, i) => g.lineTo((i / (v.length - 1)) * w, h - 2 - ((x - lo) / s) * (h - 4)));
    g.strokeStyle = color; g.lineWidth = 1.25; g.stroke();
  });
  return <canvas ref={ref} style={{ width: w, height: h, display: "block" }} aria-hidden />;
}

/** Horizontal bars for small comparisons; the number is always printed. */
export function Bars({ rows, max, unit = "", digits = 0 }: { rows: { label: ReactNode; value: number; color?: string; note?: string }[]; max?: number; unit?: string; digits?: number }) {
  const m = max ?? Math.max(1e-9, ...rows.map((r) => Math.abs(r.value)));
  return (
    <div className="bars">{rows.map((r, i) => (
      <div key={i}><span className="l">{r.label}</span><span className="b"><i style={{ width: `${(100 * Math.abs(r.value)) / m}%`, background: r.color ?? "#7f95ad" }} /></span>
        <span className="num">{fmt(r.value, digits)}{unit && <em>{unit}</em>}</span>{r.note && <span className="t3">{r.note}</span>}</div>
    ))}</div>
  );
}

/** Sortable table. */
export interface Col<T> { key: string; label: string; num?: boolean; get: (r: T) => ReactNode; sort?: (r: T) => number | string }
export function Table<T>({ cols, rows, rowKey, onRow, selected, initial }: {
  cols: Col<T>[]; rows: T[]; rowKey: (r: T, i: number) => string | number; onRow?: (r: T) => void; selected?: string | number; initial?: [string, 1 | -1];
}) {
  const [by, setBy] = useState<[string, 1 | -1] | null>(initial ?? null);
  const c = cols.find((x) => x.key === by?.[0]);
  const list = c?.sort ? [...rows].sort((a, b) => { const x = c.sort!(a), y = c.sort!(b); return (x < y ? -1 : x > y ? 1 : 0) * by![1]; }) : rows;
  const click = useCallback((k: string) => setBy((b) => [k, b?.[0] === k ? (-b[1] as 1 | -1) : -1]), []);
  return (
    <table className="tbl">
      <thead><tr>{cols.map((x) => (
        <th key={x.key} className={x.num ? "r" : ""} aria-sort={by?.[0] === x.key ? (by[1] > 0 ? "ascending" : "descending") : undefined}>
          {x.sort ? <button onClick={() => click(x.key)}>{x.label}{by?.[0] === x.key ? (by[1] > 0 ? " ↑" : " ↓") : ""}</button> : x.label}
        </th>))}</tr></thead>
      <tbody>{list.map((r, i) => {
        const k = rowKey(r, i);
        return (
          <tr key={k} className={k === selected ? "sel" : ""} onClick={onRow && (() => onRow(r))} tabIndex={onRow ? 0 : undefined} style={onRow && { cursor: "pointer" }}
            onKeyDown={onRow && ((e) => { if (e.key === "Enter") onRow(r); })}>
            {cols.map((x) => <td key={x.key} className={x.num ? "r" : ""}>{x.get(r)}</td>)}
          </tr>);
      })}</tbody>
    </table>
  );
}

/** Resizable split; sizes are remembered per id. */
export { Group as SplitGroup, Panel as SplitPanel, Separator as SplitHandle } from "react-resizable-panels";
