// Thin uPlot wrapper: re-creates the plot when the series layout changes, otherwise just setData (fast path).
import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

export type PlotSeries = { label: string; color: string; width?: number; dash?: number[] };

export default function Plot({ data, series, yRange, hlines, vlines, height, title }: {
  data: number[][]; series: PlotSeries[]; yRange?: [number, number]; hlines?: { y: number; color: string }[];
  vlines?: { x: number; color: string }[]; height?: number; title?: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const extra = useRef({ hlines, vlines });
  extra.current = { hlines, vlines };
  const key = series.map((s) => s.label + s.color).join("|") + (yRange ? yRange.join(",") : "");

  useEffect(() => {
    const el = box.current!;
    const opts: uPlot.Options = {
      title, width: el.clientWidth || 300, height: height || Math.max(80, el.clientHeight - 30 || 120),
      legend: { show: true, live: false },
      cursor: { drag: { x: true, y: false } },
      scales: { x: { time: false }, y: yRange ? { range: yRange } : { auto: true } },
      axes: [
        { stroke: "#9aa3b2", grid: { stroke: "#2a2f38" }, ticks: { stroke: "#2a2f38" }, size: 28 },
        { stroke: "#9aa3b2", grid: { stroke: "#2a2f38" }, ticks: { stroke: "#2a2f38" }, size: 46 },
      ],
      series: [{ label: "t (s)" }, ...series.map((s) => ({ label: s.label, stroke: s.color, width: s.width ?? 1.4, dash: s.dash, points: { show: false } }))],
      hooks: {
        draw: [(u: uPlot) => {
          const ctx = u.ctx; const { left, top, width, height: h } = u.bbox;
          ctx.save(); ctx.lineWidth = 1 * devicePixelRatio; ctx.setLineDash([4 * devicePixelRatio, 3 * devicePixelRatio]);
          for (const l of extra.current.hlines || []) {
            const y = u.valToPos(l.y, "y", true); if (y < top || y > top + h) continue;
            ctx.strokeStyle = l.color; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + width, y); ctx.stroke();
          }
          for (const l of extra.current.vlines || []) {
            const x = u.valToPos(l.x, "x", true); if (x < left || x > left + width) continue;
            ctx.strokeStyle = l.color; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + h); ctx.stroke();
          }
          ctx.restore();
        }],
      },
    };
    plot.current = new uPlot(opts, data as any, el);
    const ro = new ResizeObserver(() => plot.current?.setSize({ width: el.clientWidth, height: height || Math.max(80, el.clientHeight - 30) }));
    ro.observe(el);
    return () => { ro.disconnect(); plot.current?.destroy(); plot.current = null; };
  }, [key, height]);

  useEffect(() => { plot.current?.setData(data as any); }, [data]);
  return <div ref={box} className="plot" />;
}
