// Panel 6 — episode timeline / scrubber. Scrubbing sets the store cursor: every panel shows that moment.
import { useRef } from "react";
import { goLive, MARKER_COLORS, store, useStore } from "../store";

export default function Timeline() {
  useStore(100);
  const bar = useRef<HTMLDivElement>(null);
  const tMax = Math.max(1e-3, store.tMax());
  const marks = store.series["marker"]?.msgs || [];
  const safety = (store.series["safety"]?.msgs || []).filter((s) => s.severity !== "info");
  const stalls = store.series["stall"]?.msgs || [];
  const cur = store.now();
  const scrub = (clientX: number) => {
    const r = bar.current!.getBoundingClientRect();
    store.setCursor(Math.max(0, Math.min(1, (clientX - r.left) / r.width)) * tMax);
  };
  const decs = store.series["decision"]?.msgs || [];
  const stepAt = (() => { const d = store.at("decision"); return d?.step ?? "–"; })();
  const all = [...marks, ...safety.map((s) => ({ ...s, kind: s.kind === "estop" ? "estop" : "safety_hold", label: s.kind })),
    ...stalls.map((s) => ({ ...s, kind: "stall", label: s.kind }))];
  return (
    <div className="timeline">
      <div className="tl-head">
        <span>{store.mode === "replay" ? `REPLAY ${store.runId}` : store.cursor === null ? "LIVE" : "SCRUBBING (live paused in view)"}</span>
        <span>t = {cur.toFixed(2)} / {tMax.toFixed(1)} s · step {stepAt} · {decs.length} decisions</span>
        <button onClick={() => store.setCursor(Math.max(0, cur - 0.4))}>◀ step</button>
        <button onClick={() => store.setCursor(Math.min(tMax, cur + 0.4))}>step ▶</button>
        {store.mode === "live" && store.cursor !== null && <button onClick={() => store.setCursor(null)}>follow live</button>}
        {store.mode === "replay" && <button onClick={goLive}>back to live</button>}
      </div>
      <div className="tl-bar" ref={bar}
        onMouseDown={(e) => { scrub(e.clientX); const mv = (ev: MouseEvent) => scrub(ev.clientX); const up = () => { removeEventListener("mousemove", mv); removeEventListener("mouseup", up); }; addEventListener("mousemove", mv); addEventListener("mouseup", up); }}>
        {decs.map((d, k) => <i key={`d${k}`} className="tick" style={{ left: `${(100 * d.t) / tMax}%` }} />)}
        {all.map((m, k) => (
          <b key={k} className="mark" title={`${m.kind}: ${m.label || ""} @ ${m.t.toFixed(1)} s`}
            style={{ left: `${(100 * m.t) / tMax}%`, background: MARKER_COLORS[m.kind] || "#aaa" }} />
        ))}
        <div className="cursor" style={{ left: `${(100 * cur) / tMax}%` }} />
      </div>
      <div className="tl-legend">
        {Object.entries(MARKER_COLORS).map(([k, c]) => <span key={k}><i style={{ background: c }} />{k}</span>)}
      </div>
    </div>
  );
}
