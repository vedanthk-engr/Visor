// Panel 3 — decision inspector: every candidate with its score breakdown; chosen vs runner-up stacked bars.
import { useState } from "react";
import { store, useStore } from "../store";

const TERM_COLORS: Record<string, string> = {
  progress: "#3ddc6a", grasp: "#4dd2ff", place: "#4d8dff", collision: "#ff4d4d", drop: "#ffb020", unc: "#c77dff",
  uncertainty: "#c77dff", commit: "#9aa4ff", value: "#e0e0e0", time: "#888", contact: "#ff8a00",
};

function Bars({ terms, scale }: { terms: Record<string, number>; scale: number }) {
  const entries = Object.entries(terms || {});
  const pos = entries.filter(([, v]) => v > 0), neg = entries.filter(([, v]) => v < 0);
  const seg = (arr: [string, number][]) => arr.map(([k, v]) => (
    <div key={k} title={`${k}: ${v.toFixed(3)}`} style={{ width: `${(100 * Math.abs(v)) / scale}%`, background: TERM_COLORS[k] || "#aaa" }} className="seg" />
  ));
  return (
    <div className="bars">
      <div className="neg">{seg(neg)}</div>
      <div className="zero" />
      <div className="pos">{seg(pos)}</div>
    </div>
  );
}

export default function DecisionPanel() {
  useStore(120);
  const [sortKey, setSortKey] = useState<"score" | "kind">("score");
  const dec = store.at("decision");
  if (!dec) return <div className="empty">no decisions yet</div>;
  const cands: any[] = [...(dec.candidates || [])];
  if (sortKey === "score") cands.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
  else cands.sort((a, b) => a.kind.localeCompare(b.kind));
  const ch = cands.find((c) => c.id === dec.chosen);
  const ru = cands.find((c) => c.id === dec.runner_up);
  const scale = Math.max(1e-6, ...[ch, ru].flatMap((c) => Object.values(c?.terms || {}).map((v: any) => Math.abs(v))).map(Number)) * 2.2;
  const sel = store.selectedCandidate;
  const desc = (c: any) => `${c.kind}${c.cube >= 0 ? " cube" + c.cube : ""}${c.bin >= 0 ? " →bin" + c.bin : ""}`;
  return (
    <div className="decision">
      <div className="reason">
        <span className="tag">step {dec.step}</span><span className="tag">{dec.mode}</span>
        <span className="tag">{dec.latency_ms?.toFixed(0)} ms</span>
        {dec.phase && <span className="tag">{dec.phase}</span>}
        <div className="why">{dec.reason}</div>
      </div>
      {ch && ru && Object.keys(ch.terms || {}).length > 0 && (
        <div className="compare">
          <div className="row"><span className="lbl chosen">chosen · {desc(ch)} · {ch.score?.toFixed(2)}</span><Bars terms={ch.terms} scale={scale} /></div>
          <div className="row"><span className="lbl">runner-up · {desc(ru)} · {ru.score?.toFixed(2)}</span><Bars terms={ru.terms} scale={scale} /></div>
          <div className="legend">{Object.keys(ch.terms).map((k) => <span key={k}><i style={{ background: TERM_COLORS[k] || "#aaa" }} />{k}</span>)}</div>
        </div>
      )}
      <div className="table-wrap">
        <table className="cands">
          <thead><tr>
            <th onClick={() => setSortKey("kind")}>candidate</th><th onClick={() => setSortKey("score")}>score</th>
            <th>P grasp</th><th>P place</th><th>P coll</th><th>P drop</th><th>unc</th><th>value</th>
          </tr></thead>
          <tbody>
            {cands.map((c) => (
              <tr key={c.id} className={`${c.id === dec.chosen ? "chosen" : ""} ${c.id === dec.runner_up ? "runner" : ""} ${c.id === sel ? "sel" : ""}`}
                onClick={() => { store.selectedCandidate = c.id === sel ? null : c.id; store.bump(); }}>
                <td>{c.id === dec.chosen ? "★ " : ""}{desc(c)}</td>
                <td>{c.score?.toFixed(3) ?? "–"}</td>
                <td>{(c.p_grasp ?? 0).toFixed(2)}</td><td>{(c.p_place ?? 0).toFixed(2)}</td>
                <td className={(c.p_collision ?? 0) > 0.3 ? "warn" : ""}>{(c.p_collision ?? 0).toFixed(2)}</td>
                <td>{(c.p_drop ?? 0).toFixed(2)}</td><td>{(c.uncertainty ?? 0).toFixed(4)}</td><td>{c.value != null ? c.value.toFixed(2) : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
