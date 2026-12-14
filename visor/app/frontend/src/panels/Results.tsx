// Panel 10 — results browser: v1 vs v2 tables read from results/ (summary, per-condition, ablation, disturbance,
// upgrades, world-model error vs horizon, plots).
import { useEffect, useState } from "react";

function Table({ rows, max = 40 }: { rows: any[]; max?: number }) {
  if (!rows?.length) return null;
  const cols = Object.keys(rows[0]);
  return (
    <div className="table-wrap"><table className="mini">
      <thead><tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr></thead>
      <tbody>{rows.slice(0, max).map((r, k) => <tr key={k}>{cols.map((c) => <td key={c}>{fmt(r[c])}</td>)}</tr>)}</tbody>
    </table>{rows.length > max && <small>{rows.length - max} more rows…</small>}</div>
  );
}
const fmt = (v: any) => (typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(3)) : typeof v === "object" && v !== null ? JSON.stringify(v).slice(0, 80) : String(v ?? ""));

function flatSummary(s: any): any[] {
  if (!s) return [];
  const rows: any[] = [];
  const walk = (o: any, pre: string) => {
    for (const [k, v] of Object.entries(o)) {
      if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length < 40) walk(v, pre ? `${pre}.${k}` : k);
      else rows.push({ metric: pre ? `${pre}.${k}` : k, value: v });
    }
  };
  walk(s, "");
  return rows;
}

export default function Results() {
  const [data, setData] = useState<any>(null);
  const [ver, setVer] = useState("v2");
  const [tab, setTab] = useState("summary");
  useEffect(() => { fetch("/api/results").then((r) => r.json()).then(setData); }, []);
  if (!data) return <div className="empty">loading results…</div>;
  const d = data[ver] || {};
  const tabs = Object.keys(d).filter((k) => k !== "plots");
  return (
    <div className="results">
      <div className="res-bar">
        {["v1", "v2"].map((v) => <button key={v} className={v === ver ? "on" : ""} onClick={() => setVer(v)}>{v}</button>)}
        <span className="sep" />
        {[...tabs, "plots"].map((t) => <button key={t} className={t === tab ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}
        <button onClick={() => fetch("/api/results").then((r) => r.json()).then(setData)}>↻</button>
      </div>
      <div className="res-body">
        {tab === "plots" ? (
          <div className="plots">{(d.plots || []).map((p: string) => <a key={p} href={p} target="_blank"><img src={p} alt={p} /><small>{p.split("/").pop()}</small></a>)}</div>
        ) : Array.isArray(d[tab]) ? <Table rows={d[tab]} /> : <Table rows={flatSummary(d[tab])} max={200} />}
        {!tabs.length && <div className="empty">no {ver} results yet</div>}
      </div>
    </div>
  );
}
