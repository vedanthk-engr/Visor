import type { ReactNode } from "react";
import { fmt } from "../design/ui";

export type Row = Record<string, string>;
export const yes = (x: string) => x === "True" || x === "true" || x === "1";

/** 95 % Wilson interval of a proportion. */
export function wilson(k: number, n: number): [number, number] {
  if (!n) return [0, 1];
  const z = 1.96, p = k / n, d = 1 + (z * z) / n, c = (p + (z * z) / (2 * n)) / d, h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}
/** Success rate as a dot with its 95 % interval on a 0-100 % line. */
export const Rate = ({ k, n, hi }: { k: number; n: number; hi?: boolean }) => { const [a, b] = wilson(k, n); return (
  <span className="rate" title={`95 % interval ${fmt(a * 100, 0)} to ${fmt(b * 100, 0)} %`}><i style={{ left: `${a * 100}%`, width: `${(b - a) * 100}%` }} /><b className={hi ? "hi" : ""} style={{ left: `${(100 * k) / n}%` }} /></span>); };

export const agg = (rows: Row[]) => ({ n: rows.length, k: rows.filter((r) => yes(r.success)).length, cubes: rows.reduce((s, r) => s + +r.cubes_correct, 0), time: rows.reduce((s, r) => s + +r.sim_time_s, 0) / (rows.length || 1), ret: rows.reduce((s, r) => s + +r.retries, 0) });
export const group = (rows: Row[], k: string) => { const m = new Map<string, Row[]>(); rows.forEach((r) => m.set(r[k], [...(m.get(r[k]) ?? []), r])); return m; };

export const Block = ({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) => <section className="rblock"><h2>{title}</h2>{note && <p className="t2">{note}</p>}<div className="rbody">{children}</div></section>;
