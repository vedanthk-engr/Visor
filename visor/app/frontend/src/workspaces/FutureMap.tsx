import { type Candidate, CUBE_HEX, type Future } from "../core/types";

/** Top view (robot base frame, robot at the top) of one imagined future: gripper path and cube motion. */
export function FutureMap({ f, c, bins }: { f: Future; c?: Candidate; bins: number[][] }) {
  const X = (p: number[]) => 100 + p[0] * 330, Y = (p: number[]) => 10 - p[1] * 330, pts = (l: number[][]) => l.map((p) => `${X(p).toFixed(1)},${Y(p).toFixed(1)}`).join(" ");
  const T = f.cube_traj ?? [], path = c?.path ?? f.gripper_traj ?? [];
  return (
    <svg viewBox="0 0 200 116" className="fmap" role="img" aria-label="Imagined future from above">
      {[0.1, 0.24].map((r) => <path key={r} d={`M ${100 - r * 330} 10 A ${r * 330} ${r * 330} 0 0 0 ${100 + r * 330} 10`} fill="none" stroke="var(--line-strong)" strokeDasharray="2 3" />)}
      <circle cx="100" cy="10" r="4" fill="var(--text-3)" />
      {bins.map((b, i) => <rect key={i} x={X(b) - 14.5} y={Y(b) - 14.5} width="29" height="29" fill="none" stroke={CUBE_HEX[i]} strokeWidth="2" rx="1" />)}
      {path.length > 1 && <polyline points={pts(path)} fill="none" stroke="var(--accent)" strokeWidth="1.5" />}
      {T.length > 0 && T[0].map((_, i) => {
        const l = T.map((t) => t[i]), e = l[l.length - 1], m = Math.hypot(e[0] - l[0][0], e[1] - l[0][1]) > 0.004;
        return <g key={i}>{m && <><rect x={X(l[0]) - 4} y={Y(l[0]) - 4} width="8" height="8" fill="none" stroke={CUBE_HEX[i]} /><polyline points={pts(l)} fill="none" stroke="#fff" strokeWidth="1.5" /></>}<rect x={X(e) - 4} y={Y(e) - 4} width="8" height="8" fill={CUBE_HEX[i]} stroke="rgb(255 255 255 / .35)" strokeWidth=".75" /></g>;
      })}
      {path.length > 1 && <circle cx={X(path[path.length - 1])} cy={Y(path[path.length - 1])} r="2.5" fill="var(--accent)" />}
    </svg>
  );
}
