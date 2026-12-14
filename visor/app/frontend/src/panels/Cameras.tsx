// Panel 2 — camera views: overhead (detections, IDs, bins, projected imagined cube paths) + wrist.
import { CUBE_COLORS, store, useStore } from "../store";

export default function Cameras() {
  useStore(66);
  const ov = store.frameAt("overhead");
  const wr = store.frameAt("wrist");
  const o = ov?.msg?.overlay || {};
  const w = ov?.msg?.w || 480, h = ov?.msg?.h || 360;
  const dec = store.at("decision");
  const chosen = dec?.futures?.[0]?.candidate_id;
  const sel = store.selectedCandidate;
  return (
    <div className="cams">
      <div className="cam-main">
        {ov ? (
          <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="xMidYMid meet" className="cam-svg">
            <image href={ov.url} x={0} y={0} width={w} height={h} />
            {(o.bins || []).map((b: any) => (
              <g key={`b${b.bin}`}>
                <rect x={b.uv[0] - 22} y={b.uv[1] - 22} width={44} height={44} fill="none" stroke={CUBE_COLORS[b.bin]} strokeWidth={1.5} strokeDasharray="5 3" />
                <text x={b.uv[0] - 20} y={b.uv[1] - 25} fill={CUBE_COLORS[b.bin]} fontSize={11}>{`bin ${b.bin}`}</text>
              </g>
            ))}
            {(o.paths || []).map((p: any, k: number) => {
              const isChosen = p.candidate === chosen;
              const isSel = p.candidate === sel;
              return <polyline key={`p${k}`} points={p.uv.map((u: number[]) => u.join(",")).join(" ")} fill="none"
                stroke={isChosen ? "#fff" : isSel ? "#ffd54d" : "#7fd"} strokeWidth={isChosen || isSel ? 2.5 : 1.2}
                strokeDasharray={isChosen ? undefined : "4 3"} opacity={isChosen || isSel ? 1 : 0.7} markerEnd="url(#arrow)" />;
            })}
            {(o.dets || []).map((d: any) => (
              <g key={`d${d.cube}`} opacity={d.visible ? 1 : 0.45}>
                <circle cx={d.uv[0]} cy={d.uv[1]} r={11} fill="none" stroke={CUBE_COLORS[d.cube]} strokeWidth={2} strokeDasharray={d.visible ? undefined : "3 3"} />
                <text x={d.uv[0] + 13} y={d.uv[1] + 4} fill="#fff" fontSize={11} stroke="#000" strokeWidth={0.4}>{`#${d.cube}${d.held ? " held" : ""}${d.visible ? "" : " (memory)"}`}</text>
              </g>
            ))}
            <defs><marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#fff" /></marker></defs>
          </svg>
        ) : <div className="empty">no overhead frames yet</div>}
        <div className="cam-label">overhead · t={ov?.msg?.t?.toFixed(2) ?? "–"} s</div>
      </div>
      <div className="cam-side">
        {wr ? <img src={wr.url} alt="wrist" /> : <div className="empty">no wrist frames</div>}
        <div className="cam-label">wrist</div>
      </div>
    </div>
  );
}
