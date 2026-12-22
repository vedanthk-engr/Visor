/** Real Data: what the real (or Mock) arm has recorded, what fine-tuning on it did, which freeze the trials use, and
 *  how the arm runs went. Read-only: collecting, fine-tuning and freezing run from the command line on the robot laptop
 *  (docs/FINALE_RUNBOOK.md), because each one needs the typed confirmation or a quiet machine. */
import { CheckCircle2, CircleX, Database, Lock } from "lucide-react";
import { useUi } from "../core/store";
import { Badge, Empty, Panel } from "../design/ui";
import { useApi } from "./api";

interface DataSet { source: "real" | "mock"; camera_mode: string; episodes: number; mb: number; updated?: string | null }
interface Tune {
  name: string; camera_mode: string; backend: string; episodes?: Record<string, number>; minutes?: number;
  val_cube_h16: { base: number; finetune: number }; test_cube_h16: { base: number; finetune: number };
  closed_loop: { base?: { scenes: number; success: number; contact: number }; candidate?: { scenes: number; success: number; contact: number } };
  decision?: { accepted: boolean; reason: string };
}
interface Freeze { name: string; modes?: string[]; created?: string; n_files: number; code_hash?: string }
interface Run { name: string; backend: string; drive: string; camera_mode: string; episodes: number; success: number; cubes: number; fallbacks: number }
interface Data { datasets: DataSet[]; finetunes: Tune[]; freezes: Freeze[]; active?: { name?: string; path?: string } | null; runs: Run[] }

const MODE = (m?: string) => (m === "overhead_only" ? "overhead only" : m === "overhead_wrist" ? "overhead + wrist" : m ?? "–");
const pct = (b: number, f: number) => (b > 0 && Number.isFinite(f) ? Math.round((100 * (b - f)) / b) : null);

export default function RealData() {
  const { data } = useApi<Data>("/api/realdata");
  const freeze = useUi((x) => x.status.freeze);
  if (!data) return <div className="realdata"><Empty title="Loading…" /></div>;
  const real = data.datasets.filter((d) => d.source === "real");
  return (
    <div className="realdata" data-testid="realdata">
      <div className="rd-top">
        <Panel title="Recorded data" sub="episodes per camera mode" pad>
          {!data.datasets.length ? <Empty title="Nothing recorded yet">On the robot laptop: python scripts/collect_real.py --camera-mode … (FINALE_RUNBOOK, step 4)</Empty> :
            <table className="rd-table"><thead><tr><th>Source</th><th>Camera mode</th><th className="num">Episodes</th><th className="num">Size</th><th>Last</th></tr></thead>
              <tbody>{data.datasets.map((d) => <tr key={d.source + d.camera_mode}>
                <td><Badge tone={d.source === "real" ? "ok" : "info"}>{d.source === "real" ? "real arm" : "Mock rig"}</Badge></td>
                <td>{MODE(d.camera_mode)}</td><td className="num">{d.episodes}</td><td className="num">{d.mb} MB</td><td className="t2">{d.updated ?? "–"}</td></tr>)}</tbody></table>}
          {!real.length && data.datasets.length > 0 && <p className="t3 rd-note">Only Mock-rig data so far: the real arm's data is recorded at the venue.</p>}
        </Panel>
        <Panel title="Freeze used by the trials" sub="models + calibration + config, hashed" pad>
          <div className="rd-freeze">
            <Lock />
            <div>
              <b>{freeze?.name ?? data.active?.name ?? "none active"}</b>
              <span className="t2">{freeze?.code_hash ? `code ${String(freeze.code_hash).slice(0, 10)}` : data.active ? "checkpoints/frozen/real_active.json" : "Freeze after fine-tuning: python scripts/freeze_real.py"}</span>
            </div>
          </div>
          <ul className="rd-list">{data.freezes.map((f) => <li key={f.name}><span className="num">{f.name}</span><span className="t2">{(f.modes ?? []).map(MODE).join(", ")} · {f.n_files} files</span></li>)}</ul>
        </Panel>
      </div>
      <Panel title="Fine-tunes" sub="accepted only if better on held-out real episodes AND not worse in closed loop" pad>
        {!data.finetunes.length ? <Empty title="No fine-tune yet" /> :
          <div className="rd-tunes">{data.finetunes.map((t) => {
            const v = pct(t.val_cube_h16.base, t.val_cube_h16.finetune), te = pct(t.test_cube_h16.base, t.test_cube_h16.finetune), cl = t.closed_loop;
            return <article key={t.name} className={`rd-tune ${t.decision?.accepted ? "accepted" : "rejected"}`} data-accepted={t.decision?.accepted ? "1" : "0"}>
              <header>{t.decision?.accepted ? <CheckCircle2 className="ok" /> : <CircleX className="danger" />}<b>{MODE(t.camera_mode)}</b>
                <Badge tone={t.backend === "real" ? "ok" : "info"}>{t.backend === "real" ? "real arm" : "Mock rig"}</Badge><span className="t3 num" title={t.name}>{t.name.replace("finetune_", "")}</span></header>
              <dl>
                <dt>Episodes train / val / test</dt><dd className="num">{t.episodes ? `${t.episodes.train} / ${t.episodes.val} / ${t.episodes.test}` : "–"}</dd>
                <dt>Cube error at +16, validation</dt><dd className="num">{t.val_cube_h16.base} → {t.val_cube_h16.finetune} mm{v != null && <em className={v > 0 ? "ok" : "danger"}> {v > 0 ? "−" : "+"}{Math.abs(v)} %</em>}</dd>
                <dt>Cube error at +16, test</dt><dd className="num">{t.test_cube_h16.base} → {t.test_cube_h16.finetune} mm{te != null && <em className={te > 0 ? "ok" : "danger"}> {te > 0 ? "−" : "+"}{Math.abs(te)} %</em>}</dd>
                <dt>Closed loop (practice scenes)</dt><dd className="num">{cl.base && cl.candidate ? `${cl.base.success}/${cl.base.scenes} → ${cl.candidate.success}/${cl.candidate.scenes}, contacts ${cl.base.contact} → ${cl.candidate.contact}` : "–"}</dd>
              </dl>
              <p className="t2">{t.decision?.reason}</p>
            </article>;
          })}</div>}
      </Panel>
      <Panel title="Arm runs" sub="shadow → slow → normal, newest first">
        {!data.runs.length ? <Empty title="No arm runs yet" /> :
          <table className="rd-table pad"><thead><tr><th>Run</th><th>Rig</th><th>Drive</th><th>Camera mode</th><th className="num">Sorted all 3</th><th className="num">Cubes</th><th className="num">Fallbacks</th></tr></thead>
            <tbody>{data.runs.map((r) => <tr key={r.name}><td className="num">{r.name}</td><td>{r.backend === "real" ? "real arm" : "Mock"}</td>
              <td><Badge tone={r.drive === "normal" ? "ok" : r.drive === "slow" ? "warn" : "info"}>{r.drive}</Badge></td><td>{MODE(r.camera_mode)}</td>
              <td className="num">{r.success}/{r.episodes}</td><td className="num">{r.cubes}/{3 * r.episodes}</td><td className="num">{r.fallbacks}</td></tr>)}</tbody></table>}
      </Panel>
      <p className="t3 rd-foot"><Database /> Read-only view. Recording, fine-tuning and freezing run on the robot laptop (docs/FINALE_RUNBOOK.md).</p>
    </div>
  );
}
