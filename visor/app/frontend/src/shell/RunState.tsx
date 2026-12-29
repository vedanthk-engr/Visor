/** Always-visible run state: SIM / MOCK / SHADOW / SLOW / REAL / LIVE ARM, the speed profile, and the freeze padlock. */
import { Lock, LockOpen } from "lucide-react";
import { useUi } from "../core/store";
import { Tip } from "../design/ui";

const TEXT: Record<string, [string, string, string]> = {
  sim: ["SIM", "sim", "Simulation: the MuJoCo twin. Nothing physical moves."],
  mock: ["MOCK", "mock", "Mock rig: the hardware code path against a simulated arm and cameras. Nothing physical moves."],
  arm: ["LIVE ARM", "arm", "The twin follows the physical arm. The cubes are virtual; the camera panels say whether a picture is real. The app cannot move the arm."],
  demo: ["DEMO ARM", "mock", "Emulated servo bus (VISOR_ARM=demo). No physical arm is connected."],
  shadow: ["SHADOW", "shadow", "Real cameras and arm state, the planner decides, the arm does NOT move."],
  slow: ["SLOW", "slow", "The real arm moves at 30 % speed through the safety layer."],
  real: ["REAL", "real", "The real arm moves through the safety layer."],
};

export function runState(source: string, drive?: string, demo?: boolean): keyof typeof TEXT {
  if (source === "arm") return demo ? "demo" : "arm";
  if (source === "real") return drive === "shadow" ? "shadow" : drive === "slow" ? "slow" : "real";
  return source === "mock" ? "mock" : "sim";
}

export function RunState({ big = false }: { big?: boolean }) {
  const s = useUi((x) => x.status), k = runState(s.source, s.drive, s.arm?.demo), [txt, cls, tip] = TEXT[k];
  const fz = s.freeze;
  return (
    <span className={`runstate ${big ? "big" : ""}`} data-testid="runstate" data-state={k}>
      <Tip text={tip + (s.profile ? ` Speed profile: ${s.profile}.` : "")}><span className={`rs ${cls}`} tabIndex={0}>{txt}{s.profile && k !== "sim" && <em>{s.profile}</em>}</span></Tip>
      {fz ? <Tip text={`Frozen models and code (${fz.name ?? "freeze"}): code ${fz.code_hash ?? "?"}${fz.wm ? `, models ${Object.values(fz.wm).join(" / ")}` : ""}. Training is refused until the freeze is released.`}>
        <span className="rs lock" tabIndex={0} data-testid="freeze-lock"><Lock size={big ? 18 : 13} />{fz.code_hash?.slice(0, 6) ?? "frozen"}</span></Tip>
        : big ? null : <Tip text="No freeze in force: models and code may change (fine for sim, not for scored trials)"><span className="rs open" tabIndex={0}><LockOpen size={13} /></span></Tip>}
      {s.trial_session && !s.station && <span className="rs trial">{s.trial_session}</span>}
    </span>
  );
}
