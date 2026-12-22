import { useEffect } from "react";
import { create } from "zustand";
import { toast } from "./notify";
import { useUi } from "./store";

export interface Blob { x: number; y: number; w: number; h: number; area: number }
export interface Guard {
  active: boolean; events?: { kind: string; t: number; source?: string; detail?: string; area?: number; joint?: string | number }[]; can_resume?: boolean; safety_state?: string; holding?: string[];
  zone_picture?: { scale: number; w: number; h: number; clear_s: number } | null;
  profile?: { name: string; max_speed?: number }; counts?: { operator_estop: number; auto_hard_stop: number; safety_hold: number };
  stop?: Record<string, string | boolean>; force?: { state: string } | null;
  zone?: { state: string; intrusion?: boolean; blobs?: Blob[]; area?: number; clear_for?: number } | null;
}
export const useGuard = create<{ g: Guard }>(() => ({ g: { active: false } }));

/** Reads the safety guard of a Mock or real run twice a second (five times while the arm is held). */
export function useGuardPoll() {
  const ext = useUi((s) => !!s.status.external);
  useEffect(() => {
    if (!ext) { useGuard.setState({ g: { active: false } }); return; }
    let t = 0, dead = false;
    const run = async () => {
      let g: Guard = { active: false };
      try { const r = await fetch("/api/guard"); if (r.ok) g = await r.json(); } catch { /* the connection banner reports it */ }
      if (dead) return;
      useGuard.setState({ g });
      t = window.setTimeout(run, g.holding?.length ? 200 : 500);
    };
    run();
    return () => { dead = true; clearTimeout(t); };
  }, [ext]);
}

export async function confirmZone() {
  try {
    const r = await fetch("/api/guard/confirm", { method: "POST" }), b = await r.json().catch(() => ({}));
    if (r.ok) toast.success("Workspace confirmed clear. The arm goes on."); else toast.error(b.error ?? "The confirmation was not accepted.");
  } catch { toast.error("The robot program did not answer. Use C in its terminal."); }
}
