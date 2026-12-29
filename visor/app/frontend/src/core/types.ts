/** Wire types. They mirror visor/telemetry/schema.py and visor/app/gateway.py. */
export type Vec3 = [number, number, number];

export interface Layout { fields: Record<string, [number, number]>; misc: string[]; states: string[] }
export interface StateMsg { type: "state"; n: number; t: number; wall: number; epoch: number; b: Float32Array }

export interface Candidate {
  id: number; kind: string; cube?: number; bin?: number; score?: number; terms?: Record<string, number>;
  p_grasp?: number; p_place?: number; p_collision?: number; p_drop?: number; uncertainty?: number; value?: number;
  source?: string; path?: Vec3[]; params?: Record<string, number>;
}
export interface Future {
  candidate_id: number; score: number; cube_traj?: Vec3[][]; gripper_traj?: Vec3[]; joint_traj?: number[][];
}
interface Head { type: string; t?: number; wall?: number; step?: number; source?: string; run_id?: string }
export interface Decision extends Head {
  candidates: Candidate[]; chosen: number; runner_up: number; reason: string; futures?: Future[];
  events?: Record<string, number>; uncertainty?: number; latency_ms?: number; mode?: string; phase?: string;
  why?: string; pipelined?: boolean; timing?: { observe?: number; plan?: number; pause?: number };
}
export interface CubeEstimate {
  pos: Vec3; yaw?: number; visible?: boolean; held?: boolean; sorted?: boolean; age?: number; sigma_mm?: number;
}
export interface Perception extends Head { cubes: CubeEstimate[]; bins: [number, number][]; base_pose: number[]; contact?: string; final?: boolean }
/** What the wrist camera saw at a decision (overhead_wrist only). Offsets in the gripper frame: along / across the jaw. */
export interface WristMsg extends Head {
  visible: boolean[]; offset_mm: [number, number][]; sigma_mm: number[]; shift_mm: number[]; used: boolean[]; held: number[];
  rim?: "" | "inside" | "rim" | "outside"; clear_mm?: number; target?: number; age_ms?: number; latency_ms?: number; notes?: string[];
  axis?: [number, number][]; pos?: (Vec3 | [])[]; overhead?: Vec3[];
  outlines?: { kind: "bin" | "cube" | "held"; id: number; uv: [number, number][] }[];
}
export type CameraMode = "overhead_wrist" | "overhead_only";
export interface CameraInfo { camera: string; name: string; w: number; h: number; capture: number[]; fps: number; active: boolean; exposure_locked?: boolean }
export interface Pack { name?: string; error?: string; inputs?: string[]; files?: string[]; created?: string }
export interface Outcome extends Head {
  predicted_cubes: Vec3[]; actual_cubes: Vec3[]; prediction_error_m?: number; threshold_m?: number; surprise?: boolean; phase?: string; twin_link_mm?: number[]; twin_cube_mm?: (number | null)[];
}
export interface LogEvent extends Head {
  kind?: string; label?: string; severity?: string; joint?: number; value?: number; limit?: number; detail?: string;
  [k: string]: unknown;
}
export interface SceneMsg extends Head {
  scene: { seed: number; condition: string; base: number[]; bin_xy: number[][]; cube_xy: number[][]; table_material: string;
    table_rgba: number[] | null; light_dir: number[]; light_scale: number; light_tint: number[]; shadows: boolean };
  source: string; seed: number; epoch: number; gaps?: Record<string, unknown> | null;
}
/** Read-only link to the physical arm (source "arm", visor/hw/arm_reader.py). */
export interface ArmLink { ok: boolean; port: string; demo: boolean; torque: boolean; hz: number; error: string; warning: string; camera_opposite?: boolean }
/** Robot station (visor/app/station.py): this window starts and stops the arm. */
export interface Station {
  phase: "checking" | "placing" | "countdown" | "running" | "parking" | "scoring"; ready: boolean; hint: string; left?: number; clean: number; need: number; speeds: { id: string; label: string; ok: boolean }[];
  loose: boolean; light: string; override: boolean; wrist_view: boolean; tally: { runs: number; success: number; cubes: number };
  trial: { session: string; uid: string; trial_id: string; arm: string; condition: string; speed: string; instruction: string; done: number; total: number; note: string } | null;
  preflight: { verdict: string; bad: { name: string; level: string; value: string }[] } | null;
}
/** What scripts/mission_control.py runs behind this window (visor/app/engines.py). */
export type EngineKind = "sim" | "mock" | "real";
export interface Engine { kind: EngineKind; note: string; port?: string }
export interface Status {
  station?: Station; engine?: Engine | null; camera_opposite?: boolean; camera_view?: Manifest["overhead"];
  arm?: ArmLink | null;
  /** Source "arm": is the picture of each camera the physical one, and if not, why. */
  live_cameras?: Record<string, { real: boolean; error: string } | null>;
  state: string; source: string; condition: string; seed: number | null; mode: string; run_id: string; message: string;
  external?: boolean; stepping: boolean; autoplay: boolean; speed: number; success: boolean | null; cubes_correct?: number;
  camera_mode?: CameraMode; cameras?: CameraInfo[]; packs?: Record<CameraMode, Pack>; wrist_unplugged?: boolean; fallback?: { reason: string; age_ms: number; run_id?: string } | null;
  /** v5: how the arm is driven (run_real / judge_mode), the active speed profile, the freeze in force and the trial session. */
  drive?: "shadow" | "slow" | "normal" | "trial"; profile?: string; freeze?: { name?: string; code_hash?: string; wm?: Record<string, string> } | null; trial_session?: string;
}
export interface Perf {
  camera_fps?: Record<string, number>; camera_dropped?: Record<string, number>; camera_delay_ms?: Record<string, number>; rtf?: number; latency_mean?: number; latency_p95?: number; clients?: number;
  procs?: Record<string, boolean>; restarts?: Record<string, number>; skipped?: number;
}
export interface Manifest {
  bodies: string[]; parent: number[]; body_pos: number[][]; body_quat: number[][]; body_mass: number[]; body_ipos: number[][];
  joints: { name: string; body: number; axis: number[]; pos: number[]; range: number[] }[];
  actuators: { name: string; kp: number; kv: number; force: number[]; ctrl: number[] }[];
  safe_limits: number[][];
  sites: { name: string; body: number; pos: number[]; quat: number[] }[];
  cameras: { name: string; body: number; pos: number[]; quat: number[]; fovy: number; w?: number; h?: number; k1?: number }[];
  lights: { name: string; pos: number[]; dir: number[]; diffuse: number[]; specular: number[]; shadow: boolean; spot: boolean; cutoff: number; exponent: number }[];
  znear: number; floor: number[];
  headlight: { ambient: number[]; diffuse: number[] };
  tables: Record<string, { rgba: number[]; texture: string | null; repeat: number[] }>;
  home: number[]; jaw_open: number; cube_half: number; bin_half_inner: number;
  overhead: { fx: number; fy: number; cx: number; cy: number; pos: number[]; R: number[][]; w: number; h: number; dist?: number[] };
  geofence: { xmin: number; xmax: number; ymin: number; ymax: number; zmax: number; min_tip_z: number; mast: number[] };
  reach: [number, number]; stats: Record<string, number>; timestep: number; source: string;
}

export const JOINTS = ["Shoulder pan", "Shoulder lift", "Elbow flex", "Wrist flex", "Wrist roll", "Gripper"];
export const CUBES = ["Red", "Green", "Blue"];
export const CUBE_HEX = ["#E61414", "#14CC1F", "#142EEB"];
/** Lighter tints of the sim colours for marks that must be readable on the dark panels. */
export const CUBE_INK = ["#FF5A5A", "#3DDB4A", "#6D83FF"];
