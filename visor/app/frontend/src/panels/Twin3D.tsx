// Panel 1 — 3-D digital twin (robot base frame, z up; drawn inside a group rotated to three.js y-up).
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls, Text } from "@react-three/drei";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import URDFLoader from "urdf-loader";
import { CUBE_COLORS, JOINT_NAMES, store, useStore } from "../store";

const URDF_URL = "/robot/so101_new_calib.urdf";
// URDF root inside the VISOR base frame (see scripts/build_so101_assets.py): (0, 0.0388, 0), yaw -90 deg
const ROOT_POS: [number, number, number] = [0, 0.0388, 0];
const ROOT_YAW = -Math.PI / 2;
const CAMERA_WORLD = [0, 0, 0.65];
const TABLE_HALF = [0.3, 0.3];

let robotPromise: Promise<any> | null = null;
function loadRobot(): Promise<any> {
  if (!robotPromise) {
    robotPromise = new Promise((resolve, reject) => {
      const loader = new URDFLoader();
      loader.packages = "/robot";
      loader.load(URDF_URL, resolve, undefined, reject);
    });
  }
  return robotPromise;
}

function worldToBase(p: number[], base: number[]): number[] {
  const [bx, by, yaw] = base.length >= 3 ? base : [0, 0.22, 0];
  const dx = p[0] - bx, dy = p[1] - by, c = Math.cos(yaw), s = Math.sin(yaw);
  return [c * dx + s * dy, -s * dx + c * dy, p[2] ?? 0];
}

function setJoints(robot: any, q: number[] | undefined) {
  if (!robot || !q) return;
  JOINT_NAMES.forEach((n, i) => { if (robot.joints[n] && q[i] !== undefined) robot.joints[n].setJointValue(q[i]); });
}

function Robot({ ghost = 0, q, color }: { ghost?: number; q?: number[]; color?: string }) {
  const [robot, setRobot] = useState<any>(null);
  useEffect(() => {
    let alive = true;
    loadRobot().then((r) => {
      if (!alive) return;
      const inst = ghost ? r.clone() : r;
      inst.traverse((o: any) => {
        if (o.isMesh) {
          o.castShadow = !ghost;
          o.material = ghost
            ? new THREE.MeshBasicMaterial({ color: color || "#9fd3ff", transparent: true, opacity: 0.16 * ghost, depthWrite: false })
            : new THREE.MeshStandardMaterial({ color: "#f2c94c", metalness: 0.1, roughness: 0.6 });
        }
      });
      setRobot(inst);
    });
    return () => { alive = false; };
  }, [ghost, color]);
  useEffect(() => setJoints(robot, q), [robot, q]);
  if (!robot) return null;
  return <group position={ROOT_POS} rotation={[0, 0, ROOT_YAW]}><primitive object={robot} /></group>;
}

function LiveRobot() {
  // the live arm is posed every animation frame straight from the store (no React re-render needed)
  const [robot, setRobot] = useState<any>(null);
  useEffect(() => { loadRobot().then((r) => {
    r.traverse((o: any) => { if (o.isMesh) { o.castShadow = true; o.material = new THREE.MeshStandardMaterial({ color: "#f2c94c", metalness: 0.15, roughness: 0.55 }); } });
    setRobot(r);
  }); }, []);
  useFrame(() => setJoints(robot, store.at("joint_state")?.q));
  if (!robot) return null;
  return <group position={ROOT_POS} rotation={[0, 0, ROOT_YAW]}><primitive object={robot} /></group>;
}

function scoreColor(score: number, lo: number, hi: number): string {
  const u = hi > lo ? (score - lo) / (hi - lo) : 1;
  return new THREE.Color().setHSL(0.02 + 0.33 * u, 0.85, 0.55).getStyle(); // red (low) -> green (high)
}

function Cube({ i, c }: { i: number; c: any }) {
  const fade = c.visible ? 1 : Math.max(0.25, 1 - 0.07 * (c.age || 0));
  const sig = Math.max(0.002, (c.sigma_mm || 2) / 1000);
  return (
    <group position={c.pos as any} rotation={[0, 0, c.yaw || 0]}>
      <mesh castShadow>
        <boxGeometry args={[0.025, 0.025, 0.025]} />
        <meshStandardMaterial color={CUBE_COLORS[i]} transparent opacity={fade} />
      </mesh>
      {/* 2-sigma position uncertainty ring on the table */}
      <mesh position={[0, 0, -0.0122]}>
        <ringGeometry args={[0.018 + 2 * sig, 0.02 + 2 * sig, 40]} />
        <meshBasicMaterial color={CUBE_COLORS[i]} transparent opacity={0.6 * fade} side={THREE.DoubleSide} />
      </mesh>
      {!c.visible && <Text position={[0, 0, 0.03]} fontSize={0.012} color="#bbb" rotation={[Math.PI / 2, 0, 0]}>{`unseen ${c.age}`}</Text>}
    </group>
  );
}

function Bin({ xy, j }: { xy: number[]; j: number }) {
  const s = 0.044, h = 0.04, t = 0.004;
  const col = CUBE_COLORS[j];
  const walls: [number, number, number, number][] = [[0, s, 2 * s, t], [0, -s, 2 * s, t], [s, 0, t, 2 * s], [-s, 0, t, 2 * s]];
  return (
    <group position={[xy[0], xy[1], 0]}>
      {walls.map(([x, y, w, d], k) => (
        <mesh key={k} position={[x, y, h / 2]}><boxGeometry args={[w, d, h]} /><meshStandardMaterial color={col} transparent opacity={0.55} /></mesh>
      ))}
    </group>
  );
}

function Scene() {
  useStore(60);
  const perc = store.at("perception");
  const dec = store.at("decision");
  const js = store.at("joint_state");
  const base = perc?.base_pose?.length ? perc.base_pose : [0, 0.22, 0];
  const futures: any[] = dec?.futures || [];
  const sel = store.selectedCandidate;
  const scores = futures.map((f) => f.score);
  const lo = Math.min(...scores, 0), hi = Math.max(...scores, 1e-6);
  const table = useMemo(() => {
    const corners = [[-TABLE_HALF[0], -TABLE_HALF[1]], [TABLE_HALF[0], -TABLE_HALF[1]], [TABLE_HALF[0], TABLE_HALF[1]], [-TABLE_HALF[0], TABLE_HALF[1]]];
    return corners.map((c) => worldToBase([c[0], c[1], 0], base));
  }, [base[0], base[1], base[2]]);
  const cam = worldToBase(CAMERA_WORLD, base);
  const tableShape = useMemo(() => { const s = new THREE.Shape(); table.forEach((p, k) => (k ? s.lineTo(p[0], p[1]) : s.moveTo(p[0], p[1]))); return s; }, [table]);

  return (
    <group rotation={[-Math.PI / 2, 0, 0]}>
      {/* table + grid */}
      <mesh receiveShadow position={[0, 0, -0.001]}><shapeGeometry args={[tableShape]} /><meshStandardMaterial color="#2b2f36" /></mesh>
      <gridHelper args={[0.6, 12, "#3a4150", "#30353f"]} rotation={[Math.PI / 2, 0, 0]} position={[cam[0], cam[1], 0]} />
      {/* geofence: reachable annulus + workspace height */}
      <mesh position={[0, 0, 0.0005]}><ringGeometry args={[0.1, 0.25, 64, 1, Math.PI, Math.PI]} /><meshBasicMaterial color="#4dd2ff" transparent opacity={0.06} side={THREE.DoubleSide} /></mesh>
      <Line points={[...Array(65)].map((_, k) => { const a = Math.PI + (Math.PI * k) / 64; return [0.25 * Math.cos(a), 0.25 * Math.sin(a), 0.001]; }) as any} color="#4dd2ff" lineWidth={1} dashed dashSize={0.01} gapSize={0.006} />
      {/* camera frustum */}
      <group position={cam as any}>
        {[[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy], k) => (
          <Line key={k} points={[[0, 0, 0], [sx * 0.08, sy * 0.06, -0.14]] as any} color="#8a93a6" lineWidth={1} />
        ))}
        <Line points={[[-0.08, -0.06, -0.14], [0.08, -0.06, -0.14], [0.08, 0.06, -0.14], [-0.08, 0.06, -0.14], [-0.08, -0.06, -0.14]] as any} color="#8a93a6" lineWidth={1} />
      </group>
      {/* calibrated base pose axes */}
      <axesHelper args={[0.05]} />
      {(perc?.bins || []).map((b: number[], j: number) => <Bin key={j} xy={b} j={j} />)}
      {(perc?.cubes || []).map((c: any, i: number) => !c.held && <Cube key={i} i={i} c={c} />)}
      <LiveRobot />
      {/* ghost arms: top-3 imagined futures (final planned joint target), chosen first */}
      {futures.slice(0, 3).map((f, k) => {
        const jt = f.joint_traj || [];
        const q = jt.length ? jt[jt.length - 1] : undefined;
        const isSel = sel !== null ? f.candidate_id === sel : k === 0;
        return q ? <Robot key={`g${k}`} ghost={isSel ? 2 : 1} q={q} color={k === 0 ? "#ffffff" : scoreColor(f.score, lo, hi)} /> : null;
      })}
      {/* imagined gripper + cube trajectories, coloured by score (chosen = white) */}
      {futures.map((f, k) => {
        const col = k === 0 ? "#ffffff" : scoreColor(f.score, lo, hi);
        const width = sel === f.candidate_id ? 4 : k === 0 ? 3 : 1.5;
        const g = (f.gripper_traj || []) as number[][];
        const out: any[] = [];
        if (g.length > 1) out.push(<Line key={`gt${k}`} points={g as any} color={col} lineWidth={width} />);
        const ct = (f.cube_traj || []) as number[][][];
        for (let i = 0; i < 3 && ct.length > 1; i++) {
          const pts = ct.map((step) => step[i]).filter(Boolean);
          const moved = Math.hypot(pts[pts.length - 1][0] - pts[0][0], pts[pts.length - 1][1] - pts[0][1], pts[pts.length - 1][2] - pts[0][2]);
          if (moved > 0.005) out.push(<Line key={`ct${k}${i}`} points={pts as any} color={col} lineWidth={width} dashed dashSize={0.008} gapSize={0.004} />);
        }
        return out;
      })}
      {js?.twin_divergence_mm != null && (
        <Text position={[0, 0.05, 0.35]} fontSize={0.016} color="#ffb020" rotation={[Math.PI / 2, 0, 0]}>
          {`twin divergence ${js.twin_divergence_mm.toFixed(1)} mm`}
        </Text>
      )}
    </group>
  );
}

export default function Twin3D() {
  const ref = useRef<HTMLDivElement>(null);
  return (
    <div ref={ref} style={{ width: "100%", height: "100%", position: "relative" }}>
      <Canvas shadows camera={{ position: [0.42, 0.55, 0.62], fov: 45, near: 0.01, far: 10 }} gl={{ antialias: true, preserveDrawingBuffer: true }}>
        <color attach="background" args={["#14171c"]} />
        <ambientLight intensity={0.55} />
        <directionalLight position={[0.4, 1.0, 0.3]} intensity={1.6} castShadow shadow-mapSize={[1024, 1024]} />
        <Scene />
        <OrbitControls target={[0, 0.03, 0.17]} makeDefault />
      </Canvas>
      <Legend />
    </div>
  );
}

function Legend() {
  useStore(250);
  const dec = store.at("decision");
  return (
    <div className="overlay-legend">
      <span><b style={{ color: "#fff" }}>━</b> chosen future</span>
      <span><b style={{ color: "#5d5" }}>━</b>/<b style={{ color: "#e44" }}>━</b> other futures (score)</span>
      <span>ghosts: top-3 imagined end poses</span>
      {dec?.phase && <span>phase: {dec.phase}</span>}
    </div>
  );
}
