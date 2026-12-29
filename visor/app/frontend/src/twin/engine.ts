/**
 * The 3-D twin: MuJoCo's own geometry (scene.glb), streamed body poses, MuJoCo-style visual flags and the world model's
 * imagination on top. Plain three.js, one engine per canvas; React only mounts it and passes flags.
 *
 * Shading reproduces MuJoCo's fixed-function look: Phong materials, gamma-space lighting (colour management off), the
 * same headlight, key and fill lights as the model.
 */
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { type Feed, jawGap, type Sample } from "../core/feed";
import { ang, type Flags } from "../core/store";
import { CUBE_INK, type Decision, JOINTS, type Manifest } from "../core/types";
import { ArmKin } from "./kin";

THREE.ColorManagement.enabled = false;
// MuJoCo spot lights fall off with cos^exponent inside a hard cut-off; three's smoothstep cone looks different.
// `penumbraCosine` carries nothing else here, so the exponent (10 in this model) is fixed in the chunk.
THREE.ShaderChunk.lights_pars_begin = THREE.ShaderChunk.lights_pars_begin.replace(
  "return smoothstep( coneCosine, penumbraCosine, angleCosine );", "return angleCosine > coneCosine ? pow( angleCosine, 10.0 ) : 0.0;");
const L = Math.PI;                               // three divides diffuse by pi; MuJoCo does not
const V = (a: ArrayLike<number>, i = 0) => new THREE.Vector3(a[i], a[i + 1], a[i + 2]);
const CUBE0 = 11, BIN0 = 14, GHOST_ALPHA = [0.3, 0.16, 0.1];
const JOINT_OF_BODY = [-1, -1, -1, 0, 1, 2, 3, 4, 4, 4, 5];
const isRobot = (b: number) => b >= 1 && b <= 10;
export type View = "free" | "front" | "side" | "top" | "gripper" | "overhead" | "wrist" | "demo";

let glb: Promise<THREE.Group> | null = null;
const loadScene = () => (glb ??= new GLTFLoader().loadAsync("/twin/scene.glb").then((g) => g.scene as unknown as THREE.Group));

interface Opts { labels?: HTMLElement | null; interactive?: boolean }

const lineMat = (color: number, opacity: number) => new THREE.LineBasicMaterial({ color, transparent: true, opacity });
const onTop = (color: number, opacity = 1) => new THREE.MeshBasicMaterial({ color, opacity, transparent: true, depthTest: false });
const segments = (v: number[], mat: THREE.LineBasicMaterial) =>
  new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(v, 3)), mat);

export class TwinEngine {
  r: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  cam = new THREE.PerspectiveCamera(42, 1, 0.01, 20);
  ctl: OrbitControls;
  kin: ArmKin;
  bodies: THREE.Group[] = [];
  ready = false;
  flags!: Flags;
  view: View = "free";
  onSelect: ((body: string | null) => void) | null = null;
  selected: string | null = null;
  onFrame: (() => void) | null = null;          // runs right after a frame is drawn, while its pixels are still readable
  lod = 0;
  /** Presentation mode fades overlay groups in and out (0..1). */
  reveal = { ghosts: 1, paths: 1, candidates: 1 };
  private raf = 0;
  private alive = true;
  private mats: THREE.MeshPhongMaterial[] = [];
  private visual: THREE.Mesh[] = [];
  private coll: THREE.Mesh[] = [];
  private table: THREE.Mesh | null = null;
  private texs: Record<string, THREE.Texture> = {};
  private key = new THREE.SpotLight(0xffffff, L, 0, Math.PI / 4, 0, 0);
  private fill = new THREE.SpotLight(0xffffff, L, 0, Math.PI / 4, 0, 0);
  private head = new THREE.DirectionalLight(0xffffff, L);
  private G: Record<string, THREE.Group> = {};
  private contacts!: THREE.InstancedMesh;
  private arrows: THREE.ArrowHelper[] = [];
  private ghosts: { group: THREE.Group; parts: { o: THREE.Object3D; b: number }[]; mat: THREE.MeshPhongMaterial }[] = [];
  private seenDecision: Decision | null = null;
  private seenOutcome: unknown = null;
  private seenScene: unknown = null;
  private seenEstimate: unknown = null;
  /** False while the robot works without its wrist camera. */
  wristOn = true;
  quality: "adaptive" | "high" | "low" = "adaptive";
  private pulse: { mesh: THREE.Mesh; t0: number } | null = null;
  private labels: Record<string, HTMLElement> = {};
  private tween: { t0: number; p0: THREE.Vector3; q0: THREE.Vector3; p1: THREE.Vector3; q1: THREE.Vector3; ms: number } | null = null;
  private ft: number[] = [];
  private prev = 0;
  private dpr: number;
  private heat = new Float32Array(6);
  private ray = new THREE.Raycaster();
  private ro: ResizeObserver;

  constructor(public el: HTMLElement, public m: Manifest, public feed: Feed, public o: Opts = {}) {
    this.r = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.r.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.r.setPixelRatio(this.dpr);
    this.r.shadowMap.enabled = true;
    this.r.shadowMap.type = THREE.PCFShadowMap;
    const dom = this.r.domElement;
    dom.style.cssText = "display:block;width:100%;height:100%;outline:none";
    el.appendChild(dom);
    this.scene.background = new THREE.Color(0x0a0c10);
    this.scene.fog = new THREE.Fog(0x0a0c10, 2.2, 5.5);
    this.cam.up.set(0, 0, 1);
    this.cam.position.set(0.42, -0.62, 0.5);
    this.ctl = new OrbitControls(this.cam, dom);
    this.ctl.target.set(0, 0.0, 0.06);
    this.ctl.enableDamping = true;
    this.ctl.dampingFactor = 0.12;
    this.ctl.minDistance = 0.08;
    this.ctl.maxDistance = 3;
    this.ctl.maxPolarAngle = Math.PI * 0.95;
    this.ctl.zoomToCursor = true;
    this.ctl.enabled = o.interactive !== false;
    this.ctl.addEventListener("start", () => { this.tween = null; if (this.view !== "gripper") this.view = "free"; });
    this.kin = new ArmKin(m);
    this.lights();
    for (const k of ["ghosts", "paths", "candidates", "errors", "estimates", "coverage", "cameras", "reach", "geofence", "grid", "contacts", "forces"]) this.scene.add((this.G[k] = new THREE.Group()));
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(el);
    this.resize();
    dom.addEventListener("dblclick", (e) => this.pick(e, true));
    let down = 0, dx = 0, dy = 0;
    dom.addEventListener("pointerdown", (e) => { down = performance.now(); dx = e.clientX; dy = e.clientY; });
    dom.addEventListener("pointerup", (e) => { if (performance.now() - down < 250 && Math.hypot(e.clientX - dx, e.clientY - dy) < 4) this.pick(e, false); });
    loadScene().then((s) => { if (this.alive) this.build(s.clone(true)); });
    const loop = (now: number) => { if (!this.alive) return; this.raf = requestAnimationFrame(loop); this.frame(now); };
    this.raf = requestAnimationFrame(loop);
  }

  // ------------------------------------------------------------------ construction
  private lights() {
    const { m, key, fill } = this;
    const amb = new THREE.AmbientLight(0xffffff, L * m.headlight.ambient[0]);
    this.head.intensity = L * m.headlight.diffuse[0];
    key.color.setRGB(m.lights[0].diffuse[0], m.lights[0].diffuse[1], m.lights[0].diffuse[2]);
    fill.color.setRGB(m.lights[1].diffuse[0], m.lights[1].diffuse[1], m.lights[1].diffuse[2]);
    for (const [o, l] of [[key, m.lights[0]], [fill, m.lights[1]]] as const) {
      o.angle = (l.cutoff * Math.PI) / 180;
      o.position.copy(V(l.pos));
      o.target.position.copy(V(l.pos).add(V(l.dir)));
    }
    key.castShadow = true;
    const c = key.shadow;
    c.mapSize.set(2048, 2048);
    c.camera.near = 0.3;
    c.camera.far = 3;
    c.bias = -0.0004;
    c.normalBias = 0.0008;
    c.radius = 3;
    this.scene.add(amb, key, key.target, fill, fill.target, this.head, this.head.target);
  }

  private build(root: THREE.Group) {
    root.traverse((o) => { if (o.userData.body !== undefined) this.bodies[o.userData.body] = o as THREE.Group; });
    const cache = new Map<string, THREE.MeshPhongMaterial>();
    const meshes: THREE.Mesh[] = [];
    root.traverse((o) => { if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh); });
    for (const me of meshes) {
      const u = me.userData as { geom: number; group: number; material: string; bodyId: number };
      const c = me.material as THREE.MeshStandardMaterial;
      const body = this.bodies.indexOf(me.parent as THREE.Group);
      u.bodyId = body;
      me.receiveShadow = true;
      if (u.group === 3) {
        me.visible = false;
        me.material = new THREE.MeshBasicMaterial({ color: 0x3bc8ff, wireframe: true, transparent: true, opacity: 0.35, depthWrite: false });
        this.coll.push(me);
        continue;
      }
      const id = `${u.material}|${isRobot(body) ? body : "s"}`;
      let mat = cache.get(id);
      if (!mat) {
        mat = new THREE.MeshPhongMaterial({ color: c.color.clone(), specular: 0x030303, shininess: 64 });
        mat.userData = { base: mat.color.clone(), body };
        cache.set(id, mat);
        this.mats.push(mat);
      }
      me.material = mat;
      me.castShadow = body >= 1 && body <= BIN0 + 2;
      this.visual.push(me);
      if (u.geom === 1) this.table = me;
      if (u.geom === 0) this.floor(me);
    }
    this.scene.add(root);
    this.buildHelpers();
    this.buildGhosts();
    this.ready = true;
  }

  private floor(me: THREE.Mesh) {                              // checker like the MuJoCo viewer, fading into the background
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d")!;
    g.fillStyle = "#12161d";
    g.fillRect(0, 0, 128, 128);
    g.fillStyle = "#0d1015";
    g.fillRect(0, 0, 64, 64);
    g.fillRect(64, 64, 64, 64);
    const t = new THREE.CanvasTexture(c);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(14, 14);
    t.anisotropy = 8;
    t.colorSpace = THREE.NoColorSpace;
    me.geometry = new THREE.PlaneGeometry(8, 8);
    me.material = new THREE.MeshPhongMaterial({ map: t, shininess: 8, specular: 0x111111 });
    me.castShadow = false;
  }

  private buildHelpers() {
    const { G, m } = this;
    const add = (body: number, o: THREE.Object3D, flag: keyof Flags) => { o.userData.flag = flag; o.renderOrder = 5; this.bodies[body].add(o); };
    const ball = new THREE.SphereGeometry(0.005, 12, 8);
    for (const b of this.kin.arm.filter((b) => m.body_mass[b] > 0)) {
      const f = new THREE.AxesHelper(0.045);
      (f.material as THREE.Material).depthTest = false;
      add(b, f, "frames");
      const c = new THREE.Mesh(ball, onTop(0xf5b942));
      c.position.copy(V(m.body_ipos[b]));
      add(b, c, "com");
    }
    for (const j of m.joints) {
      const o = new THREE.Mesh(new THREE.CylinderGeometry(0.0016, 0.0016, 0.09, 8), onTop(0x3bc8ff, 0.9));
      o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), V(j.axis).normalize());
      o.position.copy(V(j.pos));
      add(j.body, o, "axes");
    }
    const site = m.sites.find((s) => s.name === "grasp_site");
    if (site) {
      const s = new THREE.Mesh(new THREE.OctahedronGeometry(0.005), onTop(0x3bc8ff));
      s.position.copy(V(site.pos));
      add(site.body, s, "sites");
    }
    for (const c of m.cameras.filter((x) => x.name !== "demo")) {
      const d = c.name === "overhead" ? 0.6 : 0.12, h = Math.tan((c.fovy * Math.PI) / 360) * d, w = (h * (c.w ?? 4)) / (c.h ?? 3), col = c.name === "wrist_cam" ? 0x3bc8ff : 0x9aa4b2;
      const p = [[-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d]], v: number[] = [];
      p.forEach((a, i) => v.push(0, 0, 0, ...a, ...a, ...p[(i + 1) % 4]));
      const f = segments(v, lineMat(col, c.name === "wrist_cam" ? 0.85 : 0.5));
      f.userData.camera = c.name;
      f.position.copy(V(c.pos));
      f.quaternion.set(c.quat[1], c.quat[2], c.quat[3], c.quat[0]);
      if (c.body) add(c.body, f, "cameras"); else G.cameras.add(f);
    }
    for (const [name, col] of [["overhead", 0x9aa4b2], ["wrist_cam", 0x3bc8ff]] as const) {      // what each camera sees of the table
      const g = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));
      g.setIndex([0, 1, 2, 0, 2, 3]);
      const fill = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: name === "overhead" ? 0.1 : 0.2, side: THREE.DoubleSide, depthWrite: false }));
      const edge = new THREE.LineLoop(g, lineMat(col, 0.9));
      fill.frustumCulled = edge.frustumCulled = false;
      fill.userData.camera = edge.userData.camera = name;
      G.coverage.add(fill, edge);
    }
    // reach ring and geofence live in the robot base frame
    const arc = (r: number) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(
      Array.from({ length: 65 }, (_, i) => new THREE.Vector3(r * Math.cos(-Math.PI + (Math.PI * i) / 64), r * Math.sin(-Math.PI + (Math.PI * i) / 64), 0))), lineMat(0x3bc8ff, 0.6));
    G.reach.add(new THREE.Mesh(new THREE.RingGeometry(m.reach[0], m.reach[1], 64, 1, -Math.PI, Math.PI),
      new THREE.MeshBasicMaterial({ color: 0x3bc8ff, transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false })), arc(m.reach[0]), arc(m.reach[1]));
    G.reach.children.forEach((c) => (c.position.z = 0.0012));
    const gf = m.geofence;
    const gb = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(gf.xmax - gf.xmin, gf.ymax - gf.ymin, gf.zmax - gf.min_tip_z)), lineMat(0xf5b942, 0.7));
    gb.position.set((gf.xmin + gf.xmax) / 2, (gf.ymin + gf.ymax) / 2, (gf.zmax + gf.min_tip_z) / 2);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(gf.mast[2], gf.mast[2], 0.5, 32, 1, true),
      new THREE.MeshBasicMaterial({ color: 0xff4d5e, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
    mast.rotation.x = Math.PI / 2;
    mast.position.set(gf.mast[0], gf.mast[1], 0.25);
    G.geofence.add(gb, mast);
    const grid: number[] = [];
    for (let i = -6; i <= 6; i++) { const x = i * 0.05; grid.push(x, -0.3, 0, x, 0.3, 0, -0.3, x, 0, 0.3, x, 0); }
    const gl = segments(grid, lineMat(0x000000, 0.28));
    gl.position.z = 0.0008;
    G.grid.add(gl);
    this.contacts = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.004, 0.004, 0.0016, 12), onTop(0xf5b942, 0.9), 24);
    this.contacts.frustumCulled = false;
    this.contacts.renderOrder = 7;
    this.contacts.count = 0;
    G.contacts.add(this.contacts);
    for (let i = 0; i < 24; i++) {
      const a = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.03, 0xff8a4d, 0.008, 0.005);
      a.visible = false;
      G.forces.add(a);
      this.arrows.push(a);
    }
  }

  private buildGhosts() {
    for (let k = 0; k < 3; k++) {
      const mat = new THREE.MeshPhongMaterial({ color: k === 0 ? 0xdfe9f5 : 0x7f95ad, transparent: true, opacity: GHOST_ALPHA[k], depthWrite: false });
      const group = new THREE.Group(), parts: { o: THREE.Object3D; b: number }[] = [];
      for (const b of this.kin.arm) {
        const g = new THREE.Group();
        g.matrixAutoUpdate = false;
        for (const me of this.visual.filter((x) => x.userData.bodyId === b && x.userData.group === 2)) {
          const x = new THREE.Mesh(me.geometry, mat);
          x.position.copy(me.position);
          x.quaternion.copy(me.quaternion);
          g.add(x);
        }
        group.add(g);
        parts.push({ o: g, b });
      }
      group.visible = false;
      this.G.ghosts.add(group);
      this.ghosts.push({ group, parts, mat });
    }
  }

  // ------------------------------------------------------------------ public controls
  private flipped = false;
  /** Real arm whose wrist camera sits on the other face of the gripper: mirror the one-piece mount (Scene.set_camera_side). */
  cameraSide(opposite: boolean) {
    if (!this.ready || opposite === this.flipped) return;
    this.flipped = opposite;
    const S = new THREE.Matrix4().makeScale(1, -1, 1), X = new THREE.Matrix4().makeScale(-1, 1, 1);
    const mounts = [...this.visual, ...this.coll].filter((x) => x.userData.geom !== undefined && String(x.userData.material).startsWith("wrist_cam_mount"));
    const shapes = new Set(mounts.map((x) => x.geometry)), ghosts = this.ghosts.flatMap((g) => g.parts.flatMap((p) => p.o.children)).filter((o) => shapes.has((o as THREE.Mesh).geometry));
    for (const o of [...mounts, ...ghosts]) { if (o.matrixAutoUpdate) { o.updateMatrix(); o.matrixAutoUpdate = false; } o.matrix.premultiply(S); o.matrixWorldNeedsUpdate = true; }
    const b = this.m.bodies.indexOf("wrist_camera_mount");
    if (b >= 0) this.kin.local[b].premultiply(S).multiply(X);
  }
  setFeed(f: Feed) {
    this.feed = f;
    this.seenDecision = null;
    this.seenOutcome = null;
    this.seenScene = null;
    this.seenEstimate = null;
    this.clearOverlays();
  }
  setView(v: View, ms = 600) {
    this.view = v;
    const P: Partial<Record<View, [number, number, number, number, number, number]>> = {
      free: [0.42, -0.62, 0.5, 0, 0, 0.06], front: [0, -0.85, 0.32, 0, 0, 0.06], side: [0.9, 0.02, 0.28, 0, 0, 0.06],
      top: [0, -0.001, 0.95, 0, 0, 0], demo: [0, -0.55, 0.55, 0, 0, 0],
    };
    const p = P[v];
    if (p) this.fly(V(p), V(p, 3), ms);
  }
  fly(p: THREE.Vector3, t: THREE.Vector3, ms = 600) {
    if (ms <= 0 || matchMedia("(prefers-reduced-motion: reduce)").matches) { this.cam.position.copy(p); this.ctl.target.copy(t); this.ctl.update(); return; }
    this.tween = { t0: performance.now(), p0: this.cam.position.clone(), q0: this.ctl.target.clone(), p1: p, q1: t, ms };
  }
  focus(name: string) {
    const b = this.bodies[this.m.bodies.indexOf(name)];
    if (!b) return;
    const t = b.getWorldPosition(new THREE.Vector3());
    const d = this.cam.position.clone().sub(this.ctl.target).normalize().multiplyScalar(name.startsWith("cube") ? 0.2 : 0.3);
    this.view = "free";
    this.fly(t.clone().add(d), t);
  }
  /** Render one frame from a model camera at a fixed size (fidelity comparison against the MuJoCo renderer). */
  snapshot(camera: string, w: number, h: number): string {
    const c = this.m.cameras.find((x) => x.name === camera)!, cam = new THREE.PerspectiveCamera(c.fovy, w / h, this.m.znear, 20);
    const s = this.feed.sample();
    if (s) this.pose(s);
    this.cameraPose(c, cam);
    this.head.position.copy(cam.position);
    this.head.target.position.copy(cam.position.clone().add(new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion)));
    const bg = this.scene.background, fog = this.scene.fog;
    this.scene.fog = null;
    const floor = this.visual.find((x) => x.userData.geom === 0), fm = floor?.material;
    if (floor) floor.material = new THREE.MeshPhongMaterial({ color: new THREE.Color(...(this.m.floor.slice(0, 3) as [number, number, number])), specular: 0x030303, shininess: 64 });
    this.r.setPixelRatio(1);
    this.r.setSize(w, h, false);
    this.r.render(this.scene, cam);
    const u = this.r.domElement.toDataURL("image/png");
    if (floor && fm) floor.material = fm;
    this.scene.background = bg;
    this.scene.fog = fog;
    this.r.setPixelRatio(this.dpr);
    this.resize();
    return u;
  }
  private pick(e: MouseEvent, focus: boolean) {
    if (!this.ready || this.o.interactive === false) return;
    const r = this.r.domElement.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), this.cam);
    const b = this.ray.intersectObjects(this.visual, false)[0]?.object.userData.bodyId ?? 0, name = b > 0 ? this.m.bodies[b] : null;
    if (!focus) this.onSelect?.(name);
    else if (name) this.focus(name);
  }
  private resize() {
    const w = this.el.clientWidth || 10, h = this.el.clientHeight || 10;
    this.r.setSize(w, h, false);
    this.cam.aspect = w / h;
    this.cam.updateProjectionMatrix();
  }
  dispose() {
    this.alive = false;
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.ctl.dispose();
    this.r.dispose();
    this.r.forceContextLoss();
    this.r.domElement.remove();
    if (this.o.labels) this.o.labels.textContent = "";
  }

  // ------------------------------------------------------------------ per frame
  private frame(now: number) {
    const dt = now - this.prev;
    this.prev = now;
    if (dt > 0 && dt < 200) { this.ft.push(dt); if (this.ft.length >= 90) this.adapt(); }
    const s = this.ready && this.feed.layout ? this.feed.sample() : null;
    if (s) { this.pose(s); this.overlays(now, s); }
    const k = this.tween;
    if (k) {
      const u = Math.min(1, (now - k.t0) / k.ms), e = 1 - (1 - u) ** 3;
      this.cam.position.lerpVectors(k.p0, k.p1, e);
      this.ctl.target.lerpVectors(k.q0, k.q1, e);
      if (u >= 1) this.tween = null;
    }
    const pov = this.view === "overhead" || this.view === "wrist";
    const c = pov ? this.m.cameras.find((x) => x.name === (this.view === "wrist" ? "wrist_cam" : "overhead"))! : null;
    const fov = c ? c.fovy : 42;
    if (this.cam.fov !== fov) { this.cam.fov = fov; this.cam.updateProjectionMatrix(); }
    if (c && this.ready) this.cameraPose(c, this.cam); else this.ctl.update();
    this.head.position.copy(this.cam.position);
    this.head.target.position.copy(this.cam.position.clone().add(new THREE.Vector3(0, 0, -1).applyQuaternion(this.cam.quaternion)));
    this.r.render(this.scene, this.cam);
    this.onFrame?.();
    if (s && this.o.labels) this.drawLabels(s);
  }
  /** Adaptive quality: render resolution and shadow map follow the measured frame time. */
  private adapt() {
    const top = Math.min(window.devicePixelRatio || 1, 1.5), want = this.quality === "high" ? top : this.quality === "low" ? 0.75 : 0;
    if (want) { this.ft = []; if (Math.abs(want - this.dpr) > 0.01) { this.dpr = want; this.r.setPixelRatio(want); this.resize(); } return; }
    const med = [...this.ft].sort((a, b) => a - b)[45], d0 = this.dpr, max = Math.min(window.devicePixelRatio || 1, 1.5);
    this.ft = [];
    if (med > 21) this.dpr = Math.max(0.6, this.dpr * 0.85);
    else if (med < 17.2 && this.dpr < max) this.dpr = Math.min(max, this.dpr * 1.08);
    if (Math.abs(d0 - this.dpr) > 0.01) { this.r.setPixelRatio(this.dpr); this.resize(); }
    const sh = this.dpr < 0.75 ? 1024 : 2048, map = this.key.shadow;
    if (map.mapSize.x !== sh) { map.mapSize.set(sh, sh); map.map?.dispose(); map.map = null; }
  }
  private cameraPose(c: Manifest["cameras"][number], cam: THREE.PerspectiveCamera) {
    const p = V(c.pos), q = new THREE.Quaternion(c.quat[1], c.quat[2], c.quat[3], c.quat[0]);
    if (c.body) { const b = this.bodies[c.body]; p.applyQuaternion(b.quaternion).add(b.position); q.premultiply(b.quaternion); }
    cam.position.copy(p);
    cam.quaternion.copy(q);
    cam.updateMatrixWorld();
  }

  private pose(s: Sample) {
    const f = this.feed, X = f.field(s.b, "xpos"), Q = f.field(s.b, "xquat"), F = this.flags;
    for (let i = 1; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      b.position.set(X[3 * i], X[3 * i + 1], X[3 * i + 2]);
      b.quaternion.set(Q[4 * i + 1], Q[4 * i + 2], Q[4 * i + 3], Q[4 * i]);
    }
    if (f.scene !== this.seenScene) { this.seenScene = f.scene; this.applyScene(); }
    const li = f.field(s.b, "light"), base = f.field(s.b, "base");
    this.key.color.setRGB(li[0], li[1], li[2]);
    this.fill.color.setRGB(li[3], li[4], li[5]);
    this.key.castShadow = F.shadows && (f.scene?.scene.shadows ?? true);
    for (const g of [this.G.reach, this.G.geofence]) { g.position.set(base[0], base[1], 0); g.rotation.z = base[2]; }
    if (this.view === "gripper") {
      const d = this.cam.position.clone().sub(this.ctl.target);
      this.ctl.target.lerp(V(f.field(s.b, "grasp")), 0.15);
      this.cam.position.copy(this.ctl.target).add(d.setLength(Math.max(0.12, Math.min(d.length(), Math.max(0.34, d.length() * 0.97)))));
    }
    for (const b of this.kin.arm) for (const c of this.bodies[b].children) if (c.userData.flag) c.visible = F[c.userData.flag as keyof Flags] && (c.userData.camera !== "wrist_cam" || this.wristOn);
    for (const k of ["reach", "geofence", "grid", "cameras", "contacts", "forces"] as const) this.G[k].visible = F[k];
    this.G.coverage.visible = F.coverage;
    if (F.coverage) this.drawCoverage();
    for (const c of this.coll) c.visible = F.collision;
    const load = f.field(s.b, "load"), sel = this.selected ? this.m.bodies.indexOf(this.selected) : -1;
    for (let i = 0; i < 6; i++) this.heat[i] += (Math.min(1, Math.abs(load[i]) / 0.5) - this.heat[i]) * 0.15;
    for (const mt of this.mats) {
      const b = mt.userData.body as number, robot = isRobot(b), op = robot && F.transparent ? 0.35 : 1;
      mt.wireframe = F.wireframe && robot;
      if (mt.opacity !== op) { mt.opacity = op; mt.transparent = op < 1; mt.depthWrite = op === 1; mt.needsUpdate = true; }
      mt.color.copy(mt.userData.base);
      if (F.effort && robot && JOINT_OF_BODY[b] >= 0) mt.color.lerp(heatColor(this.heat[JOINT_OF_BODY[b]]), 0.85);
      mt.emissive.setHex(b === sel && b > 0 ? 0x0c3a4d : 0);
    }
    if (F.contacts || F.forces) this.drawContacts(s);
  }

  /** The part of the table inside each camera's picture: corner rays of the picture cut with the table. */
  private drawCoverage() {
    const cam = new THREE.PerspectiveCamera();
    for (const o of this.G.coverage.children as THREE.Mesh[]) {
      const c = this.m.cameras.find((x) => x.name === o.userData.camera);
      o.visible = !!c && (o.userData.camera !== "wrist_cam" || this.wristOn);
      if (!c || !o.visible || !(o as any).isMesh) continue;
      this.cameraPose(c, cam);
      const th = Math.tan((c.fovy * Math.PI) / 360), tw = (th * (c.w ?? 4)) / (c.h ?? 3), a = o.geometry.getAttribute("position") as THREE.BufferAttribute;
      [[-tw, -th], [tw, -th], [tw, th], [-tw, th]].forEach(([x, y], i) => {
        const d = new THREE.Vector3(x, y, -1).applyQuaternion(cam.quaternion);
        const k = d.z < -1e-3 ? Math.min(cam.position.z / -d.z, 0.7 / Math.hypot(d.x, d.y)) : 0.7 / Math.max(1e-3, Math.hypot(d.x, d.y));      // rays above the horizon end 0.7 m away
        a.setXYZ(i, Math.max(-0.6, Math.min(0.6, cam.position.x + d.x * k)), Math.max(-0.6, Math.min(0.6, cam.position.y + d.y * k)), 0.002);
      });
      a.needsUpdate = true;
    }
  }

  private drawContacts(s: Sample) {
    const nc = this.feed.misc(s.b, "ncon"), con = this.feed.layout!.fields.con[0];
    const M = new THREE.Matrix4(), up = new THREE.Vector3(0, 1, 0), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
    for (let i = 0; i < 24; i++) {
      const a = this.arrows[i];
      if (i >= nc) { a.visible = false; continue; }
      const o = con + 7 * i, p = V(s.b, o), fo = V(s.b, o + 3), mag = fo.length();
      q.setFromUnitVectors(up, mag > 1e-6 ? fo.clone().divideScalar(mag) : new THREE.Vector3(0, 0, 1));
      this.contacts.setMatrixAt(i, M.compose(p, q, one));
      a.visible = mag > 0.02;
      if (a.visible) {
        a.position.copy(p);
        a.setDirection(fo.clone().multiplyScalar((fo.z < 0 ? -1 : 1) / mag));
        a.setLength(Math.min(0.12, 0.012 + mag * 0.02), 0.008, 0.005);
      }
    }
    this.contacts.count = Math.min(nc, 24);
    this.contacts.instanceMatrix.needsUpdate = true;
  }

  private applyScene() {
    const s = this.feed.scene?.scene;
    if (!s || !this.table) return;
    this.key.target.position.copy(this.key.position).add(V(s.light_dir).normalize());
    const t = this.m.tables[s.table_material], mat = this.table.material as THREE.MeshPhongMaterial, rgba = s.table_rgba ?? t.rgba;
    (mat.userData.base as THREE.Color).setRGB(rgba[0], rgba[1], rgba[2]);
    mat.map = null;
    if (t.texture) {
      // a MuJoCo "2d" texture on a box: every face is mapped from its local x/y, repeated `texrepeat` times
      const g = this.table.geometry as THREE.BufferGeometry, p = g.getAttribute("position"), uv = new Float32Array(p.count * 2);
      for (let i = 0; i < p.count; i++) { uv[2 * i] = (p.getX(i) / 0.6) * t.repeat[0]; uv[2 * i + 1] = (p.getY(i) / 0.6) * t.repeat[1]; }
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      const url = `/twin/${t.texture}`;
      if (!this.texs[url]) {
        const x = new THREE.TextureLoader().load(url);
        x.wrapS = x.wrapT = THREE.RepeatWrapping;
        x.colorSpace = THREE.NoColorSpace;
        x.anisotropy = 8;
        this.texs[url] = x;
      }
      mat.map = this.texs[url];
    }
    mat.needsUpdate = true;
  }

  // ------------------------------------------------------------------ imagination
  private toWorld(p: ArrayLike<number>, b: ArrayLike<number>) {
    const c = Math.cos(b[2]), s = Math.sin(b[2]);
    return new THREE.Vector3(b[0] + c * p[0] - s * p[1], b[1] + s * p[0] + c * p[1], p[2]);
  }
  private empty(g: THREE.Group) {
    for (const c of [...g.children] as THREE.Mesh[]) { c.removeFromParent(); c.geometry?.dispose(); (c.material as THREE.Material)?.dispose(); }
  }
  private clearOverlays() {
    for (const k of ["paths", "candidates", "errors", "estimates"]) if (this.G[k]) this.empty(this.G[k]);
    this.ghosts.forEach((g) => (g.group.visible = false));
  }
  private overlays(now: number, s: Sample) {
    const f = this.feed, F = this.flags, d = f.perception?.final ? null : f.decision;     // nothing is imagined once the episode is over
    const base = f.perception?.base_pose?.length === 3 ? f.perception.base_pose : f.field(s.b, "base");
    if (d !== this.seenDecision) {
      this.seenDecision = d;
      this.empty(this.G.paths);
      this.empty(this.G.candidates);
      this.ghosts.forEach((g) => (g.group.visible = false));
      if (d) this.drawDecision(d, base);
    }
    this.G.ghosts.visible = F.ghosts && this.reveal.ghosts > 0.01;
    this.G.paths.visible = F.paths && this.reveal.paths > 0.01;
    this.G.candidates.visible = F.candidates && this.reveal.candidates > 0.01;
    this.G.errors.visible = F.errors;
    this.ghosts.forEach((g, k) => (g.mat.opacity = GHOST_ALPHA[k] * this.reveal.ghosts));
    this.G.estimates.visible = F.estimates;
    if (F.estimates && f.perception !== this.seenEstimate) { this.seenEstimate = f.perception; this.empty(this.G.estimates); this.drawEstimates(base); }
    const o = f.outcome;
    if (o !== this.seenOutcome) {
      this.seenOutcome = o;
      this.empty(this.G.errors);
      if (o) {
        o.predicted_cubes.forEach((p, i) => {
          const a = this.toWorld(p, base), b = this.toWorld(o.actual_cubes[i], base);
          if (a.distanceTo(b) < 0.004) return;
          const m = lineMat(o.surprise ? 0xff4d5e : 0xf5b942, 1);
          m.depthTest = false;
          const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), m);
          l.renderOrder = 8;
          this.G.errors.add(l);
        });
        if (o.surprise && F.errors) this.ring(this.toWorld(worst(o.predicted_cubes, o.actual_cubes), base), now);
      }
    }
    if (this.pulse) {
      const u = (now - this.pulse.t0) / 900, me = this.pulse.mesh;
      if (u >= 1) { me.removeFromParent(); me.geometry.dispose(); this.pulse = null; } else {
        const k = 0.4 + 2.6 * (1 - (1 - u) ** 3);
        me.scale.set(k, k, 1);
        (me.material as THREE.MeshBasicMaterial).opacity = 0.9 * (1 - u);
      }
    }
  }
  private ring(p: THREE.Vector3, now: number) {
    this.pulse?.mesh.removeFromParent();
    const m = new THREE.Mesh(new THREE.RingGeometry(0.024, 0.028, 48), onTop(0xff4d5e));
    (m.material as THREE.Material).side = THREE.DoubleSide;
    m.position.set(p.x, p.y, Math.max(0.003, p.z));
    m.renderOrder = 9;
    this.scene.add(m);
    this.pulse = { mesh: m, t0: now };
  }
  /** Overhead estimate: grey square; wrist estimate: cyan diamond; fused position: white disc of twice its uncertainty with a pin. */
  private drawEstimates(base: ArrayLike<number>) {
    const p = this.feed.perception, w = p && this.feed.wrist && (this.feed.wrist.step ?? 0) === (p.step ?? 0) ? this.feed.wrist : null;
    if (!p) return;
    const poly = (c: THREE.Vector3, r: number, n: number, turn: number, col: number) => {
      const l = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: n }, (_, i) => new THREE.Vector3(c.x + r * Math.cos(turn + (2 * Math.PI * i) / n), c.y + r * Math.sin(turn + (2 * Math.PI * i) / n), c.z))), lineMat(col, 1));
      (l.material as THREE.Material).depthTest = false;
      l.renderOrder = 8;
      this.G.estimates.add(l);
    };
    p.cubes.forEach((c, i) => {
      const top = 0.0135, f = this.toWorld(c.pos, base), o = this.toWorld(w?.overhead?.[i] ?? c.pos, base), m = w?.pos?.[i];
      f.z += top; o.z += top;
      if (c.visible && !c.held) poly(o, 0.0185, 4, Math.PI / 4 + (c.yaw ?? 0) + base[2], 0xb6c0cc);
      if (m && m.length === 3) { const q = this.toWorld(m, base); q.z += top; poly(q, 0.013, 4, 0, 0x3bc8ff); }
      const r = Math.max(0.0015, (2 * (w?.sigma_mm[i] ?? c.sigma_mm ?? 2)) / 1000);
      const d = new THREE.Mesh(new THREE.CircleGeometry(r, 24), onTop(c.visible ? 0xffffff : 0xf5b942, 0.85));
      d.position.copy(f); d.renderOrder = 9;
      const pin = segments([f.x, f.y, f.z, f.x, f.y, f.z + 0.03], lineMat(c.visible ? 0xffffff : 0xf5b942, 0.9));
      pin.renderOrder = 8;
      this.G.estimates.add(d, pin);
    });
  }
  private drawDecision(d: Decision, base: ArrayLike<number>) {
    const mats: THREE.Matrix4[] = [];
    // the chosen future first (while exploring it is not always the top-scored one)
    const ord = [...(d.futures ?? [])].sort((a, b) => +(b.candidate_id === d.chosen) - +(a.candidate_id === d.chosen) || b.score - a.score);
    ord.slice(0, 3).forEach((u, k) => {
      const g = this.ghosts[k], q = u.joint_traj?.at(-1), top = k === 0;
      if (q) {
        this.kin.fk(q, base, mats);
        for (const p of g.parts) { p.o.matrix.copy(mats[p.b]); p.o.matrixWorldNeedsUpdate = true; }
        g.group.visible = true;
      }
      for (let i = 0; i < 3; i++) {
        const pts = (u.cube_traj ?? []).map((c) => this.toWorld(c[i], base));
        if (pts.length < 2 || pts[0].distanceTo(pts[pts.length - 1]) < 0.006) continue;
        const tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, top ? 0.0022 : 0.0013, 8), onTop(top ? 0xffffff : 0x8fa3bb, top ? 0.95 : 0.45));
        tube.renderOrder = 6 - k;
        const end = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.025, 0.025),
          new THREE.MeshBasicMaterial({ color: CUBE_INK[i], transparent: true, opacity: top ? 0.35 : 0.15, depthWrite: false }));
        end.position.copy(pts[pts.length - 1]);
        end.rotation.z = base[2];
        this.G.paths.add(tube, end);
      }
    });
    const sc = d.candidates.map((c) => c.score ?? 0), lo = Math.min(...sc), hi = Math.max(...sc), v: number[] = [], col: number[] = [];
    const dim = new THREE.Color(0x2a3a4d), acc = new THREE.Color(0x3bc8ff);
    for (const c of d.candidates) {
      const u = hi > lo ? ((c.score ?? 0) - lo) / (hi - lo) : 0, k = c.id === d.chosen ? new THREE.Color(0xffffff) : dim.clone().lerp(acc, u * u);
      const p = (c.path ?? []).map((x) => this.toWorld(x, base));
      for (let i = 1; i < p.length; i++) { v.push(...p[i - 1].toArray(), ...p[i].toArray()); col.push(k.r, k.g, k.b, k.r, k.g, k.b); }
    }
    if (v.length) {
      const l = segments(v, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85, depthTest: false }));
      l.geometry.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
      l.renderOrder = 4;
      this.G.candidates.add(l);
    }
  }

  // ------------------------------------------------------------------ labels (level of detail)
  private label(id: string, cls: string): HTMLElement {
    let e = this.labels[id];
    if (!e) { e = this.labels[id] = document.createElement("div"); e.className = cls; this.o.labels!.appendChild(e); }
    e.dataset.on = "1";
    return e;
  }
  private place(e: HTMLElement, p: THREE.Vector3, dx = 0, dy = 0) {
    const v = p.clone().project(this.cam), out = v.z > 1 || Math.abs(v.x) > 1.02 || Math.abs(v.y) > 1.02;
    e.style.opacity = out ? "0" : "1";
    if (!out) e.style.transform = `translate(${((v.x + 1) / 2) * this.el.clientWidth + dx}px,${((1 - v.y) / 2) * this.el.clientHeight + dy}px)`;
  }
  private drawLabels(s: Sample) {
    const f = this.feed, F = this.flags, dist = this.cam.position.distanceTo(this.ctl.target);
    this.lod = !F.detail || this.view === "overhead" || this.view === "wrist" || dist > 0.62 ? 0 : dist > 0.34 ? 1 : 2;
    for (const e of Object.values(this.labels)) e.dataset.on = "";
    const text = (e: HTMLElement, t: string) => { if (e.textContent !== t) e.textContent = t; };
    if (F.badges && this.view !== "wrist") {
      const held = f.field(s.b, "held"), sorted = f.field(s.b, "sorted"), per = f.perception;
      const put: THREE.Vector3[] = [];
      for (let i = 0; i < 3; i++) {
        const c = per?.cubes[i], st = held[i] ? "held" : sorted[i] ? "sorted" : c && !c.visible ? "unseen" : "";
        if (!st) continue;
        const e = this.label(`c${i}`, "tl tl-cube"), p = this.bodies[CUBE0 + i].position.clone();
        p.z += 0.026;
        e.dataset.state = st;
        text(e, st);
        const v = p.clone().project(this.cam), W = this.el.clientWidth / 2, H = this.el.clientHeight / 2;
        let dy = -8;                                        // stack labels that would cover each other
        while (put.some((q) => Math.abs((q.x - v.x) * W) < 56 && Math.abs(q.z - (dy - v.y * H)) < 19)) dy -= 19;
        put.push(new THREE.Vector3(v.x, 0, dy - v.y * H));
        this.place(e, p, 0, dy);
      }
    }
    if (this.lod > 0) {
      const q = f.field(s.b, "q"), c = f.field(s.b, "ctrl"), lo = f.field(s.b, "load"), a = f.field(s.b, "current"), t = f.field(s.b, "temperature");
      const { k, u: U, d } = ang(), deg = (x: number) => (x * k).toFixed(1 + d);
      this.m.joints.forEach((j, i) => {
        const e = this.label(`j${i}`, "tl tl-joint"), b = this.bodies[j.body], bar = `<i style="--v:${Math.min(1, Math.abs(lo[i])).toFixed(2)}"></i>`;
        const html = this.lod === 1 ? `<b>${JOINTS[i]}</b><span>${deg(q[i])}${U}</span>${bar}`
          : `<b>${JOINTS[i]}</b><span>${deg(q[i])}${U}<em>pos</em></span><span>${deg(c[i])}${U}<em>cmd</em></span><span>${(lo[i] * 100).toFixed(0)} %<em>load</em></span>`
            + `<span>${a[i].toFixed(2)} A<em>current</em></span><span>${t[i].toFixed(0)} °C<em>temp</em></span>${bar}`;
        if (e.dataset.h !== html) { e.dataset.h = html; e.innerHTML = html; }
        this.place(e, V(j.pos).applyQuaternion(b.quaternion).add(b.position), 14, -10);
      });
    }
    if (this.lod === 2) {
      const g = V(f.field(s.b, "grasp"));
      const e = this.label("gap", "tl tl-gap");
      text(e, `jaw ${jawGap(f.field(s.b, "q")[5]).toFixed(1)} mm · height ${(g.z * 1000).toFixed(0)} mm`);
      this.place(e, g, -40, 26);
      if (F.forces || F.contacts) {
        const nc = f.misc(s.b, "ncon"), o = f.layout!.fields.con[0];
        for (let i = 0; i < nc; i++) {
          const k = o + 7 * i, n = Math.hypot(s.b[k + 3], s.b[k + 4], s.b[k + 5]);
          if (!s.b[k + 6] || n < 0.1) continue;
          const l = this.label(`n${i}`, "tl tl-force");
          text(l, `${n.toFixed(1)} N`);
          this.place(l, V(s.b, k), 6, 2);
        }
      }
    }
    for (const e of Object.values(this.labels)) if (!e.dataset.on) e.style.opacity = "0";
  }
}

function worst(a: ArrayLike<number>[], b: ArrayLike<number>[]) {
  let k = 0, m = -1;
  a.forEach((p, i) => { const d = Math.hypot(p[0] - b[i][0], p[1] - b[i][1], p[2] - b[i][2]); if (d > m) { m = d; k = i; } });
  return b[k];
}
const COLD = new THREE.Color(0x2b4a66), WARM = new THREE.Color(0xf5b942), HOT = new THREE.Color(0xff4d5e);
export const heatColor = (u: number) => (u < 0.5 ? COLD.clone().lerp(WARM, u * 2) : WARM.clone().lerp(HOT, u * 2 - 1));
