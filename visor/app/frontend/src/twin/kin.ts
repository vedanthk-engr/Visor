/** Forward kinematics of the arm from the exported MuJoCo body tree (ghost arms). */
import * as THREE from "three";
import type { Manifest } from "../core/types";

const v3 = (p: number[]) => new THREE.Vector3(p[0], p[1], p[2]);

export class ArmKin {
  local: THREE.Matrix4[];
  joint: ({ i: number; axis: THREE.Vector3; pos: THREE.Vector3 } | null)[];
  /** Body ids of the robot, parents first. */
  arm: number[];
  constructor(public m: Manifest) {
    this.local = m.body_pos.map((p, i) => {
      const q = m.body_quat[i];
      return new THREE.Matrix4().compose(v3(p), new THREE.Quaternion(q[1], q[2], q[3], q[0]), new THREE.Vector3(1, 1, 1));
    });
    this.joint = m.bodies.map(() => null);
    m.joints.forEach((j, i) => { this.joint[j.body] = { i, axis: v3(j.axis), pos: v3(j.pos) }; });
    this.arm = m.bodies.map((_, i) => i).filter((i) => i >= 1 && i <= 10);
  }
  /** World matrices of the arm bodies for joint angles `q` and base pose (x, y, yaw). */
  fk(q: ArrayLike<number>, base: ArrayLike<number>, out: THREE.Matrix4[]): THREE.Matrix4[] {
    const R = new THREE.Matrix4(), T = new THREE.Matrix4();
    for (const b of this.arm) {
      const M = (out[b] ??= new THREE.Matrix4());
      if (b === 1) { M.makeRotationZ(base[2]); M.setPosition(base[0], base[1], 0); continue; }
      M.multiplyMatrices(out[this.m.parent[b]], this.local[b]);
      const j = this.joint[b];
      if (!j) continue;
      M.multiply(T.makeTranslation(j.pos.x, j.pos.y, j.pos.z)).multiply(R.makeRotationAxis(j.axis, q[j.i]))
        .multiply(T.makeTranslation(-j.pos.x, -j.pos.y, -j.pos.z));
    }
    return out;
  }
}
