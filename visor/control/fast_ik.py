"""Compiled kinematics for the 5-DoF arm: forward kinematics, damped-least-squares IK and the grasp-yaw search.

Same algorithm, tolerances and iteration order as the v2 Python/MuJoCo solver (``IKSolver.solve``); the kinematic chain
is read from the MuJoCo model, so no geometry is duplicated here. ``tests/test_v3_fast.py`` compares both.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from numba import njit


def chain_of(model, site: int, dof_joints) -> dict:
    """Fixed transforms and joint axes from the world to ``site`` (hinge joints ``dof_joints``, in chain order)."""
    bodies = []
    b = int(model.site_bodyid[site])
    while b > 0:
        bodies.append(b)
        b = int(model.body_parentid[b])
    bodies.reverse()
    Rf, pf, axis, anchor = [], [], [], []     # per joint: transform from the previous joint frame, then the rotation
    R, p = np.eye(3), np.zeros(3)
    jids = list(dof_joints)
    for b in bodies:
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, model.body_quat[b])
        p = p + R @ model.body_pos[b]
        R = R @ M.reshape(3, 3)
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            if j in jids:
                Rf.append(R), pf.append(p), axis.append(model.jnt_axis[j].copy()), anchor.append(model.jnt_pos[j].copy())
                R, p = np.eye(3), np.zeros(3)
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, model.site_quat[site])
    return dict(Rf=np.array(Rf), pf=np.array(pf), axis=np.array(axis), anchor=np.array(anchor), Re=R @ M.reshape(3, 3),
                pe=p + R @ model.site_pos[site])


@njit(cache=True, nogil=True)
def _rot(a, q, out):
    c, s = math.cos(q), math.sin(q)
    t = 1.0 - c
    x, y, z = a[0], a[1], a[2]
    out[0, 0], out[0, 1], out[0, 2] = t * x * x + c, t * x * y - s * z, t * x * z + s * y
    out[1, 0], out[1, 1], out[1, 2] = t * x * y + s * z, t * y * y + c, t * y * z - s * x
    out[2, 0], out[2, 1], out[2, 2] = t * x * z - s * y, t * y * z + s * x, t * z * z + c


@njit(cache=True, nogil=True)
def _mm(A, B, C):
    for i in range(3):
        for j in range(3):
            C[i, j] = A[i, 0] * B[0, j] + A[i, 1] * B[1, j] + A[i, 2] * B[2, j]


@njit(cache=True, nogil=True)
def fk_jac(Rf, pf, axis, anchor, Re, pe, q, p, R, J):
    """Site pose (p, R) and geometric Jacobian J (6, n) at joints q."""
    n = len(q)
    Rw, A, B, Q = np.eye(3), np.empty((3, 3)), np.empty((3, 3)), np.empty((3, 3))
    o = np.zeros(3)
    ax_w, an_w = np.empty((n, 3)), np.empty((n, 3))
    for k in range(n):
        for i in range(3):
            o[i] += Rw[i, 0] * pf[k, 0] + Rw[i, 1] * pf[k, 1] + Rw[i, 2] * pf[k, 2]
        _mm(Rw, Rf[k], A)
        for i in range(3):
            ax_w[k, i] = A[i, 0] * axis[k, 0] + A[i, 1] * axis[k, 1] + A[i, 2] * axis[k, 2]
            an_w[k, i] = o[i] + A[i, 0] * anchor[k, 0] + A[i, 1] * anchor[k, 1] + A[i, 2] * anchor[k, 2]
        _rot(axis[k], q[k], Q)
        _mm(A, Q, B)
        for i in range(3):      # rotation about the anchor point
            o[i] = an_w[k, i] - (B[i, 0] * anchor[k, 0] + B[i, 1] * anchor[k, 1] + B[i, 2] * anchor[k, 2])
            for j in range(3):
                Rw[i, j] = B[i, j]
    for i in range(3):
        p[i] = o[i] + Rw[i, 0] * pe[0] + Rw[i, 1] * pe[1] + Rw[i, 2] * pe[2]
    _mm(Rw, Re, R)
    for k in range(n):
        rx, ry, rz = p[0] - an_w[k, 0], p[1] - an_w[k, 1], p[2] - an_w[k, 2]
        ax, ay, az = ax_w[k, 0], ax_w[k, 1], ax_w[k, 2]
        J[0, k], J[1, k], J[2, k] = ay * rz - az * ry, az * rx - ax * rz, ax * ry - ay * rx
        J[3, k], J[4, k], J[5, k] = ax, ay, az


@njit(cache=True, nogil=True)
def _chol_solve6(A, b):
    """In-place Cholesky solve of a symmetric positive definite 6x6 system."""
    for j in range(6):
        for k in range(j):
            A[j, j] -= A[j, k] * A[j, k]
        A[j, j] = math.sqrt(A[j, j])
        for i in range(j + 1, 6):
            for k in range(j):
                A[i, j] -= A[i, k] * A[j, k]
            A[i, j] /= A[j, j]
    for i in range(6):
        for k in range(i):
            b[i] -= A[i, k] * b[k]
        b[i] /= A[i, i]
    for i in range(5, -1, -1):
        for k in range(i + 1, 6):
            b[i] -= A[k, i] * b[k]
        b[i] /= A[i, i]


@njit(cache=True, nogil=True)
def solve(Rf, pf, axis, anchor, Re, pe, lo, hi, pos, yaw, q0, iters, tol, rot_weight, damping):
    """Returns (q, position error, tilt from straight down)."""
    n = len(q0)
    q = q0.copy()
    p, R, J = np.empty(3), np.empty((3, 3)), np.empty((6, n))
    A, e = np.empty((6, 6)), np.empty(6)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rt = np.array([[cy, 0.0, sy], [sy, 0.0, -cy], [0.0, 1.0, 0.0]])   # columns: jaw axis, up, jaw axis x up
    for _ in range(iters):
        fk_jac(Rf, pf, axis, anchor, Re, pe, q, p, R, J)
        er0 = er1 = er2 = 0.0
        for c in range(3):
            er0 += R[1, c] * Rt[2, c] - R[2, c] * Rt[1, c]
            er1 += R[2, c] * Rt[0, c] - R[0, c] * Rt[2, c]
            er2 += R[0, c] * Rt[1, c] - R[1, c] * Rt[0, c]
        er0, er1, er2 = 0.5 * er0, 0.5 * er1, 0.5 * er2
        e0, e1, e2 = pos[0] - p[0], pos[1] - p[1], pos[2] - p[2]
        if math.sqrt(e0 * e0 + e1 * e1 + e2 * e2) < tol and math.sqrt(er0 * er0 + er1 * er1 + er2 * er2) < 0.03:
            break
        e[0], e[1], e[2], e[3], e[4], e[5] = e0, e1, e2, rot_weight * er0, rot_weight * er1, rot_weight * er2
        for k in range(n):
            J[3, k] *= rot_weight
            J[4, k] *= rot_weight
            J[5, k] *= rot_weight
        for i in range(6):
            for j in range(i + 1):
                s = 0.0
                for k in range(n):
                    s += J[i, k] * J[j, k]
                A[i, j] = s
            A[i, i] += damping * damping
        _chol_solve6(A, e)
        nrm = 0.0
        dq = np.empty(n)
        for k in range(n):
            s = 0.0
            for i in range(6):
                s += J[i, k] * e[i]
            dq[k] = s
            nrm += s * s
        nrm = math.sqrt(nrm)
        sc = 0.5 / nrm if nrm > 0.5 else 1.0
        for k in range(n):
            q[k] = min(max(q[k] + sc * dq[k], lo[k]), hi[k])
    fk_jac(Rf, pf, axis, anchor, Re, pe, q, p, R, J)
    err = math.sqrt((pos[0] - p[0]) ** 2 + (pos[1] - p[1]) ** 2 + (pos[2] - p[2]) ** 2)
    return q, err, math.acos(min(1.0, max(-1.0, R[2, 1])))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


_wrap_nb = njit(cache=True, nogil=True)(_wrap)


@njit(cache=True, nogil=True)
def clear_yaw(px, py, cube_yaw, bins, others, tip_m, tip_f, bin_half, want):
    """Grasp yaw among the 4 symmetric cube yaws with the most fingertip clearance (see ``IKSolver.clear_yaw``)."""
    nat = math.atan2(py, px) + math.pi / 2
    best, best_cost = 0.0, 1e18
    for k in range(4):
        y = _wrap_nb(cube_yaw + k * math.pi / 2)
        ux, uy = math.cos(y), math.sin(y)
        clear = want
        for t in (tip_m, tip_f):
            tx, ty = px + t * ux, py + t * uy
            for j in range(len(bins)):
                m = max(abs(tx - bins[j, 0]), abs(ty - bins[j, 1]))
                d_in = bin_half - m
                dw = abs(d_in) - (0.004 if d_in > 0 else 0.0)
                if max(abs(px - bins[j, 0]), abs(py - bins[j, 1])) < bin_half:
                    dw = (bin_half - 0.004) - m
                clear = min(clear, dw)
            for j in range(len(others)):
                clear = min(clear, math.hypot(tx - others[j, 0], ty - others[j, 1]) - 0.018)
        cost = -10.0 * min(clear, want) + 0.05 * abs(_wrap_nb(nat - y))
        if cost < best_cost:
            best, best_cost = y, cost
    return best


# ---------------------------------------------------------------------- grasp geometry (v3, P2 / P3)
@njit(cache=True, nogil=True)
def _finger_clear(px, py, ux, uy, x0, x1, zh, bins, inside, others, wall_in, wall_out):
    """Smallest distance (m) of a finger footprint (jaw-axis interval [x0, x1], half width zh) to bin walls / cubes."""
    c = 1.0
    for a in range(3):
        x = x0 + 0.5 * a * (x1 - x0)
        for s in (-1.0, 0.0, 1.0):
            tx, ty = px + x * ux - s * zh * uy, py + x * uy + s * zh * ux
            for j in range(len(bins)):
                m = max(abs(tx - bins[j, 0]), abs(ty - bins[j, 1]))
                c = min(c, wall_in - m if inside == j else m - wall_out)
            for j in range(len(others)):
                c = min(c, math.hypot(tx - others[j, 0], ty - others[j, 1]) - 0.0150)
    return c


@njit(cache=True, nogil=True)
def grasp_options(px, py, cube_yaw, bin_yaw, bins, others, jaws, jaw_in, jaw_out, fixed_in, fixed_out, zh, half, want):
    """All (yaw, jaw opening, shift along the jaw axis) grasps of a cube with their cost; rows
    (cost, yaw, jaw, shift, clearance). Low cost: clear of walls and other cubes, cube centred between the fingers, wide
    opening, wrist close to neutral. Rows 4-7 of the yaw loop grip across the corners (the closing jaw turns the cube
    square); they cost 0.1 extra and win only when a wall or cube blocks every face grasp. ``bin_yaw`` rotates everything into the bins' axis-aligned frame."""
    c, s = math.cos(-bin_yaw), math.sin(-bin_yaw)
    X, Y = c * px - s * py, s * px + c * py
    B = np.empty_like(bins)
    for j in range(len(bins)):
        B[j, 0], B[j, 1] = c * bins[j, 0] - s * bins[j, 1], s * bins[j, 0] + c * bins[j, 1]
    O = np.empty_like(others)
    for j in range(len(others)):
        O[j, 0], O[j, 1] = c * others[j, 0] - s * others[j, 1], s * others[j, 0] + c * others[j, 1]
    inside = -1
    for j in range(len(B)):
        if max(abs(X - B[j, 0]), abs(Y - B[j, 1])) < 0.040:
            inside = j
    nat = math.atan2(py, px) + math.pi / 2
    shifts = (-0.004, -0.002, 0.0, 0.002, 0.004)
    out = np.empty((8 * len(jaws) * len(shifts), 5))
    n = 0
    for k in range(8):
        y = _wrap_nb(cube_yaw + k * math.pi / 2 + (math.pi / 4 if k >= 4 else 0.0))
        hw, extra = (half * 1.4142, 0.1) if k >= 4 else (half, 0.0)
        ux, uy = math.cos(y - bin_yaw), math.sin(y - bin_yaw)
        for a in range(len(jaws)):
            for sh in shifts:
                gx, gy = X + sh * ux, Y + sh * uy
                cl = min(_finger_clear(gx, gy, ux, uy, -fixed_out, -fixed_in, zh, B, inside, O, 0.040, 0.044),
                         _finger_clear(gx, gy, ux, uy, jaw_in[a], jaw_out[a], zh, B, inside, O, 0.040, 0.044))
                gap = min(jaw_in[a] + sh, fixed_in - sh) - hw          # free space between each finger and the cube
                cost = 10.0 * max(0.0, want - cl) + 10.0 * max(0.0, 0.0045 - gap) + 0.004 * a + 2.0 * abs(sh) \
                    + 0.05 * abs(_wrap_nb(nat - y)) + extra
                out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4] = cost, y, jaws[a], sh, cl
                n += 1
    return out
