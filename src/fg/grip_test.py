"""元の手だけで回収ケースを持てるかを、学習なしで調べる（胴体は固定）。

台の上の箱を両手で横から挟む → 5 cm 持ち上げる → 台を下げる → 10 秒揺する。
揺れは、重力の向きと大きさを時間で変えて与える（胴体の加速度と同じ効果）。
手の高さ（z_off）と押し込み量（squeeze）の組み合わせを総当たりする。

使い方：python src/fg/grip_test.py [--image out/grip.png]
"""

import argparse
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fg import luna_constants as L  # noqa: E402
from fg.free_bin import ARM_KP_SCALE  # noqa: E402
from fg.own_hand import add_own_hands  # noqa: E402

ARM_KEYS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw")
DT = 0.002
FRICTION = 0.8  # 前回と同じ仮の値
NUM_CANS = 3


def build(kp_scale: float) -> mujoco.MjModel:
  spec = L.get_spec()
  spec.delete(spec.joint("floating_base_joint"))
  spec.body("base_link").pos = [0, 0, L.KNEES_BENT_KEYFRAME.pos[2]]
  for body in spec.bodies:  # ロボットの元の当たり判定は切る（手の部位だけを使う）
    for g in body.geoms:
      g.contype, g.conaffinity = 0, 0
  add_own_hands(spec, conaffinity=2, friction=FRICTION)

  box = spec.worldbody.add_body(name="bin")
  box.add_freejoint(name="bin_joint")
  L.add_bin_geoms(box, NUM_CANS, contype=2, conaffinity=1, condim=4, friction=(FRICTION, 0.005, 0.0001))
  table = spec.worldbody.add_body(name="table", mocap=True)
  table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.07, 0.07, 0.01], contype=0, conaffinity=2,
                 rgba=[0.5, 0.5, 0.5, 1])
  spec.worldbody.add_light(pos=[1, -1, 3], dir=[-0.3, 0.3, -1])

  kps = {"shoulder": (L.ARMATURE_MID, 70.0), "elbow": (L.ARMATURE_ELBOW, 30.0), "wrist": (L.ARMATURE_SMALL, 15.8),
         "head": (L.ARMATURE_SMALL, 15.8), "hip": (L.ARMATURE_HIP_KNEE, 200.0), "knee": (L.ARMATURE_HIP_KNEE, 200.0),
         "ankle": (L.ARMATURE_MID * 2, 70.0), "waist": (L.ARMATURE_MID * 2, 70.0)}
  for j in spec.joints:
    if j.name == "bin_joint":
      continue
    key = next(k for k in kps if k in j.name)
    armature, effort = kps[key]
    kp, kd = L._gains(armature)
    scale = kp_scale if key in ("shoulder", "elbow", "wrist") else 1.0
    j.armature = armature
    a = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=kp * scale, kv=kd * scale**0.5)
    a.forcerange, a.forcelimited = [-effort, effort], True

  spec.option.timestep = DT
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10
  return spec.compile()


def stand_qpos(m: mujoco.MjModel) -> np.ndarray:
  import re

  q = m.qpos0.copy()
  for j in range(m.njnt):
    for pat, v in {**L.KNEES_BENT_KEYFRAME.joint_pos, **L.CARRY_ARM_POSE}.items():
      if re.fullmatch(pat, m.joint(j).name):
        q[m.jnt_qposadr[j]] = v
  return q


PALM = (0.0, 0.018, -0.090)  # 手のひらの面の中央（手首リンクの座標。y の向きは左が −、右が +）


def solve_arms(m: mujoco.MjModel, pos: dict, q_seed: np.ndarray, rot: np.ndarray | None = None):
  """手のひらの中央を目標（世界座標）に置き、手のひらが内・指が前を向く腕の角度を解く。"""
  R_t = np.eye(3) if rot is None else rot  # 手の向きの目標を回す（胴体が傾いている時の補正）
  d = mujoco.MjData(m)
  out = q_seed.copy()
  worst = 0.0
  for side, sgn in (("left", 1.0), ("right", -1.0)):
    jids = [m.joint(f"{side}_{k}_joint").id for k in ARM_KEYS]
    qadr = [m.jnt_qposadr[j] for j in jids]
    lo, hi = m.jnt_range[jids].T
    b = m.body(f"{side}_wrist_yaw_link").id

    def fk(q):
      d.qpos[:] = q_seed
      d.qpos[qadr] = q
      mujoco.mj_kinematics(m, d)
      R = d.xmat[b].reshape(3, 3)
      local = np.array([PALM[0], -sgn * PALM[1], PALM[2]])
      return d.xpos[b] + R @ local, R @ [0.0, -sgn, 0.0], -R[:, 2], R[:, 0]

    def res(q):
      p, n, f, up = fk(q)  # 掌の位置・掌の向き（内）・指の向き（前）・親指の側（上）
      return np.concatenate([(p - pos[side]) * 20, n - R_t @ [0, -sgn, 0], (f - R_t @ [1, 0, 0]) * 0.3, (up - R_t @ [0, 0, 1]) * 0.3])

    best = None
    for wy, elbow in itertools.product((-1.4, 0.0, 1.4), (-1.3, -0.6)):
      s0 = np.clip([-0.4, 0.0, 0.0, elbow, wy], lo, hi)
      r = least_squares(res, s0, bounds=(lo, hi), max_nfev=80)
      if best is None or r.cost < best.cost:
        best = r
    out[qadr] = best.x
    worst = max(worst, float(np.linalg.norm(fk(best.x)[0] - pos[side])))
  return out, worst


BOX_X, BOX_Z = 0.36, 1.02  # 箱の中心（胴の軸から前、床から）
HALF_WALL = L.BIN_INNER[1] / 2 + L.BIN_WALL  # 壁の外側までの半幅


def trial(m: mujoco.MjModel, z_off: float, squeeze: float, x_off: float = -0.02, render: str | None = None) -> dict:
  q0 = stand_qpos(m)
  flange_bottom = BOX_Z + L.BIN_OUTER[2] / 2 - L.BIN_FLANGE_T

  def poses(y: float, lift: float):
    return {s: np.array([BOX_X + x_off, sg * y, flange_bottom + z_off + lift]) for s, sg in (("left", 1), ("right", -1))}

  y_touch = HALF_WALL
  q_open, e1 = solve_arms(m, poses(y_touch + 0.07, 0.0), q0)
  q_close, e2 = solve_arms(m, poses(y_touch - squeeze, 0.0), q_open)
  q_lift, e3 = solve_arms(m, poses(y_touch - squeeze, 0.05), q_close)

  d = mujoco.MjData(m)
  d.qpos[:] = q_open
  adr = m.jnt_qposadr[m.joint("bin_joint").id]
  d.qpos[adr : adr + 7] = [BOX_X, 0, BOX_Z, 1, 0, 0, 0]
  tz = BOX_Z - L.BIN_OUTER[2] / 2 - 0.01
  d.mocap_pos[0] = [BOX_X, 0, tz]
  act_q = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
  bid = m.body("bin").id

  def blend(a, b, s):
    s = np.clip(s, 0, 1)
    return (a + (b - a) * s * s * (3 - 2 * s))[act_q]

  hold_ref, max_slip, held_t, max_tilt = None, 0.0, 0.0, 0.0
  m.opt.gravity[:] = [0, 0, -9.81]
  t = 0.0
  while t < 13.0:
    if t < 0.5:
      d.ctrl[:] = q_open[act_q]
    elif t < 1.7:
      d.ctrl[:] = blend(q_open, q_close, (t - 0.5) / 1.0)
    else:
      d.ctrl[:] = blend(q_close, q_lift, (t - 1.7) / 0.8)
    if t > 2.7:
      d.mocap_pos[0, 2] = max(tz - 0.4, tz - (t - 2.7) * 1.0)
    if t > 3.0:
      s = t - 3.0
      g = np.array([1.5 * np.sin(4 * np.pi * s), 1.5 * np.sin(2 * np.pi * s), -9.81 + 3.0 * np.sin(4 * np.pi * s)])
      if (s % 1.0) < 0.05:  # 着地の衝撃の代わり
        g[2] -= 5.0
      m.opt.gravity[:] = g
    mujoco.mj_step(m, d)
    t += DT
    if t > 3.0:
      p = d.xpos[bid].copy()
      if hold_ref is None:
        hold_ref = p
      slip = float(np.linalg.norm(p - hold_ref))
      max_slip = max(max_slip, slip)
      tilt = float(np.degrees(np.arccos(np.clip(d.xmat[bid][8], -1, 1))))
      max_tilt = max(max_tilt, tilt)
      if slip > 0.04 or p[2] < BOX_Z - 0.03:
        break
      held_t = t - 3.0
  lifted = hold_ref is not None and hold_ref[2] > BOX_Z + 0.02
  torque = float(np.max(np.abs(d.actuator_force)[[i for i in range(m.nu) if "elbow" in m.actuator(i).name
                                                 or "shoulder" in m.actuator(i).name]]))
  if render:
    import matplotlib.pyplot as plt

    r = mujoco.Renderer(m, 480, 640)
    m.opt.gravity[:] = [0, 0, -9.81]
    imgs = []
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    for az, el in ((180, -15), (90, -10), (140, -35)):
      cam = mujoco.MjvCamera()
      cam.lookat[:] = d.xpos[bid]
      cam.distance, cam.azimuth, cam.elevation = 0.9, az, el
      r.update_scene(d, cam, opt)
      imgs.append(r.render())
    plt.imsave(render, np.hstack(imgs))
    r.close()
  return {"z_off": z_off, "squeeze": squeeze, "x_off": x_off, "tilt_deg": round(max_tilt, 1), "lifted": lifted, "held_s": round(held_t, 2),
          "slip_mm": round(max_slip * 1000, 1), "ik_err_mm": round(max(e1, e2, e3) * 1000, 1), "torque": round(torque, 1)}


def key(r: dict):
  """長く持てた順、次に箱の傾きが小さい順。"""
  return (not r["lifted"], -r["held_s"], r["tilt_deg"], r["slip_mm"])


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--image", type=str, default=None)
  args = ap.parse_args()
  for kp_scale in (1.0, ARM_KP_SCALE):
    m = build(kp_scale)
    res = [trial(m, z, s, x) for z, s, x in itertools.product(
      (-0.04, -0.025, -0.01, 0.005, 0.02, 0.03), (0.005, 0.015), (-0.03, -0.01, 0.01, 0.03))]
    ok = [r for r in res if r["lifted"] and r["held_s"] >= 9.9]
    print(f"腕の硬さ x{kp_scale}: 10 秒持ち続けた組み合わせ {len(ok)}/{len(res)}")
    for r in sorted(res, key=key)[:6]:
      print("  ", r)
  if args.image:
    best = sorted(res, key=key)[0]
    trial(m, best["z_off"], best["squeeze"], best["x_off"], render=args.image)
    print("画像:", args.image)


if __name__ == "__main__":
  main()
