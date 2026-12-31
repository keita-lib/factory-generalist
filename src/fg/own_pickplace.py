"""元の手で、台の上の箱を取り上げて置く。学習なしの決まった手順（腕）＋ run14 の立ち姿勢（脚・腰）。

手順：手を開いて構える → 閉じる → 6 cm 持ち上げる → 保つ → 下ろす → 開く → 6 cm 開いた位置で終わる。
腕の角度は、箱が決まった位置にあるとして前もって解く。箱の位置をわざとずらして、どこまで耐えるかを測る。

使い方：python src/fg/own_pickplace.py checkpoints/loco_run14_model_24493.pt [--err 0.02] [--video out.mp4]
"""

import argparse
import itertools
import sys
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fg import own_carry  # noqa: E402

own_carry.install()

import fg.carry_steps  # noqa: E402,F401
from fg import grip_test  # noqa: E402
from fg import luna_constants as L  # noqa: E402
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402

TASK = "FG-Carry-Steps-Luna-V12"
TABLE_TOP = 0.938  # 前回の製品テーブルの天板の高さ [m]
LIFT = 0.09  # 腕がたわむので、実際に箱が上がるのは約 5 cm
STAND_X, STAND_Y = -0.045, -0.008  # run14 が指令 0 で立った時の胴体の位置のずれ（実測）。箱と台を同じだけずらす
OPEN = 0.06  # 開いた構えで、片手を壁から離す距離 [m]
# 手順の区切り（終わりの時刻 [s]、目標の姿勢の名前）
STEPS = ((1.0, "open_low"), (2.0, "close_low"), (3.5, "high"), (6.0, "high"), (7.5, "close_low"), (8.5, "open_low"),
         (10.0, "open_low"))


def arm_poses(torso: tuple | None = None) -> dict:
  """torso：実際の上体の（位置, 回転行列）。与えると、目標をその上体から見た位置に直して解く。"""
  m = grip_test.build(1.0)
  q0 = grip_test.stand_qpos(m)
  box_z = TABLE_TOP + L.BIN_OUTER[2] / 2
  z = box_z + L.BIN_OUTER[2] / 2 - L.BIN_FLANGE_T + own_carry.Z_OFF
  rot, shift = np.eye(3), lambda p: p
  if torso is not None:
    d0 = mujoco.MjData(m)
    d0.qpos[:] = q0
    mujoco.mj_kinematics(m, d0)
    tid = m.body("waist_pitch_link").id
    p_m, p_r = d0.xpos[tid].copy(), np.asarray(torso[0])
    rot = d0.xmat[tid].reshape(3, 3) @ np.asarray(torso[1]).T
    shift = lambda p: p_m + rot @ (np.asarray(p) - p_r)
  out = {}
  for name, y, dz in (("open_low", grip_test.HALF_WALL + OPEN, 0.0), ("close_low", grip_test.HALF_WALL - own_carry.SQUEEZE, 0.0),
                      ("high", grip_test.HALF_WALL - own_carry.SQUEEZE, LIFT)):
    cx, cy = (grip_test.BOX_X + STAND_X, STAND_Y) if torso is not None else (grip_test.BOX_X, 0.0)
    pos = {s: shift([cx + own_carry.X_OFF, cy + sg * y, z + dz]) for s, sg in (("left", 1), ("right", -1))}
    q, err = grip_test.solve_arms(m, pos, q0, rot)
    assert err < 0.01, f"{name}: 腕が目標に届かない（{err * 1000:.0f} mm）"
    out[name] = {f"{s}_{k}_joint": float(q[m.jnt_qposadr[m.joint(f"{s}_{k}_joint").id]])
                 for s in ("left", "right") for k in grip_test.ARM_KEYS}
  return out


def table_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="table")
  b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.17, 0.30, 0.02], contype=1, conaffinity=1,
             condim=3, friction=[0.6, 0.005, 0.0001], rgba=[0.55, 0.55, 0.6, 1])
  # 脚（見た目だけ。当たり判定なし）
  h = (TABLE_TOP - 0.04) / 2
  b.add_geom(name="table_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, h, 0], pos=[0, 0, -0.02 - h],
             contype=0, conaffinity=0, rgba=[0.4, 0.4, 0.45, 1])
  return spec


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("checkpoint")
  ap.add_argument("--num-envs", type=int, default=128)
  ap.add_argument("--err", type=float, default=0.02, help="箱の前後・左右の位置のずれの最大 [m]")
  ap.add_argument("--yaw-err", type=float, default=5.0, help="箱の向きのずれの最大 [度]")
  ap.add_argument("--video", type=str, default=None)
  ap.add_argument("--debug", action="store_true")
  ap.add_argument("--z-off", type=float, default=own_carry.Z_OFF, help="フランジの下面から見た手のひら中央の高さ [m]")
  ap.add_argument("--squeeze", type=float, default=own_carry.SQUEEZE)
  ap.add_argument("--x-off", type=float, default=own_carry.X_OFF)
  ap.add_argument("--lift", type=float, default=LIFT)
  ap.add_argument("--sweep", action="store_true", help="握り方（高さ・押し込み・前後・持ち上げ量）を台ごとに変えて、総当たりする")
  args = ap.parse_args()

  device = "cuda:0"
  combos = [(args.z_off, args.squeeze, args.x_off, args.lift)]
  if args.sweep:
    combos = list(itertools.product((-0.05, -0.035, -0.02), (0.015, 0.03, 0.045), (-0.05, -0.02, 0.01, 0.04), (0.09,)))
    args.num_envs = len(combos)
  torch.manual_seed(1)
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.scene.env_spacing = 0.0  # 台（固定の物体）を全部の世界で同じ位置に置くため
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.entities["table"] = EntityCfg(spec_fn=table_spec, init_state=EntityCfg.InitialStateCfg(
    pos=(0.245 + 0.17 + STAND_X, STAND_Y, TABLE_TOP - 0.02)))
  for name in ("randomize_terrain", "reset_bin", "hold_bin", "carry_mode", "push_robot"):
    cfg.events.pop(name, None)
  cfg.terminations.pop("bin_dropped", None)
  for name in ("bin_drop", "bin_tilt", "bin_offset"):
    cfg.rewards.pop(name, None)
  cfg.events["reset_base"].params["pose_range"] = {}
  cfg.events["reset_base"].params["velocity_range"] = {}
  cfg.episode_length_s = 60.0
  tw = cfg.commands["twist"]
  tw.resampling_time_range = (1e9, 1e9)
  tw.heading_command = False
  tw.ranges.heading = None
  tw.rel_standing_envs = 1.0
  tw.rel_heading_envs = 0.0
  cfg.viewer.width, cfg.viewer.height = 960, 540
  cfg.viewer.azimuth, cfg.viewer.distance, cfg.viewer.elevation = 140.0, 1.8, -20.0

  agent = load_rl_cfg(TASK)
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array" if args.video else None)
  wenv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = load_runner_cls(TASK)(wenv, asdict(agent), device=device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  robot, box = env.scene["robot"], env.scene["bin"]
  term = env.action_manager.get_term("joint_pos")
  names = term.arm_names
  n = args.num_envs

  def solve_all(torso=None):
    """握り方の組ごとに腕の角度を解き、台ごとの目標（台数 × 腕の関節数）にする。"""
    global LIFT
    rows = []
    for z_off, squeeze, x_off, lift in combos:
      own_carry.Z_OFF, own_carry.SQUEEZE, own_carry.X_OFF, LIFT = z_off, squeeze, x_off, lift
      try:
        rows.append(arm_poses(torso))
      except AssertionError:
        rows.append(None)  # 腕が届かない組
    ok = next(r for r in rows if r is not None)
    out = {k: torch.tensor([[(r or ok)[k][nm] for nm in names] for r in rows], dtype=torch.float32, device=device) for k in ok}
    return {k: (v if len(v) == n else v.expand(n, -1)) for k, v in out.items()}, [r is not None for r in rows]

  Q, _ = solve_all()
  wenv.reset()
  ids, _ = robot.find_joints(names, preserve_order=True)
  q = Q["open_low"].expand(n, -1)
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
  off = (torch.rand(n, 2, device=device) * 2 - 1) * args.err
  yaw = (torch.rand(n, device=device) * 2 - 1) * np.radians(args.yaw_err)
  origin = env.scene.env_origins
  bp = origin + torch.tensor([grip_test.BOX_X + STAND_X, STAND_Y, TABLE_TOP + L.BIN_OUTER[2] / 2 + 0.001], device=device)
  bp[:, :2] += off
  bq = torch.zeros(n, 4, device=device)
  bq[:, 0], bq[:, 3] = torch.cos(yaw / 2), torch.sin(yaw / 2)
  box.write_root_link_pose_to_sim(torch.cat([bp, bq], dim=-1))
  box.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device))
  term.arm_target = Q["open_low"].expand(n, -1).clone()
  term.arm_target_mask = torch.ones(n, dtype=torch.bool, device=device)
  obs = wenv.get_observations()

  # 手を開いて 1.5 秒立たせ、上体の姿勢を測ってから腕の角度を解き直す
  tid = robot.find_bodies(("waist_pitch_link",))[0][0]
  ps, qs = [], []
  settle = int(round(1.5 / env.step_dt))
  for i in range(settle):
    with torch.no_grad():
      obs, _, _, _ = wenv.step(policy(obs))
    if i >= settle // 2:
      ps.append((robot.data.body_link_pos_w[0, tid] - origin[0]).cpu().numpy())
      qs.append(robot.data.body_link_quat_w[0, tid].cpu().numpy())
  quat = np.mean(qs, axis=0)
  quat /= np.linalg.norm(quat)
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, quat.astype(np.float64))
  old_open = Q["open_low"]
  Q, reach = solve_all((np.mean(ps, axis=0), R.reshape(3, 3)))
  fell = torch.zeros(n, dtype=torch.bool, device=device)
  z_up = torch.zeros(n, device=device)
  tilt_hold = torch.zeros(n, device=device)
  frames, prev_t, prev_q = [], 0.0, old_open
  t = 0.0
  for end, name in STEPS:
    k = int(round((end - prev_t) / env.step_dt))
    for i in range(k):
      s = min(1.0, (i + 1) / k)
      term.arm_target[:] = prev_q + (Q[name] - prev_q) * (s * s * (3 - 2 * s))
      with torch.no_grad():
        obs, _, dones, _ = wenv.step(policy(obs))
      fell |= dones.bool()
      t += env.step_dt
      if 5.9 < t <= 6.0:  # 持ち上げて保った終わり
        z_up = box.data.root_link_pos_w[:, 2] - TABLE_TOP - L.BIN_OUTER[2] / 2
        tilt_hold = own_carry.bin_tilt_deg(env)
      if args.video:
        frames.append(env.render())
    if args.debug:
      lw, rw, wp = (robot.data.body_link_pos_w[:, i] - origin for i in robot.find_bodies(
        ("left_wrist_yaw_link", "right_wrist_yaw_link", "waist_pitch_link"), preserve_order=True)[0])
      b = box.data.root_link_pos_w - origin
      f = lambda v: "[" + ", ".join(f"{float(x):+.3f}" for x in v[0]) + "]"
      jn = robot.data.joint_pos[0, ids] - term.arm_target[0]
      print(f"DBG t={end} {name}: 左手首 {f(lw)} 右手首 {f(rw)} 箱 {f(b)} 上体 {f(wp)} 傾き {own_carry.bin_tilt_deg(env)[0]:.1f}")
      print("DBG   関節の目標との差[度]", {nm.replace('_joint', ''): round(float(np.degrees(v)), 1) for nm, v in zip(names, jn.cpu())})
    prev_t, prev_q = end, Q[name]

  rel = box.data.root_link_pos_w - origin
  z_end = rel[:, 2] - TABLE_TOP - L.BIN_OUTER[2] / 2
  tilt_end = own_carry.bin_tilt_deg(env)
  move = torch.linalg.norm(rel[:, :2] - (bp - origin)[:, :2], dim=-1)
  root = robot.data.root_link_pos_w - origin
  picked = (z_up > 0.04) & (tilt_hold < 20) & ~fell
  placed = picked & (z_end.abs() < 0.01) & (tilt_end < 5) & ~fell
  if args.sweep:
    order = sorted(range(n), key=lambda i: (not reach[i], not bool(placed[i]), -float(z_up[i] - 0.001 * tilt_hold[i])))
    for i in order[:8]:
      print(f"SWEEP z {combos[i][0]} sq {combos[i][1]} x {combos[i][2]} 上昇 {z_up[i] * 100:.1f} cm 傾き {tilt_hold[i]:.0f} 度 "
            f"置けた {bool(placed[i])} 届く {reach[i]}")
  print(f"箱の位置のずれ ±{args.err * 100:.0f} cm、向き ±{args.yaw_err:.0f} 度、{n} 台")
  print(f"  取り上げ成功（6 秒の時点で 4 cm 以上上、傾き 20 度未満）: {picked.float().mean() * 100:.1f} %")
  print(f"  取り上げて、置くまで成功: {placed.float().mean() * 100:.1f} %（転倒 {int(fell.sum())} 台）")
  print(f"  持ち上げた高さ 平均 {z_up.mean() * 100:.1f} cm、保った時の傾き 平均 {tilt_hold.mean():.1f} 度、"
        f"置いた位置の移動 平均 {move[placed].mean() * 100 if placed.any() else float('nan'):.1f} cm")
  print(f"  胴体の位置の平均 x {root[:, 0].mean():+.3f} y {root[:, 1].mean():+.3f} z {root[:, 2].mean():.3f} m")
  if args.video:
    import imageio.v3 as iio

    iio.imwrite(args.video, np.stack(frames), fps=int(round(1.0 / env.step_dt)), codec="libx264")
    print(f"動画: {args.video}")
  env.close()


if __name__ == "__main__":
  main()
