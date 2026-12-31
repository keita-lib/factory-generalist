"""元の手で 1 往復：腕を下ろして歩く → ステップを上る → 取り上げる → 降りる → 製品テーブルに置く。

脚・腰は場面ごとの方策：平地は own_flat_v3、段の下りは own_stairs_v2、上りは run30（ほかの移動は run14）、振り返りは own_turn_v1、
取り上げ・置く・完了後は own_stand_v2。腕は決まった手順。
腕の角度は、上体から見た箱（置く時は置き場所）の位置・向きに合わせて 1 次の補正をする（位置はシミュレーターの正解）。

使い方：python src/fg/own_trip.py [--num-envs 64] [--video out.mp4]
"""

import argparse
import math
import sys
from dataclasses import asdict, replace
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
from fg.integrate import load_loco  # noqa: E402
from fg.own_pickplace import TABLE_TOP, table_spec  # noqa: E402
from fg.terrains import STEP_HEIGHT_RANGE, TILE_SIZE, TWO_STEP_PLATFORM, _BORDER  # noqa: E402
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg  # noqa: E402
from mjlab.utils.lab_api.math import matrix_from_quat  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TASK = "FG-Carry-Steps-Luna-V12"
H = 0.20
EDGE = TILE_SIZE / 2 - _BORDER
FLOOR = -2 * H
X_REJ = 0.55  # 排斥テーブル上の箱の位置（台の中心から）
X_PROD = -(EDGE + 5.0)  # 製品テーブル上の箱の位置
BOX_REL = 0.35  # 取り上げ・置くで立つ時の、胴体から箱の中心までの距離
BACK = 0.32  # テーブルから離れて腕を動かす距離
LIFT = 0.09
BOX_HALF_H = L.BIN_OUTER[2] / 2

(WALK_REJ, RAISE, NEAR_REJ, PICK, BACK_REJ, TURN_REJ, WALK_PROD, NEAR_PROD, PLACE, BACK_PROD, DONE, FAIL) = range(12)
NAMES = ["排斥テーブルへ歩く（上り）", "腕を構える", "テーブルに寄る", "取り上げ", "下がる", "振り返る", "製品テーブルへ歩く（下り）",
         "テーブルに寄る", "置く", "下がる", "完了", "失敗"]


class ArmTargets:
  """名前を付けた持ち方の腕の角度と、箱の位置・向きのずれに対する 1 次の補正（上体の座標）。"""

  def __init__(self, names: list[str], device: str):
    m = grip_test.build(1.0)
    q0 = grip_test.stand_qpos(m)
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    torso = d.xpos[m.body("waist_pitch_link").id].copy()
    box_z = TABLE_TOP + BOX_HALF_H
    center = np.array([BOX_REL, 0.0, box_z])
    self.nominal = torch.tensor(center - torso, dtype=torch.float32, device=device)
    z = box_z + BOX_HALF_H - L.BIN_FLANGE_T + own_carry.Z_OFF
    half = grip_test.HALF_WALL

    def solve(y, dz, dp=np.zeros(3), dr=np.zeros(3)):
      ang = float(np.linalg.norm(dr))
      Rv = np.eye(3)
      if ang > 0:
        quat, mat = np.zeros(4), np.zeros(9)
        mujoco.mju_axisAngle2Quat(quat, dr / ang, ang)
        mujoco.mju_quat2Mat(mat, quat)
        Rv = mat.reshape(3, 3)
      c = center + np.array([0.0, 0.0, dz])
      pos = {}
      for s, sg in (("left", 1.0), ("right", -1.0)):
        p = np.array([BOX_REL + own_carry.X_OFF, sg * y, z + dz])
        pos[s] = c + Rv @ (p - c) + dp
      q, _ = grip_test.solve_arms(m, pos, q0, Rv)
      return np.array([q[m.jnt_qposadr[m.joint(n).id]] for n in names])

    self.q, self.J = {}, {}
    for key, y, dz in (("wide", half + 0.13, 0.0), ("open", half + 0.06, 0.0), ("close", half - own_carry.SQUEEZE, 0.0),
                       ("high", half - own_carry.SQUEEZE, LIFT)):
      base = solve(y, dz)
      cols = []
      for k in range(6):
        h = 0.02 if k < 3 else 0.05
        e = np.zeros(3)
        e[k % 3] = h
        cols.append((solve(y, dz, dp=e) - base if k < 3 else solve(y, dz, dr=e) - base) / h)
      self.q[key] = torch.tensor(base, dtype=torch.float32, device=device)
      self.J[key] = torch.tensor(np.stack(cols, axis=1), dtype=torch.float32, device=device)

  def __call__(self, key: str, delta: torch.Tensor) -> torch.Tensor:
    return self.q[key] + delta @ self.J[key].T


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--num-envs", type=int, default=64)
  ap.add_argument("--seconds", type=float, default=110.0)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--video", type=str, default=None)
  ap.add_argument("--debug", action="store_true")
  ap.add_argument("--carry-stages", type=str, default="walk", help="--carry-policy を使う段階（walk, turn, near をコンマ区切り）")
  ap.add_argument("--carry-policy", type=str, default=None, help="箱を持って振り返る・降りる・寄る間に使う方策（.pt）")
  ap.add_argument("--squeeze", type=float, default=own_carry.SQUEEZE, help="箱の壁への押し込み量 [m]")
  ap.add_argument("--slew", type=float, default=0.0, help="箱を持っている間の指令の変化の上限 [/s²]（0 なら制限なし）")
  ap.add_argument("--turn-max", type=float, default=1.5, help="振り返る時の旋回指令の上限 [rad/s]")
  ap.add_argument("--switch", choices=("position", "terrain"), default="terrain",
                  help="方策の切り替え方。terrain：足元の周りの地面の高さ（187 点）で段を見分け、テーブルの近くでは寄る方策。position：台の中心からの距離（比較用）")
  ap.add_argument("--look-ahead", type=float, default=0.8, help="terrain の時、段を探す範囲の前の端 [m]")
  ap.add_argument("--look-back", type=float, default=0.4, help="terrain の時、段を探す範囲の後ろの端 [m]")
  ap.add_argument("--near-table", type=float, default=1.0, help="テーブル手前の目標点まで、この距離より近ければ寄る方策にする [m]")
  ap.add_argument("--turn-policy", type=str, default=str(ROOT / "checkpoints" / "own_turn_v1.pt"), help="振り返りの方策")
  ap.add_argument("--carry-vmax", type=float, default=0.6, help="箱を持って歩く時の前進指令の上限 [m/s]")
  ap.add_argument("--stats", type=str, default=None, help="台ごとの持ち方と結果を .npz に保存")
  ap.add_argument("--still", action="store_true", help="取り上げ・置く間は、足腰を基準の立ち姿勢で固定する")
  ap.add_argument("--walk-vmax", type=float, default=0.6, help="歩行の前進指令の上限 [m/s]（テーブルの前を除く）")
  ap.add_argument("--stand-policy", type=str, default=str(ROOT / "checkpoints" / "own_stand_v2.pt"), help="取り上げ・置く間に使う、立ったまま保つ方策（.pt）")
  ap.add_argument("--flat-policy", type=str, default=str(ROOT / "checkpoints" / "own_flat_v3.pt"), help="段から離れた平地を歩く間に使う方策（.pt）")
  ap.add_argument("--flat-vmax", type=float, default=0.8, help="--flat-policy で歩く時の前進指令の上限 [m/s]")
  ap.add_argument("--near-tol", type=float, default=0.07, help="テーブルの前で合わせる位置の許容差 [m]")
  ap.add_argument("--near-hold", type=float, default=0.3, help="合った状態がこの時間続いたら次へ [s]")
  ap.add_argument("--near-flat", action="store_true", help="テーブルに寄る間も --flat-policy を使う")
  ap.add_argument("--back-flat", action="store_true", help="置いた後に下がる間と完了後も --flat-policy を使う")
  ap.add_argument("--done-flat", action="store_true", help="完了後の立ち止まりに --flat-policy を使う")
  ap.add_argument("--done-mode", type=str, default="stand", choices=["loco", "stand", "mask"], help="完了後の立ち止まり：歩行のまま／--stand-policy／腕の入力を 0")
  ap.add_argument("--blend-raise", action=argparse.BooleanOptionalAction, default=True, help="立ち止まらず、テーブルに寄りながら腕を構える")
  ap.add_argument("--stairs-policy", type=str, default=str(ROOT / "checkpoints" / "own_stairs_v2.pt"), help="段を歩く間に使う方策（.pt）")
  ap.add_argument("--stairs-use", type=str, default="down", help="--stairs-policy を使う向き")
  args = ap.parse_args()
  own_carry.SQUEEZE = args.squeeze
  own_carry.carry_pose.cache_clear()
  device = "cuda:0"
  torch.manual_seed(args.seed)
  n = args.num_envs

  cfg = load_env_cfg(TASK, play=True)
  cfg.seed = args.seed
  cfg.scene.num_envs = n
  lo, hi = STEP_HEIGHT_RANGE
  diff = (H - lo) / (hi - lo)
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(TILE_SIZE, TILE_SIZE), border_width=8.0, num_rows=1, num_cols=1, curriculum=False,
    sub_terrains={"two_step": replace(TWO_STEP_PLATFORM, proportion=1.0)}, difficulty_range=(diff, diff))
  # テーブル（固定）。台の中心は、箱の中心より 6.5 cm 奥
  cfg.scene.entities["table_a"] = EntityCfg(spec_fn=table_spec, init_state=EntityCfg.InitialStateCfg(
    pos=(X_REJ + 0.065, 0.0, 2 * H + TABLE_TOP - 0.02)))
  cfg.scene.entities["table_b"] = EntityCfg(spec_fn=table_spec, init_state=EntityCfg.InitialStateCfg(
    pos=(X_PROD - 0.065, 0.0, TABLE_TOP - 0.02)))  # 固定の物体の位置は世界の座標（床が z=0、台の上面が z=2H）
  for name in ("randomize_terrain", "reset_bin", "hold_bin", "carry_mode", "push_robot"):
    cfg.events.pop(name, None)
  cfg.terminations.pop("bin_dropped", None)
  for name in ("bin_drop", "bin_tilt", "bin_offset"):
    cfg.rewards.pop(name, None)
  x0 = X_PROD + 0.8
  cfg.events["reset_base"].params["pose_range"] = {"x": (x0, x0), "y": (-0.02, 0.02), "z": (FLOOR, FLOOR), "yaw": (0.0, 0.0)}
  cfg.events["reset_base"].params["velocity_range"] = {}
  cfg.episode_length_s = 1000.0
  tw = cfg.commands["twist"]
  tw.resampling_time_range = (1e9, 1e9)
  tw.heading_command = False
  tw.ranges.heading = None
  tw.rel_standing_envs = 0.0
  tw.rel_heading_envs = 0.0
  cfg.viewer.width, cfg.viewer.height = 1280, 720
  cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 3.5, -18.0, 120.0
  cfg.viewer.max_extra_envs = 0

  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array" if args.video else None)
  wenv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
  ck = ROOT / "checkpoints"
  loco = load_loco(str(ck / "loco_run14_model_24493.pt"))
  climb = load_loco(str(ck / "climb_run30_model_24692.pt"))
  turn = load_loco(args.turn_policy)
  carry_pol = load_loco(args.carry_policy) if args.carry_policy else None
  stand = load_loco(args.stand_policy) if args.stand_policy else None
  flat_pol = load_loco(args.flat_policy) if args.flat_policy else None
  stairs_pol = load_loco(args.stairs_policy) if args.stairs_policy else None
  wenv.reset()
  robot, box = env.scene["robot"], env.scene["bin"]
  term = env.action_manager.get_term("joint_pos")
  cmd = env.command_manager.get_term("twist")
  names = term.arm_names
  arms = ArmTargets(names, device)
  jids, _ = robot.find_joints(names, preserve_order=True)
  torso_id = robot.find_bodies(("waist_pitch_link",))[0][0]

  def stand_value(name):
    import re

    for pat, v in L.KNEES_BENT_KEYFRAME.joint_pos.items():
      if re.fullmatch(pat, name):
        return v
    return 0.0

  # 脚の方策に渡す入力のうち、腕の関節の角度・速さは 0（基準の姿勢のまま）にする
  om = env.observation_manager
  arm_obs, start = [], 0
  for name, dim in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
    size = int(np.prod(dim))
    if name in ("joint_pos", "joint_vel"):
      assert size == len(robot.joint_names)
      arm_obs += [start + i for i, nm in enumerate(robot.joint_names) if any(a in nm for a in ("shoulder", "elbow", "wrist"))]
    start += size
  arm_obs = torch.tensor(arm_obs, device=device)
  down_q = torch.tensor([stand_value(nm) for nm in names], dtype=torch.float32, device=device)
  carry_q = torch.tensor([own_carry.carry_pose()["squeeze"][nm] for nm in names], dtype=torch.float32, device=device)
  zero = torch.zeros(n, 6, device=device)

  robot.write_joint_state_to_sim(down_q.expand(n, -1), torch.zeros(n, len(names), device=device), joint_ids=jids)
  org = env.scene.env_origins
  bp = org + torch.tensor([X_REJ, 0.0, TABLE_TOP + BOX_HALF_H + 0.001], device=device)
  bq = torch.tensor([1.0, 0, 0, 0], device=device).expand(n, 4)
  box.write_root_link_pose_to_sim(torch.cat([bp, bq], dim=-1))
  box.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device))

  term.arm_target = down_q.expand(n, -1).clone()
  term.arm_target_mask = torch.ones(n, dtype=torch.bool, device=device)
  arm_from = term.arm_target.clone()
  stage = torch.full((n,), WALK_REJ, dtype=torch.long, device=device)
  t_stage = torch.zeros(n, device=device)
  delta = torch.zeros(n, 6, device=device)
  still = torch.zeros(n, device=device)
  fail_at = torch.full((n,), -1, dtype=torch.long, device=device)
  why = [""] * n
  t_done = torch.full((n,), float("nan"), device=device)
  obs = wenv.get_observations()
  v_prev = torch.zeros(n, 3, device=device)
  grip = torch.full((n, 5), float("nan"), device=device)  # 持ち上げた直後：箱のずれ x, y, z、傾き、胴体から見た向き
  dt = env.step_dt
  wrists = robot.find_bodies(("left_wrist_yaw_link", "right_wrist_yaw_link"), preserve_order=True)[0]
  held_ref = torch.zeros(n, 3, device=device)  # 持ち上げた直後の、両手首の中点から見た箱の位置（上体の座標）

  def held_rel():
    R = matrix_from_quat(robot.data.body_link_quat_w[:, torso_id])
    mid = robot.data.body_link_pos_w[:, wrists].mean(dim=1)
    return torch.einsum("nji,nj->ni", R, box.data.root_link_pos_w - mid)
  frames = []
  contacts, stages = [], []  # 効果音を足の接地に合わせるための記録
  knees = robot.find_joints(("left_knee_joint", "right_knee_joint"), preserve_order=True)[0]
  knee_sum, knee_n = [0.0, 0.0], [0, 0]
  lean = []  # 完了後の上体の傾き
  dur = torch.zeros(n, 12, device=device)  # 段階ごとの時間
  spd_sum, spd_n = torch.zeros(2, n, device=device), torch.zeros(2, n, device=device)
  sway_lo, sway_hi = torch.full((2, n, 2), 1e9, device=device), torch.full((2, n, 2), -1e9, device=device)
  tilt_lo, tilt_hi = torch.full((2, n), 1e9, device=device), torch.full((2, n), -1e9, device=device)

  # 切り替わった場所（台の中心からの前後の位置）の記録：上り・下りの方策を使った範囲
  sw_lo, sw_hi = torch.full((2, n), 1e9, device=device), torch.full((2, n), -1e9, device=device)

  def ground(yaw):
    """地面の高さから (前が高い段, 前が低い段, 平ら) を判定する。"""
    sd = env.scene["terrain_scan"].data
    d = sd.hit_pos_w[..., :2] - robot.data.root_link_pos_w[:, None, :2]
    z = sd.hit_pos_w[..., 2]
    c, sn = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    xl, yl = c * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + c * d[..., 1]
    valid = sd.distances >= 0
    under = torch.where(valid & (xl.abs() < 0.2) & (yl.abs() < 0.2), z, float("nan")).nanmedian(dim=1).values
    valid &= z - under[:, None] < 0.35  # テーブルの天板は地面に数えない

    def mean(mask):
      return torch.where(mask, z, 0.0).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def span(mask):
      return torch.where(mask, z, -1e9).amax(dim=1) - torch.where(mask, z, 1e9).amin(dim=1)

    win = valid & (xl > -args.look_back) & (xl < args.look_ahead) & (yl.abs() < 0.3)
    step = span(win) > 0.08
    front, back = mean(win & (xl > 0.2)), mean(win & (xl < 0.0))
    # 平地用の方策は、床の高さで周りが平らな時だけ（台の上も平らだが、テーブルが近いので使わない）
    return step & (front > back + 0.02), step & (front < back - 0.02), (span(valid) < 0.05)

  def smooth(s):
    s = s.clamp(0, 1)
    return (s * s * (3 - 2 * s))[:, None]

  def go(mask, new, t):
    stage[mask] = new
    t_stage[mask] = t
    arm_from[mask] = term.arm_target[mask]
    still[mask] = 0.0

  def fail(mask, t, reason):
    ids = torch.nonzero(mask).flatten().tolist()
    for i in ids:
      why[i] = f"{NAMES[int(stage[i])]}：{reason}"
    fail_at[mask] = stage[mask]
    go(mask, FAIL, t)

  def box_delta(target_pos, target_yaw):
    """上体から見た箱（目標）の位置・向きの、基準からのずれ（6 個）。"""
    R = matrix_from_quat(robot.data.body_link_quat_w[:, torso_id])
    p = torch.einsum("nji,nj->ni", R, target_pos - robot.data.body_link_pos_w[:, torso_id])
    cy, sy = torch.cos(target_yaw), torch.sin(target_yaw)
    Rb = torch.zeros(n, 3, 3, device=device)
    Rb[:, 0, 0], Rb[:, 0, 1], Rb[:, 1, 0], Rb[:, 1, 1], Rb[:, 2, 2] = cy, -sy, sy, cy, 1.0
    dR = R.transpose(1, 2) @ Rb
    v = 0.5 * torch.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], dim=-1)
    out = torch.cat([(p - arms.nominal).clamp(-0.12, 0.12), v.clamp(-0.35, 0.35)], dim=-1)
    out[:, [1, 3, 5]] = 0.0  # 左右・横の傾き・向きは補正しない（両腕を対称に保つ）
    return out

  for k in range(int(args.seconds / dt)):
    t = k * dt
    dur[torch.arange(n, device=device), stage] += dt
    p = robot.data.root_link_pos_w - org
    R = matrix_from_quat(robot.data.root_link_quat_w)
    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    tin = t - t_stage

    # --- 行き先（x, y, 向き）と速度の指令
    goal = torch.zeros(n, 3, device=device)
    goal[:, :2] = p[:, :2]
    goal[:, 2] = yaw
    move = torch.zeros(n, dtype=torch.bool, device=device)
    for st, gx, gyaw in ((WALK_REJ, X_REJ - BOX_REL - BACK, 0.0), (NEAR_REJ, X_REJ - BOX_REL, 0.0),
                         (BACK_REJ, X_REJ - BOX_REL - BACK, 0.0), (WALK_PROD, X_PROD + BOX_REL + BACK, math.pi),
                         (NEAR_PROD, X_PROD + BOX_REL, math.pi), (BACK_PROD, X_PROD + BOX_REL + BACK, math.pi)):
      m = stage == st
      goal[m, 0], goal[m, 1], goal[m, 2] = gx, 0.0, gyaw
      move |= m
    m = stage == TURN_REJ
    goal[m, 2] = math.pi
    move |= m
    dx, dy = goal[:, 0] - p[:, 0], goal[:, 1] - p[:, 1]
    ex, ey = torch.cos(yaw) * dx + torch.sin(yaw) * dy, -torch.sin(yaw) * dx + torch.cos(yaw) * dy
    eyaw = torch.remainder(goal[:, 2] - yaw + math.pi, 2 * math.pi) - math.pi
    near = (stage == NEAR_REJ) | (stage == NEAR_PROD)
    tol = torch.where(near, args.near_tol, 0.09)

    def speed(e, vmax, vmin, tl):
      v = e.abs().clamp(max=vmax).clamp(min=vmin) * torch.sign(e)
      return torch.where(e.abs() > tl, v, 0.0)

    v = torch.zeros(n, 3, device=device)
    # 小さな指令では足が出ないので、下限を大きくする
    v[:, 0] = speed(ex, args.walk_vmax, 0.18, tol)
    # 段から離れた平地：平地用の方策で速く歩く（段の手前 0.6 m からは段用の速さに戻す）
    walking = (stage == WALK_REJ) | (stage == WALK_PROD)
    if args.switch == "terrain":
      step_up, step_down, level = ground(yaw)
      flat = walking & level & (torch.hypot(goal[:, 0] - p[:, 0], goal[:, 1] - p[:, 1]) > args.near_table) & (flat_pol is not None)
    else:
      flat = walking & (p[:, 0] < -EDGE - 0.6) & (flat_pol is not None)
    v[:, 0] = torch.where(flat, speed(ex, args.flat_vmax, 0.18, tol), v[:, 0])
    v[:, 1] = speed(ey, 0.20, 0.18, tol)
    v[:, 2] = (1.2 * eyaw).clamp(-0.6, 0.6) * (eyaw.abs() > 0.035)
    turning = stage == TURN_REJ
    v[turning, 0] = 0.0
    v[turning, 1] = 0.0
    v[turning, 2] = torch.sign(eyaw[turning]) * eyaw[turning].abs().clamp(0.3, args.turn_max)
    loaded = stage == WALK_PROD
    slow = loaded & ~flat
    v[slow, 0] = v[slow, 0].clamp(-args.carry_vmax, args.carry_vmax)
    # 段の上り下りの間は横の指令を出さない（横の指令を出すと縁で止まる）
    if args.switch == "terrain":
      stairs = walking & (step_up | step_down)
    else:
      stairs = walking & (p[:, 0] > -EDGE - 0.6) & (p[:, 0] < -0.55)
    v[stairs, 1] = 0.0
    # テーブルの前：合っていない方向があれば、足が出る大きさの指令にする
    v[near, 1] = torch.where(ey[near].abs() > tol[near], 0.25 * torch.sign(ey[near]), 0.0)
    v[near, 2] = torch.where(eyaw[near].abs() > 0.10, eyaw[near].clamp(-0.5, 0.5).abs().clamp(min=0.3) * torch.sign(eyaw[near]), 0.0)
    v[near, 0] = torch.where(ex[near].abs() > tol[near], 0.20 * torch.sign(ex[near]), 0.0)
    v[~move] = 0.0
    if args.slew > 0:
      held = (stage >= BACK_REJ) & (stage <= NEAR_PROD)
      v = torch.where(held[:, None], v_prev + (v - v_prev).clamp(-args.slew * dt, args.slew * dt), v)
    v_prev = v.clone()
    cmd.vel_command_b[:] = v

    # --- 腕の目標
    # 体が流れるので、手を閉じ終える（置く時は開き始める）まで、毎ステップ箱（置き場所）の位置に合わせ直す
    m = (stage == PICK) & (tin < 0.45)
    if m.any():
      Rb = matrix_from_quat(box.data.root_link_quat_w)
      delta[m] = box_delta(box.data.root_link_pos_w, torch.atan2(Rb[:, 1, 0], Rb[:, 0, 0]))[m]
    m = (stage == PLACE) & (tin < 0.4)
    if m.any():
      spot = org + torch.tensor([X_PROD, 0.0, FLOOR + TABLE_TOP + BOX_HALF_H + 0.005], device=device)
      delta[m] = box_delta(spot, torch.full((n,), math.pi, device=device))[m]
    for st in (RAISE, NEAR_REJ, PICK, BACK_REJ, PLACE, BACK_PROD, WALK_PROD, WALK_REJ):
      m = stage == st
      if not m.any():
        continue
      if st == WALK_REJ:
        term.arm_target[m] = down_q
      elif st == RAISE:
        term.arm_target[m] = (arm_from + (arms("wide", zero) - arm_from) * smooth(tin / 1.5))[m]
      elif st == NEAR_REJ:
        if args.blend_raise:
          term.arm_target[m] = (arm_from + (arms("wide", zero) - arm_from) * smooth(tin / 1.5))[m]
        else:
          term.arm_target[m] = arms("wide", zero)[m]
      elif st == PICK:
        # 開く → 閉じる → そのまま運ぶ姿勢へ（左右対称）
        a1 = arm_from + (arms("open", delta) - arm_from) * smooth(tin / 0.5)
        a2 = a1 + (arms("close", delta) - a1) * smooth((tin - 0.5) / 0.7)
        term.arm_target[m] = (a2 + (carry_q - a2) * smooth((tin - 1.3) / 1.0))[m]
      elif st == BACK_REJ:
        term.arm_target[m] = (arm_from + (carry_q - arm_from) * smooth(tin / 1.0))[m]
      elif st == WALK_PROD:
        term.arm_target[m] = carry_q
      elif st == PLACE:
        # 運ぶ姿勢から直接下ろす → 開く（左右対称）
        a1 = arm_from + (arms("close", delta) - arm_from) * smooth(tin / 1.5)
        term.arm_target[m] = (a1 + (arms("wide", delta) - a1) * smooth((tin - 1.7) / 0.9))[m]
      elif st == BACK_PROD:
        # 手がテーブルから離れてから、腕を下ろす
        term.arm_target[m] = (arm_from + (down_q - arm_from) * smooth((tin - 1.2) / 1.5))[m]

    if False:
      for i in range(min(n, 6)):
        print(f"DBG t={t:.0f} env{i} 段階{int(stage[i])} x {p[i, 0]:+.2f} y {p[i, 1]:+.2f} z {p[i, 2]:+.2f} 向き {math.degrees(float(yaw[i])):+.0f} 指令 {v[i, 0]:+.2f} {v[i, 1]:+.2f} {v[i, 2]:+.2f} ずれ {ex[i]:+.3f} {ey[i]:+.3f} {math.degrees(float(eyaw[i])):+.0f}")
    # --- 方策（上りは run30、振り返りは run31、ほかは run14）
    o = obs["actor"].clone()
    empty_walk = (stage == WALK_REJ) | ((stage == BACK_PROD) & (tin > 2.0))  # 腕を下ろして歩く間だけ隠す（取り上げ中に隠すと、体が流れる）
    if args.done_mode == "mask":
      empty_walk = empty_walk | (stage == DONE)
    o[:, arm_obs] = torch.where(empty_walk[:, None], 0.0, o[:, arm_obs])
    with torch.no_grad():
      act = loco(o)
      if args.switch == "terrain":
        up = (stage == WALK_REJ) & step_up
      else:
        up = (stage == WALK_REJ) & (p[:, 0] > -EDGE - 0.5) & (p[:, 0] < -0.5)
      act = torch.where(up[:, None], climb(o), act)
      act = torch.where(turning[:, None], turn(o), act)
      if carry_pol is not None:
        use = args.carry_stages.split(",")
        holding = torch.zeros(n, dtype=torch.bool, device=device)
        for key, mask in (("walk", stage == WALK_PROD), ("turn", turning), ("near", stage == NEAR_PROD)):
          if key in use:
            holding |= mask
        act = torch.where(holding[:, None], carry_pol(o), act)
      if flat_pol is not None:
        use_flat = flat.clone()
        if args.near_flat:
          use_flat |= near
        if args.back_flat:
          use_flat |= (stage == BACK_PROD) | (stage == DONE)
        if args.done_flat:
          use_flat |= stage == DONE
        act = torch.where(use_flat[:, None], flat_pol(o), act)
      if stairs_pol is not None:
        on = torch.zeros(n, dtype=torch.bool, device=device)
        if "up" in args.stairs_use:
          on |= up
        if "down" in args.stairs_use:
          on |= (stage == WALK_PROD) & (step_down if args.switch == "terrain" else ~flat)
        act = torch.where(on[:, None], stairs_pol(o), act)
      down_on = (stage == WALK_PROD) & (step_down if args.switch == "terrain" else ~flat)
      for si, m in enumerate((up, down_on)):
        sw_lo[si, m] = torch.minimum(sw_lo[si, m], p[m, 0])
        sw_hi[si, m] = torch.maximum(sw_hi[si, m], p[m, 0])
      if stand is not None:
        act = torch.where(((stage == PICK) | (stage == PLACE))[:, None], stand(o), act)
      if args.done_mode == "stand" and stand is not None:
        act = torch.where((stage == DONE)[:, None], stand(o), act)
      if args.still:
        standing = (stage == PICK) | (stage == PLACE)
        act = torch.where(standing[:, None], act * (1.0 - smooth(tin / 0.5)), act)
      obs, _, dones, _ = wenv.step(act)
    for si, st in enumerate((WALK_REJ, WALK_PROD)):
      m = (stage == st) & (p[:, 0] > -EDGE - 0.5) & (p[:, 0] < -0.5)
      if m.any():
        c = env.scene["feet_ground_contact"].data.found[m] > 0
        q = robot.data.joint_pos[m][:, knees]
        knee_sum[si] += float(q[c].sum())
        knee_n[si] += int(c.sum())
    # 取り上げ・置く間の上体の揺れ（水平の動いた幅と、傾きの幅）
    for si, st in enumerate((PICK, PLACE)):
      m = (stage == st) & (tin > 0.5)
      tp = robot.data.body_link_pos_w[:, torso_id, :2]
      spd_sum[si, m] += torch.linalg.norm(robot.data.body_link_lin_vel_w[:, torso_id, :2], dim=-1)[m]
      spd_n[si, m] += 1
      up_z = matrix_from_quat(robot.data.body_link_quat_w[:, torso_id])[:, 2, 2]
      tilt = torch.rad2deg(torch.acos(up_z.clamp(-1, 1)))
      sway_lo[si, m] = torch.minimum(sway_lo[si, m], tp[m])
      sway_hi[si, m] = torch.maximum(sway_hi[si, m], tp[m])
      tilt_lo[si, m] = torch.minimum(tilt_lo[si, m], tilt[m])
      tilt_hi[si, m] = torch.maximum(tilt_hi[si, m], tilt[m])
    if args.video:
      frames.append(env.sim.data.qpos.clone())  # 後で成功した台を描く
      contacts.append((env.scene["feet_ground_contact"].data.found > 0).clone())
      stages.append(stage.clone())

    # --- 段階の切り替え
    active = stage < DONE
    fell = dones.bool() & active
    if fell.any():
      fail(fell, t, "転倒")
    tin = t + dt - t_stage
    carrying = (stage == BACK_REJ) | (stage == TURN_REJ) | (stage == WALK_PROD) | (stage == NEAR_PROD)
    # 落とした：持ち上げた直後の位置から 8 cm 以上ずれた、または 45 度以上傾いた
    # 下がりながら運ぶ姿勢へ移す間は、高さと傾きだけで見る（移し終えた位置を、以後の基準にする）
    moved = (torch.linalg.norm(held_rel() - held_ref, dim=-1) > 0.08) & (stage != BACK_REJ)
    low = box.data.root_link_pos_w[:, 2] < robot.data.root_link_pos_w[:, 2] - 0.15
    lost = carrying & (moved | low | (own_carry.bin_tilt_deg(env) > 45))
    if lost.any():
      fail(lost, t, "箱を落とした")
    at_goal = (ex.abs() <= tol) & (ey.abs() <= tol) & (eyaw.abs() <= 0.12)
    # テーブルの前で 8 秒たっても合わせきれない時は、補正できる範囲（7 cm）にいれば先へ進む
    # テーブルから下がる時は、5 秒下がれば十分とする
    at_goal |= ((stage == BACK_REJ) | (stage == BACK_PROD)) & (tin > 5.0)
    still = torch.where(((stage == BACK_REJ) | (stage == BACK_PROD)) & (tin > 5.0), still + 1.0, still)
    at_goal |= near & (tin > 8.0) & (ex.abs() <= 0.07) & (ey.abs() <= 0.07) & (eyaw.abs() <= 0.17)
    still = torch.where(at_goal, still + dt, torch.zeros_like(still))
    for st, nxt, hold in ((WALK_REJ, RAISE, 0.3), (NEAR_REJ, PICK, args.near_hold), (BACK_REJ, TURN_REJ, 0.1), (TURN_REJ, WALK_PROD, 0.2),
                          (WALK_PROD, NEAR_PROD, 0.3), (NEAR_PROD, PLACE, args.near_hold), (BACK_PROD, DONE, 0.3)):
      m = (stage == st) & (still >= hold) & ((st != BACK_REJ) | (tin > 1.0))
      if st == BACK_PROD:
        m = m & (tin > 3.5)  # 腕を下ろし終えるまで
      if not m.any():
        continue
      if nxt == PICK:
        rel = box.data.root_link_pos_w
        Rb = matrix_from_quat(box.data.root_link_quat_w)
        delta[m] = box_delta(rel, torch.atan2(Rb[:, 1, 0], Rb[:, 0, 0]))[m]
      if nxt == PLACE:
        spot = org + torch.tensor([X_PROD, 0.0, FLOOR + TABLE_TOP + BOX_HALF_H + 0.005], device=device)
        delta[m] = box_delta(spot, torch.full((n,), math.pi, device=device))[m]
      if nxt == TURN_REJ:
        held_ref[m] = held_rel()[m]
        nom = torch.tensor(own_carry.carry_pose()["from_wrists"], dtype=torch.float32, device=device)
        Rt = matrix_from_quat(robot.data.body_link_quat_w[:, torso_id])
        Rb = Rt.transpose(1, 2) @ matrix_from_quat(box.data.root_link_quat_w)
        grip[m, :3] = (held_ref - nom)[m]
        grip[m, 3] = own_carry.bin_tilt_deg(env)[m]
        grip[m, 4] = torch.rad2deg(torch.atan2(Rb[:, 1, 0], Rb[:, 0, 0]))[m]
      if nxt == DONE:
        t_done[m] = t
      go(m, NEAR_REJ if (args.blend_raise and nxt == RAISE) else nxt, t + dt)
    tin = t + dt - t_stage  # 段階を切り替えた台は 0 から数え直す
    m = (stage == RAISE) & (tin >= 1.6)
    go(m, NEAR_REJ, t + dt)
    tin = t + dt - t_stage
    m = (stage == PICK) & (tin >= 2.6)
    if m.any():
      ok = box.data.root_link_pos_w[:, 2] > TABLE_TOP + BOX_HALF_H + 0.01
      held_ref[m & ok] = held_rel()[m & ok]
      go(m & ok, BACK_REJ, t + dt)
      if (m & ~ok).any():
        fail(m & ~ok, t, "持ち上がらない")
    tin = t + dt - t_stage
    m = (stage == PLACE) & (tin >= 2.8)
    go(m, BACK_PROD, t + dt)
    limit = torch.where((stage == WALK_REJ) | (stage == WALK_PROD), 45.0, 15.0)
    tin = t + dt - t_stage
    late = (stage < DONE) & (tin > limit)
    if late.any():
      if args.debug:
        for i in torch.nonzero(late).flatten().tolist()[:12]:
          b = box.data.root_link_pos_w[i] - org[i]
          print(f"LATE env{i} 段階{int(stage[i])} 胴体 x {p[i, 0]:+.3f} y {p[i, 1]:+.3f} ずれ {ex[i]:+.3f} {ey[i]:+.3f} {math.degrees(float(eyaw[i])):+.0f}度 指令 {v[i, 0]:+.2f} {v[i, 1]:+.2f} {v[i, 2]:+.2f} 箱 {b[0]:+.3f} {b[1]:+.3f} {b[2]:+.3f}")
      fail(late, t, "時間切れ")
    if k % 25 == 0 and (stage == DONE).any():
      up_z = matrix_from_quat(robot.data.body_link_quat_w[:, torso_id])[:, 2, 2]
      lean.append(torch.rad2deg(torch.acos(up_z.clamp(-1, 1)))[stage == DONE].median().item())
    if bool((stage >= DONE).all()):
      break

  rel = box.data.root_link_pos_w - org
  on_table = (((rel[:, 2] - (FLOOR + TABLE_TOP + BOX_HALF_H)).abs() < 0.015) & (own_carry.bin_tilt_deg(env) < 8)
              & ((rel[:, 0] - X_PROD).abs() < 0.12) & (rel[:, 1].abs() < 0.12))
  ok = (stage == DONE) & on_table
  print(f"1 往復の成功: {ok.float().mean() * 100:.1f} %（{int(ok.sum())}/{n}）、乱数シード {args.seed}")
  if ok.any():
    print(f"  成功した台の時間 平均 {t_done[ok].mean():.1f} 秒、置いた位置のずれ 平均 "
          f"{torch.linalg.norm(rel[ok, :2] - torch.tensor([X_PROD, 0.0], device=device), dim=-1).mean() * 100:.1f} cm")
  from collections import Counter

  for si, label in enumerate(("上りの方策", "下りの方策")):
    used = sw_hi[si] > -1e8
    if used.any():
      print(f"  {label}を使った範囲（台の中心からの前後、中央値） {sw_lo[si, used].median():+.2f} 〜 {sw_hi[si, used].median():+.2f} m")
  print("  段の支持脚の膝 " + "、".join(f"{l} {knee_sum[i] / max(knee_n[i], 1):.2f} rad" for i, l in enumerate(("上り", "下り"))))
  if lean:
    print(f"  完了後の上体の傾き {lean[-1]:.1f} 度")
  if ok.any():
    print("  段階の時間（中央値、秒）: " + "、".join(f"{NAMES[i]} {dur[ok, i].median():.1f}" for i in range(DONE)))

  for si, label in enumerate(("取り上げ", "置く")):
    used = spd_n[si] > 0
    if used.any():
      print(f"  {label}中の上体の水平の速さ 平均 {(spd_sum[si, used] / spd_n[si, used]).median() * 100:.1f} cm/s")
    m = tilt_hi[si] > -1e8
    if m.any():
      print(f"  {label}中の上体の揺れ 水平 {torch.linalg.norm(sway_hi[si, m] - sway_lo[si, m], dim=-1).median() * 1000:.0f} mm、"
            f"傾き {(tilt_hi[si, m] - tilt_lo[si, m]).median():.1f} 度（中央値、{int(m.sum())} 台）")

  for i in torch.nonzero((stage == DONE) & ~on_table).flatten().tolist():
    why[i] = "置く：テーブルの上に正しく置けていない"
  for i in torch.nonzero(stage < DONE).flatten().tolist():
    why[i] = f"{NAMES[int(stage[i])]}：打ち切り"
  for reason, c in Counter(w for w in why if w).most_common():
    print(f"  失敗 {c} 台  {reason}")
  if args.stats:
    np.savez(args.stats, grip=grip.cpu().numpy(), why=np.array(why), ok=ok.cpu().numpy())
  if args.video and frames:
    import imageio.v3 as iio

    ids = torch.nonzero(ok).flatten().tolist()
    i = ids[0] if ids else 0
    env._offline_renderer._env_ids = (i,)
    images = []
    for q in frames:
      env.sim.data.qpos[:] = q
      env.sim.forward()
      env._offline_renderer.update(env.sim.data)
      images.append(env._offline_renderer.render())
    iio.imwrite(args.video, np.stack(images), fps=int(round(1.0 / dt)), codec="libx264")
    np.savez(str(Path(args.video).with_suffix(".npz")), contact=torch.stack(contacts)[:, i].cpu().numpy(), stage=torch.stack(stages)[:, i].cpu().numpy())
    print(f"動画: {args.video}（台 {i}、{'成功' if ids else '失敗'}）")
  env.close()


if __name__ == "__main__":
  main()
