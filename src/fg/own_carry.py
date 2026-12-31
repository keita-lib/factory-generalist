"""ジグ（受け具）を使わず、元の手で箱の側面を挟んで持つ環境（mjlab 1.6.0）。

install() を呼ぶと、fg.free_bin の apply_free_bin などを差し替える。fg.carry_steps を読み込む前に呼ぶこと。
持ち方（手の高さ・押し込み量・前後の位置）は src/fg/grip_test.py の総当たりで選んだ値。
"""

from dataclasses import replace
from functools import lru_cache

import mujoco
import torch

from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.utils.spec_config import CollisionCfg

import fg.free_bin as free_bin
from fg import grip_test
from fg import luna_constants as L
from fg.own_hand import add_own_hands

Z_OFF, SQUEEZE, X_OFF = -0.035, 0.03, -0.02  # own_pickplace の総当たりで選んだ値（取り上げと運搬で同じ）
FRICTION = 0.8  # 前回と同じ仮の値
DROP_DISTANCE = 0.08  # [m] 手首から見た箱の位置が、持ち始めの位置からこれ以上ずれたら落とした
DROP_TILT = 45.0  # [度]
HOLD = 0.4  # [s] 手が閉じるまで箱を保つ時間

OWN_HAND_EXPR = r"^own_hand_.*_collision$"
# 箱（contype 2）は元の手の部位だけに当たる。床・段（contype 1）は今まで通り全部に当たる
COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision.*",),
  contype=0,
  conaffinity={OWN_HAND_EXPR: 3, ".*_collision.*": 1},
  condim={L.FOOT_GEOM_EXPR: 3, OWN_HAND_EXPR: 3, ".*_collision.*": 1},
  priority={L.FOOT_GEOM_EXPR: 1, ".*": 0},
  friction={L.FOOT_GEOM_EXPR: (0.6,), OWN_HAND_EXPR: (FRICTION, 0.005, 0.0001)},
)


@lru_cache(maxsize=1)
def carry_pose() -> dict:
  """持つ姿勢の腕の角度（squeeze：押し込んだ目標、open：手を 6 cm 開いた位置）と、胴体から見た箱の中心。"""
  m = grip_test.build(1.0)
  q0 = grip_test.stand_qpos(m)
  flange_bottom = grip_test.BOX_Z + L.BIN_OUTER[2] / 2 - L.BIN_FLANGE_T
  out = {}
  for name, y in (("squeeze", grip_test.HALF_WALL - SQUEEZE), ("open", grip_test.HALF_WALL + 0.06)):
    pos = {s: [grip_test.BOX_X + X_OFF, sg * y, flange_bottom + Z_OFF] for s, sg in (("left", 1), ("right", -1))}
    q, err = grip_test.solve_arms(m, pos, q0)
    assert err < 0.01, f"腕が目標に届かない（{err * 1000:.0f} mm）"
    out[name] = {f"{s}_{k}_joint": float(q[m.jnt_qposadr[m.joint(f"{s}_{k}_joint").id]])
                 for s in ("left", "right") for k in grip_test.ARM_KEYS}
  out["box"] = (grip_test.BOX_X, 0.0, grip_test.BOX_Z - L.KNEES_BENT_KEYFRAME.pos[2])
  # 左右の手首の中点から見た箱の中心（上体の座標。持ち始めの姿勢は上体がまっすぐ）
  d = mujoco.MjData(m)
  d.qpos[:] = q0
  for n, v in out["squeeze"].items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
  mujoco.mj_kinematics(m, d)
  mid = (d.xpos[m.body("left_wrist_yaw_link").id] + d.xpos[m.body("right_wrist_yaw_link").id]) / 2
  out["from_wrists"] = tuple(float(v) for v in (grip_test.BOX_X - mid[0], -mid[1], grip_test.BOX_Z - mid[2]))
  return out


def get_spec_own() -> mujoco.MjSpec:
  spec = L.get_spec()
  add_own_hands(spec, conaffinity=3, friction=FRICTION, condim=3)
  return spec


def reset_bin_in_hands(env, env_ids):
  """ロボットのリセットのあと：手を開いた角度にする（腕の目標は押し込んだ角度のままなので、すぐに閉じる）。
  閉じきるまで、箱は hold_bin が胴体に対して決まった位置に保つ。"""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  robot, box = env.scene["robot"], env.scene["bin"]
  pose_cfg = carry_pose()
  names = list(pose_cfg["open"])
  ids, found = robot.find_joints(names, preserve_order=True)
  assert list(found) == names
  q = torch.tensor([pose_cfg["open"][n] for n in names], dtype=torch.float32, device=env.device)
  q = q.expand(len(env_ids), -1)
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids, env_ids=env_ids)

  _place_bin(env, env_ids)


def _place_bin(env, env_ids) -> None:
  """箱を、胴体に対する持ち始めの位置に置く（胴体の位置・向きは qpos から直接読む）。"""
  robot, box = env.scene["robot"], env.scene["bin"]
  qa, va = robot.indexing.free_joint_q_adr, robot.indexing.free_joint_v_adr
  qpos = env.sim.data.qpos[env_ids][:, qa]
  qvel = env.sim.data.qvel[env_ids][:, va]
  pos, quat = qpos[:, 0:3], qpos[:, 3:7]
  off = torch.tensor(carry_pose()["box"], dtype=torch.float32, device=env.device)
  p = pos + quat_apply(quat, off.expand(len(env_ids), 3))
  box.write_root_link_pose_to_sim(torch.cat([p, quat], dim=-1), env_ids=env_ids)
  vel = torch.zeros(len(env_ids), 6, device=env.device)
  vel[:, 0:3] = qvel[:, 0:3]
  box.write_root_link_velocity_to_sim(vel, env_ids=env_ids)


def hold_bin(env, env_ids):
  """始めの HOLD 秒は、箱を持ち始めの位置に保つ（毎ステップ呼ぶ）。"""
  ids = torch.nonzero(env.episode_length_buf * env.step_dt < HOLD).flatten()
  if len(ids):
    _place_bin(env, ids)


def bin_offset(env, **_) -> torch.Tensor:
  """両手首の中点から見た箱の位置（上体の座標）の、持ち始めの位置からのずれ [m]。"""
  robot, box = env.scene["robot"], env.scene["bin"]
  ids, _ = robot.find_bodies(("left_wrist_yaw_link", "right_wrist_yaw_link", "waist_pitch_link"), preserve_order=True)
  lw, rw = (robot.data.body_link_pos_w[:, i] for i in ids[:2])
  rel = quat_apply_inverse(robot.data.body_link_quat_w[:, ids[2]], box.data.root_link_pos_w - (lw + rw) / 2)
  nom = torch.tensor(carry_pose()["from_wrists"], dtype=torch.float32, device=env.device)
  return torch.linalg.norm(rel - nom, dim=-1)


def bin_tilt_deg(env) -> torch.Tensor:
  box = env.scene["bin"]
  z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3)
  return torch.rad2deg(torch.acos(torch.clamp(quat_apply(box.data.root_link_quat_w, z)[:, 2], -1.0, 1.0)))


def bin_diag(env) -> torch.Tensor:
  """fg.free_bin.bin_diag と同じ並び：(ずれ, 上下のずれ, 傾き, 手首の高さ − 胴体の高さ, 手首の間隔)。"""
  robot, box = env.scene["robot"], env.scene["bin"]
  ids, _ = robot.find_bodies(("left_wrist_yaw_link", "right_wrist_yaw_link"))
  lw, rw = (robot.data.body_link_pos_w[:, i] for i in ids)
  dz = box.data.root_link_pos_w[:, 2] - (lw[:, 2] + rw[:, 2]) / 2 - carry_pose()["from_wrists"][2]
  return torch.stack([bin_offset(env), dz, bin_tilt_deg(env), lw[:, 2] - robot.data.root_link_pos_w[:, 2],
                      torch.linalg.norm(lw - rw, dim=-1)], dim=-1)


def bin_dropped(env, **_) -> torch.Tensor:
  return (bin_offset(env) > DROP_DISTANCE) | (bin_tilt_deg(env) > DROP_TILT)


def apply_own_bin(env_cfg, cans: int) -> None:
  robot = env_cfg.scene.entities["robot"]
  arm_keys = ("shoulder", "elbow", "wrist")
  joint_pos = {k: v for k, v in L.KNEES_BENT_KEYFRAME.joint_pos.items() if not any(a in k for a in arm_keys)}
  joint_pos.update(carry_pose()["squeeze"])
  stiff = {id(a) for a in (L.LUNA_ACTUATOR_SHOULDER, L.LUNA_ACTUATOR_ELBOW, L.LUNA_ACTUATOR_SMALL)}
  acts = tuple(
    replace(a, stiffness=a.stiffness * free_bin.ARM_KP_SCALE, damping=a.damping * free_bin.ARM_KD_SCALE)
    if id(a) in stiff else a
    for a in robot.articulation.actuators
  )
  env_cfg.scene.entities["robot"] = replace(
    robot,
    articulation=replace(robot.articulation, actuators=acts),
    spec_fn=get_spec_own,
    collisions=(COLLISION,),
    init_state=replace(robot.init_state, joint_pos=joint_pos),
  )
  env_cfg.scene.entities["bin"] = EntityCfg(spec_fn=free_bin.get_free_bin_spec(cans),
                                            init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)))
  if env_cfg.sim.nconmax is not None:
    env_cfg.sim.nconmax += 100
  env_cfg.sim.njmax = max(env_cfg.sim.njmax or 0, 300) + 400
  env_cfg.events["reset_bin"] = EventTermCfg(func=reset_bin_in_hands, mode="reset", params={})
  env_cfg.events["hold_bin"] = EventTermCfg(func=hold_bin, mode="interval", interval_range_s=(0.0, 0.0), params={})
  env_cfg.terminations["bin_dropped"] = TerminationTermCfg(func=bin_dropped, params={})


def install() -> None:
  free_bin.apply_free_bin = apply_own_bin
  free_bin.bin_offset_from_hand = bin_offset
  free_bin.bin_diag = bin_diag
  free_bin.bin_dropped = bin_dropped
