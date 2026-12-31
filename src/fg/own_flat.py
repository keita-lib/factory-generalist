"""平地用の歩行の学習。速くて自然な歩き方にする。引数は train.py と同じ。

タスク FG-Own-Flat-Luna：平らな床で、半分の台は腕を下ろして手ぶら、残りは元の手で箱を持つ。
段に備えて足を高く上げる run14 と違い、足の高さの目標を下げ、上体をまっすぐに保つ。
手ぶらの台は、own_trip.py の手ぶらの歩行と同じく、腕の関節の角度・速さの入力を 0 にする。
"""

import re
import runpy
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fg import own_carry  # noqa: E402

own_carry.install()

import torch  # noqa: E402

from fg import carry_steps  # noqa: E402
from fg import luna_constants as L  # noqa: E402
from fg.velocity_steps import luna_steps_ppo_runner_cfg  # noqa: E402
from mjlab.envs import mdp as envs_mdp  # noqa: E402
from mjlab.managers.event_manager import EventTermCfg  # noqa: E402
from mjlab.managers.reward_manager import RewardTermCfg  # noqa: E402
from mjlab.managers.termination_manager import TerminationTermCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402

ARM_RE = ("shoulder", "elbow", "wrist")


def stand_value(name: str) -> float:
  for pat, v in L.KNEES_BENT_KEYFRAME.joint_pos.items():
    if re.fullmatch(pat, name):
      return v
  return 0.0


def randomize_mode(env, env_ids, fraction: float = 0.5):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  empty = carry_steps.is_empty(env)
  e = torch.rand(len(env_ids), device=env.device) < fraction
  empty[env_ids] = e
  act = env.action_manager.get_term("joint_pos")
  down = torch.tensor([stand_value(n) for n in act.arm_names], dtype=torch.float32, device=env.device)
  if act.arm_target is None:
    act.arm_target = down.expand(env.num_envs, -1).clone()
    act.arm_target_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  act.arm_target_mask[env_ids] = e
  ids = env_ids[e]
  if len(ids):
    robot, box = env.scene["robot"], env.scene["bin"]
    jids = robot.find_joints(act.arm_names, preserve_order=True)[0]
    q = down.expand(len(ids), -1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=jids, env_ids=ids)
    p = env.scene.env_origins[ids] + torch.tensor([1.0, 1.0, 3.0], device=env.device)
    quat = torch.tensor([1.0, 0, 0, 0], device=env.device).expand(len(ids), 4)
    box.write_root_link_pose_to_sim(torch.cat([p, quat], dim=-1), env_ids=ids)
    box.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), env_ids=ids)


def park_box(env, env_ids):
  """手ぶらの台の箱は、毎ステップ遠くの空中に戻す（落ちてきて邪魔をしないように）。"""
  ids = torch.nonzero(carry_steps.is_empty(env)).flatten()
  if len(ids):
    box = env.scene["bin"]
    p = env.scene.env_origins[ids] + torch.tensor([1.0, 1.0, 3.0], device=env.device)
    quat = torch.tensor([1.0, 0, 0, 0], device=env.device).expand(len(ids), 4)
    box.write_root_link_pose_to_sim(torch.cat([p, quat], dim=-1), env_ids=ids)
    box.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), env_ids=ids)


def hold_bin_carrying(env, env_ids):
  ids = torch.nonzero((env.episode_length_buf * env.step_dt < own_carry.HOLD) & ~carry_steps.is_empty(env)).flatten()
  if len(ids):
    own_carry._place_bin(env, ids)


def stance_knee(env, target: float = 0.2):
  """接地している脚の膝の曲がりすぎを減点する（腰を落とした歩き方を防ぐ）。"""
  robot = env.scene["robot"]
  if not hasattr(env, "_fg_knee"):
    env._fg_knee = robot.find_joints(("left_knee_joint", "right_knee_joint"), preserve_order=True)[0]
  contact = env.scene["feet_ground_contact"].data.found > 0
  over = (robot.data.joint_pos[:, env._fg_knee] - target).clamp(min=0.0)
  return (over**2 * contact.float()).sum(dim=1)


def _arm_masked(func):
  def f(env, **kw):
    out = func(env, **kw)
    robot = env.scene["robot"]
    if not hasattr(env, "_fg_arm_cols"):
      env._fg_arm_cols = torch.tensor([any(a in n for a in ARM_RE) for n in robot.joint_names], device=env.device)
    hide = carry_steps.is_empty(env)[:, None] & env._fg_arm_cols[None, :]
    return torch.where(hide, 0.0, out)

  f.__name__ = func.__name__ + "_flat"
  return f


def env_cfg(play: bool = False):
  cfg = carry_steps.luna_carry_steps_v13_env_cfg(play=play)
  cfg.events.pop("randomize_terrain", None)
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.env_spacing = 2.5
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)  # 発散した台だけ打ち切る
  cfg.events["carry_mode"] = EventTermCfg(func=randomize_mode, mode="reset", params={})
  cfg.events["hold_bin"] = EventTermCfg(func=hold_bin_carrying, mode="interval", interval_range_s=(0.0, 0.0), params={})
  cfg.events["park_box"] = EventTermCfg(func=park_box, mode="interval", interval_range_s=(0.0, 0.0), params={})
  for name, func in (("joint_pos", envs_mdp.joint_pos_rel), ("joint_vel", envs_mdp.joint_vel_rel)):
    term = cfg.observations["actor"].terms[name]
    cfg.observations["actor"].terms[name] = replace(term, func=_arm_masked(func), params={})
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x = (-0.4, 1.2)
  tw.ranges.lin_vel_y = (-0.3, 0.3)
  tw.ranges.ang_vel_z = (-1.0, 1.0)
  tw.rel_standing_envs = 0.1
  # 自然な歩き方：足は低く運び、上体はまっすぐ、動きは滑らかに
  cfg.rewards["foot_clearance"].params["target_height"] = 0.06
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.06
  cfg.rewards["air_time"].weight = 0.5
  cfg.rewards["air_time"].params["command_threshold"] = 0.3
  cfg.rewards["upright"].weight = 3.0
  cfg.rewards["stance_knee"] = RewardTermCfg(func=stance_knee, weight=-2.0, params={})
  return cfg


register_mjlab_task(task_id="FG-Own-Flat-Luna", env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True),
                    rl_cfg=luna_steps_ppo_runner_cfg(), runner_cls=VelocityOnPolicyRunner)

if __name__ == "__main__":
  runpy.run_path(str(Path(__file__).with_name("train.py")), run_name="__main__")
