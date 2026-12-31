"""取り上げ・置くの間、立ったまま体を保つ方策の学習。引数は train.py と同じ。

タスク FG-Own-Stand-Luna：指令は常に停止。腕は own_trip.py の取り上げ・置くと同じ順番と時間で動かす
（箱の位置・向きのずれは毎回ばらつかせる）。箱は置かず、重さは両手首への下向きの力で与える。
run14 は指令 0 でも足踏みを続け、取り上げ中の上体が水平に約 7 cm 揺れた（2026-12-31、own_trip.py）。
"""

import runpy
import sys
from dataclasses import dataclass, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fg import own_carry  # noqa: E402

own_carry.install()

import torch  # noqa: E402

from fg import carry_steps  # noqa: E402
from fg.own_trip import ArmTargets  # noqa: E402
from fg.velocity_steps import luna_steps_ppo_runner_cfg, luna_steps_v9_env_cfg  # noqa: E402
from mjlab.envs import mdp as envs_mdp  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionActionCfg  # noqa: E402
from mjlab.managers.event_manager import EventTermCfg  # noqa: E402
from mjlab.managers.termination_manager import TerminationTermCfg  # noqa: E402
from mjlab.managers.reward_manager import RewardTermCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402

LOAD = 1.45 * 9.81 / 2  # [N] 片手にかかる箱の重さ
SPREAD = (0.06, 0.04, 0.05, 0.08, 0.08, 0.15)  # 箱の位置 [m]・向き [rad] のずれの幅


def smooth(s):
  s = s.clamp(0, 1)
  return (s * s * (3 - 2 * s))[:, None]


class PickPlaceArmAction(carry_steps.ArmLockedJointPositionAction):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    n = env.num_envs
    self.arms = ArmTargets(self.arm_names, env.device)
    q = own_carry.carry_pose()["squeeze"]
    self.carry_q = torch.tensor([q[nm] for nm in self.arm_names], dtype=torch.float32, device=env.device)
    self.is_place = torch.zeros(n, dtype=torch.bool, device=env.device)
    self.delta = torch.zeros(n, 6, device=env.device)
    self.t = torch.zeros(n, device=env.device)
    self.start = torch.zeros(n, device=env.device)
    self.weight = torch.ones(n, device=env.device)
    self.home = torch.zeros(n, 2, device=env.device)
    self.arm_target = self.carry_q.expand(n, -1).clone()
    self.arm_target_mask = torch.ones(n, dtype=torch.bool, device=env.device)
    robot = env.scene["robot"]
    self.hands = robot.find_bodies(("left_wrist_yaw_link", "right_wrist_yaw_link"), preserve_order=True)[0]

  def reset_episode(self, ids):
    m = len(ids)
    dev = self.device
    self.is_place[ids] = torch.rand(m, device=dev) < 0.5
    spread = torch.tensor(SPREAD, device=dev)
    self.delta[ids] = (2 * torch.rand(m, 6, device=dev) - 1) * spread
    self.delta[ids] *= torch.tensor([1.0, 0, 1, 0, 1, 0], device=dev)  # 左右対称（own_trip.py と同じ）
    self.t[ids] = 0.0
    self.start[ids] = 0.3 + 1.2 * torch.rand(m, device=dev)
    self.weight[ids] = 0.5 + 0.8 * torch.rand(m, device=dev)  # 箱の重さのばらつき（倍率）
    wide = self.arms("wide", torch.zeros(m, 6, device=dev))
    self.arm_target[ids] = torch.where(self.is_place[ids][:, None], self.carry_q.expand(m, -1), wide)

  def process_actions(self, actions):
    self.t += self._env.step_dt
    s = self.t - self.start
    n = self.num_envs
    d = self.delta
    zero = torch.zeros(n, 6, device=self.device)
    carry = self.carry_q.expand(n, -1)
    wide0 = self.arms("wide", zero)
    # 取り上げ：開く → 閉じる → そのまま運ぶ姿勢へ（own_trip.py と同じ順番と時間）
    a = wide0 + (self.arms("open", d) - wide0) * smooth(s / 0.5)
    a = a + (self.arms("close", d) - a) * smooth((s - 0.5) / 0.7)
    pick = a + (carry - a) * smooth((s - 1.3) / 1.0)
    # 置く：運ぶ姿勢から直接下ろす → 開く
    b = carry + (self.arms("close", d) - carry) * smooth(s / 1.5)
    place = b + (self.arms("wide", d) - b) * smooth((s - 1.7) / 0.9)
    self.arm_target = torch.where(self.is_place[:, None], place, pick)
    load = torch.where(self.is_place, 1.0 - smooth((s - 1.2) / 0.4)[:, 0], smooth((s - 1.2) / 0.5)[:, 0]) * self.weight
    force = torch.zeros(n, 2, 3, device=self.device)
    force[:, :, 2] = -LOAD * load[:, None]
    self._env.scene["robot"].write_external_wrench_to_sim(force, torch.zeros_like(force), body_ids=self.hands)
    super().process_actions(actions)


@dataclass(kw_only=True)
class PickPlaceArmActionCfg(JointPositionActionCfg):
  def build(self, env):
    return PickPlaceArmAction(self, env)


def reset_arms(env, env_ids):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  term = env.action_manager.get_term("joint_pos")
  term.reset_episode(env_ids)
  robot = env.scene["robot"]
  if not hasattr(env, "_fg_arm_ids"):
    env._fg_arm_ids = robot.find_joints(term.arm_names, preserve_order=True)[0]
  q = term.arm_target[env_ids]
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=env._fg_arm_ids, env_ids=env_ids)
  qa = robot.indexing.free_joint_q_adr
  term.home[env_ids] = env.sim.data.qpos[env_ids][:, qa][:, 0:2]


def feet_speed(env):
  robot = env.scene["robot"]
  if not hasattr(env, "_fg_feet_ids"):
    env._fg_feet_ids = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"))[0]
  return torch.sum(torch.square(robot.data.body_link_lin_vel_w[:, env._fg_feet_ids]), dim=(1, 2))


def torso_speed(env):
  robot = env.scene["robot"]
  if not hasattr(env, "_fg_torso_id"):
    env._fg_torso_id = robot.find_bodies(("waist_pitch_link",))[0][0]
  v = robot.data.body_link_lin_vel_w[:, env._fg_torso_id]
  w = robot.data.body_link_ang_vel_w[:, env._fg_torso_id]
  return torch.sum(torch.square(v), dim=-1) + 0.2 * torch.sum(torch.square(w), dim=-1)


def drift(env):
  term = env.action_manager.get_term("joint_pos")
  p = env.scene["robot"].data.root_link_pos_w[:, :2]
  return torch.sum(torch.square(p - term.home), dim=-1).clamp(max=0.09)


def env_cfg(play: bool = False):
  cfg = luna_steps_v9_env_cfg(play=play)
  a = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = PickPlaceArmActionCfg(**{f.name: getattr(a, f.name) for f in fields(a) if f.init})
  # 持つ時と同じ腕の硬さにする
  from fg import free_bin, luna_constants as L
  from dataclasses import replace

  robot = cfg.scene.entities["robot"]
  stiff = {id(x) for x in (L.LUNA_ACTUATOR_SHOULDER, L.LUNA_ACTUATOR_ELBOW, L.LUNA_ACTUATOR_SMALL)}
  acts = tuple(replace(x, stiffness=x.stiffness * free_bin.ARM_KP_SCALE, damping=x.damping * free_bin.ARM_KD_SCALE)
               if id(x) in stiff else x for x in robot.articulation.actuators)
  cfg.scene.entities["robot"] = replace(robot, articulation=replace(robot.articulation, actuators=acts),
                                        spec_fn=own_carry.get_spec_own)
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)  # 発散した台だけ打ち切る
  cfg.events["reset_arms"] = EventTermCfg(func=reset_arms, mode="reset", params={})
  cfg.events.pop("push_robot", None)
  cfg.events.pop("randomize_terrain", None)
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.env_spacing = 2.5
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x = (0.0, 0.0)
  tw.ranges.lin_vel_y = (0.0, 0.0)
  tw.ranges.ang_vel_z = (0.0, 0.0)
  tw.heading_command = False
  tw.ranges.heading = None
  tw.rel_standing_envs = 1.0
  tw.rel_heading_envs = 0.0
  cfg.episode_length_s = 5.0
  cfg.rewards["stand_feet_still"] = RewardTermCfg(func=feet_speed, weight=-5.0, params={})
  cfg.rewards["stand_torso_still"] = RewardTermCfg(func=torso_speed, weight=-60.0, params={})
  cfg.rewards["drift"] = RewardTermCfg(func=drift, weight=-400.0, params={})
  return cfg


register_mjlab_task(task_id="FG-Own-Stand-Luna", env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True),
                    rl_cfg=luna_steps_ppo_runner_cfg(), runner_cls=VelocityOnPolicyRunner)

if __name__ == "__main__":
  runpy.run_path(str(Path(__file__).with_name("train.py")), run_name="__main__")
