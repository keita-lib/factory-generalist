"""箱を持ったまま、その場で振り返る方策の学習。引数は train.py と同じ。

タスク FG-Own-Turn-Luna：平らな床で、全部の台が元の手で箱を持ち、前後・横の指令は 0、旋回の指令だけを出す。
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fg import own_flat  # noqa: E402  （元の手への差し替えを含む）
from fg.turn_skill import turn_progress_penalty  # noqa: E402
from fg.velocity_steps import luna_steps_ppo_runner_cfg  # noqa: E402
from mjlab.managers.reward_manager import RewardTermCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402


def env_cfg(play: bool = False):
  cfg = own_flat.env_cfg(play=play)
  cfg.events["carry_mode"].params = {"fraction": 0.0}  # 全部の台が箱を持つ
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x = (0.0, 0.0)
  tw.ranges.lin_vel_y = (0.0, 0.0)
  tw.ranges.ang_vel_z = (-1.6, 1.6)
  tw.heading_command = True
  tw.ranges.heading = (-3.1416, 3.1416)
  tw.rel_heading_envs = 0.7
  tw.heading_control_stiffness = 1.5
  tw.rel_forward_envs = 0.0
  tw.rel_standing_envs = 0.15
  cfg.rewards["track_angular_velocity"].weight = 4.0
  cfg.rewards["track_angular_velocity"].params["std"] = 0.45
  cfg.rewards["ang_vel_error"].weight = -1.0
  cfg.rewards["turn_progress"] = RewardTermCfg(func=turn_progress_penalty, weight=-1.5, params={"command_name": "twist"})
  cfg.rewards["stance_knee"].weight = -1.0
  return cfg


register_mjlab_task(task_id="FG-Own-Turn-Luna", env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True),
                    rl_cfg=luna_steps_ppo_runner_cfg(), runner_cls=VelocityOnPolicyRunner)

if __name__ == "__main__":
  runpy.run_path(str(Path(__file__).with_name("train.py")), run_name="__main__")
