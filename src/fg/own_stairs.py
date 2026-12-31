"""段の上り下りの学習。膝を伸ばした歩き方にする。引数は train.py と同じ。

タスク FG-Own-Stairs-Luna：段のある地形（run14 と同じ）で、半分の台は腕を下ろして手ぶら、残りは元の手で箱を持つ。
"""

import runpy
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fg import own_flat  # noqa: E402  （元の手への差し替えを含む）
from fg import carry_steps  # noqa: E402
from fg.velocity_steps import luna_steps_ppo_runner_cfg  # noqa: E402
from mjlab.envs import mdp as envs_mdp  # noqa: E402
from mjlab.managers.event_manager import EventTermCfg  # noqa: E402
from mjlab.managers.reward_manager import RewardTermCfg  # noqa: E402
from mjlab.managers.termination_manager import TerminationTermCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402


def env_cfg(play: bool = False):
  cfg = carry_steps.luna_carry_steps_v13_env_cfg(play=play)
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)
  cfg.events["carry_mode"] = EventTermCfg(func=own_flat.randomize_mode, mode="reset", params={})
  cfg.events["hold_bin"] = EventTermCfg(func=own_flat.hold_bin_carrying, mode="interval", interval_range_s=(0.0, 0.0), params={})
  cfg.events["park_box"] = EventTermCfg(func=own_flat.park_box, mode="interval", interval_range_s=(0.0, 0.0), params={})
  for name, func in (("joint_pos", envs_mdp.joint_pos_rel), ("joint_vel", envs_mdp.joint_vel_rel)):
    term = cfg.observations["actor"].terms[name]
    cfg.observations["actor"].terms[name] = replace(term, func=own_flat._arm_masked(func), params={})
  # 段では足を上げる必要があるので、足の高さの目標は変えず、接地している脚の膝だけを弱く減点する
  cfg.rewards["upright"].weight = 2.0
  cfg.rewards["stance_knee"] = RewardTermCfg(func=own_flat.stance_knee, weight=-1.0, params={})
  return cfg


register_mjlab_task(task_id="FG-Own-Stairs-Luna", env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True),
                    rl_cfg=luna_steps_ppo_runner_cfg(), runner_cls=VelocityOnPolicyRunner)

if __name__ == "__main__":
  runpy.run_path(str(Path(__file__).with_name("train.py")), run_name="__main__")
