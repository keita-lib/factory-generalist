"""Luna の元の手（指は固定）の当たり判定を、手のひら・親指・4 本の指に分けて作る。

MuJoCo はメッシュの当たり判定を凸包で扱うため、手首 yaw リンクのメッシュのままだと指の曲がりと親指のすき間がつぶれる。
STL の頂点を部位ごとに分けて、部位ごとの凸包を当たり判定にする（見た目は元のメッシュのまま）。

STL の座標：指先が −z、4 本の指は x 方向に並び、親指は +x。手のひら側は左手が −y、右手が +y。
親指は STL の中で独立した部品（頂点がつながっていない）なので、つながりで分ける。
"""

import struct

import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from fg.luna_constants import LUNA_XML

MESH_DIR = LUNA_XML.parent.parent / "meshes" / "HU_L04_01"
GEOM_Z = 0.004  # MJCF での手首メッシュの位置（手首リンクの座標で z = +4 mm）
OWN_HAND_PREFIX = "own_hand"


def _stl_parts(path) -> list[np.ndarray]:
  """つながっている部品ごとの頂点。"""
  data = path.read_bytes()
  n = struct.unpack_from("<I", data, 80)[0]
  rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
  v, inv = np.unique(np.round(rec["v"].reshape(-1, 3).astype(np.float64), 5), axis=0, return_inverse=True)
  t = inv.reshape(-1, 3)
  e = np.vstack([t[:, [0, 1]], t[:, [1, 2]]])
  adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
  nc, lab = connected_components(adj, directed=False)
  return [v[lab == i] for i in range(nc)]


def hand_parts(side: str) -> dict[str, np.ndarray]:
  """部位名 → 頂点（手首リンクの座標）。"""
  comps = _stl_parts(MESH_DIR / f"{side}_wrist_yaw_link.STL")
  low = [c for c in comps if c[:, 2].min() < -0.14]  # 手首より先まで伸びる部品：手（指を含む）と親指
  hand, thumb = max(low, key=len), min(low, key=len)
  wrist = np.vstack([c for c in comps if c is not hand and c is not thumb])
  parts = {
    "wrist": np.vstack([wrist, hand[hand[:, 2] > -0.050]]),
    "palm": hand[(hand[:, 2] <= -0.045) & (hand[:, 2] > -0.132)],
    "thumb_base": thumb[thumb[:, 2] > -0.115],
    "thumb_tip": thumb[thumb[:, 2] <= -0.110],
  }
  fingers = hand[hand[:, 2] <= -0.128]
  edges = (-0.045, -0.021, -0.001, 0.019, 0.047)
  for i in range(4):
    f = fingers[(fingers[:, 0] >= edges[i]) & (fingers[:, 0] < edges[i + 1])]
    parts[f"finger{i}_a"] = f[f[:, 2] > -0.168]
    parts[f"finger{i}_b"] = f[f[:, 2] <= -0.163]
  out = {k: p + [0.0, 0.0, GEOM_Z] for k, p in parts.items() if len(p) >= 8}
  return out


def add_own_hands(spec: mujoco.MjSpec, conaffinity: int, friction: float, condim: int = 4) -> None:
  """左右の手首に、部位ごとの凸包の当たり判定を足す（contype = 0。箱の側の contype と conaffinity で当たる）。"""
  for side in ("left", "right"):
    body = spec.body(f"{side}_wrist_yaw_link")
    for name, pts in hand_parts(side).items():
      mesh_name = f"{OWN_HAND_PREFIX}_{side}_{name}"
      spec.add_mesh(name=mesh_name, uservert=pts.flatten().tolist())
      body.add_geom(name=f"{mesh_name}_collision", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name,
                    contype=0, conaffinity=conaffinity, condim=condim, friction=[friction, 0.005, 0.0001],
                    group=3, mass=0.0, rgba=[0.9, 0.4, 0.2, 1.0])
