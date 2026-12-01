"""Playback must preserve world poses, finger signs, and the state's model identity."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


def replay_module():
  # An assertion gives a useful RED result before the implementation exists.
  import importlib.util

  assert importlib.util.find_spec("scripts.replay") is not None, "replay is missing"
  from scripts import replay

  return replay


def state_fixture(path: Path, urdf: Path, hands=("left", "right"), bad_time=False):
  import rerun as rr
  from rerun.chunk import Chunk
  from scipy.spatial.transform import Rotation
  from specialist_dataset import schema
  from specialist_dataset.layer import clock, write_layer

  times = np.array([2.0, 2.5, 3.0])
  rows = np.array([200, 250, 300])
  chunks = []
  for hand in hands:
    chunks += [
      Chunk.from_columns(
        schema.state_pose(hand),
        indexes=clock(times, rows),
        columns=rr.Transform3D.columns(
          translation=[[0, 0, 1], [1, 0, 1], [2, 0, 1]],
          quaternion=Rotation.from_rotvec(
            np.deg2rad([[0, 0, 0], [0, 0, 45], [0, 0, 90]])
          ).as_quat(),
        ),
      ),
      Chunk.from_columns(
        schema.state_opening(hand),
        indexes=clock(times + (0.01 if bad_time else 0), rows),
        columns=rr.Scalars.columns(scalars=[0.1, 0.2, 0.3]),
      ),
    ]
  write_layer(
    path,
    "synthetic-replay",
    {"urdf_sha": sha256(urdf.read_bytes()).hexdigest()},
    chunks,
  )
  return path


@pytest.mark.parametrize("hands", [("right",), ("left", "right")])
def test_reads_real_state_layer_and_interpolates_time(tmp_path, hands):
  replay = replay_module()
  from scipy.spatial.transform import Rotation

  urdf = tmp_path / "model.urdf"
  urdf.write_text("test model identity")
  path = state_fixture(tmp_path / "state.rrd", urdf, hands)
  motions = replay.load_state(path, urdf)
  assert tuple(motions) == hands
  position, quat, opening = motions[hands[0]].sample(2.25)
  np.testing.assert_allclose(position, [0.5, 0, 1])
  np.testing.assert_allclose(
    Rotation.from_quat(quat).as_euler("xyz", degrees=True), [0, 0, 22.5]
  )
  assert opening == pytest.approx(0.15)


def test_rejects_different_urdf_and_misaligned_state(tmp_path):
  replay = replay_module()
  urdf = tmp_path / "model.urdf"
  urdf.write_text("original")
  path = state_fixture(tmp_path / "state.rrd", urdf)
  urdf.write_text("changed")
  with pytest.raises(ValueError, match="URDF"):
    replay.load_state(path, urdf)
  path = state_fixture(tmp_path / "bad.rrd", urdf, bad_time=True)
  with pytest.raises(ValueError, match="time"):
    replay.load_state(path, urdf)


def test_mujoco_places_tag_in_world_and_drives_both_fingers(tmp_path):
  pytest.importorskip("mujoco")
  replay = replay_module()
  mjcf = tmp_path / "model.xml"
  mjcf.write_text("""<mujoco><worldbody><body name="base">
    <geom type="sphere" size="0.01"/>
    <body name="base_tag" pos="0.1 0 0" quat="0.70710678 0 0 0.70710678"/>
    <body name="left_finger"><joint name="left_finger" axis="0 0 1"/>
      <geom type="capsule" size="0.01 0.05"/></body>
    <body name="right_finger"><joint name="right_finger" axis="0 0 1"/>
      <geom type="capsule" size="0.01 0.05"/></body>
  </body></worldbody></mujoco>""")
  motion = replay.Motion(
    np.array([0.0, 1.0]),
    np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]),
    np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]),
    np.array([0.0, 0.4]),
  )
  scene = replay.ReplayScene({"left": motion, "right": motion}, mjcf)
  assert scene.options().geomgroup[0] == 1  # Custom MJCF defaults must remain visible.
  scene.set_time(0.5)
  for hand in ("left", "right"):
    np.testing.assert_allclose(
      scene.data.body(f"{hand}/base_tag").xpos, [1, 2, 3], atol=1e-7
    )
    np.testing.assert_allclose(
      scene.data.body(f"{hand}/base_tag").xmat.reshape(3, 3), np.eye(3), atol=1e-7
    )
    np.testing.assert_allclose(
      scene.data.body(f"{hand}/base").xpos, [1, 2.1, 3], atol=1e-7
    )
    assert scene.data.joint(f"{hand}/left_finger").qpos[0] == pytest.approx(0.2)
    assert scene.data.joint(f"{hand}/right_finger").qpos[0] == pytest.approx(-0.2)


def test_rejects_nonfinite_and_nonmonotonic_motion():
  replay = replay_module()
  for times, position in [
    ([0.0, 0.0], [[0, 0, 0], [0, 0, 0]]),
    ([0.0, 1.0], [[0, 0, 0], [float("nan"), 0, 0]]),
  ]:
    with pytest.raises(ValueError):
      replay.Motion(
        np.array(times), np.array(position), np.array([[0, 0, 0, 1]] * 2), np.zeros(2)
      )


def test_playback_clock_respects_speed_and_shared_time_range():
  replay = replay_module()
  np.testing.assert_allclose(replay.frame_times(2.0, 3.0, fps=4, speed=2), [2.0, 2.5])
  for fps, speed in [(0, 1), (30, 0), (30, float("nan"))]:
    with pytest.raises(ValueError):
      replay.frame_times(2, 3, fps, speed)


def test_publish_does_not_clobber_an_output_created_during_render(tmp_path):
  replay = replay_module()
  final = tmp_path / "video.mp4"
  temporary = tmp_path / "unique.mp4"
  temporary.write_bytes(b"new video")
  final.write_bytes(b"other render")
  with pytest.raises(FileExistsError):
    replay.publish_video(temporary, final, overwrite=False)
  assert final.read_bytes() == b"other render"
  replay.publish_video(temporary, final, overwrite=True)
  assert final.read_bytes() == b"new video"
  assert not temporary.exists()
