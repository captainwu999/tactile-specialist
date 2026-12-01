"""Opt-in EGL smoke test: render an actual RRD through the playback CLI."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(
  os.environ.get("MUJOCO_GL") != "egl", reason="requires an EGL renderer"
)
def test_state_cli_renders_real_model_to_mp4_without_overwriting(tmp_path: Path):
  pytest.importorskip("mujoco")
  import av
  from specialist_description import get_urdf_path

  from tests.unit.record.test_replay import state_fixture

  state = state_fixture(
    tmp_path / "state.rrd", Path(get_urdf_path("specialist_handheld")), ("right",)
  )
  output = tmp_path / "replay.mp4"
  unrelated = tmp_path / "replay.partial.mp4"
  unrelated.write_bytes(b"unrelated file")
  cmd = [
    sys.executable,
    "scripts/replay.py",
    "--state",
    str(state),
    "--output",
    str(output),
    "--width",
    "320",
    "--height",
    "240",
    "--fps",
    "4",
  ]
  result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
  assert result.returncode == 0, result.stdout + result.stderr
  with av.open(str(output)) as clip:
    frames = [f.to_ndarray(format="rgb24") for f in clip.decode(video=0)]
  assert len(frames) == 4
  assert frames[0].shape == (240, 320, 3)
  assert np.std(frames[0]) > 5  # Catch a blank framebuffer.
  assert np.mean(np.abs(frames[0].astype(float) - frames[-1])) > 0.1
  original = output.read_bytes()
  result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
  assert result.returncode != 0
  assert output.read_bytes() == original
  assert unrelated.read_bytes() == b"unrelated file"


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") != "egl", reason="requires EGL")
def test_replay_draws_rrd_pressure_in_top_left_panel(tmp_path):
  pytest.importorskip("mujoco")
  import av
  from specialist_dataset.layer import write_layer
  from specialist_dataset.read import Recording
  from specialist_dataset.tactile import TactileTrace
  from specialist_description import get_urdf_path

  from specialist.loader.tactile_sync import fit_alignment
  from specialist.pressure_panel import PressurePanel
  from specialist.record.base import write_base_recording
  from specialist.record.tactile import base_chunks, state_chunks
  from tests.unit.record.test_replay import state_fixture

  urdf = Path(get_urdf_path("specialist_handheld"))
  state = state_fixture(tmp_path / "state.rrd", urdf, ("right",))
  times = np.array([2.0, 2.5, 3.0])
  pressure = np.zeros((3, 10, 20))
  pressure[:, 0, 0] = [100, 500, 900]
  trace = TactileTrace(times, pressure)
  base = tmp_path / "base.rrd"
  write_base_recording(
    base, "test", [], base_chunks(trace, "cam00", fit_alignment([0], [0]), (0, 4))
  )
  with Recording(base) as recording:
    chunks = state_chunks(recording, "cam00", "right", times, np.array([200, 250, 300]))
  tactile_state = tmp_path / "tactile.rrd"
  write_layer(tactile_state, "test", {"units": "ADC"}, chunks)
  # The CLI can read a tactile-bearing state, or a separately converted base layer.
  output = tmp_path / "pressure.mp4"
  result = subprocess.run(
    [
      sys.executable,
      "scripts/replay.py",
      "--state",
      str(state),
      "--tactile-recording",
      str(tactile_state),
      "--output",
      str(output),
      "--width",
      "640",
      "--height",
      "480",
      "--fps",
      "4",
    ],
    capture_output=True,
    text=True,
    timeout=120,
  )
  assert result.returncode == 0, result.stdout + result.stderr
  with av.open(str(output)) as clip:
    frames = [f.to_ndarray(format="rgb24") for f in clip.decode(video=0)]
  expected = PressurePanel(trace, "right").image(2.0, 280)
  region = frames[0][8 : 8 + expected.shape[0], 8:288]
  assert np.mean(np.abs(region.astype(float) - expected.astype(float))) < 9
  assert (
    np.mean(np.abs(frames[0][36:50, 16:28].astype(float) - frames[-1][36:50, 16:28]))
    > 10
  )
