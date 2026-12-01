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
