"""Catch CSV ordering, clock mapping and fabricated samples outside coverage."""

import csv
from datetime import datetime, timedelta

import numpy as np
import pytest


def write_csv(path, times=(0, 0.05, 0.11), values=None):
  values = (
    np.arange(len(times) * 200).reshape(len(times), 200) if values is None else values
  )
  with path.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Rows", 10, "Cols", 20])
    writer.writerow(
      [
        "Timestamp",
        "SensorType",
        *[f"r{r}c{c}" for r in range(1, 11) for c in range(1, 21)],
      ]
    )
    for t, pressure in zip(times, values, strict=True):
      writer.writerow(
        [
          (datetime(2026, 12, 1, 15, 34, 13, 345000) + timedelta(seconds=t)).isoformat(
            sep=" "
          ),
          "10x20",
          *pressure,
        ]
      )
  return path


def test_csv_preserves_row_major_matrix_and_irregular_times(tmp_path):
  from specialist_dataset.tactile import read_csv

  trace = read_csv(write_csv(tmp_path / "adc.csv"))
  np.testing.assert_allclose(trace.times, [0, 0.05, 0.11])
  assert trace.pressure.shape == (3, 10, 20)
  assert trace.pressure[0, 0, 19] == 19
  assert trace.pressure[0, 1, 0] == 20
  assert trace.pressure[2, 9, 19] == 599
  assert trace.source_start == "2026-12-01 15:34:13.345000"


@pytest.mark.parametrize("times", [(0, 0), (0, -0.1)])
def test_csv_rejects_duplicate_or_reversed_times(tmp_path, times):
  from specialist_dataset.tactile import read_csv

  with pytest.raises(ValueError, match="increasing"):
    read_csv(write_csv(tmp_path / "adc.csv", times=times))


def test_csv_rejects_incomplete_or_nonfinite_matrices(tmp_path):
  from specialist_dataset.tactile import read_csv

  path = write_csv(tmp_path / "adc.csv")
  text = path.read_text(encoding="utf-8-sig")
  path.write_text(text.replace(",599", ""))
  with pytest.raises(ValueError, match="200|columns"):
    read_csv(path)
  path = write_csv(path, values=np.full((3, 200), np.nan))
  with pytest.raises(ValueError, match="finite"):
    read_csv(path)


def test_sampling_interpolates_without_extrapolation_or_crossing_gaps():
  from specialist_dataset.tactile import TactileTrace

  trace = TactileTrace(
    np.array([0, 0.06, 0.12, 1, 1.06]),
    np.broadcast_to(np.arange(5)[:, None, None], (5, 10, 20)).copy(),
  )
  values, valid = trace.sample(np.array([-0.01, 0.03, 0.12, 0.5, 1, 1.07]))
  np.testing.assert_array_equal(valid, [False, True, True, False, True, False])
  np.testing.assert_allclose(values[1], 0.5)
  np.testing.assert_allclose(values[4], 3)
  assert np.isnan(values[~valid]).all()


def test_alignment_maps_pressure_time_into_audio_session_clock():
  from specialist.loader.tactile_sync import fit_alignment

  one = fit_alignment([2], [5])
  np.testing.assert_allclose(one.apply(np.array([0, 2, 3])), [3, 5, 6])
  two = fit_alignment([2, 12], [5, 15.01])
  assert two.scale == pytest.approx(1.001)
  np.testing.assert_allclose(two.apply(np.array([2, 7, 12])), [5, 10.005, 15.01])
  with pytest.raises(ValueError):
    fit_alignment([2, 2], [5, 6])


def test_pressure_event_rejects_static_and_ambiguous_signals():
  from specialist_dataset.tactile import TactileTrace

  from specialist.loader.tactile_sync import detect_pressure_event

  times = np.arange(100) * 0.06
  pressure = np.zeros((100, 10, 20))
  with pytest.raises(ValueError, match="event"):
    detect_pressure_event(TactileTrace(times, pressure))
  pressure[30:, 3, 5] = 1000
  assert detect_pressure_event(TactileTrace(times, pressure)) == pytest.approx(1.8)
  pressure[70:, 3, 5] = 2000
  with pytest.raises(ValueError, match="ambiguous"):
    detect_pressure_event(TactileTrace(times, pressure))


def test_synthetic_audio_and_pressure_recover_known_offset(tmp_path):
  from specialist_dataset.tactile import TactileTrace

  from specialist.loader.tactile_sync import align_events
  from tests.unit.loader.test_audio_sync import _burst_signal, _write_wav

  times = np.arange(100) * 0.06
  pressure = np.zeros((100, 10, 20))
  pressure[30:, 4, 7] = 1000
  audio = _write_wav(
    tmp_path / "event.wav", _burst_signal(16000, 7, [3.3], seed=19), 16000
  )
  result = align_events(TactileTrace(times, pressure), audio)
  assert result.offset == pytest.approx(1.5, abs=0.02)


def test_rrd_native_and_state_roundtrip_preserves_matrix_and_validity(tmp_path):
  from specialist_dataset.layer import write_layer
  from specialist_dataset.read import Recording
  from specialist_dataset.tactile import load_trace, read_csv

  from specialist.loader.tactile_sync import fit_alignment
  from specialist.record.base import write_base_recording
  from specialist.record.tactile import base_chunks, state_chunks

  trace = read_csv(write_csv(tmp_path / "adc.csv"))
  base = tmp_path / "base.rrd"
  write_base_recording(
    base, "test", [], base_chunks(trace, "cam00", fit_alignment([0], [2]), (0, 5))
  )
  with Recording(base) as recording:
    native = load_trace(recording, "tactile/cam00")
    np.testing.assert_allclose(native.times, [2, 2.05, 2.11])
    np.testing.assert_allclose(native.pressure, trace.pressure)
    times = np.array([1.99, 2.025, 2.12])
    chunks = state_chunks(recording, "cam00", "right", times, np.array([199, 202, 212]))
  state = tmp_path / "state.rrd"
  write_layer(state, "test", {"units": "ADC"}, chunks)
  with Recording(state) as recording:
    sampled = load_trace(recording, "state/right/tactile")
    np.testing.assert_array_equal(sampled.valid, [False, True, False])
    np.testing.assert_allclose(sampled.pressure[1], trace.pressure[0] + 100)
    assert state_chunks(recording, "missing", "left", times, np.arange(3)) == []


def test_pressure_panel_keeps_top_left_taxel_and_marks_missing_data():
  from specialist_dataset.tactile import TactileTrace

  from specialist.pressure_panel import PressurePanel

  pressure = np.zeros((2, 10, 20))
  pressure[:, 0, 0] = 1000
  panel = PressurePanel(TactileTrace(np.array([0.0, 1.0]), pressure))
  image = panel.image(0.5, 320)
  assert image.dtype == np.uint8 and image.shape[1] == 320
  assert not np.array_equal(image[35, 20], image[35, 300])
  missing = panel.image(2, 320)
  assert not np.array_equal(image, missing)


def test_tactile_only_cli_converts_real_csv_format_without_audio(tmp_path):
  import subprocess
  import sys

  from specialist_dataset.read import Recording
  from specialist_dataset.tactile import load_trace

  csv_path = write_csv(tmp_path / "input.csv")
  output = tmp_path / "tactile.rrd"
  command = [
    sys.executable,
    "scripts/tactile.py",
    "--csv",
    str(csv_path),
    "--output",
    str(output),
    "--offset",
    "2.0",
  ]
  result = subprocess.run(command, capture_output=True, text=True)
  assert result.returncode == 0, result.stdout + result.stderr
  with Recording(output) as recording:
    trace = load_trace(recording, "tactile/cam00")
    np.testing.assert_allclose(trace.times, [2, 2.05, 2.11])
    assert trace.pressure[2, 9, 19] == 599
  original = output.read_bytes()
  assert subprocess.run(command, capture_output=True).returncode != 0
  assert output.read_bytes() == original


def test_automatic_audio_rejects_stationary_noise(tmp_path):
  from specialist.loader.tactile_sync import detect_audio_event
  from tests.unit.loader.test_audio_sync import _write_wav

  noise = np.random.default_rng(0).normal(0, 1e-3, 24000)
  audio = _write_wav(tmp_path / "noise.wav", noise, 16000)
  with pytest.raises(ValueError, match="event"):
    detect_audio_event(audio)


def test_pressure_onset_in_long_dropout_is_unobservable():
  from specialist_dataset.tactile import TactileTrace

  from specialist.loader.tactile_sync import detect_pressure_event

  times = np.array([0.0, 0.06, 0.12, 4.0, 4.06, 4.12])
  pressure = np.zeros((6, 10, 20))
  pressure[3:, 0, 0] = 1000
  with pytest.raises(ValueError, match="event"):
    detect_pressure_event(TactileTrace(times, pressure))


def test_base_trimming_preserves_original_dropout_limit(tmp_path):
  from specialist_dataset.read import Recording
  from specialist_dataset.tactile import TactileTrace, load_trace

  from specialist.loader.tactile_sync import fit_alignment
  from specialist.record.base import write_base_recording
  from specialist.record.tactile import base_chunks

  times = np.array([0.0, 0.06, 0.12, 4.0, 4.06, 4.12])
  pressure = np.zeros((6, 10, 20))
  pressure[3:, 0, 0] = 1000
  trace = TactileTrace(times, pressure)
  output = tmp_path / "cropped.rrd"
  chunks = base_chunks(trace, "cam00", fit_alignment([0], [0]), (0.12, 4.0))
  write_base_recording(output, "cropped", [], chunks)
  with Recording(output) as recording:
    cropped = load_trace(recording, "tactile/cam00")
    _, valid = cropped.sample(np.array([2.0]))
  assert not valid[0]


def test_audio_with_missing_packets_is_rejected_instead_of_shifting_event(tmp_path):
  import subprocess

  from specialist.loader.audio_sync import resolve_ffmpeg
  from specialist.loader.tactile_sync import detect_audio_event
  from tests.unit.loader.test_audio_sync import _burst_signal, _write_wav

  audio = _write_wav(
    tmp_path / "input.wav", _burst_signal(16000, 3, [2.0], seed=9), 16000
  )
  gapped = tmp_path / "gapped.mka"
  subprocess.run(
    [
      resolve_ffmpeg(),
      "-v",
      "error",
      "-i",
      str(audio),
      "-af",
      r"asetnsamples=n=160,aselect=lt(t\,0.5)+gte(t\,1.5)",
      "-c:a",
      "pcm_s16le",
      str(gapped),
    ],
    check=True,
  )
  with pytest.raises(ValueError, match="discontinuous"):
    detect_audio_event(gapped)


def test_panel_resize_fits_short_viewport_and_hides_when_minimized():
  from scripts.replay import panel_images
  from specialist_dataset.tactile import TactileTrace

  from specialist.pressure_panel import PressurePanel

  panel = PressurePanel(TactileTrace(np.array([0.0, 1.0]), np.zeros((2, 10, 20))))
  images = list(panel_images([panel], 0.5, 640, 200))
  assert len(images) == 1
  x, y, image = images[0]
  assert x + image.shape[1] <= 640 and y + image.shape[0] <= 200
  assert list(panel_images([panel], 0.5, 0, 0)) == []
