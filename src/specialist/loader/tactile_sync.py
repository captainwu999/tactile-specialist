"""Align a deliberate audible grasp with a 10×20 pressure onset."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.signal import find_peaks
from specialist_dataset.tactile import TactileTrace

from specialist.loader.audio_sync import _DEMUX_RATE, _decode_mono_pcm

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Alignment:
  scale: float
  offset: float
  pressure_events: tuple[float, ...] = ()
  audio_events: tuple[float, ...] = ()
  method: str = "manual"

  def __post_init__(self) -> None:
    if not np.isfinite([self.scale, self.offset]).all() or self.scale <= 0:
      raise ValueError("alignment needs a positive finite scale and finite offset")

  def apply(self, times: FloatArray) -> FloatArray:
    return self.scale * times + self.offset


def fit_alignment(
  pressure_events: Sequence[float], audio_events: Sequence[float]
) -> Alignment:
  """One anchor fits offset; two anchors also fit drift. All times are seconds."""
  pressure = np.asarray(pressure_events, dtype=float)
  audio = np.asarray(audio_events, dtype=float)
  if pressure.ndim != 1 or pressure.shape != audio.shape or pressure.size not in (1, 2):
    raise ValueError("provide one or two paired pressure/audio event times")
  if not np.isfinite(pressure).all() or not np.isfinite(audio).all():
    raise ValueError("event times must be finite")
  if np.any(pressure < 0) or np.any(audio < 0):
    raise ValueError("event times must be nonnegative")
  scale = 1.0
  if pressure.size == 2:
    if pressure[1] <= pressure[0] or audio[1] <= audio[0]:
      raise ValueError("paired event times must be strictly increasing")
    scale = float((audio[1] - audio[0]) / (pressure[1] - pressure[0]))
  return Alignment(
    scale, float(audio[0] - scale * pressure[0]), tuple(pressure), tuple(audio)
  )


def _single_event(times: FloatArray, signal: FloatArray, noise: float) -> float:
  """Refuse weak or multiple comparable onsets instead of guessing an anchor."""
  if not signal.size or not np.isfinite(signal).all():
    raise ValueError("no observable synchronization event")
  peak = float(signal.max())
  if peak <= max(noise, np.finfo(float).eps):
    raise ValueError("no observable synchronization event above noise")
  candidates, _ = find_peaks(np.r_[0.0, signal, 0.0], height=max(noise, peak * 0.5))
  candidates = candidates - 1
  if not len(candidates):
    raise ValueError("no observable synchronization event")
  # Several samples within 0.2s describe one physical event.
  groups = np.split(candidates, np.flatnonzero(np.diff(times[candidates]) > 0.2) + 1)
  if len(groups) != 1:
    raise ValueError("ambiguous synchronization events; supply paired event times")
  if times[groups[0][-1]] - times[groups[0][0]] > 0.2:
    raise ValueError(
      "ambiguous extended synchronization event; supply paired event times"
    )
  return float(times[groups[0][0]])


def detect_pressure_event(trace: TactileTrace) -> float:
  if len(trace.times) < 4 or not trace.valid.all():
    raise ValueError("pressure event needs at least four valid samples")
  total = trace.pressure.sum(axis=(1, 2))
  intervals = np.diff(trace.times)
  assert trace.max_gap is not None
  supported = intervals <= trace.max_gap
  changes = (np.diff(total) / intervals)[supported]
  if not changes.size:
    raise ValueError("no pressure event with continuous sampling")
  center = np.median(changes)
  noise = max(8 * np.median(np.abs(changes - center)), abs(center) * 3)
  return _single_event(trace.times[1:][supported], np.maximum(changes, 0), float(noise))


def detect_audio_event(path: Path) -> float:
  """Find a sharp RMS onset, expressed on the audio container's PTS clock."""
  import av

  pcm = _decode_mono_pcm(path)
  width = _DEMUX_RATE // 200  # 5ms bins, finer than the CSV's ~60ms intervals.
  n = len(pcm) // width
  if n < 4:
    raise ValueError("audio event needs at least 20ms of samples")
  rms = np.sqrt(np.mean(pcm[: n * width].reshape(n, width) ** 2, axis=1))
  signed_changes = np.diff(rms, prepend=rms[0])
  noise = float(8 * np.median(np.abs(signed_changes - np.median(signed_changes))))
  changes = np.maximum(signed_changes, 0)
  with av.open(str(path)) as container:
    if not container.streams.audio:
      raise ValueError("recording has no audio stream")
    frames = container.decode(container.streams.audio[0])
    first = next(frames, None)
    if first is None or first.pts is None or first.time_base is None:
      raise ValueError("audio has no timestamped samples")
    origin = float(first.pts * first.time_base)
    expected = origin + first.samples / first.sample_rate
    for frame in frames:
      if frame.pts is None or frame.time_base is None:
        raise ValueError("audio has no timestamped samples")
      stamp = float(frame.pts * frame.time_base)
      tolerance = max(2 * float(frame.time_base), 2 / frame.sample_rate)
      if abs(stamp - expected) > tolerance:
        raise ValueError("discontinuous audio timestamps; supply verified event times")
      expected = stamp + frame.samples / frame.sample_rate
  return origin + _single_event(np.arange(n) / 200.0, changes, noise)


def align_events(
  trace: TactileTrace,
  audio: Path,
  pressure_events: tuple[float, ...] = (),
  audio_events: tuple[float, ...] = (),
) -> Alignment:
  automatic = not pressure_events and not audio_events
  pressure = pressure_events or (detect_pressure_event(trace),)
  sound = audio_events or (detect_audio_event(audio),)
  if any(t < trace.times[0] or t > trace.times[-1] for t in pressure):
    raise ValueError("pressure event lies outside CSV coverage")
  fitted = fit_alignment(pressure, sound)
  return Alignment(
    fitted.scale,
    fitted.offset,
    fitted.pressure_events,
    fitted.audio_events,
    "automatic_event" if automatic else "manual_events",
  )


def resolve_alignment(
  trace: TactileTrace,
  audio: Path | None = None,
  pressure_events: tuple[float, ...] = (),
  audio_events: tuple[float, ...] = (),
  offset: float | None = None,
) -> Alignment:
  if offset is not None:
    if pressure_events or audio_events:
      raise ValueError("choose an explicit offset or paired event times")
    return Alignment(1.0, offset, method="explicit_offset")
  if pressure_events and audio_events:
    if any(t < trace.times[0] or t > trace.times[-1] for t in pressure_events):
      raise ValueError("pressure event lies outside CSV coverage")
    return fit_alignment(pressure_events, audio_events)
  if audio is None:
    raise ValueError("provide audio, paired event times, or an explicit offset")
  return align_events(trace, audio, pressure_events, audio_events)
