"""Native 10×20 ADC traces and gap-aware samples on the session clock."""

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
  from specialist_dataset.read import Recording

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
SHAPE = (10, 20)


@dataclass
class TactileTrace:
  times: FloatArray
  pressure: FloatArray
  source_start: str = ""
  valid: BoolArray = field(default_factory=lambda: np.empty(0, dtype=bool))
  max_gap: float | None = None

  def __post_init__(self) -> None:
    self.times = np.asarray(self.times, dtype=np.float64)
    self.pressure = np.asarray(self.pressure, dtype=np.float64)
    n = len(self.times)
    if not self.valid.size:
      self.valid = np.ones(n, dtype=bool)
    self.valid = np.asarray(self.valid, dtype=bool)
    if (
      not n
      or self.times.shape != (n,)
      or self.pressure.shape != (n, *SHAPE)
      or self.valid.shape != (n,)
    ):
      raise ValueError("tactile trace needs times (N,) and pressure (N,10,20)")
    if not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
      raise ValueError("tactile times must be finite and strictly increasing")
    if not np.isfinite(self.pressure[self.valid]).all():
      raise ValueError("valid tactile pressure must be finite")
    if np.any(self.pressure[self.valid] < 0):
      raise ValueError("ADC values must be nonnegative")
    if self.max_gap is None:
      self.max_gap = float(3 * np.median(np.diff(self.times))) if n > 1 else 0.0
    if not np.isfinite(self.max_gap) or self.max_gap < 0:
      raise ValueError(
        "tactile maximum interpolation gap must be finite and nonnegative"
      )

  def sample(self, instants: FloatArray) -> tuple[FloatArray, BoolArray]:
    """Linear samples, with NaNs outside coverage, across gaps or invalid rows."""
    instants = np.asarray(instants, dtype=np.float64)
    if instants.ndim != 1 or not np.isfinite(instants).all():
      raise ValueError("tactile sample instants must be a finite vector")
    right = np.searchsorted(self.times, instants).clip(0, len(self.times) - 1)
    left = (right - 1).clip(0)
    exact = self.times[right] == instants
    left = np.where(exact, right, left)
    span = self.times[right] - self.times[left]
    max_gap = self.max_gap
    assert max_gap is not None
    valid = (
      (instants >= self.times[0])
      & (instants <= self.times[-1])
      & (span <= max_gap)
      & self.valid[left]
      & self.valid[right]
    )
    weight = np.divide(
      instants - self.times[left], span, out=np.zeros_like(instants), where=span > 0
    )
    values = self.pressure[left] + weight[:, None, None] * (
      self.pressure[right] - self.pressure[left]
    )
    values[~valid] = np.nan
    return values, valid


def read_csv(path: Path) -> TactileTrace:
  """Read the ADC export, preserving r1c1…r10c20 order and actual intervals."""
  expected = [f"r{row}c{col}" for row in range(1, 11) for col in range(1, 21)]
  times, pressure = [], []
  first: datetime | None = None
  with path.open(encoding="utf-8-sig", newline="") as file:
    rows = (row for row in csv.reader(file) if row)
    if next(rows, []) != ["Rows", "10", "Cols", "20"]:
      raise ValueError("CSV metadata must specify Rows,10,Cols,20")
    if next(rows, []) != ["Timestamp", "SensorType", *expected]:
      raise ValueError("CSV columns must be Timestamp,SensorType,r1c1…r10c20")
    for number, row in enumerate(rows, start=3):
      if len(row) != 202 or row[1] != "10x20":
        raise ValueError(f"CSV row {number} must contain 200 values for 10x20")
      stamp = datetime.fromisoformat(row[0])
      first = stamp if first is None else first
      times.append((stamp - first).total_seconds())
      pressure.append([float(value) for value in row[2:]])
  if first is None:
    raise ValueError("CSV contains no tactile samples")
  return TactileTrace(
    np.asarray(times), np.asarray(pressure).reshape(-1, *SHAPE), str(first)
  )


def load_trace(recording: "Recording", entity: str) -> TactileTrace | None:
  """Read a native or state tactile entity, returning None for older layers."""
  if f"{entity}/pressure" not in recording.entity_paths():
    return None
  times, pressure = recording.scalars(f"{entity}/pressure", 200)
  valid = np.ones(len(times), dtype=bool)
  if f"{entity}/valid" in recording.entity_paths():
    valid_times, flags = recording.scalars(f"{entity}/valid", 1)
    if not np.array_equal(times, valid_times):
      raise ValueError("tactile pressure and validity times differ")
    valid = flags[:, 0].astype(bool)
  stored_gap = np.asarray(recording.row(entity).get("max_gap", [])).ravel()
  max_gap = float(stored_gap[0]) if stored_gap.size else None
  return TactileTrace(times, pressure.reshape(-1, *SHAPE), valid=valid, max_gap=max_gap)
