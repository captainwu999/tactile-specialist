"""Tactile ADC matrices at native sample times and on state rows."""

import numpy as np
import numpy.typing as npt
import rerun as rr
from rerun.chunk import Chunk
from specialist_dataset import schema
from specialist_dataset.layer import clock
from specialist_dataset.read import Recording
from specialist_dataset.tactile import BoolArray, FloatArray, TactileTrace, load_trace

from specialist.loader.tactile_sync import Alignment


def _signals(
  entity: str,
  times: FloatArray,
  pressure: FloatArray,
  valid: BoolArray,
  rows: npt.NDArray[np.int64] | None = None,
) -> list[Chunk]:
  indexes = (
    [rr.TimeColumn(schema.TIMELINE, duration=times)]
    if rows is None
    else clock(times, rows)
  )
  flattened = pressure.reshape(len(times), 200)
  features = np.column_stack(
    (flattened.sum(axis=1), flattened.max(axis=1), (flattened > 0).sum(axis=1))
  ).astype(float)
  features[~valid] = np.nan
  return [
    Chunk.from_columns(
      f"{entity}/{name}", indexes=indexes, columns=rr.Scalars.columns(scalars=values)
    )
    for name, values in (
      ("pressure", flattened),
      ("valid", valid[:, None].astype(float)),
      ("features", features),
    )
  ]


def base_chunks(
  trace: TactileTrace, slot: str, alignment: Alignment, window: tuple[float, float]
) -> list[Chunk]:
  times = alignment.apply(trace.times)
  assert trace.max_gap is not None
  keep = (times >= window[0]) & (times <= window[1])
  if not keep.any():
    raise ValueError("aligned tactile data does not overlap the session window")
  entity = schema.tactile(slot)
  metadata = Chunk.from_columns(
    entity,
    indexes=[],
    columns=rr.AnyValues.columns(
      rows=[10],
      cols=[20],
      units=["ADC"],
      source_start=[trace.source_start],
      clock_scale=[alignment.scale],
      clock_offset=[alignment.offset],
      max_gap=[trace.max_gap * alignment.scale],
      sync_method=[alignment.method],
      pressure_events=[list(alignment.pressure_events)],
      audio_events=[list(alignment.audio_events)],
      feature_names=[["sum_adc", "max_adc", "nonzero_taxels"]],
    ),
  )
  return [
    metadata,
    *_signals(entity, times[keep], trace.pressure[keep], trace.valid[keep]),
  ]


def state_chunks(
  base: Recording, slot: str, hand: str, times: FloatArray, rows: npt.NDArray[np.int64]
) -> list[Chunk]:
  trace = load_trace(base, schema.tactile(slot))
  if trace is None:
    return []
  values, valid = trace.sample(times)
  entity = schema.state_tactile(hand)
  metadata = Chunk.from_columns(
    entity,
    indexes=[],
    columns=rr.AnyValues.columns(
      slot=[slot],
      rows=[10],
      cols=[20],
      units=["ADC"],
      interpolation=["linear"],
      max_gap=[trace.max_gap],
      feature_names=[["sum_adc", "max_adc", "nonzero_taxels"]],
    ),
  )
  return [metadata, *_signals(entity, times, values, valid, rows)]
