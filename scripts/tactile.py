"""Convert a tactile CSV to an aligned RRD, including without a video capture."""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import tyro
from specialist_dataset.tactile import read_csv

from specialist.loader.tactile_sync import resolve_alignment
from specialist.record.base import write_base_recording
from specialist.record.tactile import base_chunks


@dataclass
class Args:
  csv: Path
  output: Path
  # An audio-bearing original capture; unnecessary with explicit anchors/offset.
  audio: Path | None = None
  slot: str = "cam00"
  # Seconds from the CSV's first sample and the camera session's zero.
  pressure_events: tuple[float, ...] = ()
  audio_events: tuple[float, ...] = ()
  offset: float | None = None
  overwrite: bool = False


def main(args: Args) -> None:
  if not args.slot or "/" in args.slot:
    raise ValueError("slot must be a single camera name, such as cam00")
  if args.output.exists() and not args.overwrite:
    raise FileExistsError(f"{args.output} exists; pass --overwrite to replace it")
  trace = read_csv(args.csv)
  alignment = resolve_alignment(
    trace, args.audio, args.pressure_events, args.audio_events, args.offset
  )
  times = alignment.apply(trace.times)
  chunks = base_chunks(trace, args.slot, alignment, (float(times[0]), float(times[-1])))
  args.output.parent.mkdir(parents=True, exist_ok=True)
  # Unique staging and a hard link keep interrupted/retried writers consistent.
  with tempfile.TemporaryDirectory(
    dir=args.output.parent, prefix="tactile-"
  ) as temporary:
    staged = Path(temporary) / "tactile.rrd"
    write_base_recording(staged, args.csv.stem, [], chunks)
    if args.overwrite:
      staged.replace(args.output)
    else:
      os.link(staged, args.output)
  print(f"samples={len(trace.times)}, shape=10x20, units=ADC")
  print(
    f"t_session={alignment.scale:.9f}*t_csv{alignment.offset:+.6f}s ({alignment.method})"
  )
  print(f"Wrote {args.output}")


if __name__ == "__main__":
  try:
    main(tyro.cli(Args))
  except (ValueError, FileNotFoundError, FileExistsError) as exc:
    raise SystemExit(str(exc)) from exc
