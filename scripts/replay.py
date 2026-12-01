"""Replay a Specialist state layer in MuJoCo, or render it to an MP4.

This is kinematic playback of the recorded grippers, not a contact simulation.
Install the optional dependency with ``uv sync --extra replay``.
"""

import os
import tempfile
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation, Slerp

Float64Array = npt.NDArray[np.float64]


@dataclass
class Motion:
  times: Float64Array
  position: Float64Array
  quaternion: Float64Array  # xyzw, as stored in the state layer
  opening: Float64Array

  def __post_init__(self) -> None:
    n = len(self.times)
    arrays = (self.times, self.position, self.quaternion, self.opening)
    if n < 2 or any(not np.isfinite(a).all() for a in arrays):
      raise ValueError("motion needs at least two finite samples")
    if (
      self.times.shape != (n,)
      or self.position.shape != (n, 3)
      or self.quaternion.shape != (n, 4)
      or self.opening.shape != (n,)
      or (np.diff(self.times) <= 0).any()
    ):
      raise ValueError("motion shapes or strictly increasing times are invalid")
    self._rotation = Slerp(self.times, Rotation.from_quat(self.quaternion))

  def sample(self, instant: float) -> tuple[Float64Array, Float64Array, float]:
    if not self.times[0] <= instant <= self.times[-1]:
      raise ValueError("playback time is outside the motion")
    position = np.array(
      [np.interp(instant, self.times, self.position[:, i]) for i in range(3)]
    )
    return (
      position,
      self._rotation(instant).as_quat(),
      float(np.interp(instant, self.times, self.opening)),
    )


def load_state(path: Path, urdf: Path) -> dict[str, Motion]:
  from specialist_dataset import schema
  from specialist_dataset.read import Recording

  if not path.is_file():
    raise ValueError(f"state recording not found: {path}")
  digest = sha256(urdf.read_bytes()).hexdigest()
  motions = {}
  with Recording(path) as recording:
    stored = np.asarray(recording.property(schema.STATE).get("urdf_sha", [])).ravel()
    if stored.size != 1 or str(stored[0]) != digest:
      raise ValueError(
        "state URDF hash differs from the playback URDF; use the same model"
      )
    paths = recording.entity_paths()
    for hand in schema.HANDS:
      if schema.state_pose(hand) not in paths:
        continue
      t, position = recording.values(
        schema.state_pose(hand), schema.POSE_TRANSLATION, 3
      )
      tq, quaternion = recording.values(
        schema.state_pose(hand), schema.POSE_QUATERNION, 4
      )
      ta, opening = recording.scalars(schema.state_opening(hand), 1)
      if not np.array_equal(t, tq) or not np.array_equal(t, ta):
        raise ValueError(f"{hand}: pose and opening times do not match")
      motions[hand] = Motion(t, position, quaternion, opening[:, 0])
  if not motions:
    raise ValueError("recording has no state hand poses; pass a state layer")
  return motions


def frame_times(start: float, end: float, fps: int, speed: float) -> Float64Array:
  if not np.isfinite([start, end, fps, speed]).all() or fps <= 0 or speed <= 0:
    raise ValueError("fps and speed must be positive and finite")
  if end <= start:
    raise ValueError("hands have no shared playback time window")
  steps = int(np.ceil((end - start) * fps / speed))
  return np.minimum(start + np.arange(steps) * speed / fps, end)


class ReplayScene:
  """One independently placed gripper for each hand, with tag-to-base correction."""

  def __init__(
    self,
    motions: dict[str, Motion],
    mjcf: Path,
    width: int = 1280,
    height: int = 720,
    hide_colliders: bool = False,
  ):
    import mujoco

    self.motions = motions
    self.hide_colliders = hide_colliders
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]
    children = []
    for hand in motions:
      child = mujoco.MjSpec.from_file(str(mjcf.resolve()))
      base = child.body("base")
      tag = child.body("base_tag")
      if base is None or tag is None or base.joints:
        raise ValueError("MJCF needs a joint-free base body and a fixed base_tag")
      base.mocap = True
      base.add_site(
        name="hand_marker",
        pos=[0, 0, 0.10],
        size=[0.008, 0, 0],
        rgba=[0.9, 0.2, 0.2, 1] if hand == "left" else [0.2, 0.5, 1, 1],
      )
      spec.attach(child, frame=spec.worldbody.add_frame(), prefix=f"{hand}/")
      children.append(child)  # Keep attached specs alive until compilation.
    positions = np.concatenate([m.position for m in motions.values()])
    low, high = positions.min(axis=0), positions.max(axis=0)
    self.center = (low + high) / 2
    self.distance = max(0.65, float(np.linalg.norm(high - low)) * 1.4 + 0.3)
    spec.worldbody.add_geom(
      name="reference_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      pos=[0, 0, float(low[2] - 0.20)],
      size=[0, 0, 0.05],
      rgba=[0.22, 0.25, 0.30, 1],
      contype=0,
      conaffinity=0,
      group=2,
    )
    spec.worldbody.add_light(pos=[*self.center[:2], float(high[2] + 2)])
    self.model = spec.compile()
    self.model.vis.global_.offwidth = width
    self.model.vis.global_.offheight = height
    self.data = mujoco.MjData(self.model)
    mujoco.mj_forward(self.model, self.data)
    self.seats = {}
    for hand in motions:
      base = self.model.body(f"{hand}/base")
      tag = self.model.body(f"{hand}/base_tag")
      parent = tag.id
      while parent != base.id:
        if parent == 0 or self.model.body_jntnum[parent]:
          raise ValueError("base_tag must be fixed to the gripper base")
        parent = self.model.body_parentid[parent]
      base_data, tag_data = self.data.body(base.id), self.data.body(tag.id)
      world_R_base = base_data.xmat.reshape(3, 3)
      base_R_tag = world_R_base.T @ tag_data.xmat.reshape(3, 3)
      base_t_tag = world_R_base.T @ (tag_data.xpos - base_data.xpos)
      for name in ("left_finger", "right_finger"):
        joint = self.model.joint(f"{hand}/{name}")
        if joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE:
          raise ValueError(f"{hand}/{name} must be a hinge joint")
      self.seats[hand] = (int(base.mocapid[0]), base_R_tag.copy(), base_t_tag.copy())

  def set_time(self, instant: float) -> None:
    import mujoco

    for hand, motion in self.motions.items():
      position, xyzw, opening = motion.sample(instant)
      mocap, base_R_tag, base_t_tag = self.seats[hand]
      world_R_base = Rotation.from_quat(xyzw).as_matrix() @ base_R_tag.T
      self.data.mocap_pos[mocap] = position - world_R_base @ base_t_tag
      quat = Rotation.from_matrix(world_R_base).as_quat()
      self.data.mocap_quat[mocap] = quat[[3, 0, 1, 2]]  # MuJoCo uses wxyz.
      self.data.joint(f"{hand}/left_finger").qpos[0] = opening
      self.data.joint(f"{hand}/right_finger").qpos[0] = -opening
    self.data.time = instant
    mujoco.mj_forward(self.model, self.data)

  def options(self) -> Any:
    import mujoco

    options = mujoco.MjvOption()
    if self.hide_colliders:
      options.geomgroup[0] = 0
    return options

  def camera(self) -> Any:
    import mujoco

    camera = mujoco.MjvCamera()
    camera.lookat[:] = self.center
    camera.distance = self.distance
    camera.azimuth, camera.elevation = 135, -25
    return camera


def publish_video(temporary: Path, output: Path, overwrite: bool) -> None:
  if overwrite:
    temporary.replace(output)
  else:
    # Same-directory hard link atomically refuses a concurrently created output.
    os.link(temporary, output)
    temporary.unlink()


def export_video(
  scene: ReplayScene,
  instants: Float64Array,
  output: Path,
  fps: int,
  width: int,
  height: int,
  overwrite: bool = False,
) -> None:
  import av
  import mujoco

  if output.exists() and not overwrite:
    raise ValueError(f"{output} exists; pass --overwrite to replace it")
  if width <= 0 or height <= 0 or width % 2 or height % 2:
    raise ValueError("video width and height must be positive even numbers")
  output.parent.mkdir(parents=True, exist_ok=True)
  fd, filename = tempfile.mkstemp(
    prefix=output.stem + ".", suffix=".mp4", dir=output.parent
  )
  os.close(fd)
  partial = Path(filename)
  try:
    with mujoco.Renderer(scene.model, height=height, width=width) as renderer:
      with av.open(str(partial), "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        camera = scene.camera()
        options = scene.options()
        for i, instant in enumerate(instants):
          scene.set_time(float(instant))
          renderer.update_scene(scene.data, camera=camera, scene_option=options)
          frame = av.VideoFrame.from_ndarray(renderer.render(), format="rgb24")
          for packet in stream.encode(frame):
            container.mux(packet)
          if i % max(1, fps * 5) == 0:
            print(f"render {i + 1}/{len(instants)}", flush=True)
        for packet in stream.encode():
          container.mux(packet)
    publish_video(partial, output, overwrite)
  finally:
    partial.unlink(missing_ok=True)
  print(f"Wrote {output}")


@dataclass
class Args:
  state: Path
  # Omit to open the desktop viewer; provide an MP4 path for headless export.
  output: Path | None = None
  fps: int = 30
  speed: float = 1.0
  width: int = 1280
  height: int = 720
  # Seconds from the start of the shared state window.
  start: float = 0.0
  duration: float | None = None
  loop: bool = False
  overwrite: bool = False
  # Custom models must be provided as a matching URDF/MJCF pair.
  urdf_path: Path | None = None
  mjcf_path: Path | None = None


def main(args: Args) -> None:
  from specialist_description import get_mjcf_path, get_urdf_path

  if (args.urdf_path is None) != (args.mjcf_path is None):
    raise ValueError("provide both --urdf-path and --mjcf-path for a custom model")
  if not np.isfinite(args.start) or args.start < 0:
    raise ValueError("start must be finite and nonnegative")
  if args.duration is not None and (
    not np.isfinite(args.duration) or args.duration <= 0
  ):
    raise ValueError("duration must be positive and finite")
  if args.loop and args.output is not None:
    raise ValueError("--loop is only available in the desktop viewer")
  if args.output is not None:
    if args.output.suffix.lower() != ".mp4":
      raise ValueError("output must have the .mp4 extension")
    os.environ.setdefault("MUJOCO_GL", "egl")
  elif not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    raise ValueError("no desktop display; use --output replay.mp4 for headless export")
  urdf = args.urdf_path or Path(get_urdf_path("specialist_handheld"))
  mjcf = args.mjcf_path or Path(get_mjcf_path("specialist_handheld"))
  motions = load_state(args.state, urdf)
  start = max(m.times[0] for m in motions.values()) + args.start
  end = min(m.times[-1] for m in motions.values())
  if args.duration is not None:
    end = min(end, start + args.duration)
  instants = frame_times(float(start), float(end), args.fps, args.speed)
  scene = ReplayScene(
    motions, mjcf, args.width, args.height, hide_colliders=args.mjcf_path is None
  )
  print(f"hands={list(motions)}, window=[{start:.3f}, {end:.3f}], speed={args.speed}")
  if args.output is not None:
    export_video(
      scene, instants, args.output, args.fps, args.width, args.height, args.overwrite
    )
    return

  import mujoco.viewer

  scene.set_time(float(start))
  with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
    camera = scene.camera()
    with viewer.lock():
      viewer.cam.lookat[:] = camera.lookat
      viewer.cam.distance = camera.distance
      viewer.cam.azimuth, viewer.cam.elevation = camera.azimuth, camera.elevation
      viewer.opt.geomgroup[:] = scene.options().geomgroup
    began = time.monotonic()
    while viewer.is_running():
      elapsed = (time.monotonic() - began) * args.speed
      if args.loop:
        elapsed %= end - start
      with viewer.lock():
        scene.set_time(float(min(start + elapsed, end)))
      viewer.sync()
      time.sleep(1 / args.fps)


if __name__ == "__main__":
  import tyro

  try:
    main(tyro.cli(Args))
  except (ValueError, FileNotFoundError, FileExistsError) as exc:
    raise SystemExit(str(exc)) from exc
