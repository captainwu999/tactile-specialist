"""A fixed-scale ADC pressure image shared by MuJoCo desktop and MP4 replay."""

import cv2
import numpy as np
import numpy.typing as npt
from specialist_dataset.tactile import TactileTrace


class PressurePanel:
  def __init__(self, trace: TactileTrace, label: str = "Tactile") -> None:
    self.trace = trace
    self.label = label
    finite = trace.pressure[np.isfinite(trace.pressure)]
    self.maximum = max(1.0, float(finite.max())) if finite.size else 1.0

  def image(self, instant: float, width: int = 320) -> npt.NDArray[np.uint8]:
    """Row 1 is at the top, column 1 at the left, with one scale per trace."""
    width = max(160, int(width))
    grid_height = (width - 16) // 2
    image = np.full((grid_height + 72, width, 3), 22, dtype=np.uint8)
    values, valid = self.trace.sample(np.array([instant]))
    title = f"{self.label} 10x20 | ADC"
    cv2.putText(
      image,
      title,
      (8, 18),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.45,
      (235, 235, 235),
      1,
      cv2.LINE_AA,
    )
    if valid[0]:
      pressure = values[0]
      scaled = np.rint(np.clip(pressure / self.maximum, 0, 1) * 255).astype(np.uint8)
      colors = cv2.cvtColor(
        cv2.applyColorMap(scaled, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB
      )
      image[28 : 28 + grid_height, 8 : width - 8] = cv2.resize(
        colors, (width - 16, grid_height), interpolation=cv2.INTER_NEAREST
      )
      status = f"sum {pressure.sum():.0f}  max {pressure.max():.0f}"
    else:
      status = f"t {instant:.3f}s"
      cv2.putText(
        image,
        "NO TACTILE DATA",
        (12, 50 + grid_height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
      )
    cv2.putText(
      image,
      status,
      (8, grid_height + 46),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.43,
      (230, 230, 230),
      1,
      cv2.LINE_AA,
    )
    bar = np.tile(np.arange(256, dtype=np.uint8), (5, 1))
    colored_bar = cv2.cvtColor(
      cv2.applyColorMap(bar, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB
    )
    image[-15:-10, 8 : width - 8] = cv2.resize(colored_bar, (width - 16, 5))
    cv2.putText(
      image,
      f"0 - {self.maximum:.0f} ADC",
      (8, image.shape[0] - 1),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.3,
      (230, 230, 230),
      1,
    )
    return image
