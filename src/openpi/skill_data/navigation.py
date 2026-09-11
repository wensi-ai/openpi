"""Geometry and configurable navigation completion; no simulator imports."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NavigationCriteria:
    max_distance_m: float
    max_heading_error_rad: float
    max_speed_m_s: float
    max_yaw_rate_rad_s: float
    hold_frames: int

    def __post_init__(self):
        values = (self.max_distance_m, self.max_heading_error_rad, self.max_speed_m_s, self.max_yaw_rate_rad_s)
        if any(not math.isfinite(v) or v < 0 for v in values) or self.hold_frames < 1:
            raise ValueError("Thresholds must be finite/nonnegative and hold_frames positive")


def geometry(base_position, base_quaternion, target_position):
    """Planar distance and heading to object center; assumes robot forward is +X.

    Quaternion order is xyzw. This is an approach proxy, not reachability proof.
    """
    x, y, z, w = base_quaternion
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy = target_position[0] - base_position[0], target_position[1] - base_position[1]
    error = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
    return {"distance_m": math.hypot(dx, dy), "heading_error_rad": abs(error), "base_yaw_rad": yaw}


class NavigationMonitor:
    """Checks consecutive recorded frames; reset for every new planner command."""

    def __init__(self, criteria):
        self.criteria = criteria
        self.reset()

    def reset(self):
        self.count = 0
        self.previous_frame = None

    def update(self, sample):
        c = self.criteria
        keys = ("distance_m", "heading_error_rad", "speed_m_s", "yaw_rate_rad_s")
        values = [sample.get(k, float("nan")) for k in keys]
        valid = all(math.isfinite(v) and v >= 0 for v in values)
        within = valid and all(v <= limit for v, limit in zip(values, (
            c.max_distance_m, c.max_heading_error_rad, c.max_speed_m_s, c.max_yaw_rate_rad_s)))
        frame = sample["frame"]
        if self.previous_frame is not None and frame != self.previous_frame + 1:
            self.count = 0
        self.count = self.count + 1 if within else 0
        self.previous_frame = frame
        return {"status": "unknown" if not valid else "success" if self.count >= c.hold_frames else "running",
                "within_thresholds": within, "consecutive_frames": self.count}
