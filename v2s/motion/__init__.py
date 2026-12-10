"""Motion measurement from video: rotary part speeds and high-speed Slo-mo putt/chain tracking.

The original rotary tracking symbols (`polar_maps`, `strip`, `turning`, `symmetry`, `correlations`, `steadiness`,
`Speed`, `measure`) are re-exported here for backwards compatibility.
"""
from __future__ import annotations

from v2s.motion import capture_check, flag
from v2s.motion.capture_check import analyze_timestamps, check_slomo_clip, check_slomo_frames, detect_flicker
from v2s.motion.flag import (
    FlagFrame,
    FlagModel,
    FlagTrack,
    SwingFit,
    detect_flag_in_frame,
    fit_damped_swing,
    locate_flag,
    seed_flag_from_color,
    seed_flag_from_pick,
    track_flag,
)
from v2s.motion.rotary import (
    Speed,
    correlations,
    measure,
    polar_maps,
    steadiness,
    strip,
    symmetry,
    turning,
)

__all__ = [
    "FlagFrame",
    "FlagModel",
    "FlagTrack",
    "Speed",
    "SwingFit",
    "analyze_timestamps",
    "capture_check",
    "check_slomo_clip",
    "check_slomo_frames",
    "correlations",
    "detect_flag_in_frame",
    "detect_flicker",
    "fit_damped_swing",
    "flag",
    "locate_flag",
    "measure",
    "polar_maps",
    "seed_flag_from_color",
    "seed_flag_from_pick",
    "steadiness",
    "strip",
    "symmetry",
    "track_flag",
    "turning",
]
