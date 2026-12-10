"""Motion measurement from video: rotary part speeds and high-speed Slo-mo putt/chain tracking.

The original rotary tracking symbols (`polar_maps`, `strip`, `turning`, `symmetry`, `correlations`, `steadiness`,
`Speed`, `measure`) are re-exported here for backwards compatibility.
"""
from __future__ import annotations

from v2s.motion import capture_check, chains, disc, flag, putt
from v2s.motion.capture_check import analyze_timestamps, check_slomo_clip, check_slomo_frames, detect_flicker
from v2s.motion.chains import (
    ChainEnergy,
    PuttOutcome,
    compute_chain_motion_energy,
    determine_outcome,
    project_box_roi,
    rois_from_parts,
)
from v2s.motion.disc import (
    DEFAULT_DISC_DIAMETER_M,
    CirclePose,
    DiscFrame,
    DiscTrack,
    Ellipse2D,
    detect_disc_ellipse,
    disambiguate_and_fit_disc,
    solve_circle_pose,
    track_disc,
)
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
from v2s.motion.putt import analyze_putt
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
    "ChainEnergy",
    "CirclePose",
    "DEFAULT_DISC_DIAMETER_M",
    "DiscFrame",
    "DiscTrack",
    "Ellipse2D",
    "FlagFrame",
    "FlagModel",
    "FlagTrack",
    "PuttOutcome",
    "Speed",
    "SwingFit",
    "analyze_putt",
    "analyze_timestamps",
    "capture_check",
    "chains",
    "check_slomo_clip",
    "check_slomo_frames",
    "compute_chain_motion_energy",
    "correlations",
    "detect_disc_ellipse",
    "detect_flag_in_frame",
    "detect_flicker",
    "determine_outcome",
    "disambiguate_and_fit_disc",
    "disc",
    "fit_damped_swing",
    "flag",
    "locate_flag",
    "measure",
    "polar_maps",
    "project_box_roi",
    "putt",
    "rois_from_parts",
    "seed_flag_from_color",
    "seed_flag_from_pick",
    "solve_circle_pose",
    "steadiness",
    "strip",
    "symmetry",
    "track_disc",
    "track_flag",
    "turning",
]
