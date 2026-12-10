"""Planar layered-object registration, depth parallax estimation, state tracking, and metric stitching.

General-purpose tools for flat layered mechanisms moved by hand (laser-cut puzzles, sliding drawers, planar
linkages): register every view to a rigid canonical frame in mm, recover recessed layer depths from parallax,
track sliding pins and sliding sheets, and stitch 0.1 mm/px metric rasters.
"""
from __future__ import annotations

from v2s.planar import depth, frame, state, stitch
from v2s.planar.depth import (
    DepthEstimate,
    decompose_homography,
    estimate_focal_from_homographies,
    estimate_layer_depth,
    homography_at_depth,
    pinhole_K,
    view_cos_angle,
)
from v2s.planar.frame import CanonicalFrame, FrameRegistration, PlanarRegistrar, rigid_edge_signal
from v2s.planar.state import (
    PinObservation,
    SlideObservation,
    SlideSpec,
    SlotSpec,
    check_linked_pairs,
    track_sliding_layer,
    track_slot_pin,
)
from v2s.planar.stitch import (
    CHANNEL,
    UNSEEN,
    WALL,
    ClassifiedLayer,
    StitchedLayer,
    classify_layer_wall_channel,
    colorize_classified_map,
    stitch_layer_raster,
    stitch_through_apertures,
)

__all__ = [
    "CHANNEL",
    "CanonicalFrame",
    "ClassifiedLayer",
    "DepthEstimate",
    "FrameRegistration",
    "PinObservation",
    "PlanarRegistrar",
    "SlideObservation",
    "SlideSpec",
    "SlotSpec",
    "StitchedLayer",
    "UNSEEN",
    "WALL",
    "check_linked_pairs",
    "classify_layer_wall_channel",
    "colorize_classified_map",
    "decompose_homography",
    "depth",
    "estimate_focal_from_homographies",
    "estimate_layer_depth",
    "frame",
    "homography_at_depth",
    "pinhole_K",
    "rigid_edge_signal",
    "state",
    "stitch",
    "stitch_layer_raster",
    "stitch_through_apertures",
    "track_sliding_layer",
    "track_slot_pin",
    "view_cos_angle",
]
