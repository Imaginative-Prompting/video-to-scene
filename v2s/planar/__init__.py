"""Planar layered-object registration, depth parallax estimation, state tracking, and metric stitching.

General-purpose tools for flat layered mechanisms moved by hand (laser-cut puzzles, sliding drawers, planar
linkages): register every view to a rigid canonical frame in mm, recover recessed layer depths from parallax,
track sliding pins and sliding sheets, and stitch 0.1 mm/px metric rasters.
"""
from __future__ import annotations

from v2s.planar import clearance, depth, frame, grid, state, stitch
from v2s.planar.clearance import (
    ChannelAuditThresholds,
    ChannelMap,
    ClearanceAuditReport,
    FollowerObservation,
    MissAuditRow,
    audit_follower_clearance,
    channel_clearance_edt,
    local_box_sharpness,
    thresholds_from_observations,
    wall_direction_from_edt,
)
from v2s.planar.grid import (
    GridClassification,
    GridElement,
    GridGeometry,
    classify_orthogonal_grid,
    fit_orthogonal_grid,
    render_grid_overlay,
)
from v2s.planar.depth import (
    DepthEstimate,
    decompose_homography,
    estimate_focal_from_homographies,
    estimate_layer_depth,
    homography_at_depth,
    pinhole_K,
    project_point_between_depths,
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
    "ChannelAuditThresholds",
    "ChannelMap",
    "ClassifiedLayer",
    "ClearanceAuditReport",
    "DepthEstimate",
    "FollowerObservation",
    "FrameRegistration",
    "GridClassification",
    "GridElement",
    "GridGeometry",
    "MissAuditRow",
    "PinObservation",
    "PlanarRegistrar",
    "SlideObservation",
    "SlideSpec",
    "SlotSpec",
    "StitchedLayer",
    "UNSEEN",
    "WALL",
    "audit_follower_clearance",
    "channel_clearance_edt",
    "check_linked_pairs",
    "classify_layer_wall_channel",
    "classify_orthogonal_grid",
    "clearance",
    "colorize_classified_map",
    "decompose_homography",
    "depth",
    "estimate_focal_from_homographies",
    "estimate_layer_depth",
    "fit_orthogonal_grid",
    "frame",
    "grid",
    "homography_at_depth",
    "local_box_sharpness",
    "pinhole_K",
    "project_point_between_depths",
    "render_grid_overlay",
    "rigid_edge_signal",
    "state",
    "stitch",
    "stitch_layer_raster",
    "stitch_through_apertures",
    "thresholds_from_observations",
    "track_sliding_layer",
    "track_slot_pin",
    "view_cos_angle",
    "wall_direction_from_edt",
]
