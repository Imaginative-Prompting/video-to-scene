"""General mechanism state-space modeling, continuous collision checking, search, reporting, and track export."""
from .channels import Channel2D, ChannelQuery, PolygonChannel, RasterChannel
from .model import (
    BodySpec,
    ChannelBinding,
    CouplingSpec,
    FollowerSpec,
    JointSpec,
    Mechanism,
    SegmentCheck,
    StateCheck,
    Violation,
)
from .report import render_channel_check, summarize_search, validate_measured_states
from .search import SearchResult, StateSpaceSearch
from .tracks import build_oneshot_sequence, concat_tracks, explode_track, path_to_track, reverse_track

__all__ = [
    "BodySpec",
    "Channel2D",
    "ChannelBinding",
    "ChannelQuery",
    "CouplingSpec",
    "FollowerSpec",
    "JointSpec",
    "Mechanism",
    "PolygonChannel",
    "RasterChannel",
    "SearchResult",
    "SegmentCheck",
    "StateCheck",
    "StateSpaceSearch",
    "Violation",
    "build_oneshot_sequence",
    "concat_tracks",
    "explode_track",
    "path_to_track",
    "render_channel_check",
    "reverse_track",
    "summarize_search",
    "validate_measured_states",
]
