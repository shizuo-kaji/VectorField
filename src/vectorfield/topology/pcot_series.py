"""Runs and transitions of sampled, independently witnessed PCOT states."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from types import MappingProxyType
from typing import Literal

from .disk_distance import _root_type, marked_distance
from .disk_pcot import DiskPCOT
from .planar_cot import PlanarNode, parse_planar_word

Time = int | float | Fraction


@dataclass(frozen=True)
class PCOTFrame:
    """One measured carrier, rooted ordinary word, or diagnosed gap at a known time.

    The convention identifies the producer, root/cut, orientation, and energy
    units and origin as applicable. It is part of the state identity.
    """

    time: Time
    series_id: str
    convention: str
    value: DiskPCOT | PlanarNode | None = None
    failure: str | None = None

    def __post_init__(self):
        if isinstance(self.time, bool) or not isinstance(self.time, Real):
            raise TypeError("time must be a finite integer, float or Fraction")
        if isinstance(self.time, Integral):
            object.__setattr__(self, "time", int(self.time))
        elif not isinstance(self.time, Fraction):
            time = float(self.time)
            if not math.isfinite(time):
                raise ValueError("time must be finite")
            object.__setattr__(self, "time", time)
        for label in (self.series_id, self.convention):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("series_id and convention must be nonempty strings")
        if self.value is None:
            if not isinstance(self.failure, str) or not self.failure.strip():
                raise ValueError("a missing frame must have a failure reason")
        elif self.failure is not None:
            raise ValueError("a successful frame cannot also have a failure reason")
        elif not isinstance(self.value, DiskPCOT) and not (
            isinstance(self.value, PlanarNode) and self.value.kind == "root"
        ):
            raise ValueError("a successful frame needs a DiskPCOT or complete rooted PlanarNode")


@dataclass(frozen=True)
class StateObservation:
    time: Time
    series_id: str
    convention: str
    state_id: int | None
    failure: str | None
    distance_from_previous: Fraction | None
    distance_failure: str | None


@dataclass(frozen=True)
class StateRun:
    series_id: str
    state_id: int
    first_time: Time
    last_time: Time
    samples: int


@dataclass(frozen=True)
class PCOTSummary:
    """IDs index representative states in first-observation order."""

    states: tuple[DiskPCOT | PlanarNode, ...]
    observations: tuple[StateObservation, ...]
    runs: tuple[StateRun, ...]
    transitions: Mapping[tuple[int, int], int]


def summarize_pcot_series(
    frames: Iterable[PCOTFrame], *, state: Literal["pcot", "cot"] = "pcot",
    min_samples: int = 1, distances: bool = False,
) -> PCOTSummary:
    """Process frames once, with separate cursors for interleaved series.

    PCOT identity is exact boundary-rooted height-tree isomorphism including
    orientation and physical energy origin, up to regular subdivision. COT
    identity compares complete normalized rooted words. min_samples restricts
    transition counts to directly adjacent eligible runs; all runs and gaps
    are retained. Optional exact distances use the marked-disk solver.
    """
    if state not in ("pcot", "cot"):
        raise ValueError("state must be 'pcot' or 'cot'")
    if type(min_samples) is not int or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if distances and state != "pcot":
        raise ValueError("marked distances require PCOT states")
    types = {}  # Shared integer labels for height-rooted subtree isomorphism.
    state_ids = {}
    states = []
    observations = []
    runs = []
    transitions = Counter()
    previous = {}
    active = {}
    incoming = {}
    for frame in frames:
        if not isinstance(frame, PCOTFrame):
            raise TypeError("expected PCOTFrame observations")
        series = frame.series_id
        last = previous.get(series)
        if last is not None and frame.time <= last.time:
            raise ValueError(f"times in series {series!r} must be strictly increasing")
        previous[series] = frame
        value = frame.value
        failure = frame.failure
        if state == "pcot" and isinstance(value, PlanarNode):
            failure = "ordinary COT lacks a witnessed disk carrier and exact energy heights"
            value = None
        if value is None:
            active.pop(series, None)
            observations.append(StateObservation(
                frame.time, series, frame.convention, None, failure, None, None
            ))
            continue
        if state == "pcot":
            key = (frame.convention, value.orientation, value.heights[value.boundary],
                   _root_type(value, types))
        else:
            if isinstance(value, DiskPCOT):
                value = parse_planar_word(value.decode_boundary_cut_word())
            key = (frame.convention, value.word())
        index = state_ids.setdefault(key, len(states))
        if index == len(states):
            states.append(value)
        run_id = active.get(series)
        if last is not None and last.convention != frame.convention:
            run_id = None
        distance = distance_failure = None
        if distances and run_id is not None:
            if value.orientation != last.value.orientation:
                distance_failure = "marked distances require matching time orientations"
            else:
                distance = (Fraction(0) if index == runs[run_id].state_id
                            else marked_distance(last.value, value))
        observations.append(StateObservation(
            frame.time, series, frame.convention, index, None, distance, distance_failure
        ))
        if run_id is not None and runs[run_id].state_id == index:
            old = runs[run_id]
            run = StateRun(series, index, old.first_time, frame.time, old.samples + 1)
            runs[run_id] = run
        else:
            incoming[series] = (runs[run_id].state_id if run_id is not None
                                and runs[run_id].samples >= min_samples else None)
            active[series] = len(runs)
            run = StateRun(series, index, frame.time, frame.time, 1)
            runs.append(run)
        if run.samples == min_samples and incoming[series] is not None:
            transitions[incoming[series], index] += 1
    return PCOTSummary(tuple(states), tuple(observations), tuple(runs),
                       MappingProxyType(dict(transitions)))
