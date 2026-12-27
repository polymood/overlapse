"""Decide which camera model fits the photos and solve it."""
from collections import namedtuple
from functools import partial

import numpy as np

from ..progress import silent
from .matching import distance, move_point
from .solve_flat import solve_flat
from .solve_panorama import solve_panorama

Solution = namedtuple("Solution", "photos cameras join_quality")

SOLVER_FAILED = ValueError, np.linalg.LinAlgError
UNKNOWN_LENS_GUESSES = [.55, .8, 1.15, 1.7, 2.5]        # times the assumed focal length


def solve_cameras(frames, joins, to_root, used, kind="auto", report=silent, rough=False):
    """kind: "flat", "scenery" or "auto". Appends to `used` the joins that only fit once the cameras are known."""
    solve, solution = _choose_model(frames, to_root, used, kind, report, rough)
    if not rough:
        extra = _joins_left_open(frames, joins, used, solution)
        if extra:                                       # closes loops, such as a full circle
            used += extra
            solution = solve(start=solution.cameras)
    return solution


def _choose_model(frames, to_root, used, kind, report, rough):
    """Returns (solver, solution) of the model that explains the photos better."""
    def solver(function):
        return lambda start=None: Solution(*function(frames, to_root, used, start=start, report=report, rough=rough))

    flat, scenery = solver(solve_flat), solver(solve_panorama)
    if kind == "scenery":
        return scenery, scenery()
    if kind == "flat" or not _camera_only_turned(frames, used):
        return flat, flat()

    as_scenery, as_flat = _attempt(scenery), _attempt(flat)
    if as_scenery is None:
        return flat, as_flat or flat()
    if as_flat is None:
        return scenery, as_scenery
    explained = partial(_share_explained, frames, used)
    # Very narrow "scenery" is what a flat thing looks like when the lens is unknown
    very_narrow = as_scenery.cameras.focal[0] > 2.2 * frames[0].longest
    if very_narrow and explained(as_flat) > .5 or explained(as_scenery) < .9 * explained(as_flat):
        return flat, as_flat
    return scenery, as_scenery


def _attempt(solve):
    try:
        return solve()
    except SOLVER_FAILED:
        return None


def _camera_only_turned(frames, used):
    """True if the joins could come from one camera turning: seen through the lens, each fit is then a rotation."""
    lens_known = all(f.photo.focal_35mm for f in frames)
    off = []
    for zoom in [1.0] if lens_known else UNKNOWN_LENS_GUESSES:
        deviations = []
        for join in used:
            first, second = frames[join.first].lens_matrix(zoom), frames[join.second].lens_matrix(zoom)
            rotation = np.linalg.inv(second) @ join.fits[join.pick] @ first
            rotation /= np.cbrt(np.linalg.det(rotation))
            deviations.append(abs(rotation.T @ rotation - np.eye(3)).max())
        off.append(np.median(deviations))
    return min(off) < (.1 if lens_known else .16)


def _share_explained(frames, used, solution):
    """Share of all matching details a solution puts within about 3 px.
    Unlike the solver's own error figure, this counts what the solver dropped."""
    position = {photo: k for k, photo in enumerate(solution.photos)}
    cameras, hits, total = solution.cameras, 0, 0
    for join in used:
        if len(join.first_points):
            limit = max(3 * frames[join.first].longest / 2048, 1.5)
            spots = cameras.to_world(position[join.first], join.first_points)
            off = cameras.to_image(position[join.second], spots) - join.second_points
            hits += (np.linalg.norm(off, axis=1) < limit).sum()
            total += len(off)
    return hits / max(total, 1)


def _joins_left_open(frames, joins, used, solution):
    """Joins the layout did not use but which agree with the solved cameras."""
    position, cameras = {photo: k for k, photo in enumerate(solution.photos)}, solution.cameras
    in_use, extra = {id(join) for join in used}, []
    for join in joins:
        if id(join) in in_use or join.locked or join.first not in position or join.second not in position:
            continue
        centre = frames[join.first].centre
        spot = cameras.to_world(position[join.first], centre[None])
        expected = cameras.to_image(position[join.second], spot)[0]
        off = [distance(expected, move_point(fit, centre)) for fit in join.fits]
        best = int(np.argmin(off))
        if off[best] < 130 and join.scores[best] > .15:
            join.pick = best
            join.forget_points()
            extra.append(join)
    return extra
