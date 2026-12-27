"""One arrangement of all photos that makes as many joins as possible agree.

The layout grows photo by photo. Several arrangements are kept alive (a beam search), and a new photo is judged
against every photo already placed, so one wrong repeat has to fool several overlaps at once.
"""
from dataclasses import dataclass

import numpy as np

from .matching import distance, move_point

LOWEST_SCORE = .05
LOCKED_SCORE, LOCKED_TRUST = 5.0, 10.0
SAME_SPOT = 30              # px: two positions this close are the same arrangement
AGREES_WITHIN = 45          # px: a join supports a position this close to where it would put the photo
DRIFT = 60                  # px: chaining many joins adds up to small errors like this


@dataclass
class _Layout:
    score: float
    to_root: dict           # photo -> homography into the first placed photo
    trail: tuple            # rounded positions, to recognise equal layouts


def choose_layout(frames, joins, beam_width=60):
    """Returns (photo -> homography into a common plane, joins in use) and sets `pick` and `lead` on those joins."""
    fits, trust = _weigh_joins(joins)
    neighbours = {i: [j for j in range(len(frames)) if (i, j) in fits] for i in range(len(frames))}
    group = _largest_group(neighbours)
    if len(group) < 2:
        raise ValueError("The photos do not seem to overlap. Check that neighbouring photos share at least a third.")

    root = max(group, key=lambda i: sum(trust[i, j] for j in neighbours[i]))
    layouts, placed = [_Layout(0.0, {root: np.eye(3)}, ())], {root}
    while len(placed) < len(group):
        waiting = [i for i in group - placed if any(j in placed for j in neighbours[i])]
        photo = max(waiting, key=lambda i: max(trust[j, i] for j in neighbours[i] if j in placed))
        beside = [j for j in neighbours[photo] if j in placed]
        grown = _place(photo, beside, layouts, frames, fits, trust)
        layouts = _best_different(grown, beam_width)
        placed.add(photo)

    to_root = layouts[0].to_root
    return to_root, _joins_in_use(to_root, frames, joins)


def _weigh_joins(joins):
    """fits[i, j]: (score, homography i -> j) in both directions. trust[i, j]: how much a join may decide."""
    fits, trust = {}, {}
    for join in joins:
        i, j = join.photos
        if join.locked:
            weight, options = LOCKED_TRUST, [(LOCKED_SCORE, join.fits[join.pick])]
        else:
            # A look-alike elsewhere also scores well, but rarely much better than its own alternatives.
            # Neighbours in shooting order are the likeliest true overlaps.
            best, runner_up = (sorted(join.scores, reverse=True) + [0])[:2]
            by_order = {1: 1.0, 2: .7}.get(abs(i - j), .3)
            weight = by_order * (.03 + max(best - runner_up, 0))
            options = [(score, fit) for score, fit in zip(join.scores, join.fits) if score > LOWEST_SCORE]
        trust[i, j] = trust[j, i] = weight
        if options:
            fits.setdefault((i, j), []).extend(options)
            fits.setdefault((j, i), []).extend((score, np.linalg.inv(fit)) for score, fit in options)
    return fits, trust


def _largest_group(neighbours):
    """Largest set of photos connected through joins."""
    left, groups = set(neighbours), []
    while left:
        waiting, group = [next(iter(left))], set()
        while waiting:
            photo = waiting.pop()
            if photo not in group:
                group.add(photo)
                waiting += neighbours[photo]
        groups.append(group)
        left -= group
    return max(groups, key=len)


def _place(photo, beside, layouts, frames, fits, trust):
    """Every layout, extended by every position its placed neighbours suggest for the photo."""
    centre = frames[photo].centre
    ways = [(score * trust[i, photo], i, np.linalg.inv(fit)) for i in beside for score, fit in fits[i, photo]]
    ways.sort(key=lambda way: -way[0])
    # Where each neighbour's middle should appear in the new photo, according to their joins
    expected = {i: [(score, move_point(fit, frames[i].centre)) for score, fit in fits[i, photo]] for i in beside}

    grown = []
    for layout in layouts:
        from_root, tried = np.linalg.inv(layout.to_root[ways[0][1]]), []
        for _, neighbour, fit in ways:
            to_root = layout.to_root[neighbour] @ fit
            spot = move_point(from_root @ to_root, centre)
            if any(distance(spot, other) < SAME_SPOT for other in tried):
                continue
            tried.append(spot)
            score, into_photo = layout.score, np.linalg.inv(to_root)
            for i in beside:
                actual = move_point(into_photo @ layout.to_root[i], frames[i].centre)
                support = max((s for s, wanted in expected[i] if abs(actual - wanted).max() < AGREES_WITHIN), default=0)
                best_possible = max(s for s, _ in expected[i])
                score += (support - .5 * best_possible) * trust[i, photo]
            normalised = to_root / np.cbrt(np.linalg.det(to_root))
            trail = layout.trail + tuple((spot // 40).astype(int))
            grown.append(_Layout(score, {**layout.to_root, photo: normalised}, trail))
    return grown


def _best_different(layouts, count):
    """The best layouts, counting those with the same last few positions only once."""
    kept, seen = [], set()
    for layout in sorted(layouts, key=lambda l: -l.score):
        recent = layout.trail[-12:]
        if recent not in seen:
            seen.add(recent)
            kept.append(layout)
        if len(kept) >= count:
            break
    return kept


def _joins_in_use(to_root, frames, joins):
    """Joins that agree with the layout, each set to its agreeing fit."""
    used = []
    for join in joins:
        if join.first not in to_root or join.second not in to_root:
            continue
        centre = frames[join.first].centre
        actual = move_point(np.linalg.inv(to_root[join.second]) @ to_root[join.first], centre)
        off = [distance(actual, move_point(fit, centre)) for fit in join.fits]
        # Positions drift along the chain of joins, so nearness only shortlists; the score decides
        best = int(np.argmax([score - o / 400 if o < DRIFT else -9 for score, o in zip(join.scores, off)]))
        if join.locked or off[best] < DRIFT:
            if not join.locked:
                join.pick = best
            others = [score for k, score in enumerate(join.scores) if k != join.pick]
            join.lead = join.scores[join.pick] - max(others, default=0)
            used.append(join)
    return used
