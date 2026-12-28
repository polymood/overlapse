"""One stitching job from photos to files, without any window. The app and the command line both drive this.

    load -> align -> (adjust joins, outline, raised areas) -> build -> (adjust colour, holes) -> export
"""
import pickle
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path

import cv2
import numpy as np

from .alignment.background import guess_background, subject_mask, to_lab
from .alignment.cameras import FlatCameras, PanoramaCameras
from .alignment.features import detect_features
from .alignment.frames import load_frames, smaller_frame
from .alignment.layout import choose_layout
from .alignment.matching import Join, distance, find_joins, match_along, move_point
from .alignment.solve import SOLVER_FAILED, Solution, solve_cameras
from .alignment.solve_flat import solve_flat
from .draft import BACKGROUND, SUBJECT, make_draft, photo_footprints
from .edges import crop_corners, guess_corners, snap_to_edges
from .export import ExportOptions, planned_files, write_files
from .focus import merge_focus
from .gpu import default_gpu
from .outline import Outline
from .photos import find_photos, save_picture
from .progress import portion, silent
from .rendering.cutouts import Cut, find_hole, find_shape
from .rendering.picture import Picture
from .rendering.plan import RenderPlan
from .rendering.tone import Tone

SHAPE_ROOM = 40             # px around the outline when the object's own shape is cut out
DEFAULT_TRIM = 1.3
MERGED_FOLDER = "focus merged"
SMALLEST_CUT = 25           # square px at working size
# What undo brings back: things the user set, and what was worked out from them
EDITS = ("kind", "background", "background_tolerance", "background_confirmed", "mode", "trim", "outline", "raised",
         "keep_whole", "holes", "cuts", "tone")
WORKED_OUT = "marks_outline", "cameras", "placed", "placed_frames", "join_quality", "draft"
MANY_REPEATS = 30           # more repeats than this per photo: a grid of identical parts


@dataclass(eq=False)
class EditState:
    edits: bytes                # EDITS, pickled: a copy that later changes cannot reach, and easy to compare
    worked_out: tuple           # WORKED_OUT, which are replaced and never changed
    picture: object


class Project:
    def __init__(self, gpu=None):
        self.gpu = gpu or default_gpu()
        self._reset()

    def _reset(self):
        # photos
        self.paths, self.frames = [], []
        self.turns = {}                     # path -> quarter turns asked for by the user
        self.kind = "auto"                  # auto, flat or scenery
        self.background = []                # Lab colours
        self.background_tolerance = 1.0
        self.background_confirmed = False   # set by the user, so never dropped
        self._background_checked = False    # a rough stitch has seen whether the guess hides anything
        self._matched_early = None          # (settings, joins) of full matching already done by the rough stitch
        self.locked_fits = {}               # join key -> homography chosen by the user
        self._forget_alignment()
        # result
        self.trim = DEFAULT_TRIM
        self.tone, self.export_options = Tone(), ExportOptions()

    def _forget_alignment(self):
        self.alignment = object()           # another one with every alignment, for telling them apart
        self.joins, self.joins_in_use, self.join_quality = [], [], {}
        self.placed, self.placed_frames, self.cameras = [], [], None
        self.draft = self.outline = None
        self.mode = "edges"                 # edges, shape or crop
        self.raised = []                    # Outlines at their own height
        self.keep_whole = []                # fractions (left, right, top, bottom) seams avoid
        self.holes = []                     # (x, y, radius) at working size
        self.cuts = []                      # Cuts at working size
        self.marks_outline = None           # the outline `keep_whole`, `holes` and `cuts` were placed in
        self.picture = self.preview = None

    @property
    def is_aligned(self):
        return self.cameras is not None

    @property
    def is_scenery(self):
        return isinstance(self.cameras, PanoramaCameras)

    def snapshot(self):
        """Returns a function that puts everything back as it is now."""
        state = {name: list(value) if isinstance(value, list) else value for name, value in vars(self).items()}
        joins = [(join, dict(vars(join), fits=list(join.fits), scores=list(join.scores))) for join in self.joins]

        def restore():
            vars(self).clear()
            vars(self).update(state)
            for join, values in joins:
                vars(join).update(values)
        return restore

    def edit_state(self):
        """What the user set since the photos were aligned, for undo."""
        return EditState(pickle.dumps([getattr(self, name) for name in EDITS]),
                         tuple(getattr(self, name) for name in WORKED_OUT), self.picture)

    def restore_edits(self, state):
        vars(self).update(zip(EDITS, pickle.loads(state.edits)), picture=state.picture)
        vars(self).update(zip(WORKED_OUT, state.worked_out))
        if self.picture is not None:
            self.develop()

    # ================================================================ photos
    def load(self, paths, report=silent):
        paths = [str(p) for p in find_photos(paths)]
        if not paths:
            raise ValueError("No photos there (JPG, PNG, TIFF, WebP, or a ZIP of those).")
        kept = dict(turns={path: turn for path, turn in self.turns.items() if path in paths},
                    kind=self.kind, export_options=self.export_options)
        frames = load_frames(paths, report, kept["turns"])
        self._reset()
        vars(self).update(kept, paths=paths, frames=frames, background=guess_background(frames))

    def merge_focus(self, numbers, report=silent):
        """Replace shots of one spot, each focused differently, by one that is sharp all over. The files stay."""
        shots = [Path(self.paths[i]) for i in numbers]
        merged = shots[0].parent / MERGED_FOLDER / f"{shots[0].stem}-merged.png"
        for number in count(2):                 # an earlier one may be in use by a saved project
            if not merged.exists():
                break
            merged = merged.with_name(f"{shots[0].stem}-merged-{number}.png")
        save_picture(merged, merge_focus(shots, portion(report, 0, .7)))
        self.turns[str(merged)] = self.turns.get(self.paths[numbers[0]], 0)
        paths = [path for i, path in enumerate(self.paths) if i not in numbers[1:]]
        paths[paths.index(self.paths[numbers[0]])] = str(merged)
        self.load(paths, portion(report, .7, .3))

    def turn_photos(self, numbers, quarter_turns):
        """Turn single photos clockwise. Anything already aligned is void after this."""
        for i in numbers:
            frame, photo = self.frames[i], self.frames[i].photo
            frame.image = np.ascontiguousarray(np.rot90(frame.image, -quarter_turns))
            if quarter_turns % 2:
                photo.width, photo.height = photo.height, photo.width
            photo.turn = self.turns[self.paths[i]] = (photo.turn + quarter_turns) % 4
        self._forget_alignment()
        self.locked_fits = {}

    def add_background_at(self, number, x, y):
        """Take the colour around a spot in a photo as background."""
        lab = to_lab(self.frames[number].image, 8)
        row, column = min(int(y / 8), lab.shape[0] - 1), min(int(x / 8), lab.shape[1] - 1)
        around = lab[max(0, row - 2):row + 3, max(0, column - 2):column + 3].reshape(-1, 3)
        self.background = self.background + [np.median(around, 0).tolist()]
        self.background_confirmed = True

    def clear_background(self):
        self.background, self.background_confirmed = [], True

    def background_in(self, number):
        """True where a photo shows background."""
        return subject_mask(self.frames[number].image, self.background, self.background_tolerance) == 0

    # ================================================================ rough stitch
    def rough_stitch(self, report=silent):
        """Quick stitch from small copies, to show within seconds. Changes no result, except that it drops a guessed
        background which turns out to hide real parts of the picture.
        Returns (BGR picture, photo outlines in it, photo numbers)."""
        self._matched_early = None
        frames, solution = self._try_rough(self.background, report)
        if self.background and not self.background_confirmed:
            failed = isinstance(solution, Exception)
            scenery = not failed and isinstance(solution.cameras, PanoramaCameras)
            if failed or scenery or len(solution.photos) < len(frames):
                other_frames, other = self._try_rough([], report)
                better = not isinstance(other, Exception) and (
                    failed or scenery or len(other.photos) > len(solution.photos))
                if better:
                    self.background, frames, solution = [], other_frames, other
        self._background_checked = True
        if isinstance(solution, Exception):
            raise solution
        placed = [frames[i] for i in solution.photos]
        draft = make_draft(placed, solution.cameras, 3000)
        report(1.0, "Rough stitch")
        return draft.image, photo_footprints(placed, solution.cameras, draft), solution.photos

    def _try_rough(self, background, report):
        """(frames used, Solution or the exception that stopped it)."""
        note = "Rough stitch"
        frames = [smaller_frame(frame, 800) for frame in self.frames]
        detect_features(frames, background, self.background_tolerance, portion(report, 0, .3, note), limit=2500)
        if np.median([len(frame.repeats) for frame in frames]) > MANY_REPEATS:
            # Grids of identical parts fold up when matched small. Do the real matching now; align() reuses it.
            closer = "Repeating pattern, so matching takes a closer look…"
            frames, self._matched_early = self.frames, None
            detect_features(frames, background, self.background_tolerance, portion(report, .3, .2, closer))
            joins = find_joins(frames, self.gpu, portion(report, .5, .3, closer))
            self._matched_early = self._matching_settings(background), joins
        else:
            joins = find_joins(frames, self.gpu, portion(report, .3, .5, note), partners=4)
        try:
            if len(frames) == 1:
                return frames, _only_photo(frames[0])
            to_root, used = choose_layout(frames, joins)
            return frames, solve_cameras(frames, joins, to_root, used, self.kind, portion(report, .8, .1, note), rough=True)
        except SOLVER_FAILED as error:
            return frames, error

    def _matching_settings(self, background):
        return list(self.paths), dict(self.turns), self.background_tolerance, list(background)

    # ================================================================ alignment
    def align(self, report=silent):
        self.picture = self.draft = None
        if self.background and not self.background_confirmed and not self._background_checked:
            try:
                self.rough_stitch()
            except ValueError:
                pass
        early, self._matched_early = self._matched_early, None
        if early and early[0] == self._matching_settings(self.background):
            self.joins = early[1]
            for join in self.joins:
                join.forget_points()
        else:
            detect_features(self.frames, self.background, self.background_tolerance, portion(report, 0, .25))
            self.joins = find_joins(self.frames, self.gpu, portion(report, .25, .5))
        self._add_missing_neighbours()
        self._restore_locked_joins()
        self.solve(portion(report, .75, .25))

    def _add_missing_neighbours(self):
        """Neighbours without any match still get an entry, so they can be joined by hand."""
        found = {join.photos for join in self.joins}
        neighbours = [(i, i + 1) for i in range(len(self.frames) - 1)]
        self.joins += [Join(i, j, [np.eye(3)], [0.0]) for i, j in neighbours if (i, j) not in found]
        self.joins.sort(key=lambda join: join.photos)

    def solve(self, report=silent):
        """Choose a layout and work out the cameras. Needed again after a join was changed by hand."""
        if len(self.frames) == 1:
            used = []
            self.placed, self.cameras, self.join_quality = _only_photo(self.frames[0])
        else:
            picks = [join.pick for join in self.joins]
            to_root, used = choose_layout(self.frames, self.joins)
            for join, pick in zip(self.joins, picks):
                if join.pick != pick:
                    join.forget_points()
            self.placed, self.cameras, self.join_quality = solve_cameras(
                self.frames, self.joins, to_root, used, self.kind, report)
        self.joins_in_use, self.alignment = used, object()
        self.keep_whole, self.holes, self.cuts, self.marks_outline = [], [], [], None
        self.raised, self.picture = [], None
        self.placed_frames = [self.frames[i] for i in self.placed]
        self.draft = make_draft(self.placed_frames, self.cameras)
        self._find_outline()

    def draft_footprints(self):
        """Outline of every placed photo in the draft, as (points, photo number)."""
        return [(points, self.placed[k]) for points, k in photo_footprints(self.placed_frames, self.cameras, self.draft)]

    # ---- joins changed by hand
    def lock_join(self, join, pick):
        join.pick, join.locked = pick, True
        join.forget_points()
        self.locked_fits[self._join_key(join)] = join.fits[pick].tolist()

    def unlock_join(self, join):
        join.locked = False
        join.forget_points()
        self.locked_fits.pop(self._join_key(join), None)

    def snap_join(self, join, rough_fit):
        """Improve a fit that was placed by hand. Returns the number of matching details, 0 if it found none;
        otherwise the improved fit is added to the join as its last one."""
        first, second = self.frames[join.first], self.frames[join.second]
        _, _, fit, agreeing = match_along(first, second, rough_fit, (70, 25, 8), similar=.75, distinct=.95)
        if agreeing < 15:
            return 0
        join.fits.append(fit / fit[2, 2])
        join.scores.append(0.0)
        return agreeing

    def _join_key(self, join):
        return "|".join(Path(self.paths[i]).name for i in join.photos)

    def _restore_locked_joins(self):
        for join in self.joins:
            fit = self.locked_fits.get(self._join_key(join))
            if fit is None:
                continue
            fit, centre = np.array(fit), self.frames[join.first].centre
            off = [distance(move_point(fit, centre), move_point(known, centre)) for known in join.fits]
            if min(off) < 25:
                join.pick = int(np.argmin(off))
            else:
                join.fits.append(fit)
                join.scores.append(0.0)
                join.pick = len(join.fits) - 1
            join.locked = True
            join.forget_points()

    # ================================================================ outline
    def _find_outline(self):
        """An object on a background gets its edges found; anything else is cropped to the part without gaps."""
        background, subject = (self.draft.seen == BACKGROUND).sum(), (self.draft.seen == SUBJECT).sum()
        if not self.is_scenery and .02 * subject < background < .9 * subject:
            self.mode = "edges"
            self.outline = Outline(guess_corners(self.draft), trim=self.trim)
            self.snap_outline()
            if sorted(self.outline.quality.values())[1] > .75:          # three good edges are enough
                return
        self.mode = "crop"
        self.crop(False)

    def crop(self, everything):
        self._set_corners(crop_corners(self.draft, everything), trim=0.0)

    def snap_outline(self, reach=130):
        """Move the outline onto the object's edges. reach: how far to look, in working-size px."""
        self.picture = None
        self.outline.trim = self._active_trim()
        if self.mode == "edges":
            self.outline = snap_to_edges(self.placed_frames, self.cameras, self.outline, reach)

    def set_mode(self, mode):
        self.mode = mode
        self._set_corners(self.outline.corners, trim=0.0)

    def set_trim(self, trim):
        self.trim, self.picture = trim, None
        self.outline.trim = self._active_trim()

    def move_corner(self, number, draft_pixel):
        corners = np.array(self.outline.corners, float)
        corners[number] = self.draft.to_world(draft_pixel)
        self._set_corners(corners, self._active_trim())

    def straighten(self, degrees):
        """Turn the crop frame by a small angle around its middle."""
        corners, angle = np.asarray(self.outline.corners, float), np.radians(degrees)
        middle = corners.mean(0)
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        self._set_corners((corners - middle) @ turn.T + middle, trim=0.0)

    def turn_result(self, quarter_turns=1):
        """Turn the result clockwise."""
        self.outline, self.picture = self.outline.turned(-quarter_turns), None
        if self.mode == "edges":
            self.snap_outline()

    def _active_trim(self):
        return self.trim if self.mode == "edges" else 0.0

    def _set_corners(self, corners, trim):
        self.outline, self.picture = Outline(corners, trim=trim), None

    # ---- raised areas
    def add_raised(self, corners, report=silent):
        """corners: 4 world points as seen in the draft. Works out the height of that area and redraws."""
        self._solve_heights([area.apparent for area in self.raised] + [np.array(corners, float)], report)

    def remove_raised(self, number, report=silent):
        self._solve_heights([area.apparent for k, area in enumerate(self.raised) if k != number], report)

    def _solve_heights(self, areas, report):
        used = self.joins_in_use
        if not used or any(join.first_points is None for join in used):
            raise ValueError("This project was reopened, so matches are gone. Align again to change raised areas.")
        # The world moves a little when solved again, so remember everything by its place in the draft
        marks = self.marks_outline or self.outline
        before = [self.draft.to_pixels(corners) for corners in [marks.corners, self.outline.corners, *areas]]
        self.placed, self.cameras, self.join_quality = solve_flat(
            self.frames, dict.fromkeys(self.placed), used, [Outline(a) for a in areas], self.cameras, report)
        self.draft = make_draft(self.placed_frames, self.cameras)
        marks_corners, corners, *areas = [self.draft.to_world(pixels) for pixels in before]
        self.marks_outline = replace(marks, corners=marks_corners)
        self._set_corners(corners, self._active_trim())
        self.snap_outline()
        self.raised = [self._raised_outline(area, height) for area, height in zip(areas, self.cameras.heights)]

    def _raised_outline(self, apparent, height):
        """Outline of a raised area at its own height, from where it appears on the main surface."""
        viewpoints, corners = self.cameras.viewpoints(), []
        for corner in apparent:
            i = int(np.argmin(np.linalg.norm(viewpoints - corner, axis=1)))
            pixel = self.cameras.to_image(i, corner[None])
            corners.append(self.cameras.to_world(i, pixel, height)[0])
        outline = snap_to_edges(self.placed_frames, self.cameras, Outline(np.array(corners), height, trim=.6), reach=40)
        outline.apparent = apparent
        return outline

    # ================================================================ picture
    def build(self, report=silent):
        """Plan the result and make the preview."""
        outline = self._outline_with_room() if self.mode == "shape" else self.outline
        self._move_marks(outline)
        plan = RenderPlan(self.placed_frames, self.cameras, outline, self.raised, self.keep_whole, portion(report, 0, .85))
        picture = Picture(plan, self.gpu, natural=self.mode == "crop")
        if self.mode == "shape":
            picture.cut_to(find_shape(picture.linear, self.background, self.background_tolerance))
        self.picture = picture
        self.develop()
        report(1.0, "Preview")

    def _move_marks(self, outline):
        """Keep holes, cuts and boxes on the same spot of the subject after the outline was changed."""
        old, self.marks_outline = self.marks_outline or outline, outline
        old_size, size = (np.array([round(side) for side in o.size]) for o in (old, outline))

        def move(points):
            return outline.fractions(old.world(*(np.array(points, float) / old_size).T)) * size

        if not (self.holes or self.cuts or self.keep_whole) or np.allclose(move([[0, 0], old_size]), [[0, 0], old_size], atol=.01):
            return
        self.holes = [(*move([(x, y)])[0].tolist(), radius) for x, y, radius in self.holes]
        self.cuts = [replace(cut, points=move(cut.points).tolist()) for cut in self.cuts]
        boxes = []
        for left, right, top, bottom in self.keep_whole:
            corners = move(np.array([[left, top], [right, top], [right, bottom], [left, bottom]]) * old_size) / size
            (left, top), (right, bottom) = np.clip([corners.min(0), corners.max(0)], 0, 1).tolist()
            if left < right and top < bottom:
                boxes.append((left, right, top, bottom))
        self.keep_whole = boxes

    def _outline_with_room(self):
        """Room around the object, so that its whole shape is inside."""
        width, height = self.outline.size
        x, y = SHAPE_ROOM / width, SHAPE_ROOM / height
        plain = Outline(np.array(self.outline.corners, float))
        return Outline(plain.world(np.array([-x, 1 + x, 1 + x, -x]), np.array([-y, -y, 1 + y, 1 + y])))

    def develop(self):
        """Make the preview (RGBA) with the current colour settings, holes and cuts."""
        self.preview = self.picture.preview(self.tone, self.holes, self.cuts)

    def add_cut(self, kind, keep, points):
        """points: corners in the preview. Returns False if they enclose nothing."""
        height, width = self.preview.shape[:2]
        points = np.clip(np.array(points, float), 0, [width, height])
        if cv2.contourArea(np.float32(points)) < SMALLEST_CUT:
            return False
        self.cuts = self.cuts + [Cut(kind, keep, points.tolist())]
        return True

    def pick_neutral(self, x, y):
        """Use the colour around a preview pixel as grey."""
        self.tone.neutral = self.picture.neutral_at(x, y)

    def toggle_hole(self, x, y):
        """Remove the hole at a preview pixel, or add one there. Returns False if no rim was found
        and a plain circle was put there instead."""
        here = [hole for hole in self.holes if np.hypot(hole[0] - x, hole[1] - y) < hole[2]]
        if here:
            self.holes = [hole for hole in self.holes if hole not in here]
            return True
        hole, found = find_hole(self.picture.linear, x, y)
        self.holes = self.holes + [hole]
        return found

    # ================================================================ export
    def result_size(self):
        """Full size in pixels, also before the picture is built."""
        if self.picture is not None:
            left, top, right, bottom = self.picture.area(self.cuts)
            return right - left, bottom - top
        scale = float(max(frame.shrink for frame in self.placed_frames))
        width, height = self.outline.size
        return int(round(round(width) * scale)), int(round(round(height) * scale))

    def export_files(self):
        return planned_files(self.export_options, self.result_size())

    def render(self, report=silent):
        """The full-size result as RGBA."""
        return self.picture.render_full(self.tone, self.holes, report, self.cuts)

    def export(self, report=silent):
        if not self.export_files():
            raise ValueError("Nothing to export: choose at least one size and one background.")
        image = self.render(portion(report, 0, .6))
        paths = write_files(image, self.export_options, portion(report, .6, .4))
        report(1.0, "Done")
        return paths


def _only_photo(frame):
    """Solution for a single photo, which is shown as it is."""
    zero = np.zeros((1, 3))
    cameras = FlatCameras(tilt=zero, turn=np.zeros(1), shift=np.array([[0.0, 0, 1]]), focal=np.array([frame.focal]),
                          unit=frame.focal, bend=0.0, middle=frame.centre[None])
    return Solution([0], cameras, {})
