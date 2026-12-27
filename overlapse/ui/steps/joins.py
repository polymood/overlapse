"""Step 2: checking how neighbouring photos fit, and correcting it by hand."""
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QListWidgetItem

from ...alignment.matching import Join
from ..style import ACCENT, DARK_RGB
from ..widgets import StepPanel, button, choice, label, list_box, silenced

BLINK, MIX, DIFFERENCE = range(3)
SMALL_LEAD = .04            # a pick this close to its best alternative could be the wrong repeat
LARGE_ERROR = 4             # px


@dataclass
class Shown:
    """The join on screen, with the fit being looked at, which need not be the one in use."""
    join: Join
    pick: int
    fit: np.ndarray


class JoinsStep(StepPanel):
    title = "Joins"
    intro = "Repeating patterns can lock on one repeat too far. Pick a join and see whether details line up."

    def build(self):
        self.shown = None
        self.edited = False                 # joins changed since the layout was made
        self.listed = []                    # join per row of the list, after the first row
        self.blink_timer = QTimer(self, interval=450)
        self.blink_timer.timeout.connect(self._blink)

        self.join_list = self.add(list_box("Joins between photos", self.show_selected))
        self.join_list.setMinimumHeight(230)
        self.comparison = self.add(choice("How to compare", ["Blink between the two", "Mix both", "Difference"],
                                          lambda _: self.show_selected(keep_view=True)))
        self.match_info = self.add(label(""))
        self.previous_button = button("Previous match", lambda: self.browse(-1))
        self.next_button = button("Next match", lambda: self.browse(1))
        self.add_row(self.previous_button, self.next_button)
        self.move_tool = self.tool_button(
            "Move by hand", "move", started=lambda: self.comparison.setCurrentIndex(MIX),
            tip="Drag the photo to roughly the right place; it then snaps to matching details")
        self.keep_button = button("Keep this match", self.keep_match)
        self.add_row(self.move_tool, self.keep_button)
        self.automatic_button = self.add(button("Back to automatic", self.back_to_automatic))
        self.note = self.add(label(""))
        self.add_stretch()
        self.rebuild_button = self.add(button("Rebuild layout", self.rebuild, primary=True))
        self.continue_button = self.add(button("Looks right, go on", lambda: self.window_.go(2)))

    def leave(self):
        self.blink_timer.stop()

    # ================================================================ list
    def is_doubtful(self, join):
        neighbours = join.second - join.first == 1
        _, error = self.project.join_quality.get(join.photos, (0, np.inf))
        return neighbours and not join.locked and (join.lead < SMALL_LEAD or error > LARGE_ERROR)

    def show_step(self, keep_view=False):
        project = self.project
        self.edited = self.edited and project.is_aligned
        in_use = {id(join) for join in project.joins_in_use}
        self.listed = [join for join in project.joins if join.second == join.first + 1 or join.locked
                       or id(join) in in_use and join.lead < SMALL_LEAD]
        row = self.join_list.currentRow()
        with silenced(self.join_list):
            self.join_list.clear()
            self.join_list.addItem("Whole layout")
            for join in self.listed:
                self.join_list.addItem(self._list_item(join, id(join) in in_use))
            self.join_list.setCurrentRow(row if 0 <= row <= len(self.listed) else 0)
        self.note.setText(self._note())
        self.rebuild_button.setEnabled(self.edited)
        self.continue_button.setEnabled(not self.edited)
        self.show_selected()

    def _list_item(self, join, in_use):
        if join.locked:
            state = "set by hand"
        elif not in_use:
            state = "not joined"
        else:
            state = "check this" if self.is_doubtful(join) else "good"
        item = QListWidgetItem(f"{join.first + 1} and {join.second + 1}   {state}")
        if state in ("check this", "not joined"):
            item.setForeground(QColor(ACCENT))
        return item

    def _note(self):
        if not self.project.joins:
            return "Joins are not stored in a project. Align again to change them."
        left_out = sorted(set(range(len(self.project.frames))) - set(self.project.placed))
        if left_out:
            return "Not in the picture: photo " + ", ".join(str(number + 1) for number in left_out) + "."
        return ""

    # ================================================================ picture
    def show_selected(self, keep_view=False):
        row = self.join_list.currentRow()
        join = self.listed[row - 1] if row > 0 else None
        self.blink_timer.stop()
        for widget in (self.previous_button, self.next_button, self.move_tool, self.keep_button,
                       self.automatic_button, self.comparison):
            widget.setEnabled(join is not None)
        self.canvas.set_overlay()
        if join is None:
            self._show_layout()
            return
        if self.shown is None or self.shown.join is not join:
            self.shown = Shown(join, join.pick, join.fits[join.pick].copy())
        self.automatic_button.setEnabled(join.locked)
        self.previous_button.setEnabled(len(join.fits) > 1)
        self.next_button.setEnabled(len(join.fits) > 1)
        pick = self.shown.pick
        self.match_info.setText(f"Match {pick + 1} of {len(join.fits)}, score {join.scores[pick]:.2f}"
                                + (" (in use)" if pick == join.pick else ""))
        self._show_comparison(keep_view)

    def _show_layout(self):
        self.match_info.setText("")
        if self.project.draft is not None:
            self.canvas.show_picture(self.project.draft.image[..., ::-1])
            self.canvas.set_overlay(frames=[(points, str(number + 1)) for points, number in self.project.draft_footprints()])
            self.match_info.setText("Numbered frames show where each photo landed.")

    def _show_comparison(self, keep_view):
        """The first photo of the join laid over the second one."""
        join, frames = self.shown.join, self.project.frames
        first, second = frames[join.first].image[..., ::-1], frames[join.second].image[..., ::-1]
        size = second.shape[1::-1]
        moved = cv2.warpPerspective(first.copy(), self.shown.fit, size, borderValue=DARK_RGB)
        shared = cv2.warpPerspective(np.ones(first.shape[:2], np.uint8), self.shown.fit, size) > 0
        mode = self.comparison.currentIndex()
        if mode == BLINK:
            dimmed = second.copy()
            dimmed[~shared] //= 3
            self.blink_pair, self.blink_phase = (moved, dimmed), 0
            self.canvas.show_picture(moved, keep_view)
            self.blink_timer.start()
        elif mode == MIX:
            mixed = (second * .5).astype(np.uint8)
            mixed[shared] = (moved[shared] * .5 + second[shared] * .5).astype(np.uint8)
            self.canvas.show_picture(mixed, keep_view)
        else:
            difference = abs(_smooth_grey(moved) - _smooth_grey(second)) * shared * 2.5
            grey = np.clip(difference, 0, 255).astype(np.uint8)
            self.canvas.show_picture(np.repeat(grey[..., None], 3, 2), keep_view)

    def _blink(self):
        self.blink_phase ^= 1
        self.canvas.show_picture(self.blink_pair[self.blink_phase], keep_view=True)

    # ================================================================ corrections
    def browse(self, step):
        """Look at the next or previous possible match."""
        join = self.shown.join
        pick = (self.shown.pick + step) % len(join.fits)
        self.shown = Shown(join, pick, join.fits[pick].copy())
        self.show_selected(keep_view=True)

    def picture_dragged(self, dx, dy, finished):
        if not self.shown:
            return
        self.shown.fit = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]]) @ self.shown.fit
        if not finished:
            self._show_comparison(keep_view=True)
            return
        join = self.shown.join
        details = self.project.snap_join(join, self.shown.fit)
        if details:
            self.shown = Shown(join, len(join.fits) - 1, join.fits[-1].copy())
            self.window_.set_status(f"Snapped to {details} matching details. Choose Keep this match if it lines up.")
        else:
            self.window_.set_status("No matching details there. Drag it closer.")
        self.show_selected(keep_view=True)

    def keep_match(self):
        self.project.lock_join(self.shown.join, self.shown.pick)
        self.move_tool.setChecked(False)
        self._joins_changed()

    def back_to_automatic(self):
        self.project.unlock_join(self.shown.join)
        self.shown = None
        self._joins_changed()

    def _joins_changed(self):
        self.edited = True
        self.window_.mark_changed()
        self.show_step()

    def rebuild(self):
        def done(_):
            self.edited, self.shown = False, None
            self.window_.refresh()
        self.window_.run(self.project.solve, done, "Rebuilding")


def _smooth_grey(image):
    grey = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    return cv2.GaussianBlur(grey, (0, 0), 1.2).astype(np.float32)
