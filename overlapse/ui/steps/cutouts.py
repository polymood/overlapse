"""Step 4: cutting to shape, holes, and parts no seam may run through."""
from dataclasses import replace

import cv2
import numpy as np
from PySide6.QtWidgets import QCheckBox

from ..widgets import StepPanel, button, choice, label, list_box, number_box, silenced, size_text

SEAM_COLOUR = (255, 60, 220, 255)
SHAPES = {                      # name: (tool of the canvas, kind of Cut, how to draw it)
    "Corner by corner": ("polygon", "polygon", "Click the corners. Click the white one, double-click or press Enter to "
                                               "close it. Backspace takes back a corner. Drag to move the picture."),
    "Drawn by hand": ("freehand", "polygon", "Draw around it in one go."),
    "Rectangle": ("box", "rectangle", "Drag from corner to corner. Hold Shift for a square."),
    "Ellipse or circle": ("ellipse", "ellipse", "Drag from corner to corner. Hold Shift for a circle."),
}
LEFT_VISIBLE = 70               # opacity of what the cuts take away, so that it can still be judged
MOST_HANDLES = 60               # shapes with more corners cannot be changed corner by corner


class CutoutsStep(StepPanel):
    title = "Cut-outs"
    intro = "Cut to shape, remove what shows through holes, and keep seams away from tall or moving things."

    def build(self):
        self.add(label("Cut to shape", "heading"))
        self.action = choice("What to do with the shape", ["Keep only", "Take away"], lambda _: None)
        self.shape = choice("Shape", list(SHAPES), self._shape_chosen)
        self.add_row(self.action, self.shape)
        self.cut_tool = self.add(self.tool_button("Draw the shape", lambda: self._tool[0]))
        self.cut_hint = self.add(label(self._tool[2]))
        self.cut_list = self.add(list_box("Shapes", self._cut_chosen))
        self.cut_list.setMaximumHeight(84)
        self.flip_button = button("Keep / take away", self.flip_cut, tip="Turn the selected shape into the other kind")
        self.remove_cut_button = button("Remove shape", self.remove_cut)
        self.add_row(self.flip_button, self.remove_cut_button)

        self.add(label("Holes", "heading"), label("Click a hole and its rim is found. Click it again to take it back."))
        self.hole_tool = self.add(self.tool_button("Mark holes", "point"))
        self.radius = number_box("Radius of the last hole", 3, 400, .5, " px", self._radius_changed)
        self.add_form(Last_hole_radius=self.radius)
        self.add(button("Remove all holes", self.remove_holes))

        self.add(label("Seams", "heading"),
                 label("Where one photo hands over to the next. If a seam cuts through something, box it in and it comes "
                       "from one photo."))
        self.show_seams = self.add(QCheckBox("Show seams"))
        self.show_seams.toggled.connect(lambda _: self.show_step(keep_view=True))
        self.box_tool = self.add(self.tool_button("Box a part to keep whole", "box"))
        self.remove_boxes_button = self.add(button("Remove all boxes", self.remove_boxes))
        self.add_stretch()
        self.add(button("Next: colour", lambda: self.window_.go(4), primary=True))

    def show_step(self, keep_view=False):
        project, plan = self.project, self.project.picture.plan
        image = self._with_seams(project.preview, plan) if self.show_seams.isChecked() else project.preview
        if project.cuts:
            image = image.copy()
            np.maximum(image[..., 3], LEFT_VISIBLE, out=image[..., 3])
        self.canvas.set_backdrop(self.window_.export_colour())
        self.canvas.show_picture(image, keep_view)
        boxes = [np.array([[left, top], [right, top], [right, bottom], [left, bottom]]) * [plan.width, plan.height]
                 for left, right, top, bottom in project.keep_whole]
        self._list_cuts()
        chosen = self._chosen_cut
        frames = [(box, "") for box in boxes] + [
            (cut.outline(), f"{number + 1}") for number, cut in enumerate(project.cuts) if cut is not chosen]
        handles = chosen.points if chosen and len(chosen.points) <= MOST_HANDLES else None
        self.canvas.set_overlay(corners=handles, curve=chosen.outline() if chosen else None,
                                circles=project.holes, frames=frames)
        self.window_.set_size_info("Result " + size_text(*project.result_size()))
        self.remove_boxes_button.setEnabled(bool(boxes))
        self.radius.setEnabled(bool(project.holes))
        if project.holes:
            with silenced(self.radius):
                self.radius.setValue(project.holes[-1][2])

    @staticmethod
    def _with_seams(image, plan):
        photo = plan.shown_photo()
        seams = np.zeros(photo.shape, np.uint8)
        seams[:, 1:] |= photo[:, 1:] != photo[:, :-1]
        seams[1:] |= photo[1:] != photo[:-1]
        image = image.copy()
        image[cv2.dilate(seams, np.ones((3, 3))) > 0] = SEAM_COLOUR
        return image

    # ---- shapes
    @property
    def _tool(self):
        return SHAPES[self.shape.currentText()]

    @property
    def _chosen_cut(self):
        row = self.cut_list.currentRow()
        return self.project.cuts[row] if 0 <= row < len(self.project.cuts) else None

    def _shape_chosen(self, _):
        self.cut_hint.setText(self._tool[2])
        if self.cut_tool.isChecked():
            self.canvas.set_mode(self._tool[0])

    def _list_cuts(self):
        row, cuts = self.cut_list.currentRow(), self.project.cuts
        with silenced(self.cut_list):
            self.cut_list.clear()
            for number, cut in enumerate(cuts):
                self.cut_list.addItem(f"{number + 1}   {'Keep only' if cut.keep else 'Take away'}, {cut.kind}")
            self.cut_list.setCurrentRow(row if row < len(cuts) else -1)
        for widget in (self.flip_button, self.remove_cut_button):
            widget.setEnabled(self._chosen_cut is not None)

    def _cut_chosen(self):
        self.show_step(keep_view=True)

    def _add_cut(self, points):
        if not self.project.add_cut(self._tool[1], self.action.currentIndex() == 0, points):
            self.window_.set_status("That shape is too small.")
            return
        self.cut_tool.setChecked(False)
        self._list_cuts()
        self.cut_list.setCurrentRow(len(self.project.cuts) - 1)
        self.window_.set_status("Drag the corners to correct the shape.")
        self._holes_changed()

    def shape_drawn(self, points):
        self._add_cut(points)

    def corner_moved(self, number, x, y):
        points = [list(point) for point in self._chosen_cut.points]
        points[number] = [x, y]
        if self._chosen_cut.kind != "polygon" and not cv2.isContourConvex(np.float32(points)):
            self.show_step(keep_view=True)              # a rectangle or an ellipse cannot be folded over
            return
        self._replace_cut(points=points)

    def flip_cut(self):
        self._replace_cut(keep=not self._chosen_cut.keep)

    def _replace_cut(self, **changes):
        row = self.cut_list.currentRow()
        self.project.cuts[row] = replace(self.project.cuts[row], **changes)
        self._holes_changed()

    def remove_cut(self):
        del self.project.cuts[self.cut_list.currentRow()]
        self._holes_changed()

    # ---- holes
    def picture_clicked(self, x, y):
        found = self.project.toggle_hole(x, y)
        self.window_.set_status("" if found else "No clear rim there, so a plain circle was drawn. Set its radius, "
                                                 "or click it to remove it.")
        self._holes_changed()

    def _radius_changed(self, radius):
        x, y, _ = self.project.holes[-1]
        self.project.holes[-1] = (x, y, radius)
        self._holes_changed()

    def remove_holes(self):
        self.project.holes = []
        self._holes_changed()

    def _holes_changed(self):
        self.window_.mark_changed()
        self.project.develop()
        self.show_step(keep_view=True)

    # ---- parts to keep whole
    def box_drawn(self, corners):
        if self.cut_tool.isChecked():
            self._add_cut(corners)
            return
        plan = self.project.picture.plan
        (left, top), (right, bottom) = np.clip(corners[[0, 2]] / [plan.width, plan.height], 0, 1).tolist()
        self.box_tool.setChecked(False)
        self.project.keep_whole = self.project.keep_whole + [(left, right, top, bottom)]
        self._place_seams()

    def remove_boxes(self):
        self.project.keep_whole = []
        self._place_seams()

    def _place_seams(self):
        def done(_):
            self.show_step(keep_view=True)
            if self.project.picture.plan.undivided_failed:
                self.window_.set_status("No single photo shows all of a boxed part, so a seam may remain there.")
        self.window_.run(self.project.build, done, "Placing seams")
