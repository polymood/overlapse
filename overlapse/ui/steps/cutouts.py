"""Step 4: holes, and parts no seam may run through."""
import cv2
import numpy as np
from PySide6.QtWidgets import QCheckBox

from ..widgets import StepPanel, button, label, number_box, silenced

SEAM_COLOUR = (255, 60, 220, 255)


class CutoutsStep(StepPanel):
    title = "Cut-outs"
    intro = "Remove what shows through holes, and keep seams away from tall or moving things."

    def build(self):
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
        self.canvas.set_backdrop(self.window_.export_colour())
        self.canvas.show_picture(image, keep_view)
        boxes = [np.array([[left, top], [right, top], [right, bottom], [left, bottom]]) * [plan.width, plan.height]
                 for left, right, top, bottom in project.keep_whole]
        self.canvas.set_overlay(circles=project.holes, frames=[(box, "") for box in boxes])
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
