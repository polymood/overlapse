"""Step 3: what to keep, which way up, and raised areas."""
import numpy as np

from ...outline import SIDES
from ..widgets import Slider, StepPanel, button, choice, label, list_box, number_box, silenced, size_text

MODES = {"edges": "Find the object's straight edges",
         "shape": "Cut out the object's own shape",
         "crop": "Plain crop"}
GOOD_EDGE = .6              # share of an edge that must fit


class OutlineStep(StepPanel):
    title = "Outline"
    intro = "Drag the corners to set what to keep. The white corner becomes top left."

    def build(self):
        self.straightened = 0.0             # degrees already applied by the slider

        self.mode = self.add(choice("How to cut", list(MODES.values()), self._mode_chosen))
        self.edge_info = self.add(label(""))
        self.find_button = self.add(button("Find edges", self.find_edges))
        self.largest_button = button("Largest without gaps", lambda: self.crop(everything=False))
        self.everything_button = button("Show everything", lambda: self.crop(everything=True),
                                        tip="Largest frame, with empty corners")
        self.add_row(self.largest_button, self.everything_button)
        self.add_row(button("Turn left", lambda: self.turn_result(-1)), button("Turn right", lambda: self.turn_result(1)))
        self.angle = self.add(Slider("Straighten", -15, 15, 0.0))
        self.angle.changed.connect(self._straighten)
        self.trim = number_box("Shave edges", 0, 20, .5, " px", self._trim_changed)
        self.add_form(Shave_edges_by=self.trim)

        self.add(label("Raised areas", "heading"),
                 label("Something flat mounted on top sits closer to the camera. Draw a box around it so it is placed "
                       "at its own height."))
        self.raised_tool = self.add(self.tool_button("Draw a raised area", "box", axes=self._box_axes))
        self.raised_list = self.add(list_box("Raised areas"))
        self.raised_list.setMaximumHeight(90)
        self.add(button("Remove selected area", self.remove_raised))
        self.add_stretch()
        self.add(button("Build picture", lambda: self.window_.go(3), primary=True))

    # ================================================================ showing
    def show_step(self, keep_view=False):
        project = self.project
        outline, draft, mode = project.outline, project.draft, project.mode
        self.canvas.show_picture(draft.image[..., ::-1], keep_view)
        self.canvas.set_overlay(
            corners=draft.to_pixels(outline.corners), curve=draft.to_pixels(self._border_points(outline)),
            frames=[(draft.to_pixels(area.apparent), f"raised {k + 1}") for k, area in enumerate(project.raised)])
        self.window_.set_size_info("Result " + size_text(*project.result_size()))

        with silenced(self.mode, self.trim):
            self.mode.setCurrentIndex(list(MODES).index(mode))
            self.trim.setValue(project.trim)
        self.trim.setEnabled(mode == "edges")
        self.find_button.setVisible(mode == "edges")
        self.largest_button.setVisible(mode == "crop")
        self.everything_button.setVisible(mode == "crop")
        self.angle.setEnabled(mode != "edges")
        if not keep_view:
            self.restart_straightening()
        self.raised_tool.setEnabled(not project.is_scenery and len(project.placed) > 1)
        self.edge_info.setText(self._edge_text(mode, outline.quality))
        self._list_raised_areas()

    @staticmethod
    def _border_points(outline):
        """Points along the outline, following its curves."""
        along, zero = np.linspace(0, 1, 40), np.zeros(40)
        one = zero + 1
        return np.vstack([outline.world(along, zero), outline.world(one, along),
                          outline.world(along[::-1], one), outline.world(zero, along[::-1])])

    @staticmethod
    def _edge_text(mode, quality):
        if mode == "shape":
            return "Everything that has the background's colour is removed. Leave a little background inside the frame."
        if mode == "crop":
            return "Keeps what is inside the frame."
        if not quality:
            return "Edges not checked yet."
        weak = [side for side in SIDES if quality.get(side, 0) < GOOD_EDGE]
        if weak:
            return f"Unsure about the {' and '.join(weak)} edge. Move its corners closer and try again."
        return "All four edges found."

    def _list_raised_areas(self):
        self.raised_list.clear()
        for k, area in enumerate(self.project.raised):
            share = abs(area.height) / max(self.project.cameras.camera_distance(), 1) * 100
            direction = "closer" if area.height < 0 else "further"
            self.raised_list.addItem(f"Area {k + 1}: {share:.1f}% of camera distance {direction}")

    def restart_straightening(self):
        self.straightened = 0.0
        self.angle.set_value(0.0)

    # ================================================================ changes
    def _changed(self):
        self.window_.mark_changed()
        self.show_step(keep_view=True)

    def corner_moved(self, number, x, y):
        self.project.move_corner(number, [x, y])
        self._changed()

    def _mode_chosen(self, index):
        self.project.set_mode(list(MODES)[index])
        self._changed()
        if self.project.mode == "edges":
            self.find_edges()

    def find_edges(self):
        self.window_.run(lambda report: self.project.snap_outline(60), self._redraw, "Finding edges")

    def crop(self, everything):
        self.project.crop(everything)
        self.window_.mark_changed()
        self.show_step()

    def turn_result(self, quarter_turns):
        def done(_):
            if self.window_.step > 2:
                self.window_.go(self.window_.step)
            else:
                self.show_step(keep_view=True)
        self.window_.run(lambda report: self.project.turn_result(quarter_turns), done, "Turning")

    def _straighten(self, degrees):
        self.project.straighten(degrees - self.straightened)
        self.straightened = degrees
        self._changed()

    def _trim_changed(self, pixels):
        self.project.set_trim(pixels)
        self._changed()

    # ---- raised areas
    def _box_axes(self):
        """Boxes follow the direction of the object, also when it lies slanted in the draft."""
        corners = self.project.draft.to_pixels(self.project.outline.corners)
        across, down = corners[1] - corners[0], corners[3] - corners[0]
        return np.array([across / np.linalg.norm(across), down / np.linalg.norm(down)])

    def box_drawn(self, corners):
        area = self.project.draft.to_world(corners)
        self.raised_tool.setChecked(False)
        self.window_.run(lambda report: self.project.add_raised(area, report), self._redraw, "Working out the height")

    def remove_raised(self):
        number = self.raised_list.currentRow()
        if number >= 0:
            self.window_.run(lambda report: self.project.remove_raised(number, report), self._redraw,
                             "Working out camera positions")

    def _redraw(self, _):
        self.show_step(keep_view=True)
