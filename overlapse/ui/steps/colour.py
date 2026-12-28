"""Step 5: colour, live."""
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox

from ...rendering.tone import Tone
from ..job import Job
from ..widgets import Slider, StepPanel, button, choice, silenced

STYLES = {"auto": "Automatic",
          "natural": "As photographed",
          "object": "Object: remove glare, even light",
          "lights": "Dark panel with many lights"}
SLIDERS = {                             # setting: (name, lowest, highest)
    "exposure": ("Brightness", -2, 2),
    "warmth": ("Warmth", -1, 1),
    "tint": ("Green to magenta", -1, 1),
    "glare": ("Remove glare", 0, 1.5),
    "even": ("Even out light", 0, 1.5),
    "contrast": ("Contrast", -1, 1),
    "shadows": ("Lift shadows", -.5, 1.5),
    "saturation": ("Saturation", 0, 2),
    "sharpen": ("Sharpen (export only)", 0, 1.5),
}


class ColourStep(StepPanel):
    title = "Colour"
    intro = "Changes show at once. Double-click a name to reset it."

    def build(self):
        self.job = None
        self.changed_meanwhile = False
        self.delay = QTimer(self, interval=40, singleShot=True)         # a moving slider reports very often
        self.delay.timeout.connect(self._develop)

        self.style_choice = self.add(choice("Starting point", list(STYLES.values()),
                                            lambda index: self._set("style", list(STYLES)[index])))
        self.grey_tool = self.add(self.tool_button("Click something grey or white", "point"))
        self.sliders = {}
        for setting, (name, low, high) in SLIDERS.items():
            slider = self.sliders[setting] = self.add(Slider(name, low, high, getattr(Tone(), setting)))
            slider.changed.connect(lambda value, setting=setting: self._set(setting, value))
        self.denoise = self.add(QCheckBox("Clean colour speckle"))
        self.denoise.toggled.connect(lambda on: self._set("denoise", on))
        self.add(button("Reset colour", self.reset))
        self.add_stretch()
        self.add(button("Next: export", lambda: self.window_.go(5), primary=True))

    def show_step(self, keep_view=False):
        tone = self.project.tone
        for setting, slider in self.sliders.items():
            slider.set_value(getattr(tone, setting))
        with silenced(self.denoise, self.style_choice):
            self.denoise.setChecked(tone.denoise)
            self.style_choice.setCurrentIndex(list(STYLES).index(tone.style))
        self.canvas.set_backdrop(self.window_.export_colour())
        self.canvas.show_picture(self.project.preview, keep_view)
        self.canvas.set_overlay()

    def _set(self, setting, value):
        setattr(self.project.tone, setting, value)
        self._tone_changed()

    def reset(self):
        self.project.tone = Tone()
        self.show_step(keep_view=True)
        self._tone_changed()

    def picture_clicked(self, x, y):
        self.wait()
        self.project.pick_neutral(int(x), int(y))
        self.grey_tool.setChecked(False)
        self._tone_changed()

    def _tone_changed(self):
        self.window_.mark_changed()
        if self.project.picture is not None:
            self.delay.start()

    # ---- recolouring off the main thread
    def wait(self):
        """Until no recolouring is using the project."""
        if self.job:
            self.job.wait()

    def settle(self):
        """Drop recolouring that has not started, and wait for what has."""
        self.delay.stop()
        self.changed_meanwhile = False
        self.wait()

    @property
    def is_busy(self):
        return self.delay.isActive() or bool(self.job and self.job.isRunning())

    def _develop(self):
        if self.window_.job or self.project.picture is None:
            return
        if self.job and self.job.isRunning():
            self.changed_meanwhile = True
            return
        self.job = Job(lambda report: self.project.develop())
        self.job.finished.connect(self._developed)
        self.job.start()

    def _developed(self):
        if self.job.error:
            self.window_.set_status(str(self.job.error))
        elif self.window_.step == 4 and not self.window_.job:
            self.canvas.show_picture(self.project.preview, keep_view=True)
        if self.changed_meanwhile:
            self.changed_meanwhile = False
            self.delay.start()
