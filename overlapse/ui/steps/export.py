"""Step 6: writing files."""
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QCheckBox, QColorDialog, QFileDialog, QLineEdit, QMessageBox, QSpinBox

from ..canvas import to_qimage
from ..settings import remember_export
from ..style import DARK
from ..widgets import StepPanel, button, label, number_box, silenced, size_text


class ExportStep(StepPanel):
    title = "Export"
    intro = "Files carry no camera or location data."

    def build(self):
        self.name = self._text_field("File name", "name")
        self.folder = self._text_field("Folder", "folder")
        self.add(label("Name", "heading"), self.name)
        self.add(label("Folder", "heading"), self.folder)
        self.add(button("Choose folder…", self.choose_folder))

        self.checks = {}
        self.add(label("Background", "heading"))
        self._add_check("solid", "Plain colour, JPG")
        self._add_check("transparent", "Removed, transparent PNG")
        self.colour_button = button("", self.choose_colour)
        self.margin = number_box("Border", 0, 20, .2, " %", lambda value: self._set("margin", value))
        self.add_form(Colour=self.colour_button, Border=self.margin)

        self.add(label("Size", "heading"))
        self._add_check("full", "Full size")
        self._add_check("small", "Smaller copy")
        self.small_width = self.add(QSpinBox(minimum=200, maximum=60000, singleStep=100, suffix=" px wide"))
        self.small_width.setAccessibleName("Width of the smaller copy")
        self.small_width.valueChanged.connect(lambda value: self._set("small_width", value))
        self.add_stretch()
        self.file_info = self.add(label(""))
        self.export_button = self.add(button("Export", self.export, primary=True))
        self.open_button = button("Open folder", self.open_folder)
        self.add_row(self.open_button, button("Copy picture", self.copy, tip="Full size, to paste into another program"))
        self.add(label("What next", "heading"))
        self.add(button("Continue with this project", lambda: self.window_.go(0),
                        tip="Back to the photos, to add or capture more"))
        self.add(button("New project", self.window_.new_project, tip="Start again with an empty window (Ctrl+N)"))

    def _text_field(self, name, option):
        field = QLineEdit()
        field.setAccessibleName(name)
        field.textEdited.connect(lambda text: self._set(option, text.strip()))
        return field

    def _add_check(self, option, text):
        check = self.checks[option] = self.add(QCheckBox(text))
        check.toggled.connect(lambda on: self._set(option, on))

    @property
    def options(self):
        return self.project.export_options

    def show_step(self, keep_view=False):
        options = self.options
        with silenced(self.name, self.folder, self.margin, self.small_width, *self.checks.values()):
            self.name.setText(options.name)
            self.folder.setText(options.folder)
            self.margin.setValue(options.margin)
            self.small_width.setValue(options.small_width)
            for option, check in self.checks.items():
                check.setChecked(getattr(options, option))
        self.checks["full"].setText("Full size, " + size_text(*self.project.result_size()))
        self._show_files()
        self._show_backdrop()
        self.canvas.show_picture(self.project.preview, keep_view)
        self.canvas.set_overlay()

    def _set(self, option, value):
        setattr(self.options, option, value)
        remember_export(self.options)
        self.window_.mark_changed()
        self._show_files()
        self._show_backdrop()

    def _show_backdrop(self):
        options = self.options
        self.canvas.set_backdrop(self.window_.export_colour() if options.solid else DARK,
                                 checkered=options.transparent and not options.solid)
        self.canvas.viewport().update()

    def _show_files(self):
        options, files = self.options, self.project.export_files()
        self.file_info.setText("\n".join(f"{file.path.name}\n    {size_text(*file.size)}" for file in files))
        name_is_plain = bool(options.name) and Path(options.name).name == options.name
        self.export_button.setEnabled(bool(files and options.folder and name_is_plain))
        self.open_button.setEnabled(bool(options.folder) and Path(options.folder).is_dir())
        red, green, blue = options.colour
        text_colour = "#111" if red + green + blue > 380 else "#eee"
        self.colour_button.setText(f"RGB {red}, {green}, {blue}")
        self.colour_button.setStyleSheet(f"background: rgb({red},{green},{blue}); color: {text_colour};")

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Export to", self.options.folder or self.window_.usual_folder())
        if folder:
            self.folder.setText(folder)
            self._set("folder", folder)

    def choose_colour(self):
        colour = QColorDialog.getColor(QColor(*self.options.colour), self, "Background colour")
        if colour.isValid():
            self._set("colour", [colour.red(), colour.green(), colour.blue()])

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.options.folder))

    def export(self):
        existing = [file.path.name for file in self.project.export_files() if file.path.exists()]
        if existing and not self._may_replace(existing):
            return

        def done(paths):
            self.window_.refresh()
            self.window_.set_status(f"Saved {len(paths)} files in {self.options.folder}")
        self.window_.run(self.project.export, done, "Exporting")

    def copy(self):
        def done(image):
            QGuiApplication.clipboard().setImage(to_qimage(image))
            self.window_.set_status("Copied. Paste it into another program.")
        self.window_.run(self.project.render, done, "Rendering full size")

    def _may_replace(self, names):
        question = "Replace these files?\n\n" + "\n".join(names)
        return QMessageBox.question(self, "Overlapse", question) == QMessageBox.Yes
