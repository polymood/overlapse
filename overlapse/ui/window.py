"""The main window: steps on the left, picture in the middle, controls of the current step on the right."""
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QHBoxLayout, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from ..gpu import skipped_devices
from ..project import Project
from ..project_file import EXTENSION, open_project, save_project
from .canvas import Canvas
from .history import History
from .job import Cancelled, Job
from .settings import recall, recall_export, recent_projects, remember, remember_project
from .steps import ALL_STEPS
from .style import STYLE_SHEET, use_dark_style
from .widgets import button, label, size_text

ICON = Path(__file__).parent / "logo.svg"
PHOTOS, JOINS, OUTLINE, CUTOUTS, COLOUR, EXPORT = range(6)
RECORD_MS = 350             # changes closer together than this, such as a moving slider, are undone together
PROJECT_FILTER = f"Overlapse project (*{EXTENSION})"


class Window(QMainWindow):
    def __init__(self, project=None):
        super().__init__()
        self.project = project or Project()
        recall_export(self.project.export_options)
        self.project_path = None
        self.has_changes = False
        self.job = None                 # slow step that is running
        self.step = PHOTOS
        self.tool_buttons = []          # filled by the panels
        self.history = History()
        self.record_soon = QTimer(self, interval=RECORD_MS, singleShot=True)
        self.record_soon.timeout.connect(self._record)

        self.resize(1440, 860)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE_SHEET)
        self.canvas = Canvas()
        self.panels = [Step(self) for Step in ALL_STEPS]
        self.photos, self.joins, self.outline, _, self.colour, _ = self.panels
        self.canvas.clicked.connect(lambda *event: self._to_panel("picture_clicked", *event))
        self.canvas.box_drawn.connect(lambda corners: self._to_panel("box_drawn", corners))
        self.canvas.shape_drawn.connect(lambda points: self._to_panel("shape_drawn", points))
        self.canvas.corner_moved.connect(lambda *event: self._to_panel("corner_moved", *event))
        self.canvas.dragged.connect(lambda *event: self._to_panel("picture_dragged", *event))
        self._make_menus()
        self._lay_out()
        self._show_busy(False)
        self.refresh()

    # ================================================================ putting it together
    def _make_menus(self):
        def add(menu, name, action, shortcut=None):
            entry = QAction(name, self)
            if shortcut:
                entry.setShortcut(QKeySequence(shortcut))
            entry.triggered.connect(lambda *_: action())
            menu.addAction(entry)
            return entry

        file_menu, edit_menu, view_menu = (self.menuBar().addMenu(name) for name in ("&File", "&Edit", "&View"))
        self.file_actions = [
            add(file_menu, "New project", self.new_project, "Ctrl+N"),
            add(file_menu, "Add photos…", self.photos.choose_photos, "Ctrl+I"),
            add(file_menu, "Add folder…", self.photos.choose_folder, "Ctrl+Shift+I"),
            add(file_menu, "Capture from camera…", self.photos.capture, "Ctrl+K"),
            add(file_menu, "Open project…", self.open, "Ctrl+O"),
            self._make_recent_menu(file_menu),
            add(file_menu, "Save project", self.save, "Ctrl+S"),
            add(file_menu, "Save project as…", lambda: self.save(ask=True), "Ctrl+Shift+S")]
        file_menu.addSeparator()
        add(file_menu, "Quit", self.close, "Ctrl+Q")
        self.undo_action = add(edit_menu, "Undo", lambda: self.step_history(-1), "Ctrl+Z")
        self.redo_action = add(edit_menu, "Redo", lambda: self.step_history(1), "Ctrl+Shift+Z")
        add(view_menu, "Rotate left", lambda: self.rotate(-1), "Ctrl+[")
        add(view_menu, "Rotate right", lambda: self.rotate(1), "Ctrl+]")
        view_menu.addSeparator()
        add(view_menu, "Fit", self.canvas.fit, "F")
        add(view_menu, "Actual pixels", self.canvas.show_actual_pixels, "1")
        add(view_menu, "Zoom in", lambda: self.canvas.zoom(1.25), "Ctrl++")
        add(view_menu, "Zoom out", lambda: self.canvas.zoom(.8), "Ctrl+-")

    def _make_recent_menu(self, file_menu):
        menu = file_menu.addMenu("Open recent")

        def fill():
            menu.clear()
            for path in recent_projects():
                menu.addAction(Path(path).stem).triggered.connect(lambda _=False, path=path: self.open(path))
            if menu.isEmpty():
                menu.addAction("Nothing yet").setEnabled(False)
        menu.aboutToShow.connect(fill)
        return menu.menuAction()

    def _lay_out(self):
        empty = label("Drop your overlapping photos here\n\na folder, a ZIP, or the pictures themselves\n\n\n"
                      "or take them now with Capture from camera", "empty")
        empty.setAlignment(Qt.AlignCenter)
        self.middle = QStackedWidget()
        self.middle.addWidget(empty)
        self.middle.addWidget(self.canvas)
        self.panel_stack = QStackedWidget()
        self.panel_stack.setFixedWidth(330)
        for panel in self.panels:
            self.panel_stack.addWidget(panel)

        centre = QVBoxLayout()
        centre.setSpacing(0)
        centre.addWidget(self.middle, 1)
        centre.addLayout(self._make_footer())
        content = QWidget()
        row = QHBoxLayout(content)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._make_step_rail())
        row.addLayout(centre, 1)
        row.addWidget(self.panel_stack)
        self.setCentralWidget(content)

    def _make_step_rail(self):
        rail = QWidget(objectName="rail")
        column = QVBoxLayout(rail)
        column.setContentsMargins(0, 10, 0, 12)
        column.setSpacing(0)
        self.step_buttons, group = [], QButtonGroup(self)
        for number, panel in enumerate(self.panels):
            step_button = QPushButton(f"{number + 1}   {panel.title}", objectName="step", checkable=True)
            step_button.setMinimumWidth(150)
            step_button.clicked.connect(lambda _, number=number: self.go(number))
            group.addButton(step_button)
            column.addWidget(step_button)
            self.step_buttons.append(step_button)
        column.addStretch()

        gpu = self.project.gpu
        device = label(gpu.name if gpu.is_gpu else
                       "No usable graphics card. Running on the processor, which is slower.")
        device.setContentsMargins(16, 0, 8, 0)
        device.setMaximumWidth(150)
        device.setToolTip("Device used for the heavy work"
                          + "".join(f"\nNot usable: {name}" for name, _ in skipped_devices))
        column.addWidget(device)
        return rail

    def _make_footer(self):
        self.status, self.size_info = label("", "status"), label("", "status")
        self.progress_bar = QProgressBar(textVisible=False, maximum=1000)
        self.progress_bar.setFixedHeight(6)
        self.cancel_button = button("Cancel", self.cancel)
        self.cancel_button.setShortcut("Esc")
        footer = QHBoxLayout()
        footer.setContentsMargins(14, 6, 14, 6)
        footer.addWidget(self.status, 1)
        footer.addWidget(self.progress_bar, 1)
        footer.addWidget(self.size_info)
        footer.addWidget(self.cancel_button)
        return footer

    # ================================================================ steps
    @property
    def panel(self):
        return self.panels[self.step]

    def go(self, step):
        """Show a step, first making the picture it needs."""
        if step >= CUTOUTS and self.project.picture is None:
            self.step_buttons[self.step].setChecked(True)
            def done(_):
                self._record(amend=True)
                self.show_step(step)
            self.run(self.project.build, done, "Building the picture")
        else:
            self.show_step(step)

    def show_step(self, step):
        self.panel.leave()
        self.step = step
        self.refresh()

    def refresh(self):
        """Bring everything on screen up to date with the project."""
        project = self.project
        if self.step >= CUTOUTS and project.picture is None:        # building it was cancelled or failed
            self.step = OUTLINE
        self._enable_steps()
        self.step_buttons[self.step].setChecked(True)
        self.panel_stack.setCurrentIndex(self.step)
        self.middle.setCurrentIndex(1 if project.frames else 0)
        self.switch_off_tools()
        self.canvas.set_mode("look")
        self.canvas.set_backdrop()
        self._show_title()
        self.set_size_info("Result " + size_text(*project.result_size()) if self.step and project.outline else "")
        self.panel.show_step()

    def _enable_steps(self):
        if self.job:
            return
        for step, step_button in enumerate(self.step_buttons):
            step_button.setEnabled(step == PHOTOS or self.project.is_aligned or step == JOINS and bool(self.project.joins))

    def switch_off_tools(self, except_for=None):
        for tool in self.tool_buttons:
            if tool is not except_for:
                tool.setChecked(False)

    def _to_panel(self, method, *event):
        if not self.job:
            getattr(self.panel, method)(*event)

    def rotate(self, quarter_turns):
        """First step: turn photos. Later: turn the result."""
        if self.job or not self.project.frames:
            return
        if self.step == PHOTOS:
            self.photos.turn_photos(quarter_turns)
        elif self.project.is_aligned:
            self.outline.turn_result(quarter_turns)

    # ================================================================ for the panels
    def set_status(self, text):
        self.status.setText(text)

    def set_size_info(self, text):
        self.size_info.setText(text)

    def export_colour(self):
        return QColor(*self.project.export_options.colour)

    def usual_folder(self):
        return str(Path(self.project.paths[0]).parent) if self.project.paths else str(Path.home())

    def mark_changed(self):
        self.has_changes = True
        self.record_soon.start()

    # ================================================================ undo
    def _record(self, amend=False):
        self.record_soon.stop()
        self.history.record(self.project, amend)
        self._enable_undo()

    def _enable_undo(self):
        for action, by in ((self.undo_action, -1), (self.redo_action, 1)):
            action.setEnabled(not self.job and self.history.can_step(by))

    def step_history(self, by):
        """by: -1 to undo, 1 to redo."""
        if self.job:
            return
        self.photos.stop_rough_stitch()
        self.colour.settle()
        if self.record_soon.isActive():
            self._record()
        if not self.history.can_step(by):
            return
        self.history.step(self.project, by)
        self.has_changes = True
        self._enable_undo()
        self._show_title()
        self.switch_off_tools()
        self.outline.restart_straightening()
        if self.step >= CUTOUTS and self.project.picture is None:
            self.go(self.step)
        else:
            self.panel.show_step(keep_view=True)
        self.set_status("Undone" if by < 0 else "Done again")

    def may_start_over(self, action):
        """Ask before throwing away an alignment."""
        if not self.project.is_aligned:
            return True
        question = f"{action} starts over: joins, outline, cut-outs and colour are reset. Continue?"
        return QMessageBox.question(self, "Overlapse", question) == QMessageBox.Yes

    # ================================================================ slow work
    def run(self, work, done, what):
        """Run work(report) in the background, then done(result) here.
        If it fails or is cancelled the project returns to how it was."""
        if self.job:
            return
        self.photos.stop_rough_stitch()
        self.colour.wait()
        if self.record_soon.isActive():
            self._record()
        restore = self.project.snapshot()
        self._show_busy(True, what)
        job = self.job = Job(work)

        def show_progress(fraction, message):
            self.progress_bar.setValue(int(fraction * 1000))
            self.set_status(message or what)

        def finish():
            self.job = None
            if job.error is not None:
                restore()
            self._show_busy(False)
            if job.error is None:
                self.mark_changed()
                self.set_status("")
                done(job.result)
                return
            cancelled = isinstance(job.error, Cancelled)
            self.set_status("Cancelled. Nothing was changed." if cancelled else "Did not finish")
            self.refresh()
            if not cancelled:
                QMessageBox.warning(self, "Overlapse", str(job.error) or type(job.error).__name__)

        job.progress.connect(show_progress)
        job.finished.connect(finish)
        job.start()

    def cancel(self):
        if self.job:
            self.job.cancel()
            self.set_status("Stopping…")

    def _show_busy(self, busy, what=""):
        self.panel_stack.setEnabled(not busy)
        for control in self.step_buttons + self.file_actions:
            control.setEnabled(not busy)
        self._enable_undo()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(busy)
        self.cancel_button.setVisible(busy)
        if busy:
            self.set_status(what)
            self.canvas.set_mode("look")
        self._enable_steps()

    # ================================================================ project files
    def new_project(self):
        """Back to the empty window, after asking whether to save."""
        if self.job or not self.may_drop_changes():
            return
        self.photos.forget()
        self.colour.wait()
        self.project = Project(self.project.gpu)
        recall_export(self.project.export_options)
        self._record()
        self.project_path, self.has_changes = None, False
        self.set_status("")
        self.show_step(PHOTOS)

    def open(self, path=None):
        if not self.may_drop_changes():
            return
        path = path or QFileDialog.getOpenFileName(self, "Open project", self.usual_folder(), PROJECT_FILTER)[0]
        if not path:
            return

        def done(_):
            self.project_path, self.has_changes = path, False
            remember_project(path)
            if self.project.is_aligned:
                self.show_step(OUTLINE)
            else:
                self.show_step(PHOTOS)
                self.photos.start_rough_stitch()

        self.run(lambda report: open_project(self.project, path, report), done, "Opening")

    def save(self, ask=False):
        """Returns whether it was saved."""
        if not self.project.frames:
            return False
        path = self.project_path
        if ask or not path:
            suggestion = Path(self.usual_folder()) / (self.project.export_options.name + EXTENSION)
            path, _ = QFileDialog.getSaveFileName(self, "Save project", str(suggestion), PROJECT_FILTER)
            if not path:
                return False
            path = path if path.endswith(EXTENSION) else path + EXTENSION
        try:
            save_project(self.project, path)
        except OSError as error:
            QMessageBox.warning(self, "Overlapse", f"Could not save: {error}")
            return False
        self.project_path, self.has_changes = path, False
        remember_project(path)
        self._show_title()
        self.set_status("Project saved")
        return True

    def _show_title(self):
        name = f"{Path(self.project_path).stem} - " if self.project_path else ""
        self.setWindowTitle(("*" if self.has_changes else "") + name + "Overlapse")

    def may_drop_changes(self):
        if not self.has_changes or not self.project.is_aligned:
            return True
        answer = QMessageBox.question(self, "Overlapse", "Save this project first?",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return answer == QMessageBox.Discard or answer == QMessageBox.Save and self.save()

    # ================================================================ dropping files, closing
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.job:
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.open_or_add([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def open_or_add(self, paths):
        """One project file is opened, anything else is added as photos."""
        paths = [str(path) for path in paths]
        if len(paths) == 1 and paths[0].endswith(EXTENSION):
            self.open(paths[0])
        elif paths:
            self.photos.add_paths(paths)

    def closeEvent(self, event):
        if self.job:
            self.set_status("Still working. Cancel first, then close.")
            event.ignore()
        elif not self.may_drop_changes():
            event.ignore()
        else:
            self.photos.stop_rough_stitch()
            self.colour.wait()
            remember("window", bytes(self.saveGeometry().toBase64()).decode())
            event.accept()


def run_app(paths=()):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Overlapse")
    app.setDesktopFileName("overlapse")
    app.setWindowIcon(QIcon(str(ICON)))
    use_dark_style(app)
    try:
        window = Window()
    except RuntimeError as error:               # no usable OpenCL device
        QMessageBox.critical(None, "Overlapse", str(error))
        return 1
    window.restoreGeometry(QByteArray.fromBase64(recall("window", "").encode()))
    window.show()
    window.open_or_add(paths)
    return app.exec()
