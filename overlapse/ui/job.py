"""Slow work off the main thread."""
import traceback

from PySide6.QtCore import QThread, Signal


class Cancelled(Exception):
    pass


class Job(QThread):
    """Runs work(report) in the background. Afterwards either `result` or `error` is set."""
    progress = Signal(float, str)

    def __init__(self, work):
        super().__init__()
        self._work, self._stop = work, False
        self.error = self.result = None

    def cancel(self):
        """Stops the work at its next progress report."""
        self._stop = True

    def _report(self, fraction, message=""):
        if self._stop:
            raise Cancelled
        self.progress.emit(float(fraction), message)

    def run(self):
        try:
            self.result = self._work(self._report)
        except BaseException as error:                  # shown to the user by the window
            self.error = error
            if not isinstance(error, (Cancelled, ValueError)):
                traceback.print_exc()
