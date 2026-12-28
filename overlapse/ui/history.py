"""Undo and redo."""
LONGEST = 60            # states
PICTURES = 3            # built pictures kept for undo; they fill the graphics card's memory


class History:
    """Every state the project was in since it was last aligned. Aligning again starts a new history."""

    def __init__(self):
        self.states, self.at, self._alignment = [], -1, None

    def record(self, project, amend=False):
        """amend: the project was only brought up to date, so there is nothing new to undo."""
        state = project.edit_state()
        if self._alignment is not project.alignment:
            self.states, self.at, self._alignment = [], -1, project.alignment
        elif amend or self.states[self.at].edits == state.edits:
            self.states[self.at] = state
            self._limit_pictures()
            return
        self.states = [*self.states[:self.at + 1], state][-LONGEST:]
        self.at = len(self.states) - 1
        self._limit_pictures()

    def can_step(self, by):
        return 0 <= self.at + by < len(self.states)

    def step(self, project, by):
        """by: -1 to undo, 1 to redo."""
        self.at += by
        project.restore_edits(self.states[self.at])

    def _limit_pictures(self):
        kept = []
        for number in sorted(range(len(self.states)), key=lambda number: abs(number - self.at)):
            state = self.states[number]
            if state.picture is None or any(state.picture is picture for picture in kept):
                continue
            if len(kept) < PICTURES:
                kept.append(state.picture)
            else:
                state.picture = None
