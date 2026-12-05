"""Fixed-width working state for one conditionally addressable unknown."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Window:
    lo: int
    hi: int

    @property
    def midpoint(self):
        return self.lo + (self.hi - self.lo) // 2

    def update(self, at_or_after):
        if self.lo == self.hi:
            return self
        mid = self.midpoint
        return Window(self.lo, mid) if at_or_after else Window(mid + 1, self.hi)


class DocumentCondition:
    """Propose a real seek; only a complete, matched read can narrow the window."""
    def __init__(self, section):
        self.section = section
        self.window = None
        self.parent = None

    def action(self):
        if self.window is None:
            return b'Open the document.'
        if self.window.lo == self.window.hi:
            return None
        return f'Read at byte {self.window.midpoint}.'.encode('ascii')

    def observe(self, text, event_id):
        if event_id == self.parent:
            return False
        if self.window is None:
            extent = re.search(r'\bDocument size: ([0-9]+) bytes\.', text)
            if not extent:
                return False
            self.window = Window(0, int(extent[1]) - 1)
        else:
            sample = re.search(r'\bByte ([0-9]+); section ([0-9]+)\.', text)
            if not sample or int(sample[1]) != self.window.midpoint:
                return False
            self.window = self.window.update(int(sample[2]) >= self.section)
        self.parent = event_id
        return True
