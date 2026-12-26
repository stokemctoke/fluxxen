"""What one visitor has made and what they are looking at. No Gradio in here.

There is one Session per visitor, changed in place. That way a batch that is still running and a
click on an older image always work from the same, current information.
"""

from dataclasses import dataclass, field


@dataclass
class Batch:
    id: str
    colour: int  # position in theme.BATCH_COLOURS, before wrapping round
    count: int
    size: tuple
    model_name: str
    steps: int = 0  # for each image
    items: list = field(default_factory=list)
    running: bool = True
    zip: str | None = None  # all its images in one file, once made

    @property
    def waiting(self):
        """Images still to come."""
        return self.count - len(self.items) if self.running else 0

    @property
    def slots(self):
        return len(self.items) + self.waiting


@dataclass
class Session:
    batches: list = field(default_factory=list)  # newest first
    job: str | None = None
    batch: Batch | None = None  # the one on screen
    item: dict | None = None  # the image opened from it, if any
    status: str = ""

    def items(self):
        """Every image in history order: newest batch first, then 1 to 4 within it."""
        return [item for batch in self.batches for item in batch.items]

    def start(self, count, size, model_name, steps=0):
        colour = self.batches[0].colour + 1 if self.batches else 0
        self.batch = Batch(self.job, colour, count, size, model_name, steps)
        self.item = None
        self.batches.insert(0, self.batch)
        return self.batch

    def running(self):
        """The batch being made, which may not be the one on screen."""
        return next((batch for batch in self.batches if batch.running), None)

    def finish(self):
        """Close the current job, whether it completed, failed or was stopped."""
        for batch in self.batches:
            batch.running = False
        self.batches = [batch for batch in self.batches if batch.items]
        if self.batch and not self.batch.items:
            self.batch = self.batches[0] if self.batches else None

    def open(self, item):
        self.batch = next(batch for batch in self.batches if item in batch.items)
        self.item = item
        self.status = ""

    def close(self):
        """Back to the whole batch."""
        self.item = None
        self.status = ""

    def shown(self):
        """The image to show on its own, or None to show the batch as a grid."""
        if self.item:
            return self.item
        if self.batch and self.batch.slots == 1 and self.batch.items:
            return self.batch.items[0]
        return None
