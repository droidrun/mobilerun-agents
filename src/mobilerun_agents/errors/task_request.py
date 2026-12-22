"""Indeterminate outcomes of task submission."""

from mobilerun.errors import MobilerunError


class TaskSubmissionOutcomeUnknown(MobilerunError):
    """A task may have been submitted, but its ID was not received."""

    def __init__(self) -> None:
        super().__init__(
            "Submission outcome unknown; check `mobilerun agent list` before retrying."
        )
