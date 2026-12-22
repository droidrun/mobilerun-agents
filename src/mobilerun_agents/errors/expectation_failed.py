from mobilerun_core.models.results import ExpectationResult


class ExpectationFailed(Exception):
    """The operator concluded that an expectation is false."""

    def __init__(self, result: ExpectationResult) -> None:
        self.result = result
        self.condition = result.condition
        self.reason = result.reason
        super().__init__(self.reason or f"Expectation failed: {self.condition}")
