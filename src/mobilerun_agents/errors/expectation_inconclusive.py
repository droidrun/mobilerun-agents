from mobilerun_core.models.results import ExecutionResult, ExpectationVerdict


class ExpectationInconclusive(Exception):
    """The operator could not produce a reliable structured verdict."""

    def __init__(self, condition: str, execution: ExecutionResult[ExpectationVerdict]) -> None:
        self.condition = condition
        self.execution = execution
        super().__init__("Could not determine whether the expectation holds: no structured verdict")
