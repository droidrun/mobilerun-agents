from mobilerun.errors.base import MobilerunError


class _RequestError(MobilerunError, RuntimeError):
    """Safe for the base CLI renderer; details are debug-only exception notes."""
