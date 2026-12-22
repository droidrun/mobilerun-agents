from functools import wraps

import pytest
from mobilerun_core import AsyncDevice


@pytest.fixture(autouse=True)
def skip_device_wait(monkeypatch):
    # Core builds its native tool schema from attributes on the public method.
    @wraps(AsyncDevice.wait)
    async def wait(self, seconds):
        pass

    monkeypatch.setattr(AsyncDevice, "wait", wait)
