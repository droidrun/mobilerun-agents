"""Named or positional resources bound to an operator."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TypeAlias

from mobilerun_core import Resource

ResourceGrant: TypeAlias = Resource | Callable[..., Awaitable[object]]
ResourceBindings: TypeAlias = Sequence[ResourceGrant] | Mapping[str, ResourceGrant]
