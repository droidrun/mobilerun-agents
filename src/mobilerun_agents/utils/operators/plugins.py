"""Discover and validate installed operator classes without instantiating them."""

from importlib.metadata import EntryPoint
from inspect import Parameter, isabstract, signature

from mobilerun.addons.plugins import discover, distribution_name, load_entry
from mobilerun.errors import PluginAPIVersionError
from mobilerun_core import Operator

from mobilerun_agents.config import OPERATOR_ENTRY_POINT_GROUP
from mobilerun_agents.errors import OperatorPluginError


def load_operator(name: str) -> type[Operator]:
    """Resolve one installed operator by name, importing only its entry point."""
    entries = discover(OPERATOR_ENTRY_POINT_GROUP)
    entry = entries.get(name)
    if entry is None:
        available = ", ".join(entries) or "none"
        raise OperatorPluginError(f"Unknown operator {name!r}. Available operators: {available}.")
    return load_operator_entry(entry)


def load_operator_entry(entry: EntryPoint) -> type[Operator]:
    """Validate a selected operator entry, as used by plugin diagnostics."""
    label = f"Operator plugin {entry.name!r} from {distribution_name(entry)!r}"
    try:
        operator = load_entry(entry)
    except PluginAPIVersionError:
        raise
    except (Exception, SystemExit):
        pass
    else:
        if (
            not isinstance(operator, type)
            or not issubclass(operator, Operator)
            or operator is Operator
            or isabstract(operator)
        ):
            raise OperatorPluginError(f"{label} must export a concrete Operator subclass.")
        try:
            has_methods = callable(operator.do) and callable(operator.expect)
        except (Exception, SystemExit):
            has_methods = False
        if not has_methods:
            raise OperatorPluginError(f"{label} must export callable do and expect methods.")
        try:
            factory = signature(operator)
            arguments = {"resources": (), "registry": None}
            run = factory.parameters.get("run")
            if run is not None and run.kind == Parameter.POSITIONAL_ONLY:
                factory.bind(None, **arguments)
            else:
                if run is not None:
                    arguments["run"] = None
                factory.bind(**arguments)
        except Exception:
            pass
        else:
            return operator
        raise OperatorPluginError(
            f"{label} must be constructible with resources= and registry=, plus run for cloud plugins."
        )
    raise OperatorPluginError(f"{label} failed to load.")
