import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def test_metadata():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    data = metadata["project"]
    assert data["name"] == "mobilerun-agents"
    assert data["version"] == "0.2.2"
    assert data["requires-python"] == ">=3.11,<3.14"
    for raw in [*data["dependencies"], *sum(data["optional-dependencies"].values(), [])]:
        dependency = Requirement(raw)
        assert dependency.name not in {"mobilerun-core", "mobilerun-sdk"}
        if dependency.name == "anthropic":
            assert {s.operator for s in dependency.specifier} == {">=", "<"}
            assert any(s.operator == "<" and s.version == "2" for s in dependency.specifier)
            continue
        specifiers = {(item.operator, item.version) for item in dependency.specifier}
        if dependency.name == "mobilerun":
            assert "1.0.1" not in dependency.specifier
            assert specifiers == {(">=", "2.0.0"), ("<", "3")}
        else:
            assert len(specifiers) == 1
            assert next(iter(specifiers))[0] == ">="
    sources = metadata["tool"].get("uv", {}).get("sources", {})
    assert not any(isinstance(source, dict) and "git" in source for source in sources.values())
    assert "mobilerun" not in sources
    groups = data["entry-points"]
    assert groups["mobilerun.operators"] == {
        "agent": "mobilerun_agents:MobilerunAgent",
        "planning": "mobilerun_agents:PlanningOperator",
    }
    assert set(groups["mobilerun.macro_handoff"]) == {"agent_macro"}
    assert set(groups["mobilerun.cli"]) == {"agent"}
    assert set(groups["mobilerun.operator_cli"]) == {"agent", "planning"}
    assert "mobilerun.agents" not in groups
    assert not (ROOT / "package.json").exists()
