import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[3]


def test_metadata():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    data = metadata["project"]
    assert data["name"] == "mobilerun-agents"
    assert data["requires-python"] == ">=3.11,<3.14"
    for raw in [*data["dependencies"], *sum(data["optional-dependencies"].values(), [])]:
        dependency = Requirement(raw)
        if dependency.name == "anthropic":
            assert {s.operator for s in dependency.specifier} == {">=", "<"}
            assert any(s.operator == "<" and s.version == "2" for s in dependency.specifier)
            continue
        specifiers = {(item.operator, item.version) for item in dependency.specifier}
        if dependency.name in {"mobilerun", "mobilerun-core", "mobilerun-sdk"}:
            floors = {"mobilerun": "2.0.0", "mobilerun-core": "3.0.0", "mobilerun-sdk": "6.8.0"}
            ceilings = {"mobilerun": "2.1", "mobilerun-core": "3.1", "mobilerun-sdk": "7"}
            assert (">=", floors[dependency.name]) in specifiers
            assert ("<", ceilings[dependency.name]) in specifiers
        else:
            assert len(specifiers) == 1
            assert next(iter(specifiers))[0] == ">="
    sources = metadata["tool"].get("uv", {}).get("sources", {})
    assert not any(isinstance(source, dict) and "git" in source for source in sources.values())
    assert "mobilerun" not in sources
    groups = data["entry-points"]
    assert groups["mobilerun." "operators"] == {
        "agent": "mobilerun_agents:LocalAgentOperator",
        "planning": "mobilerun_agents:PlanningOperator",
    }
    assert set(groups["mobilerun.cli"]) == {"agent"}
    assert "mobilerun.agents" not in groups
    assert not (ROOT / "package.json").exists()
