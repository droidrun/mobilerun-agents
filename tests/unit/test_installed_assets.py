"""Assets and CLI must work from an installed wheel outside either checkout."""

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[2]
EMPTY = ROOT / ".build" / "empty-cwd"


def test_installed_assets_resolve_and_render_outside_checkout(agent_wheel_site):
    import hashlib

    source = ROOT / "src/mobilerun_agents"
    assets = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source / "assets").rglob("*.jinja2")
    }
    assert assets
    report_path = ROOT / ".build" / "split-report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    # The requested venv may itself live inside ROOT; exclude its source tree,
    # rather than incorrectly rejecting the installed wheel for that reason.
    checkouts = [str(ROOT / "src")]
    if report.get("base_source"):
        checkouts.append(report["base_source"])
    EMPTY.mkdir(parents=True, exist_ok=True)
    script = """
import hashlib, json, sys
from pathlib import Path
from importlib.resources import files
purelib = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(purelib))
from mobilerun_agents.utils.prompts.paths import resolve_prompt_path
import mobilerun_agents
package = Path(mobilerun_agents.__file__).resolve()
assert package.is_relative_to(purelib), (package, purelib)
checkouts = [Path(path).resolve() for path in json.loads(sys.argv[2])]
assert all(not package.is_relative_to(checkout) for checkout in checkouts)
assets = json.loads(sys.argv[1])
for name, digest in assets.items():
    resolved = resolve_prompt_path(name).resolve()
    resource = files('mobilerun_agents').joinpath(name)
    assert resolved == Path(str(resource)).resolve(), (name, resolved, resource)
    assert resolved.is_relative_to(purelib)
    assert all(not resolved.is_relative_to(checkout) for checkout in checkouts)
    assert hashlib.sha256(resolved.read_bytes()).hexdigest() == digest, name
from mobilerun_agents.utils.prompts.rendering import render_prompt
assert "Read the battery" in render_prompt("assets/prompts/llm/selection_request.jinja2", state="Read the battery")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            json.dumps(assets),
            json.dumps(checkouts),
            str(agent_wheel_site),
        ],
        cwd=EMPTY,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_installed_cli_help_from_empty_cwd(tmp_path):
    cases = [
        (["agent", "--help"], ("configure", "profiles", "providers", "run")),
        (["agent", "providers", "add", "--help"], ("--api-key-stdin",)),
        (["agent", "profiles", "add", "--help"], ("--model", "--reasoning", "--min-confidence")),
        (["agent", "configure", "--help"], ("--selector", "--planner", "--executor", "--delegate")),
        (["agent", "run", "--help"], ("--steps", "--setup", "--vision", "--agent-config", "--yes")),
    ]
    cli = Path(sys.executable).parent / "mobilerun"
    assert cli.is_file(), cli
    installed = version("mobilerun")
    required = SpecifierSet(">=2.0.0,<2.1")
    assert (
        installed in required
    ), f"Installed framework version mismatch: mobilerun {installed}; requires {required}"
    # Keep one clean process for the installed entry point, but don't import the
    # whole agent stack again for every help path.
    script = """
import json, logging, socket, subprocess, sys

def blocked(*args, **kwargs):
    raise AssertionError('network or child process during help')

socket.socket.connect = blocked
socket.create_connection = blocked
subprocess.Popen.__init__ = blocked

import mobilerun
assert not hasattr(mobilerun, 'MobileAgentState')
assert not any(name.startswith('mobilerun_agents') for name in sys.modules)
import mobilerun_agents
assert not logging.getLogger('mobilerun').handlers

from click.testing import CliRunner
from importlib.metadata import distribution

entry = next(ep for ep in distribution('mobilerun').entry_points
             if ep.group == 'console_scripts' and ep.name == 'mobilerun')
for args, expected in json.loads(sys.argv[1]):
    result = CliRunner().invoke(entry.load(), args)
    assert result.exit_code == 0, (args, result.output, result.exception)
    assert all(name in result.output for name in expected), (args, result.output)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(cases)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
