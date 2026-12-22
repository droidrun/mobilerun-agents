"""Resolve agent mode before billing or opening a device."""

import sys
from contextlib import nullcontext, redirect_stdout

import click
from mobilerun.cli.base import menu, prompts

from mobilerun_agents.config.settings import CLOUD_OPTIONS, LOCAL_OPTIONS


class RunCommand(click.Command):
    def invoke(self, ctx: click.Context) -> object:
        params = ctx.params
        cloud_options = [flag for key, flag in CLOUD_OPTIONS.items() if params[key] is not None]
        with redirect_stdout(sys.stderr) if params["as_json"] else nullcontext():
            interactive = menu.is_interactive()
            if interactive and not params["local"] and not cloud_options:
                backend = prompts.select_prompt(
                    "Agent",
                    [
                        prompts.SelectChoice("cloud", "Cloud agent (task credits)"),
                        prompts.SelectChoice("local", "Local agent (your model key)"),
                    ],
                )
                if backend is None:
                    ctx.exit()
                params["local"] = backend == "local"

            if params["goal"] is None:
                if not interactive:
                    raise click.UsageError("Missing argument 'GOAL'.")
                params["goal"] = prompts.text_prompt("Goal").strip()
                if not params["goal"]:
                    click.echo("Cancelled.", err=True)
                    ctx.exit()
            elif not params["goal"].strip():
                raise click.UsageError("GOAL must not be blank.")

            if params["local"]:
                if cloud_options:
                    raise click.UsageError(f"{', '.join(cloud_options)} is only for cloud runs.")
                if params["operator_name"] is not None and (
                    params["setup"] is not None or params["vision"] is not None or params["mask"]
                ):
                    raise click.UsageError(
                        "--operator cannot be combined with --setup, --vision, or --mask."
                    )
                if params["agent_config"] is not None:
                    config_option = next(p for p in self.params if p.name == "agent_config")
                    click.Path(exists=True, dir_okay=False).convert(
                        params["agent_config"], config_option, ctx
                    )
            else:
                local_options = [
                    flag for key, flag in LOCAL_OPTIONS.items() if params[key] not in (None, False)
                ]
                if local_options:
                    raise click.UsageError(f"{', '.join(local_options)} requires --local.")
                arg, flag = params["device_arg"], params["device_option"]
                if arg and flag and arg != flag:
                    raise click.UsageError(
                        "DEVICE and --device refer to different devices; choose one."
                    )
                if not (arg or flag or interactive):
                    raise click.UsageError("Pass DEVICE or --device in non-interactive mode.")

        return super().invoke(ctx)
