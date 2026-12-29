import click


class SetupUsageError(click.ClickException):
    """Report a setup usage error without printing command help."""

    exit_code = 2
