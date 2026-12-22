"""Value-free agent tools for a credential provider borrowed from core."""

from __future__ import annotations

from mobilerun.errors.credentials import CredentialFieldNotFound
from mobilerun.models.credentials import CredentialMetadata
from mobilerun_core import AsyncDevice
from mobilerun_core.resources.credentials import ANY_PACKAGE, AnyPackage, Credentials

from mobilerun_agents.agent.tools.resources.base import ResourceTools
from mobilerun_agents.models.agent.context import ContextItem


class CredentialTools(ResourceTools[Credentials]):
    """List metadata and type a credential without returning its value."""

    family = "vault"

    _projections = {"type_secret": "_type_secret"}
    _extras = {"list": "_list_credentials"}

    async def _list_credentials(
        self,
        package: str | None = None,
    ) -> list[CredentialMetadata]:
        """List available credential names without their values."""
        rows: list[CredentialMetadata] = []
        for entry in getattr(self.resource, "entries", ()):
            if package is not None and package != entry.package_name:
                continue
            row: CredentialMetadata = {
                "package": entry.package_name,
                "name": entry.credential_name,
                "fields": list(entry.fields),
            }
            if entry.source is not None:
                row["source"] = entry.source
            rows.append(row)
        return rows

    async def _type_secret(
        self,
        device: AsyncDevice,
        name: str,
        *,
        package: str | None = None,
        field: str | None = None,
        unscoped: bool = False,
    ) -> None:
        """Type a stored credential into the focused field without revealing it."""
        if unscoped and package is not None:
            raise CredentialFieldNotFound("Conflicting credential scope selectors")
        scope: str | None | AnyPackage = (
            ANY_PACKAGE if package is None and not unscoped else package
        )
        if scope is not ANY_PACKAGE:
            matches = [
                entry
                for entry in getattr(self.resource, "entries", ())
                if entry.credential_name == name
                and (field is None or field in entry.fields)
                and entry.package_name == scope
            ]
            if len(matches) != 1:
                raise CredentialFieldNotFound(
                    "Credential not found or ambiguous in the requested scope"
                )
        self.resource.check_bind(device)
        await Credentials.type_secret(self.resource, device, name, field=field, package_name=scope)

    async def context(self) -> list[ContextItem]:
        return [
            ContextItem(
                self.name,
                "credentials",
                {
                    "package": getattr(self.resource, "package_name", None),
                    "credential_names": list(getattr(self.resource, "credential_names", ())),
                },
            )
        ]
