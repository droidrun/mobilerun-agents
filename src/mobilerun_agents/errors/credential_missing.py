from mobilerun.errors import CredentialNotFoundError


class CredentialMissing(CredentialNotFoundError):
    """No usable agent credential was supplied or saved."""
