"""Download cloud-hosted screenshots without account credentials."""

import httpx


class SignedHTTP:
    """Download signed screenshot URLs from the cloud."""

    @staticmethod
    async def download(url: str) -> bytes:
        """Follow cloud redirects and return the screenshot bytes."""
        async with httpx.AsyncClient(follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            return response.content
