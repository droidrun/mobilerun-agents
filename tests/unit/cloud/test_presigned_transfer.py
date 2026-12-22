import httpx
import pytest

from mobilerun_agents.clients.cloud.presigned_transfer import SignedHTTP


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_download_follows_cloud_redirect_and_closes_client(monkeypatch):
    original = httpx.AsyncClient
    requests = []
    clients = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(302, headers={"location": "http://localhost/image"})
        return httpx.Response(200, content=b"image")

    def make_client(**kwargs):
        client = original(transport=httpx.MockTransport(respond), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    assert await SignedHTTP.download("https://example.test/image") == b"image"
    assert [request.url.host for request in requests] == ["example.test", "localhost"]
    assert clients[0].is_closed
