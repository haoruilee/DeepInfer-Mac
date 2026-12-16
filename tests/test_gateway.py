"""Gateway selection, streaming, and transport failures before and after admission."""
import httpx
from fastapi.testclient import TestClient

from deepinfer_mac.gateway import Replica, create_gateway, reserve


def test_reservations_follow_load_and_session():
    a, b = Replica(8011), Replica(8012)
    assert reserve([a, b], "work") is a
    assert reserve([a, b], "work") is b
    a.pending = b.pending = 0
    a.session, b.session = "work", None
    a.latency, b.latency = 11, 10
    assert reserve([a, b], "work") is a
    a.latency = 60
    a.pending = 0
    assert reserve([a, b], "work") is b
    b.unavailable()
    assert reserve([a, b], None) is a


def test_connect_failure_and_streaming():
    app = create_gateway([8111, 8112])
    ports = []

    def handle(request):
        ports.append(request.url.port)
        if request.url.port == 8111:
            raise httpx.ConnectError("down")
        assert request.url.path == "/v1/messages"
        assert request.read() == b'{"stream":true}'
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=b"data: hello\n\ndata: [DONE]\n\n")

    with TestClient(app) as client:
        app.state.client._transport = httpx.MockTransport(handle)
        response = client.post("/v1/messages", content=b'{"stream":true}')
        assert ports == [8111, 8112]
        assert response.text == "data: hello\n\ndata: [DONE]\n\n"
        assert response.headers["x-deepinfer-replica"] == "8112"


def test_never_retry_after_admission():
    app = create_gateway([8111, 8112])
    ports = []

    def handle(request):
        ports.append(request.url.port)
        raise httpx.ReadTimeout("already admitted")

    with TestClient(app) as client:
        app.state.client._transport = httpx.MockTransport(handle)
        assert client.post("/v1/responses", json={}).status_code == 502
        assert ports == [8111]
        assert client.post("/v1/chat/completions", json={}).status_code == 502
        assert client.post("/v1/chat/completions", json={}).status_code == 503
