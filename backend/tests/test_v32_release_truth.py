"""Release-truth contracts for v3.2: advertised version, judge model default, Qdrant Cloud auth."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider


def test_settings_advertise_v32_release_and_current_decision_model() -> None:
    """The API version reported by /health and the studio default must match the v3.2.2 release."""
    settings = Settings(_env_file=None)
    assert settings.app_version == "3.3.0-rc1"
    assert settings.jev_model_id == "typesafe/jev-1.16"


class _RecordingQdrantClient:
    """Captures AsyncQdrantClient constructor kwargs without opening a network connection."""

    instances: list["_RecordingQdrantClient"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        _RecordingQdrantClient.instances.append(self)

    async def close(self) -> None:
        return None


@pytest.mark.parametrize(
    ("configured_key", "expected_api_key"),
    [("cloud-secret", "cloud-secret"), ("", None)],
)
def test_qdrant_cloud_api_key_is_forwarded_to_remote_client(
    monkeypatch: pytest.MonkeyPatch,
    configured_key: str,
    expected_api_key: str | None,
) -> None:
    """Qdrant Cloud rejects unauthenticated calls, so QDRANT_API_KEY must reach the client."""
    _RecordingQdrantClient.instances = []
    monkeypatch.setattr(app_main, "AsyncQdrantClient", _RecordingQdrantClient)

    settings = Settings(
        _env_file=None,
        sqlite_url="sqlite+aiosqlite:///:memory:",
        qdrant_url="https://example-cluster.cloud.qdrant.io:6333",
        qdrant_api_key=configured_key,
    )
    app = create_app(
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={
            "LOCAL_ONPREM": FakeLLMProvider(),
            "CLOUD_API": FakeLLMProvider(),
        },
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    assert len(_RecordingQdrantClient.instances) == 1
    kwargs = _RecordingQdrantClient.instances[0].kwargs
    assert kwargs["url"] == "https://example-cluster.cloud.qdrant.io:6333"
    assert kwargs.get("api_key") == expected_api_key
