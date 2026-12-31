from pathlib import Path

from app.core.config import Settings


def test_release_workflow():
    version = Settings().app_version
    workflow = (
        Path(__file__).resolve().parents[2] / ".github/workflows/build-altare-image.yml"
    ).read_text()
    assert f'test "$PREFIX" = "v{version}"' in workflow
    assert f'h["version"] == "{version}"' in workflow
    assert f'c["app_version"] == "{version}"' in workflow
    assert "3.3.0" not in workflow
