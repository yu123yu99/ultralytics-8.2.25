import hashlib
from pathlib import Path

from yolov8.tests.fixtures import download_test_model as downloader


class _Response:
    def __init__(self, payload: bytes, url: str) -> None:
        self._payload = payload
        self._position = 0
        self._url = url
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def geturl(self) -> str:
        return self._url

    def read(self, size: int) -> bytes:
        chunk = self._payload[self._position : self._position + size]
        self._position += len(chunk)
        return chunk


def test_download_file_writes_atomically_after_size_and_digest_validation(tmp_path, monkeypatch):
    url = "https://example.test/model.pt"
    payload = b"verified-model-payload"
    destination = tmp_path / "model.pt"
    destination.write_bytes(b"previous-model")
    monkeypatch.setattr(
        downloader.urllib.request,
        "urlopen",
        lambda requested_url, timeout: _Response(payload, requested_url),
    )

    succeeded = downloader.download_file(
        url,
        destination,
        chunk_size=5,
        timeout_sec=2.0,
        minimum_bytes=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    assert succeeded is True
    assert destination.read_bytes() == payload
    assert not destination.with_name(".model.pt.part").exists()


def test_download_file_rejects_unsafe_scheme_without_touching_destination(tmp_path, monkeypatch):
    destination = tmp_path / "model.pt"
    destination.write_bytes(b"previous-model")
    network_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal network_called
        network_called = True
        raise AssertionError("network must not be called")

    monkeypatch.setattr(downloader.urllib.request, "urlopen", fail_if_called)

    succeeded = downloader.download_file(
        "file:///private/model.pt",
        destination,
        chunk_size=4,
        timeout_sec=2.0,
        minimum_bytes=1,
        expected_sha256="0" * 64,
    )

    assert succeeded is False
    assert network_called is False
    assert destination.read_bytes() == b"previous-model"


def test_download_file_removes_partial_file_on_digest_mismatch(tmp_path, monkeypatch):
    url = "https://example.test/model.pt"
    payload = b"tampered-model"
    destination = tmp_path / "model.pt"
    destination.write_bytes(b"previous-model")
    monkeypatch.setattr(
        downloader.urllib.request,
        "urlopen",
        lambda requested_url, timeout: _Response(payload, requested_url),
    )

    succeeded = downloader.download_file(
        url,
        destination,
        chunk_size=4,
        timeout_sec=2.0,
        minimum_bytes=1,
        expected_sha256="0" * 64,
    )

    assert succeeded is False
    assert destination.read_bytes() == b"previous-model"
    assert not destination.with_name(".model.pt.part").exists()


def test_model_search_checks_repository_fixture_first(tmp_path, monkeypatch):
    settings = downloader.ModelFixtureSettings(
        name="model.pt",
        url="https://example.test/model.pt",
        sha256="0" * 64,
        destination_dir=tmp_path,
        minimum_bytes=1,
        chunk_bytes=4,
        download_timeout_sec=2.0,
    )
    checked: list[Path] = []

    def fake_verify(path, **kwargs):
        checked.append(Path(path))
        return Path(path) == downloader.FIXTURE_DIR / settings.name

    monkeypatch.setattr(downloader, "verify_model_file", fake_verify)

    assert downloader.get_test_model_path(settings) == str(
        downloader.FIXTURE_DIR / settings.name
    )
    assert checked == [downloader.FIXTURE_DIR / settings.name]
