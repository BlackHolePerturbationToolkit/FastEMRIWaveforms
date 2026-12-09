"""Downloads by the file manager (`few.core.files.manager`), from a local HTTP server."""

import hashlib
import http.server
import pathlib
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from few.core import exceptions
from few.core.files.manager import FileManager, FileManagerOptions
from few.core.files.registry import RegistryStack

FILE_NAME = "data.bin"
CONTENT = bytes(range(256)) * 4096  # 1 MiB


class _Server(http.server.ThreadingHTTPServer):
    """Serves `body` for every GET, in pieces `delay` seconds apart, and counts the requests."""

    daemon_threads = True

    def __init__(self, body: bytes, declared_length: int, delay: float):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.body, self.declared_length, self.delay = body, declared_length, delay
        self.requests = 0
        self.count_lock = threading.Lock()

    @property
    def url(self) -> str:
        return "http://127.0.0.1:{}".format(self.server_address[1])


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        server = self.server
        with server.count_lock:
            server.requests += 1
        self.send_response(200)
        self.send_header("Content-Length", str(server.declared_length))
        self.end_headers()
        pieces = 8
        step = -(-len(server.body) // pieces)
        for start in range(0, len(server.body), step):
            self.wfile.write(server.body[start : start + step])
            self.wfile.flush()
            time.sleep(server.delay)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    servers = []

    def start(body=CONTENT, declared_length=None, delay=0.0) -> _Server:
        server = _Server(
            body, len(body) if declared_length is None else declared_length, delay
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _write_registry(path: pathlib.Path, url: str, content: bytes = CONTENT):
    path.write_text(
        textwrap.dedent(
            f"""\
            repositories:
              - name: local
                url_pattern: "{url}/%(filename)s"
            files:
              - name: {FILE_NAME}
                repositories: [local]
                checksums: [{{algorithm: sha256, value: "{hashlib.sha256(content).hexdigest()}"}}]
                tags: []
            """
        )
    )
    return path


def _manager(registry: pathlib.Path, storage: pathlib.Path) -> FileManager:
    # built by hand so that the test does not depend on (or disturb) the global configuration
    manager = FileManager.__new__(FileManager)
    manager._registries = RegistryStack(registry)
    manager._options = FileManagerOptions(
        storage_path=storage, download_path=storage / "download"
    )
    manager._cache = {}
    manager.download_dir.mkdir(
        parents=True, exist_ok=True
    )  # as FileManagerOptions.from_config
    return manager


def _files(directory: pathlib.Path) -> set:
    """Names of the files in `directory`, lock files aside."""
    if not directory.is_dir():
        return set()
    return {p.name for p in directory.iterdir() if not p.name.endswith(".lock")}


def test_download_installs_the_file(tmp_path, serve):
    server = serve()
    manager = _manager(_write_registry(tmp_path / "registry.yml", server.url), tmp_path)

    path = manager.get_file(FILE_NAME)

    assert path.read_bytes() == CONTENT
    assert _files(tmp_path / "download") == {FILE_NAME}
    # found locally from now on
    assert manager.get_file(FILE_NAME) == path
    assert server.requests == 1


def test_concurrent_processes_download_the_file_once(tmp_path, serve):
    server = serve(delay=0.05)
    registry = _write_registry(tmp_path / "registry.yml", server.url)

    code = textwrap.dedent(
        """\
        import hashlib, pathlib, sys
        sys.path.insert(0, sys.argv[1])
        from test_file_downloads import FILE_NAME, _manager
        path = _manager(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])).get_file(FILE_NAME)
        print(hashlib.sha256(path.read_bytes()).hexdigest())
        """
    )
    here = str(pathlib.Path(__file__).parent)
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code, here, str(registry), str(tmp_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]
    results = [process.communicate(timeout=300) for process in processes]

    for process, (out, err) in zip(processes, results):
        assert process.returncode == 0, err
        assert out.strip().splitlines()[-1] == hashlib.sha256(CONTENT).hexdigest()
    assert server.requests == 1
    assert _files(tmp_path / "download") == {FILE_NAME}


def test_file_failing_its_integrity_check_is_not_installed(tmp_path, serve):
    server = serve(body=b"not the expected content")
    manager = _manager(_write_registry(tmp_path / "registry.yml", server.url), tmp_path)

    with pytest.raises(exceptions.FileDownloadException):
        manager.get_file(FILE_NAME)

    assert _files(tmp_path / "download") == set()


def test_interrupted_download_is_not_installed(tmp_path, serve):
    # the server closes the connection after half of the announced length
    half = CONTENT[: len(CONTENT) // 2]
    server = serve(body=half, declared_length=len(CONTENT))
    manager = _manager(
        _write_registry(tmp_path / "registry.yml", server.url, content=half), tmp_path
    )

    with pytest.raises(exceptions.FileDownloadException):
        manager.get_file(FILE_NAME)

    assert _files(tmp_path / "download") == set()


def test_failed_download_keeps_the_lock_usable(tmp_path, serve):
    bad = serve(body=b"not the expected content")
    registry = tmp_path / "registry.yml"
    with pytest.raises(exceptions.FileDownloadException):
        _manager(_write_registry(registry, bad.url), tmp_path).get_file(FILE_NAME)

    good = serve()
    path = _manager(_write_registry(registry, good.url), tmp_path).get_file(FILE_NAME)
    assert path.read_bytes() == CONTENT
