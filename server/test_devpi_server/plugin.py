from __future__ import annotations

from .functional import MappMixin
from _pytest import capture
from bs4 import BeautifulSoup
from contextlib import closing
from contextlib import suppress
from devpi_common.metadata import parse_version
from devpi_common.terminal import TerminalWriter
from devpi_common.url import URL
from devpi_server.config import get_pluginmanager
from devpi_server.log import thread_clear_log
from devpi_server.log import threadlog
from devpi_server.main import XOM
from devpi_server.main import parseoptions
from devpi_server.markers import NotSet
from devpi_server.markers import notset
from devpi_server.model import remote
from devpi_server.model.config import ensure_list
from devpi_server.model.simpleapi import SIMPLE_API_V1_JSON
from devpi_server.normalized import normalize_name
from importlib import import_module
from importlib.util import resolve_name
from io import BytesIO
from pathlib import Path
from pyramid.authentication import b64encode
from pyramid.httpexceptions import status_map
from queue import Queue as BaseQueue
from typing import TYPE_CHECKING
from webtest import TestApp as TApp
from webtest import TestResponse
from webtest.forms import Upload
import httpdate
import httpx2 as httpx
import json
import mimetypes
import pytest
import re
import shutil
import socket
import subprocess
import sys
import time
import warnings
import webtest


if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from typing import Any
    from typing import Protocol

    HostPort = tuple[str, str | int]

    class GenPath(Protocol):
        def __call__(self, name: str | None = None) -> Path: ...

    class MockHTTPClient(Protocol):
        pass

    class MakeFunctionalTestApp(Protocol):
        def __call__(self, host_port: HostPort) -> FunctionalTestApp: ...

    class MakeMapp(Protocol):
        def __call__(
            self,
            testapp: TestApp | None = None,
            options: Iterable = (),
        ) -> Mapp: ...

    class MakeTestApp(Protocol):
        def __call__(self, xom: XOM) -> TestApp: ...

    class MakeXOM(Protocol):
        def __call__(
            self,
            opts: Iterable = (),
            *,
            http: MockHTTPClient | None = None,
            plugins: Iterable = (),
        ) -> XOM: ...


deprecated_names = dict(
    MyFunctionalTestApp="FunctionalTestApp",
    MyTestApp="TestApp",
)


def __getattr__(name: str) -> Any:
    if name in deprecated_names:
        (new_module_name, _sep, new_name) = resolve_name(
            deprecated_names[name], __spec__.parent
        ).rpartition(".")
        warnings.warn(
            f"{__name__}.{name} is deprecated, use {new_module_name}.{new_name} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        if new_module_name:
            new_module = import_module(new_module_name)
            return getattr(new_module, new_name)
        return globals()[new_name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def pytest_configure(config):
    config.addinivalue_line("markers", "mock_frt_http: mock FileReplicationThread.http")
    config.addinivalue_line(
        "markers",
        "no_storage_option: do not set the --storage option in fixtures")
    config.addinivalue_line(
        "markers",
        "nomocking: do not mock anything in fixtures")
    config.addinivalue_line(
        "markers",
        "notransaction: do not open a transaction")
    config.addinivalue_line(
        "markers",
        "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line(
        "markers",
        "start_threads: start devpi-server threads")
    config.addinivalue_line(
        "markers",
        "storage_with_filesystem: require a storage backend which puts uploaded files on the filesystem")
    config.addinivalue_line(
        "markers",
        "with_notifier: use the notifier thread")
    config.addinivalue_line(
        "markers",
        "writetransaction: start with a write transaction")


@pytest.fixture(scope="session")
def server_version():
    from devpi_server import __version__
    return parse_version(__version__)


def make_file_url(basename, content, stagename=None, baseurl="http://localhost/", add_hash=True):
    from devpi_server.filestore import get_hashes
    from devpi_server.filestore import make_splitdir
    hash_spec = get_hashes(content).get_default_spec()
    hashdir = "/".join(make_splitdir(hash_spec))
    if add_hash:
        s = "%s{stage}/+f/%s/%s#%s" % (baseurl, hashdir, basename, hash_spec)
    else:
        s = "%s{stage}/+f/%s/%s" % (baseurl, hashdir, basename)
    if stagename is not None:
        s = s.format(stage=stagename)
    return s


class _TimeoutQueue(BaseQueue):
    def get(
        self,
        block=True,  # noqa: FBT002 - API
        timeout=2,
    ):
        return BaseQueue.get(self, block=block, timeout=timeout)


log = threadlog


@pytest.fixture(autouse=True)
def _clear():
    thread_clear_log()


LOWER_ARGON2_MEMORY_COST = 8
LOWER_ARGON2_PARALLELISM = 1
LOWER_ARGON2_TIME_COST = 1


@pytest.fixture(autouse=True)
def lower_argon2_parameters(monkeypatch):
    from devpi_server.config import Config
    import argon2

    secret_parameters = argon2.Parameters(
        type=argon2.low_level.Type.ID,
        version=argon2.low_level.ARGON2_VERSION,
        salt_len=16,
        hash_len=16,
        time_cost=LOWER_ARGON2_TIME_COST,
        memory_cost=LOWER_ARGON2_MEMORY_COST,
        parallelism=LOWER_ARGON2_PARALLELISM)

    monkeypatch.setattr(
        Config, "_secret_parameters", secret_parameters)


@pytest.fixture
def TimeoutQueue():
    return _TimeoutQueue


@pytest.fixture
def caplog(caplog):
    import logging
    """ enrich the pytest-catchlog funcarg. """
    def getrecords(msgrex=None, minlevel="DEBUG"):
        if msgrex is not None:
            msgrex = re.compile(msgrex, re.DOTALL)
        minlevelno = {"DEBUG": 10, "INFO": 20, "WARNING": 30,
                      "ERROR": 40, "FATAL": 50}.get(minlevel)
        recs = []
        for rec in caplog.records:
            if rec.levelno < minlevelno:
                continue
            if msgrex is not None and not msgrex.search(rec.getMessage()):
                continue
            recs.append(rec)
        return recs
    caplog.getrecords = getrecords
    caplog.set_level(logging.NOTSET)
    return caplog


@pytest.fixture
def gen_path(request, tmp_path_factory):
    from _pytest import __version__
    from _pytest.pathlib import LOCK_TIMEOUT
    from _pytest.pathlib import make_numbered_dir_with_cleanup

    cache: list[str] = []
    pytest_910 = parse_version("9.1.0")
    pytest_version = parse_version(__version__)

    def gen_path(name=None):
        if not cache:
            prefix = re.sub(r"[\W]", "_", request.node.name)
            basedir = tmp_path_factory.mktemp(prefix, numbered=True)
            cache.append(basedir)
        else:
            basedir = cache[0]
        if name:
            path = basedir / name
            path.mkdir()
            return path
        kw = {} if pytest_version < pytest_910 else dict(register=lambda *_: None)
        return make_numbered_dir_with_cleanup(
            prefix="gen_path",
            keep=0,
            root=basedir,
            lock_timeout=LOCK_TIMEOUT,
            mode=0o700,
            **kw,
        )

    return gen_path


@pytest.fixture(autouse=True)
def auto_transact(request):
    names = request.fixturenames
    if ("xom" not in names and "keyfs" not in names) or (
            request.node.get_closest_marker("notransaction")):
        yield
        return
    keyfs = request.getfixturevalue("keyfs")

    write = bool(request.node.get_closest_marker("writetransaction"))
    keyfs.begin_transaction_in_thread(write=write)
    yield
    with suppress(AttributeError):  # already finished within the test
        keyfs.rollback_transaction_in_thread()


@pytest.fixture
def xom(makexom):
    xom = makexom([])
    yield xom
    xom.keyfs.release_all_wait_tx()


def _speed_up_sqlite(cls):
    old = cls._execute_conn_pragmas

    def _execute_conn_pragmas(self, conn, *, old=old):
        old(self, conn)
        c = conn.connection.cursor()
        c.execute("PRAGMA synchronous=OFF")
        c.close()

    cls._execute_conn_pragmas = _execute_conn_pragmas
    return old


@pytest.fixture(autouse=True, scope="session")
def _speed_up_sqla_lite():
    from devpi_server.keyfs_sqla_lite import Storage

    old = _speed_up_sqlite(Storage)
    yield
    Storage._execute_conn_pragmas = old  # type: ignore[method-assign]


@pytest.fixture(autouse=True, scope="session")
def _speed_up_sqla_lite_files():
    from devpi_server.keyfs_sqla_lite_files import Storage

    old = _speed_up_sqlite(Storage)
    yield
    Storage._execute_conn_pragmas = old  # type: ignore[method-assign]


@pytest.fixture(scope="session")
def mock():
    from unittest import mock
    return mock


@pytest.fixture(scope="session")
def storage_plugin(request):
    from pydoc import locate

    backend = getattr(request.config.option, "devpi_server_storage_backend", None)
    if backend is None:
        backend = "devpi_server.keyfs_sqla_lite"
    plugin = locate(backend)
    if plugin is None:
        raise RuntimeError("Couldn't find storage backend '%s'" % backend)
    return plugin


@pytest.fixture(scope="session")
def storage_info(request, storage_plugin):
    settings = {}
    fsbackend = getattr(request.config.option, "devpi_server_storage_fs_backend", None)
    if fsbackend is not None:
        settings["fsbackend"] = fsbackend
    return storage_plugin.devpiserver_describe_storage_backend(settings=settings)


@pytest.fixture(scope="session")
def storage_args(storage_info):
    def storage_args(basedir):
        args = []
        if storage_info.name != "sqlite" or storage_info.settings:
            storage_option = f"--storage={storage_info.name}"
            _get_test_storage_options = getattr(
                storage_info.storage_cls, "_get_test_storage_options", None
            )
            got_options = False
            if _get_test_storage_options:
                storage_options = _get_test_storage_options(str(basedir))
                got_options = storage_options
                storage_option = storage_option + storage_options
            if storage_info.settings:
                storage_options = ",".join(
                    f"{k}={v}" for k, v in storage_info.settings.items()
                )
                storage_option = (
                    f"{storage_option},{storage_options}"
                    if got_options
                    else f"{storage_option}:{storage_options}"
                )
            args.append(storage_option)
        return args
    return storage_args


@pytest.fixture(scope="session")
def storage_io_file_factory(storage_info):
    from devpi_server.config import get_io_file_factory

    return get_io_file_factory(storage_info)


@pytest.fixture
def makexom(
    request: pytest.FixtureRequest,
    gen_path: GenPath,
    http: MockHTTPClient,
    monkeypatch: pytest.MonkeyPatch,
    storage_args: Callable[[Path], list],
    storage_plugin: Any,
) -> MakeXOM:
    def makexom(  # noqa: PLR0912
        opts: Iterable = (), *, http: MockHTTPClient = http, plugins: Iterable = ()
    ) -> XOM:
        from devpi_server import auth_basic
        from devpi_server import auth_devpi
        from devpi_server import replica
        from devpi_server import view_auth
        from devpi_server import views
        from devpi_server.interfaces import verify_connection_interface
        from devpi_server.model import local
        plugins = [
            plugin[0] if isinstance(plugin, tuple) else plugin
            for plugin in plugins]
        plugins.extend(
            plugin
            for plugin in (
                auth_basic,
                auth_devpi,
                local,
                remote,
                replica,
                view_auth,
                views,
                storage_plugin,
            )
            if plugin not in plugins
        )
        pm = get_pluginmanager(load_entrypoints=False)
        for plugin in plugins:
            pm.register(plugin)
        no_storage_option = request.node.get_closest_marker("no_storage_option")
        serverdir = gen_path()
        fullopts = [
            str(x)
            for x in (
                "devpi-server",
                *([] if "--serverdir" in opts else ["--serverdir", serverdir]),
                *opts,
            )
        ]
        if not no_storage_option:
            _storage_args = storage_args(serverdir)
            if "--storage" in fullopts:
                assert len(_storage_args) == 1
                storage_options = fullopts[fullopts.index("--storage") + 1]
                assert storage_options.startswith(":")
                if ":" in _storage_args[0]:
                    _storage_args[0] = f"{_storage_args[0]},{storage_options[1:]}"
                else:
                    _storage_args[0] = f"{_storage_args[0]}{storage_options}"
            fullopts.extend(str(x) for x in _storage_args)
        config = parseoptions(pm, fullopts)
        if config.args.acl_index_create_remote is None:
            # BBB for tests
            config.args.acl_index_create_remote = ":USER:"
        if config.args.acl_user_create is None:
            # BBB for tests
            config.args.acl_user_create = ":ANONYMOUS:"
        config.init_nodeinfo()
        if (
            request.node.get_closest_marker("storage_with_filesystem")
            and not config.storage_info.storage_with_filesystem
        ):
            pytest.skip("The storage doesn't have marker 'storage_with_filesystem'.")
        if request.node.get_closest_marker("nomocking"):
            xom = XOM(config)
        else:
            xom = XOM(config, http=http)
            add_pypistage_mocks(monkeypatch, http)
        request.addfinalizer(xom.thread_pool.kill)
        request.addfinalizer(xom.http.close)
        if not no_storage_option:
            assert storage_plugin.__name__ in {
                x.__module__ for x in xom.keyfs._storage.__class__.__mro__}
            fsbackend = getattr(
                request.config.option, "devpi_server_storage_fs_backend", None
            )
            if fsbackend is not None:
                with xom.keyfs.get_connection() as conn:
                    assert xom.keyfs.io_file_factory is not None
                    assert (
                        xom.keyfs.io_file_factory(conn)
                        .__module__.split(".")[-1]
                        .removeprefix("filestore_")
                        == fsbackend
                    )
        # verify storage interface
        with xom.keyfs.get_connection() as conn:
            verify_connection_interface(conn)
        # initialize default indexes
        from devpi_server.main import init_default_indexes
        if not xom.config.primary_url:
            init_default_indexes(xom, empty_root_passwd=True)
        if request.node.get_closest_marker("start_threads"):
            xom.thread_pool.start()
        elif request.node.get_closest_marker("with_notifier"):
            xom.thread_pool.start_one(xom.keyfs.notifier)
        if not request.node.get_closest_marker("start_threads"):
            # we always need the async_thread
            xom.thread_pool.start_one(xom.async_thread)
        return xom
    return makexom


@pytest.fixture
def replica_xom(makexom, secretfile):
    from devpi_server.replica import register_key_subscribers
    primary_url = "http://localhost:3111"
    xom = makexom(["--primary-url", primary_url, "--secretfile", secretfile])
    register_key_subscribers(xom)
    return xom


@pytest.fixture
def makefunctionaltestapp() -> MakeFunctionalTestApp:
    def makefunctionaltestapp(host_port: HostPort) -> FunctionalTestApp:
        return FunctionalTestApp(host_port)
    return makefunctionaltestapp


@pytest.fixture
def maketestapp() -> MakeTestApp:
    def maketestapp(xom: XOM) -> TestApp:
        app = xom.create_app()
        mt = TestApp(app)
        mt.xom = xom
        return mt
    return maketestapp


@pytest.fixture
def makemapp(maketestapp: MakeTestApp, makexom: MakeXOM) -> MakeMapp:
    def makemapp(testapp: TestApp | None = None, options: Iterable = ()) -> Mapp:
        if testapp is None:
            testapp = maketestapp(makexom(options))
        m = Mapp(testapp)
        if hasattr(testapp, "xom"):
            m.xom = testapp.xom
        return m
    return makemapp


@pytest.fixture
def http(pypiurls: RemoteURL) -> MockHTTPClient:
    from .simpypi import make_simple_pkg_info

    class MockHTTPClient:
        def __init__(self):
            self.url2response = {}
            self.call_log = []
            self.Errors = (
                OSError,
                httpx.HTTPError,
                httpx.RequestError,
                httpx.StreamError,
            )

        async def async_get(
            self, url, *, allow_redirects, timeout=None, extra_headers=None
        ):
            response = self.__call__(
                url,
                allow_redirects=allow_redirects,
                extra_headers=extra_headers,
                timeout=timeout,
            )
            text = response.text if response.status_code < 300 else None
            return (response, text)

        def close(self):
            pass

        def get(self, url, *, allow_redirects, timeout=None, extra_headers=None):
            return self.__call__(
                url,
                allow_redirects=allow_redirects,
                extra_headers=extra_headers,
                timeout=timeout,
            )

        def post(self, url, *, data=None, files=None, extra_headers=None):
            return self.__call__(
                url, data=data, files=files, extra_headers=extra_headers
            )

        def stream(
            self,
            _cstack,
            _method,
            url,
            *,
            allow_redirects,
            content=None,
            timeout=None,
            extra_headers=None,
            raise_on_error=False,  # noqa: ARG002
        ):
            return self.__call__(
                url,
                allow_redirects=allow_redirects,
                content=content,
                extra_headers=extra_headers,
                timeout=timeout,
            )

        def __call__(self, url, *, allow_redirects=False, extra_headers=None, **kw):
            class mockresponse:
                headers: dict
                reason: str
                status_code: int
                text: str

                def __init__(xself, url):
                    fakeresponse = self.url2response.get(url)
                    from_list = False
                    if isinstance(fakeresponse, list):
                        if not fakeresponse:
                            pytest.fail(
                                f"http_api call to {url} has no further replies"
                            )
                        from_list = True
                        fakeresponse = fakeresponse.pop(0)
                    if fakeresponse is None:
                        fakeresponse = dict(status_code=404, reason="Not Found")
                    if "exception" in fakeresponse:
                        assert set(fakeresponse.keys()) == {"exception"}
                        raise fakeresponse["exception"]
                    fakeresponse["headers"] = httpx.Headers(
                        {
                            k: str(v)
                            for k, v in fakeresponse.setdefault("headers", {}).items()
                            if v is not None
                        }
                    )
                    xself.__dict__.update(fakeresponse)
                    if "url" not in fakeresponse:
                        xself.url = url
                    xself.allow_redirects = allow_redirects
                    if "content" in fakeresponse:
                        xself.raw = BytesIO(fakeresponse["content"])

                        def stream(self):
                            yield self.read()

                        xself.raw.stream = stream.__get__(xself.raw)  # type: ignore[attr-defined]
                    xself.headers.setdefault(
                        "content-type", fakeresponse.get("content_type", "text/html")
                    )
                    if "etag" in fakeresponse:
                        # add follow up response
                        new_response = dict(fakeresponse, status_code=304)
                        new_response.pop("etag")
                        if from_list:
                            self.url2response[url].append(new_response)
                        else:
                            self.url2response[url] = new_response
                        fakeresponse["headers"]["ETag"] = fakeresponse["etag"]

                def close(xself):
                    return

                def iter_bytes(xself, chunk_size):
                    yield xself.raw.read(chunk_size)

                def iter_raw(xself, chunk_size):
                    yield xself.raw.read(chunk_size)

                def json(xself):
                    return json.loads(xself.text)

                @property
                def reason_phrase(xself):
                    return xself.reason

                @property
                def status(xself):
                    return xself.status_code

                def __repr__(xself):
                    return f"<mockresponse {xself.status_code} url={xself.url}>"

            r = mockresponse(url)
            log.debug("returning %s", r)
            self.call_log.append(
                dict(
                    url=url,
                    allow_redirects=allow_redirects,
                    extra_headers=extra_headers,
                    kw=kw,
                    response=r,
                )
            )
            return r

        def _prepare_kw(self, kw):
            if "exception" in kw:
                return
            kw.setdefault("status_code", kw.pop("code", 200))
            kw.setdefault(
                "reason",
                getattr(status_map.get(kw["status_code"]), "title", "Devpi Mock Error"),
            )

        def set(self, url, **kw):
            """Set a reply for all future uses."""
            self._prepare_kw(kw)
            log.debug("set mocking response %s %s", url, kw)
            self.url2response[url] = kw

        def add(self, url, **kw):
            """Add a one time use reply to the url."""
            self._prepare_kw(kw)
            log.debug("add mocking response %s %s", url, kw)
            self.url2response.setdefault(url, []).append(kw)

        def mockresponse(self, url, **kw):
            self.set(url, **kw)

        def mock_simple(
            self,
            name,
            text="",
            pkgver=None,
            hash_type=None,
            pypiserial=10000,
            remoteurl=None,
            requires_python=None,
            **kw,
        ):
            ret, text = make_simple_pkg_info(
                name,
                text=text,
                pkgver=pkgver,
                hash_type=hash_type,
                pypiserial=pypiserial,
                requires_python=requires_python,
            )
            if remoteurl is None:
                remoteurl = pypiurls.simple
            headers = kw.setdefault("headers", {})
            if pypiserial is not None:
                headers["X-PYPI-LAST-SERIAL"] = str(pypiserial)
            kw.setdefault("url", URL(remoteurl).joinpath(name).asdir().url)
            self.mockresponse(text=text, **kw)
            return ret

    return MockHTTPClient()


@pytest.fixture
def keyfs(xom):
    return xom.keyfs


@pytest.fixture
def model(xom):
    return xom.model


@pytest.fixture
def devpiserver_makepypistage():
    def makepypistage(xom):
        from devpi_server.main import _pypi_ixconfig_default
        from devpi_server.model.remote import RemoteIndex
        from devpi_server.model.remote import RemoteIndexCustomizer
        from devpi_server.readonly import ensure_deeply_readonly

        # we copy _pypi_ixconfig_default, otherwise the defaults will
        # be modified during config updates later on
        return RemoteIndex(
            xom,
            username="root",
            index="pypi",
            ixconfig=ensure_deeply_readonly(dict(_pypi_ixconfig_default)),
            customizer_cls=RemoteIndexCustomizer,
        )
    return makepypistage


@pytest.fixture
def pypistage(devpiserver_makepypistage, xom):
    return devpiserver_makepypistage(xom)


def add_pypistage_mocks(monkeypatch, http):
    _projects: set = set()

    # add some mocking helpers
    remote.RemoteIndex.url2response = http.url2response  # type: ignore[attr-defined]

    def mock_simple(self, name, text=None, pypiserial=10000, **kw):
        cache_expire = kw.pop("cache_expire", True)
        if cache_expire:
            self.cache_retrieve_times.expire(name)
            self.cache_retrieve_times.release(name)
        add_to_projects = kw.pop("add_to_projects", True)
        if add_to_projects:
            self.mock_simple_projects(
                _projects.union([name]), cache_expire=cache_expire)
        return self.xom.http.mock_simple(name, text=text, pypiserial=pypiserial, **kw)

    monkeypatch.setattr(remote.RemoteIndex, "mock_simple", mock_simple, raising=False)

    def mock_simple_projects(self, projectlist, cache_expire=True):
        if cache_expire:
            self.cache_projectnames.expire()
        _projects.clear()
        _projects.update(projectlist)
        t = "".join(
            '<a href="%s">%s</a>\n' % (normalize_name(name), name)
            for name in projectlist)
        threadlog.debug("patching simple page with: %s" % t)
        self.xom.http.mockresponse(self.remote_url, code=200, text=t)

    monkeypatch.setattr(
        remote.RemoteIndex, "mock_simple_projects", mock_simple_projects, raising=False
    )

    def mock_extfile(self, path, content, **kw):
        headers = {
            "content-length": len(content),
            "content-type": mimetypes.guess_type(path),
            "last-modified": httpdate.unixtime_to_httpdate(int(time.time())),
        }
        url = URL(self.remote_url).joinpath(path)
        return self.xom.http.mockresponse(
            url.url, content=content, headers=headers, **kw
        )

    monkeypatch.setattr(remote.RemoteIndex, "mock_extfile", mock_extfile, raising=False)


class RemoteURL:
    def __init__(self, *, simple):
        self.simple = simple


@pytest.fixture
def pypiurls() -> RemoteURL:
    from devpi_server.main import _pypi_ixconfig_default

    return RemoteURL(simple=_pypi_ixconfig_default["remote_url"])


@pytest.fixture
def mapp(makemapp, testapp):
    return makemapp(testapp)


class Mapp(MappMixin):
    auth: tuple[str, str] | None
    testapp: TestApp
    xom: XOM

    def __init__(self, testapp):
        self.testapp = testapp
        self.current_stage = ""

    def _getindexname(self, indexname):
        if not indexname:
            assert self.current_stage, "no index in use, none specified"
            return self.current_stage
        return indexname

    def _wait_for_serial_in_result(self, r):
        commit_serial = int(r.headers["X-DEVPI-SERIAL"])
        self.xom.keyfs.notifier.wait_event_serial(commit_serial)

    def makepkg(self, basename, content, name, version):
        return content

    def delete_user(self, user, code=200):
        r = self.testapp.delete_json("/%s" % user, expect_errors=True)
        assert r.status_code == code

    def login(self, user="root", password="", code=200):
        api = self.getapi()
        r = self.testapp.post_json(
            api.login,
            {"user": user, "password": password},
            expect_errors=True,
            headers={'Accept': 'application/json'})
        assert r.status_code == code
        if code == 200:
            password = r.json.get("result", r.json)["password"]
            self.testapp.set_auth(user, password)
            self.auth = user, password

    def login_root(self) -> None:
        self.login("root", "")

    def logout(self):
        self.auth = self.testapp.auth = None

    def getuserlist(self):
        r = self.testapp.get_json("/", {"indexes": False})
        assert r.status_code == 200
        return r.json["result"]

    def getindexlist(self, user=None):
        if user is None:
            if self.testapp.auth is None:
                raise RuntimeError("Not logged in")
            user = self.testapp.auth[0]
        r = self.testapp.get_json("/%s" % user)
        assert r.status_code == 200
        name = r.json["result"]["username"]
        result = {}
        for index, data in r.json["result"].get("indexes", {}).items():
            result["%s/%s" % (name, index)] = data
        return result

    def getpkglist(self, indexname=None):
        indexname = self._getindexname(indexname)
        r = self.testapp.get_json("/%s" % indexname)
        assert r.status_code == 200
        return r.json["result"]["projects"]

    def getreleaseslist(self, name, *, code=200, indexname=None):
        indexname = self._getindexname(indexname)
        r = self.testapp.get_json("/%s/%s" % (indexname, name))
        assert r.status_code == code
        if r.status_code >= 300:
            return None
        result = r.json["result"]
        links = set()
        for version in result.values():
            for link in version["+links"]:
                links.add(link["href"])
        return sorted(links)

    def downloadrelease(self, code, url):
        r = self.testapp.get(url, expect_errors=True)
        if isinstance(code, tuple):
            assert r.status_code in code
        else:
            assert r.status_code == code
        if r.status_code < 300:
            return r.body
        return r.json

    def change_password(self, user, password):
        r = self.testapp.patch_json("/%s" % user, dict(password=password))
        assert r.status_code == 200
        if self.testapp.auth is None:
            raise RuntimeError("Not logged in")
        self.testapp.auth = (self.testapp.auth[0],
                             r.json["result"]["password"])

    def create_user(self, user, password, email="hello@example.com", code=201):
        reqdict = dict(password=password)
        if email:
            reqdict["email"] = email
        r = self.testapp.put_json("/%s" % user, reqdict, expect_errors=True)
        assert r.status_code == code
        if code == 201:
            res = r.json["result"]
            assert res["username"] == user
            assert res.get("email") == email

    def modify_user(self, user, code=200, password=None, **kwargs):
        reqdict = dict(kwargs)
        if password:
            reqdict["password"] = password
        r = self.testapp.patch_json("/%s" % user, reqdict, expect_errors=True)
        assert r.status_code == code
        if code == 200:
            assert r.json == dict(message="user updated")

    def create_and_login_user(self, user="someuser", password="123"):  # noqa: S107
        self.create_user(user, password)
        self.login(user, password)

    def use(self, stagename):
        stagename = stagename.strip("/")
        assert stagename.count("/") == 1, stagename
        self.api = self.getapi(stagename)
        self.api.stagename = stagename
        self.current_stage = stagename
        return self.api

    def getjson(self, path, code=200):
        r = self.testapp.get_json(path, {}, expect_errors=True)
        assert r.status_code == code
        if r.status_code == 302:
            return r.headers["location"]
        return r.json

    def create_index(self, indexname, indexconfig=None, use=True, code=200):
        if indexconfig is None:
            indexconfig = {}
        if "/" in indexname:
            user, index = indexname.split("/")
        else:
            if self.testapp.auth is None:
                raise RuntimeError("Not logged in")
            user, password = self.testapp.auth
            index = indexname
        r = self.testapp.put_json("/%s/%s" % (user, index), indexconfig,
                                  expect_errors=True)
        assert r.status_code == code
        if code in (200,201):
            assert r.json["result"]["type"] == indexconfig.get("type", "local")
            if use:
                return self.use("%s/%s" % (user, index))
        if code == 400:
            return r.json["message"]
        return None

    def modify_index(self, indexname: str, indexconfig: dict, code: int = 200) -> Any:
        if "/" in indexname:
            user, index = indexname.split("/")
        else:
            if self.testapp.auth is None:
                raise RuntimeError("Not logged in")
            user, password = self.testapp.auth
            index = indexname
        path = f"/{user}/{index}"
        expected_index_type = "local"
        if isinstance(indexconfig, dict):
            r = self.testapp.get_json(f"{path}?no_projects=", {}, expect_errors=True)
            assert r.json["type"] == "indexconfig"
            expected_index_type = r.json["result"]["type"]
        r = self.testapp.patch_json(path, indexconfig, expect_errors=True)
        assert r.status_code == code
        if code in (200,201):
            if isinstance(indexconfig, dict):
                assert r.json["result"]["type"] == expected_index_type
            return r.json["result"]
        if code == 400:
            return r.json["message"]
        return None

    def delete_index(self, indexname, code=201, waithooks=False):
        if "/" in indexname:
            user, index = indexname.split("/")
        else:
            if self.testapp.auth is None:
                raise RuntimeError("Not logged in")
            user, password = self.testapp.auth
            index = indexname
        r = self.testapp.delete_json("/%s/%s" % (user, index),
                                     expect_errors=True)
        if waithooks:
            self._wait_for_serial_in_result(r)
        assert r.status_code == code

    def set_custom_data(self, data, indexname=None):
        return self.set_key_value("custom_data", data, indexname=indexname)

    def set_key_value(self, key, value, indexname=None):
        indexname = self._getindexname(indexname)
        indexurl = "/" + indexname
        r = self.testapp.get_json(indexurl)
        result = r.json["result"]
        result[key] = value
        r = self.testapp.patch_json(indexurl, result)
        assert r.status_code == 200

    def set_indexconfig_option(self, key, value, indexname=None):
        indexname = self._getindexname(indexname)
        indexurl = "/" + indexname
        r = self.testapp.get_json(indexurl)
        result = r.json["result"]
        result[key] = value
        r = self.testapp.patch_json(indexurl, result)
        assert r.status_code == 200
        assert r.json["result"][key] == value

    def set_mirror_whitelist(self, whitelist, indexname=None):
        indexname = self._getindexname(indexname)
        r = self.testapp.get_json("/%s" % indexname)
        config = []
        if "mirror_whitelist" in r.json["result"]:
            config.append(f"mirror_whitelist={whitelist}")
        else:
            whitelist = ensure_list(whitelist)
            if whitelist in ("", []):
                config.append("project_inheritance_rules=")
            elif "*" in whitelist:
                config.append("project_inheritance_rules=allow all")
            else:
                for project in whitelist:
                    if project == "*":
                        continue
                    assert (
                        self.testapp.patch_json(
                            f"/{indexname}/{project}", ["inheritance_rules=allow all"]
                        ).status_code
                        == 200
                    )
        if config:
            r = self.testapp.patch_json("/%s" % (indexname,), config)
            assert r.status_code == 200

    def set_acl(self, users, acltype="upload", indexname=None):
        indexname = self._getindexname(indexname)
        r = self.testapp.get_json("/%s" % indexname)
        result = r.json["result"]
        if not isinstance(users, list):
            users = users.split(",")
        assert isinstance(users, list)
        result["acl_" + acltype] = users
        r = self.testapp.patch_json("/%s" % (indexname,), result)
        assert r.status_code == 200

    def get_acl(self, acltype="upload", indexname=None):
        indexname = self._getindexname(indexname)
        r = self.testapp.get_json("/%s" % indexname)
        return r.json["result"].get("acl_" + acltype, None)

    def get_mirror_whitelist(self, indexname=None):
        indexname = self._getindexname(indexname)
        result = self.testapp.get_json("/%s" % indexname).json["result"]
        if "mirror_whitelist" in result:
            return result["mirror_whitelist"]
        value = result["project_inheritance_rules"]
        if value == ["allow all"]:
            return ["*"]
        if value == ["block type:remote if local_exists"]:
            return []
        msg = f"Unknown value {value!r} for project_inheritance_rules"
        raise ValueError(msg)

    def delete_project(
        self,
        project: str,
        *,
        code: int = 200,
        indexname: str | None = None,
        force: bool = False,
        waithooks: bool = False,
    ) -> TestResponse:
        indexname = self._getindexname(indexname)
        path = f"/{indexname}/{project}"
        if force:
            path = f"{path}?force"
        r = self.testapp.delete_json(path, {}, expect_errors=True)
        assert r.status_code == code
        if waithooks:
            self._wait_for_serial_in_result(r)

    def set_versiondata(self, metadata, indexname=None, code=200,
                          waithooks=False,
                          set_whitelist=True):
        indexname = self._getindexname(indexname)
        metadata = metadata.copy()
        metadata[":action"] = "submit"
        r = self.testapp.post("/%s/" % indexname, metadata,
                              expect_errors=True)
        assert r.status_code == code
        if r.status_code == 200 and set_whitelist:
            whitelist = set(self.get_mirror_whitelist(indexname=indexname))
            whitelist.add(metadata["name"])
            self.set_mirror_whitelist(sorted(whitelist), indexname=indexname)
        if waithooks:
            self._wait_for_serial_in_result(r)
        return r

    def upload_file_pypi(
        self,
        basename: str,
        content: bytes,
        name: str | None = None,
        version: str | None = None,
        indexname: str | None = None,
        *,
        register: bool = True,
        code: int = 200,
        waithooks: bool = False,
        set_whitelist: bool = True,
    ) -> TestResponse:
        assert isinstance(content, bytes)
        indexname = self._getindexname(indexname)
        if register and code == 200:
            self.set_versiondata(
                dict(name=name, version=version), set_whitelist=set_whitelist)
        r = self.testapp.post("/%s/" % indexname,
            {":action": "file_upload", "name": name, "version": version,
             "content": Upload(basename, content)}, expect_errors=True)
        if code is not None:
            assert r.status_code == code
        if waithooks:
            self._wait_for_serial_in_result(r)

        # return the file url so users/callers can easily use it
        # (probably the official server response should include the url)
        r.file_url = make_file_url(basename, content, stagename=indexname)
        r.file_url_no_hash = make_file_url(
            basename, content, stagename=indexname, add_hash=False)
        r.file_relpath = r.file_url_no_hash.removeprefix(
            f"http://localhost/{indexname}/"
        )
        return r

    def push(self, name, version, index, indexname=None, code=200):
        indexname = self._getindexname(indexname)
        req = dict(name=name, version=version, targetindex=index)
        r = self.testapp.push(
            '/%s' % indexname, json.dumps(req), expect_errors=True)
        assert r.status_code == code
        return r

    def get_release_paths(self, project: str) -> list[str]:
        r = self.get_simple(project)
        pkg_url = URL(r.request.url)
        paths = [pkg_url.joinpath(link["href"]).path
                 for link in BeautifulSoup(r.body, "html.parser").find_all("a")]
        return paths

    def upload_doc(self, basename, content, name, version, indexname=None,
                         code=200, waithooks=False):
        indexname = self._getindexname(indexname)
        form = {":action": "doc_upload", "name": name,
                "content": Upload(basename, content)}
        if version:
            form["version"] = version
        r = self.testapp.post("/%s/" % indexname, form, expect_errors=True)
        assert r.status_code == code
        if waithooks:
            self._wait_for_serial_in_result(r)

        # return the file url so users/callers can easily use it
        # (probably the official server response should include the url)
        r.file_url = make_file_url(basename, content, stagename=indexname)
        r.file_url_no_hash = make_file_url(
            basename, content, stagename=indexname, add_hash=False)

        return r

    def upload_toxresult(
        self,
        path: str,
        content: bytes | str,
        code: int = 200,
        *,
        waithooks: bool = False,
    ) -> TestResponse:
        r = self.testapp.post(path, content, expect_errors=True)
        assert r.status_code == code
        if waithooks:
            self._wait_for_serial_in_result(r)
        return r

    def get_simple(
        self, project: str, *, code: int = 200, use_json: bool = False
    ) -> TestResponse:
        headers = {}
        if use_json:
            headers["Accept"] = SIMPLE_API_V1_JSON
        r = self.testapp.get(
            self.api.simpleindex + project + "/", expect_errors=True, headers=headers
        )
        assert r.status_code == code
        if use_json:
            assert "json" in r.content_type
        return r


@pytest.fixture
def noiter(monkeypatch):
    l = []

    def body(self):
        if self.headers["Content-Type"] != "application/octet-stream":
            return self.body_old
        if self.app_iter:
            l.append(self.app_iter)
        return None

    monkeypatch.setattr(TestResponse, "body_old", TestResponse.body,
                        raising=False)
    monkeypatch.setattr(TestResponse, "body", property(body))
    yield
    for x in l:
        x.close()


class TestApp(TApp):
    auth: tuple[str, str] | None = None
    xom: XOM

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.headers = {}

    def set_auth(self, user, password):
        self.auth = (user, password)

    def set_header_default(self, name, value):
        self.headers[str(name)] = str(value)

    def _gen_request(self, method, url, params=None, headers=None, **kw):
        headers = {} if headers is None else headers.copy()
        if self.auth:
            if not headers:
                headers = kw["headers"] = {}
            headers["X-Devpi-Auth"] = b64encode("%s:%s" % self.auth)

        # fill headers with defaults
        for name, val in self.headers.items():
            headers.setdefault(name, val)

        kw["headers"] = headers
        if params is not None:
            kw["params"] = params
        return super()._gen_request(method, url, **kw)

    def post(self, *args, **kwargs):
        code = kwargs.pop("code", None)
        if code is not None and code >= 300:
            kwargs.setdefault("expect_errors", True)
        r = self._gen_request("POST", *args, **kwargs)
        if code is not None:
            assert r.status_code == code
        return r

    def push(self, url, params=None, **kw):
        kw.setdefault("expect_errors", True)
        return self._gen_request("POST", url, params=params, **kw)

    def get(self, *args: Any, **kwargs: Any) -> TestResponse:
        kwargs.setdefault("expect_errors", True)
        accept = kwargs.pop("accept", None)
        if accept is not None:
            headers = kwargs.setdefault("headers", {})
            headers["Accept"] = str(accept)
        follow = kwargs.pop("follow", True)
        response = self._gen_request("GET", *args, **kwargs)
        if follow and response.status_code == 302:
            assert response.location != args[0]
            return self.get(response.location, *args[1:], **kwargs)
        return response

    def xget(self, code, *args, **kwargs):
        if code == 302:
            kwargs["follow"] = False
        r = self.get(*args, **kwargs)
        assert r.status_code == code
        return r

    def xdel(self, code, *args, **kwargs):
        kwargs.setdefault("expect_errors", True)
        r = self._gen_request("DELETE", *args, **kwargs)
        assert r.status_code == code
        return r

    def get_json(self, *args: Any, **kwargs: Any) -> TestResponse:
        headers = kwargs.setdefault("headers", {})
        headers["Accept"] = "application/json"
        return self.get(*args, **kwargs)


class FunctionalResponseWrapper:
    def __init__(self, response):
        self.res = response

    @property
    def body(self):
        return self.res.content

    @property
    def headers(self):
        return self.res.headers

    @property
    def json(self):
        return self.res.json()

    @property
    def location(self):
        return self.res.headers["location"]

    @property
    def request(self):
        return self.res.request

    @property
    def status_code(self):
        return self.res.status_code


class FunctionalTestApp(TestApp):
    def __init__(self, host_port):
        import json

        self.base_url = "http://%s:%s" % host_port
        self.headers = {}
        self.httpx = httpx
        self.JSONEncoder = json.JSONEncoder

    def _gen_request(self, method, url, params=None, headers=None, **kw):
        headers = {} if headers is None else headers.copy()
        if self.auth:
            headers["X-Devpi-Auth"] = b64encode("%s:%s" % self.auth)

        # fill headers with defaults
        for name, val in self.headers.items():
            headers.setdefault(name, val)

        kw = dict(headers=headers)
        if params and params is not webtest.utils.NoDefault:
            if method.lower() in ('post', 'put', 'patch'):
                if isinstance(params, dict):
                    kw["data"] = data = {}
                    kw["files"] = files = {}
                    for k, v in params.items():
                        if isinstance(v, Upload):
                            f = BytesIO(v.content)
                            files[k] = (
                                (v.filename, f)
                                if v.content_type is None
                                else (v.filename, f, v.content_type)
                            )
                        else:
                            data[k] = v
                else:
                    kw["data"] = params
            else:
                kw['params'] = params
        if '://' not in url:
            url = self.base_url + url
        meth = getattr(self.httpx, method.lower())
        r = meth(url, **kw)
        return FunctionalResponseWrapper(r)


@pytest.fixture
def testapp(maketestapp: MakeTestApp, xom: XOM) -> TestApp:
    return maketestapp(xom)


def get_open_port(host):
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind((host, 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port


def wait_for_port(host, port, timeout=60):
    while timeout > 0:
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.settimeout(1)
            if s.connect_ex((host, port)) == 0:
                return
        time.sleep(1)
        timeout -= 1
    raise RuntimeError(
        "The port %s on host %s didn't become accessible" % (port, host))


@pytest.fixture(scope="class")
def server_path():
    import tempfile
    srvdir = Path(
        tempfile.mkdtemp(prefix='test-', suffix='-server-directory'))
    yield srvdir
    shutil.rmtree(srvdir, ignore_errors=True)


@pytest.fixture(scope="module")
def call_devpi_in_dir():
    # let xproc find the correct executable instead of py.test
    devpigenconfig = shutil.which("devpi-gen-config")
    devpiimport = shutil.which("devpi-import")
    devpiinit = shutil.which("devpi-init")
    devpiserver = shutil.which("devpi-server")

    def devpi(server_dir, args):
        from _pytest.monkeypatch import MonkeyPatch
        from _pytest.pytester import RunResult
        from devpi_server.genconfig import genconfig
        from devpi_server.importexport import import_
        from devpi_server.init import init
        from devpi_server.main import main
        m = MonkeyPatch()
        m.setenv("DEVPISERVER_SERVERDIR", getattr(server_dir, 'strpath', server_dir))
        cap = capture.MultiCapture(
            in_=capture.FDCapture(0),
            out=capture.FDCapture(1),
            err=capture.FDCapture(2))
        cap.start_capturing()
        now = time.time()
        entry_point: Callable
        if args[0] == 'devpi-gen-config':
            m.setattr("sys.argv", [devpigenconfig])
            entry_point = genconfig
        elif args[0] == 'devpi-import':
            m.setattr("sys.argv", [devpiimport])
            entry_point = import_
        elif args[0] == 'devpi-init':
            m.setattr("sys.argv", [devpiinit])
            entry_point = init
        elif args[0] == 'devpi-server':
            m.setattr("sys.argv", [devpiserver])
            entry_point = main
        try:
            entry_point(argv=args)
        finally:
            m.undo()
            (out, err) = cap.readouterr()
            cap.stop_capturing()
            del cap
        return RunResult(
            0, out.split("\n"), err.split("\n"), time.time() - now)

    return devpi


@pytest.fixture(scope="class")
def primary_server_path(server_path):
    return server_path / "primary"


@pytest.fixture(scope="class")
def secretfile(server_path):
    import base64
    import secrets
    secretfile = server_path / 'testserver.secret'
    if not secretfile.exists():
        secretfile.write_bytes(base64.b64encode(secrets.token_bytes(32)))
        if sys.platform != "win32":
            secretfile.chmod(0o600)
    return str(secretfile)


@pytest.fixture(scope="class")
def primary_host_port(primary_server_path, secretfile, storage_args):
    host = 'localhost'
    port = get_open_port(host)
    args = [
        "devpi-server",
        "--debug",
        "--role",
        "primary",
        "--acl-index-create-remote",
        ":USER:",
        "--acl-user-create",
        ":ANONYMOUS:",
        "--secretfile",
        secretfile,
        "--argon2-memory-cost",
        str(LOWER_ARGON2_MEMORY_COST),
        "--argon2-parallelism",
        str(LOWER_ARGON2_PARALLELISM),
        "--argon2-time-cost",
        str(LOWER_ARGON2_TIME_COST),
        "--host",
        host,
        "--port",
        str(port),
        "--requests-only",
        "--serverdir",
        str(primary_server_path),
        *storage_args(primary_server_path),
    ]
    if not primary_server_path.joinpath('.nodeinfo').exists():
        subprocess.check_call(
            [  # noqa: S607
                "devpi-init",
                "--serverdir",
                str(primary_server_path),
                "--root-passwd",
                "",
                "--no-root-pypi",
                *storage_args(primary_server_path),
            ]
        )
    p = subprocess.Popen(args)
    try:
        wait_for_port(host, port)
        yield (host, port)
    finally:
        p.terminate()
        p.wait()


@pytest.fixture(scope="class")
def replica_server_path(server_path):
    return server_path / "replica"


@pytest.fixture(scope="class")
def replica_host_port(primary_host_port, replica_server_path, secretfile, storage_args):
    host = 'localhost'
    port = get_open_port(host)
    args = [
        "devpi-server",
        "--secretfile", secretfile,
        "--argon2-memory-cost", str(LOWER_ARGON2_MEMORY_COST),
        "--argon2-parallelism", str(LOWER_ARGON2_PARALLELISM),
        "--argon2-time-cost", str(LOWER_ARGON2_TIME_COST),
        "--host", host, "--port", str(port),
        "--serverdir", str(replica_server_path),
        *storage_args(replica_server_path)]
    if not replica_server_path.joinpath('.nodeinfo').exists():
        subprocess.check_call([  # noqa: S607
            "devpi-init",
            "--serverdir", str(replica_server_path),
            *storage_args(replica_server_path),
            "--role", "replica",
            "--primary-url", "http://%s:%s" % primary_host_port])
    p = subprocess.Popen(args)
    try:
        wait_for_port(host, port)
        yield (host, port)
    finally:
        p.terminate()
        p.wait()


nginx_conf_content = """
worker_processes  1;
daemon off;
pid nginx.pid;
error_log nginx_error.log;

events {
    worker_connections  32;
}

http {
    access_log off;
    default_type  application/octet-stream;
    sendfile        on;
    keepalive_timeout 0;
    client_body_temp_path client_body_temp;
    include nginx-devpi.conf;
}
"""


@pytest.fixture(scope="class")
def adjust_nginx_conf_content():
    def adjust_nginx_conf_content(content):
        return content
    return adjust_nginx_conf_content


def _nginx_host_port(host, port, call_devpi_in_dir, server_path, adjust_nginx_conf_content):
    import os
    nginx = shutil.which("nginx")
    if nginx is None:
        pytest.skip("No nginx executable found.")
    nginx = str(nginx)

    orig_dir = Path.cwd()
    os.chdir(server_path)
    try:
        args = ["devpi-gen-config", "--host", host, "--port", str(port)]
        if not server_path.joinpath('.nodeinfo').exists():
            call_devpi_in_dir(str(server_path), ["devpi-init"])
        call_devpi_in_dir(
            str(server_path),
            args)
    finally:
        os.chdir(orig_dir)
    nginx_directory = server_path / "gen-config"
    nginx_devpi_conf = nginx_directory / "nginx-devpi.conf"
    nginx_port = get_open_port(host)
    nginx_devpi_conf_content = nginx_devpi_conf.read_text()
    nginx_devpi_conf_content = nginx_devpi_conf_content.replace(
        "listen 80;",
        "listen %s;" % nginx_port)
    nginx_devpi_conf_content = adjust_nginx_conf_content(nginx_devpi_conf_content)
    nginx_devpi_conf.write_text(nginx_devpi_conf_content)
    nginx_conf = nginx_directory / "nginx.conf"
    nginx_conf.write_text(nginx_conf_content)
    try:
        subprocess.check_output([
            nginx, "-t",
            "-c", str(nginx_conf),
            "-p", str(nginx_directory)], stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        print(e.output, file=sys.stderr)
        raise
    p = subprocess.Popen([
        nginx, "-c", str(nginx_conf), "-p", str(nginx_directory)])
    return (p, nginx_port)


@pytest.fixture(scope="class")
def nginx_host_port(request, call_devpi_in_dir, server_path, adjust_nginx_conf_content):
    if sys.platform.startswith("win"):
        pytest.skip("no nginx on windows")
    # we need the skip above before primary_host_port is called
    (host, port) = request.getfixturevalue("primary_host_port")
    (p, nginx_port) = _nginx_host_port(
        host, port, call_devpi_in_dir, server_path, adjust_nginx_conf_content)
    try:
        wait_for_port(host, nginx_port)
        yield (host, nginx_port)
    finally:
        p.terminate()
        p.wait()


@pytest.fixture(scope="class")
def nginx_replica_host_port(request, call_devpi_in_dir, server_path, adjust_nginx_conf_content):
    if sys.platform.startswith("win"):
        pytest.skip("no nginx on windows")
    # we need the skip above before primary_host_port is called
    (host, port) = request.getfixturevalue("replica_host_port")
    (p, nginx_port) = _nginx_host_port(
        host, port, call_devpi_in_dir, server_path, adjust_nginx_conf_content)
    try:
        wait_for_port(host, nginx_port)
        yield (host, nginx_port)
    finally:
        p.terminate()
        p.wait()


@pytest.fixture(scope="session")
def simpypiserver():
    from .simpypi import SimPyPIRequestHandler
    from .simpypi import SimPyPIServer
    from devpi_common.types import ensure_unicode
    import threading

    host = 'localhost'
    port = get_open_port(host)
    server = SimPyPIServer((host, port), SimPyPIRequestHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    wait_for_port(host, port, 5)
    (server_host, server_port) = server.server_address  # type: ignore[misc]
    print(f"Started simpypi server {ensure_unicode(server_host)}:{server_port}")  # type: ignore[arg-type]
    return server


@pytest.fixture
def simpypi(simpypiserver):
    from .simpypi import SimPyPI
    simpypiserver.simpypi = SimPyPI(simpypiserver.server_address)
    return simpypiserver.simpypi


@pytest.fixture
def gen():
    return Gen()


class Gen:
    def __init__(self):
        from devpi_server.filestore import DEFAULT_HASH_TYPE
        from devpi_server.filestore import get_hashes

        self.DEFAULT_HASH_TYPE = DEFAULT_HASH_TYPE
        self.get_hashes = get_hashes

    def pypi_package_link(
        self,
        pkgname: str,
        *,
        hash_spec: bool | str = True,
        hash_type: NotSet | str = notset,
    ) -> URL:
        link = f"https://pypi.org/package/some/{pkgname}"
        if hash_spec is notset or hash_spec is True:
            if isinstance(hash_type, NotSet):
                hash_type = self.DEFAULT_HASH_TYPE
            hash_spec = self.get_hashes(
                link.encode(),
                hash_types=(hash_type,),
            ).get_spec(hash_type)
        return URL(f"{link}#{hash_spec}" if hash_spec else link)


@pytest.fixture
def pyramidconfig():
    from pyramid.testing import setUp
    from pyramid.testing import tearDown
    config = setUp()
    yield config
    tearDown()


@pytest.fixture
def dummyrequest(pyramidconfig):
    from pyramid.testing import DummyRequest
    request = DummyRequest()
    pyramidconfig.begin(request=request)
    return request


@pytest.fixture
def blank_request():
    from devpi_server.timeout import Timeout
    from pyramid.request import Request

    def blank_request(*args, **kwargs):
        start_timeout = kwargs.pop("start_timeout", True)
        request = Request.blank("/blankpath", *args, **kwargs)
        request.devpi_timeout = Timeout(5)
        if start_timeout:
            request.devpi_timeout.start()
        return request

    return blank_request


@pytest.fixture(scope="session")
def file_digest():
    from devpi_server import filestore

    def file_digest(content):
        rh = filestore.RunningHashes(filestore.DEFAULT_HASH_TYPE)
        rh.update(content)
        return rh.digests.get_default_value()

    return file_digest


@pytest.fixture(params=[None, "tox38"])
def tox_result_data(request):
    from test_devpi_server.example import tox_result_data as orig_tox_result_data
    import copy

    tox_result_data: dict = copy.deepcopy(orig_tox_result_data)
    if request.param == "tox38":
        retcode = int(tox_result_data['testenvs']['py27']['test'][0]['retcode'])
        tox_result_data['testenvs']['py27']['test'][0]['retcode'] = retcode
    return tox_result_data


@pytest.fixture
def terminalwriter():
    return TerminalWriter()


@pytest.fixture(autouse=True, scope="session")
def _default_hash_type():
    from devpi_server import filestore
    import os
    import warnings
    hash_type = os.environ.get("DEVPI_SERVER_TEST_DEFAULT_HASH_TYPE")
    if hash_type:
        assert hash_type != filestore.DEFAULT_HASH_TYPE
        warnings.warn(f"DEFAULT_HASH_TYPE set to {hash_type}", stacklevel=1)
        filestore.DEFAULT_HASH_TYPE = hash_type
    filestore.DEFAULT_HASH_TYPES = filestore._get_default_hash_types()
    _hash_types = os.environ.get("DEVPI_SERVER_TEST_ADDITIONAL_HASH_TYPES")
    if _hash_types:
        hash_types = [ht.strip() for ht in _hash_types.split(",")]
        for ht in hash_types:
            assert ht not in filestore.DEFAULT_HASH_TYPES
            filestore.DEFAULT_HASH_TYPES += (ht,)
        warnings.warn(f"ADDITIONAL_HASH_TYPES {hash_types!r}", stacklevel=1)


@pytest.fixture
def sorted_serverdir():
    def sorted_serverdir(path):
        return sorted(
            name
            for x in Path(path).iterdir()
            if not (name := x.name).endswith(("-shm", "-wal"))
        )

    return sorted_serverdir
