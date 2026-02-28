"""

Implementation of the database layer for PyPI Package serving and
toxresult storage.

"""
from __future__ import annotations

from .config import hookimpl
from .exceptions import lazy_format_exception
from .filestore import AbsPath
from .filestore import BadGateway
from .filestore import Digests
from .filestore import MutableFileEntry
from .filestore import RunningHashes
from .filestore import key_from_link
from .filestore import split_name_version_pyversion_ext
from .htmlpage import HTMLPage
from .httpclient import FatalResponse
from .log import threadlog
from .markers import Absent
from .markers import absent
from .markers import deleted
from .markers import unknown
from .model import BaseStage
from .model import BaseStageCustomizer
from .model import ELink
from .model import Rel
from .model import ensure_boolean
from .normalized import NormalizedName
from .normalized import normalize_name
from .proxy import clean_response_headers
from .readonly import ensure_deeply_readonly
from asyncio import Future
from attrs import frozen
from contextlib import ExitStack
from devpi_common.metadata import BasenameMeta
from devpi_common.metadata import is_archive_of_project
from devpi_common.metadata import parse_version
from devpi_common.types import VersionStr
from devpi_common.types import cached_property
from devpi_common.url import URL
from email.message import Message
from functools import partial
from html.parser import HTMLParser
from pyramid.authentication import b64encode
from typing import TYPE_CHECKING
from typing import TypedDict
from typing import cast
from typing import overload
import contextlib
import json
import re
import threading
import time
import weakref


if TYPE_CHECKING:
    from .filestore import BaseFileEntry
    from .filestore import FileEntry
    from .httpclient import AsyncGetResponse
    from .httpclient import GetResponse
    from .httpclient import HTTPClient
    from .keyfs_types import LocatedKey
    from .keyfs_types import SearchKey
    from .keyfs_types import ULIDKey
    from .main import XOM
    from .markers import Unknown
    from .model import JoinedLink
    from .model import RequiresPython
    from .model import SimpleLinks
    from .model import Yanked
    from .readonly import DictViewReadonly
    from collections.abc import Iterator
    from typing import Any
    from typing import NotRequired
    import asyncio

    ProjectsResult = tuple[set[NormalizedName], str | None]
    JoinedLinkList = list[JoinedLink]
    ReleaseLinks = list["Link"]


class CacheLink(TypedDict):
    relpath: str
    hashes: NotRequired[dict[str, str]]
    requires_python: NotRequired[RequiresPython]
    yanked: NotRequired[Yanked]


class CacheInfo(TypedDict):
    serial: int
    etag: str | None


@frozen
class NewLinks:
    cache_info: CacheInfo
    releaselinks: ReleaseLinks
    devpi_serial: str | None


NewLinksFuture = Future[NewLinks]


SIMPLE_API_V1_JSON = "application/vnd.pypi.simple.v1+json"
SIMPLE_API_V1_VERSION = parse_version("1.0")
SIMPLE_API_V2_VERSION = parse_version("2.0")
SIMPLE_API_ACCEPT = ", ".join((
    "application/vnd.pypi.simple.v1+html;q=0.2",
    SIMPLE_API_V1_JSON,
    "text/html;q=0.01"))


def _headers_from_response(r):
    content_type = r.headers.get("content-type")
    if not content_type:
        content_type = "application/octet-stream"
    if isinstance(content_type, tuple):
        content_type = content_type[0]
    headers = {
        "X-Accel-Buffering": "no",  # disable buffering in nginx
        "content-type": content_type,
    }
    if "last-modified" in r.headers:
        headers["last-modified"] = r.headers["last-modified"]
    if "content-length" in r.headers:
        headers["content-length"] = str(r.headers["content-length"])
    return headers


def is_json_v1_api(response: GetResponse, text: str) -> bool:
    m = Message()
    m["content-type"] = response.headers.get("content-type", "application/octet-stream")
    content_type = m.get_content_type()
    return content_type == SIMPLE_API_V1_JSON or text.startswith("{")


class FileStreamer:
    def __init__(self, f, entry, response):
        self.hash_type = entry.best_available_hash_type
        self.hash_types = entry.default_hash_types
        self._hashes = entry.hashes
        self.relpath = entry.relpath
        self.response = response
        self.error = None
        self.f = f

    def __iter__(self):
        filesize = 0
        running_hashes = RunningHashes(self.hash_type, *self.hash_types)
        running_hashes.start()
        content_size = self.response.headers.get("content-length")

        yield _headers_from_response(self.response)

        data_iter = self.response.iter_raw(10240)
        while 1:
            data = next(data_iter, None)
            if data is None:
                break
            filesize += len(data)
            for rh in running_hashes._running_hashes:
                rh.update(data)
            self.f.write(data)
            yield data

        self.hashes = running_hashes.digests

        if content_size and int(content_size) != filesize:
            raise ValueError(
                "%s: got %s bytes of %r from remote, expected %s"
                % (self.relpath, filesize, self.response.url, content_size)
            )
        if self._hashes:
            err = self.hashes.exception_for(self._hashes, self.relpath)
            if err is not None:
                raise err


def iter_stream_remote_file(stage, url, headers):
    with contextlib.ExitStack() as cstack:
        headers.pop("User-Agent", None)
        r = stage.http.stream(
            cstack, "GET", url, allow_redirects=True, extra_headers=headers
        )
        if r.status_code != 200:
            r.close()
            msg = f"error {r.status_code} getting {url}"
            threadlog.error(msg)
            raise BadGateway(msg, code=r.status_code, url=url)
        try:
            yield clean_response_headers(r)
            yield from r.iter_raw(10240)
        except Exception as err:
            threadlog.error(str(err))
            raise


def iter_cache_remote_file(stage, entry, url):
    # we get and cache the file and some http headers from remote
    xom = stage.xom
    url = URL(url)

    with ExitStack() as cstack:
        r = stage.http.stream(cstack, "GET", url, allow_redirects=True)
        if r.status_code != 200:
            r.close()
            msg = f"error {r.status_code} getting {url}"
            threadlog.error(msg)
            raise BadGateway(msg, code=r.status_code, url=url)
        f = cstack.enter_context(entry.file_new_open())
        file_streamer = FileStreamer(f, entry, r)
        threadlog.info("reading remote: %r, target %s", URL(r.url), entry.relpath)

        try:
            yield from file_streamer
        except Exception as err:
            threadlog.error(str(err))
            raise

        if not entry.has_existing_metadata():
            with xom.keyfs.write_transaction(allow_restart=True):
                if entry.readonly:
                    entry = xom.filestore.get_file_entry_from_key(entry.key)
                entry.file_set_content(
                    f,
                    last_modified=r.headers.get("last-modified", None),
                    hashes=file_streamer.hashes,
                )
                if entry.project:
                    stage = xom.model.getstage(entry.user, entry.index)
                    # for mirror indexes this makes sure the project is in the database
                    # as soon as a file was fetched
                    stage.add_project_name(entry.project)
                # on Windows we need to close the file
                # before the transaction closes
                f.close()
        else:
            # the file was downloaded before but locally removed, so put
            # it back in place without creating a new serial
            with xom.keyfs.filestore_transaction():
                entry.file_set_content_no_meta(f, hashes=file_streamer.hashes)
                threadlog.debug(
                    "put missing file back into place: %s", entry.file_path_info
                )
                # on Windows we need to close the file
                # before the transaction closes
                f.close()


def iter_remote_file_replica(stage, entry, url):
    xom = stage.xom
    replication_errors = xom.replica_thread.shared_data.errors
    # construct primary URL with param
    primary_url = xom.config.primary_url.joinpath(entry.relpath).url
    if not url:
        threadlog.warn("missing private file: %s" % entry.relpath)
    else:
        threadlog.info("replica doesn't have file: %s", entry.relpath)

    with ExitStack() as cstack:
        r = stage.http.stream(
            cstack,
            "GET",
            primary_url,
            allow_redirects=True,
            extra_headers={xom.replica_thread.H_REPLICA_FILEREPL: "YES"},
        )
        if r.status_code != 200:
            r.close()
            msg = f"{primary_url}: received {r.status_code} from primary"
            if not url:
                threadlog.error(msg)
                raise BadGateway(msg)
            # try to get from original location
            headers = {}
            url = URL(url)
            username = url.username or ""
            password = url.password or ""
            if username or password:
                url = url.replace(username=None, password=None)
                auth = f"{username}:{password}".encode()
                headers["Authorization"] = f"Basic {b64encode(auth).decode()}"
            r = xom.http.stream(
                cstack, "GET", url, allow_redirects=True, extra_headers=headers
            )
            if r.status_code != 200:
                r.close()
                msg = f"{msg}\n{url}: received {r.status_code}"
                threadlog.error(msg)
                raise BadGateway(msg)
        cstack.callback(r.close)
        f = cstack.enter_context(entry.file_new_open())
        file_streamer = FileStreamer(f, entry, r)

        try:
            yield from file_streamer
        except Exception as err:  # noqa: BLE001 - we have to convert all exceptions
            # the file we got is different, so we fail
            raise BadGateway(str(err)) from err

        with xom.keyfs.filestore_transaction():
            entry.file_set_content_no_meta(f, hashes=file_streamer.hashes)
            # on Windows we need to close the file
            # before the transaction closes
            f.close()
            threadlog.debug(
                "put missing file back into place: %s", entry.file_path_info
            )
        # in case there were errors before, we can now remove them
        replication_errors.remove(entry)


def iter_fetch_remote_file(stage, entry, url):
    if not stage.xom.is_replica():
        yield from iter_cache_remote_file(stage, entry, url)
    else:
        yield from iter_remote_file_replica(stage, entry, url)


class Link(URL):
    def __init__(self, url="", *args, **kwargs):
        self.requires_python = kwargs.pop('requires_python', None)
        self.yanked = kwargs.pop('yanked', None)
        URL.__init__(self, url, *args, **kwargs)


class ProjectHTMLParser(HTMLParser):
    def __init__(self, url):
        HTMLParser.__init__(self)
        self.projects = set()
        self.baseurl = URL(url)
        self.basehost = self.baseurl.hostname
        self.project = None

    def handle_data(self, data):
        if self.project:
            self.project = data.strip()

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.project = None
            attrs = dict(attrs)
            if 'href' not in attrs:
                return
            href = attrs['href']
            if '://' not in href:
                project = href.rstrip('/').rsplit('/', 1)[-1]
            else:
                newurl = self.baseurl.joinpath(href)
                # remove trailing slashes, so basename works correctly
                newurl = newurl.asfile()
                if not newurl.is_valid_http_url():
                    return
                if not newurl.path.startswith(self.baseurl.path):
                    return
                if self.basehost != newurl.hostname:
                    return
                project = newurl.basename
            self.project = project

    def handle_endtag(self, tag):
        if tag == 'a' and self.project:
            self.projects.add(self.project)
            self.project = None


class ProjectJSONv1Parser:
    def __init__(self, url):
        self.baseurl = URL(url)

    def feed(self, data):
        meta = data['meta']
        api_version = parse_version(meta.get('api-version', '1.0'))
        if not (SIMPLE_API_V1_VERSION <= api_version < SIMPLE_API_V2_VERSION):
            raise ValueError(
                "Wrong API version %r in mirror json response."
                % api_version)
        self.projects = set(x['name'] for x in data['projects'])


class IndexParser:

    def __init__(self, project):
        self.project = normalize_name(project)
        self.basename2link = {}

    def _mergelink_ifbetter(self, newlink):
        """
        Stores a link given it's better fit than an existing one (if any).

        A link with hash_spec replaces one w/o it, even if the latter got other
        non-empty attributes (like requires_python), unlike the former.
        As soon as the first link with hash_spec is encountered, those that
        appear later are ignored.
        """
        entry = self.basename2link.get(newlink.basename)
        if entry is None or (not entry.hash_spec and (newlink.hash_spec or (
            not entry.requires_python and newlink.requires_python
        ))):
            self.basename2link[newlink.basename] = newlink
            threadlog.debug("indexparser: adding link %s", newlink)
        else:
            threadlog.debug("indexparser: ignoring candidate link %s", newlink)

    @property
    def releaselinks(self) -> ReleaseLinks:
        # the BasenameMeta wrapping essentially does link validation
        return [BasenameMeta(x).obj for x in self.basename2link.values()]

    def parse_index(self, disturl, html):
        p = HTMLPage(html, disturl.url)
        seen = set()
        for link in p.links:
            newurl = Link(link.url, requires_python=link.requires_python, yanked=link.yanked)
            if not newurl.is_valid_http_url():
                continue
            if is_archive_of_project(newurl, self.project):
                if not newurl.is_valid_http_url():
                    threadlog.warn("unparsable/unsupported url: %r", newurl)
                else:
                    seen.add(newurl.url)
                    self._mergelink_ifbetter(newurl)
                    continue


def parse_index(disturl, html):
    if not isinstance(disturl, URL):
        disturl = URL(disturl)
    project = disturl.basename or disturl.parentbasename
    parser = IndexParser(project)
    parser.parse_index(disturl, html)
    return parser


def parse_index_v1_json(disturl: URL | str, text: str) -> ReleaseLinks:
    if not isinstance(disturl, URL):
        disturl = URL(disturl)
    data = json.loads(text)
    meta = data['meta']
    api_version = parse_version(meta.get('api-version', '1.0'))
    if not (SIMPLE_API_V1_VERSION <= api_version < SIMPLE_API_V2_VERSION):
        raise ValueError(
            "Wrong API version %r in mirror json response."
            % api_version)
    result = []
    for item in data['files']:
        url = disturl.joinpath(item['url'])
        hashes = item['hashes']
        if 'sha256' in hashes:
            url = url.replace(fragment=f"sha256={hashes['sha256']}")
        elif hashes:
            url = url.replace(fragment="=".join(next(iter(hashes.items()))))
        # the BasenameMeta wrapping essentially does link validation
        result.append(BasenameMeta(Link(
            url,
            requires_python=item.get('requires-python'),
            yanked=item.get('yanked'))).obj)
    return result


def join_links_data(
    releaselinks: ReleaseLinks,
    key_index: LocatedKey | ULIDKey,
) -> JoinedLinkList:
    # build list of (key, href, require_python, yanked) tuples
    result = []
    keyfs = key_index.keyfs
    for releaselink in releaselinks:
        key = key_from_link(keyfs, releaselink, key_index)
        href = str(key.relpath)
        if releaselink.hash_spec:
            href = f"{href}#{releaselink.hash_spec}"
        result.append(
            (
                releaselink.basename,
                href,
                releaselink.requires_python,
                None if releaselink.yanked is False else releaselink.yanked,
            )
        )
    return result


class MirrorHTTPClient:
    http: HTTPClient

    def __init__(self, http, get_extra_headers, update_auth_candidates):
        self.http = http
        self.get_extra_headers = get_extra_headers
        self.update_auth_candidates = update_auth_candidates

    async def async_get(
        self,
        url: URL | str,
        *,
        allow_redirects: bool,
        timeout: float | None = None,
        extra_headers: dict | None = None,
    ) -> AsyncGetResponse:
        extra_headers = self.get_extra_headers(extra_headers)
        response, text = await self.http.async_get(
            url=URL(url).url,
            allow_redirects=allow_redirects,
            timeout=timeout,
            extra_headers=extra_headers,
        )
        # if we get an auth problem, see if we can try an alternative credential
        # to access the resource
        if (
            response.status_code in (401, 403)
            and not isinstance(response, FatalResponse)
            and self.update_auth_candidates(
                response.headers.get("WWW-Authenticate", ""),
            )
        ):
            return await self.async_get(
                url,
                allow_redirects=allow_redirects,
                timeout=timeout,
                extra_headers=extra_headers,
            )
        return response, text

    def get(self, url, *, allow_redirects, timeout=None, extra_headers=None):
        extra_headers = self.get_extra_headers(extra_headers)
        response = self.http.get(
            url=URL(url).url,
            allow_redirects=allow_redirects,
            timeout=timeout,
            extra_headers=extra_headers,
        )
        # if we get an auth problem, see if we can try an alternative credential
        # to access the resource
        if (
            response.status_code in (401, 403)
            and not isinstance(response, FatalResponse)
            and self.update_auth_candidates(
                response.headers.get("WWW-Authenticate", ""),
            )
        ):
            return self.get(
                url,
                allow_redirects=allow_redirects,
                timeout=timeout,
                extra_headers=extra_headers,
            )
        return response

    def stream(
        self, cstack, method, url, *, allow_redirects, timeout=None, extra_headers=None
    ):
        extra_headers = self.get_extra_headers(extra_headers)
        response = self.http.stream(
            cstack,
            method,
            URL(url).url,
            allow_redirects=allow_redirects,
            timeout=timeout,
            extra_headers=extra_headers,
        )
        # if we get an auth problem, see if we can try an alternative credential
        # to access the resource
        if (
            response.status_code in (401, 403)
            and not isinstance(response, FatalResponse)
            and self.update_auth_candidates(
                response.headers.get("WWW-Authenticate", ""),
            )
        ):
            return self.stream(
                cstack,
                method,
                url,
                allow_redirects=allow_redirects,
                timeout=timeout,
                extra_headers=extra_headers,
            )
        return response


class MirrorData:
    def __init__(self, stage: MirrorStage, project: NormalizedName) -> None:
        self._stage = weakref.ref(stage)
        self.project = project
        self.key_project = stage.key_project(self.project)

    def is_expired(self) -> bool:
        if self.key_project.exists(resolve_parents=True):
            stage = self.get_stage()
            return stage.cache_retrieve_times.is_expired(
                self.project, stage.cache_expiry
            )
        return True

    def get_cache_info(self) -> CacheInfo:
        cache_info = (
            self.get_stage()
            .key_projectcacheinfo(self.project)
            .with_resolved_parent()
            .get_mutable()
            if self.key_project.exists(resolve_parents=True)
            else {}
        )
        cache_info.setdefault("serial", -1)
        cache_info.setdefault("etag", None)
        return cast("CacheInfo", cache_info)

    def get_fresh_links(self) -> list | None:
        if not self.key_project.exists(resolve_parents=True):
            return None
        stage = self.get_stage()
        key_simpledata = stage.key_simpledata(
            project=self.project
        ).with_resolved_parent()
        username = stage.username
        index = stage.index
        links_with_data = []
        for k, v in key_simpledata.iter_ulidkey_values():
            entrypath = f"{username}/{index}/{v['relpath']}"
            if (
                "hashes" in v
                and (hash_spec := Digests(v["hashes"]).best_available_spec) is not None
            ):
                entrypath = f"{entrypath}#{hash_spec}"
            links_with_data.append(
                (
                    k.params["filename"],
                    entrypath,
                    v.get("requires_python"),
                    v.get("yanked"),
                )
            )
        if stage.offline and links_with_data is not None:
            entries = stage.get_entries_for_entrypaths(x[1] for x in links_with_data)
            links_with_data = ensure_deeply_readonly(
                [
                    link
                    for (link, entry) in zip(links_with_data, entries, strict=True)
                    if entry is not None and entry.file_exists()
                ]
            )
        return links_with_data

    def get_links(self) -> list | None:
        # we might implement caching in get_links
        return self.get_fresh_links()

    def get_stage(self) -> MirrorStage:
        stage = self._stage()
        assert stage is not None
        return stage

    def save_links(  # noqa: PLR0912
        self,
        releaselinks: ReleaseLinks,
        cache_info: CacheInfo | None,
    ) -> None:
        project = self.project
        stage = self.get_stage()
        tx = stage.keyfs.tx
        data: dict[str, CacheLink] = {}
        key_index = stage.key_index.resolve(fetch=True)
        keyfs = stage.keyfs
        name_key_file_map = {}
        name_url_map = {}
        name_version_map = {}
        seen_names = set()
        for releaselink in releaselinks:
            fn = releaselink.basename
            (projectname, version, _pyversion, _ext) = split_name_version_pyversion_ext(
                project, fn
            )
            if projectname not in seen_names:
                assert normalize_name(projectname) == project
                seen_names.add(projectname)
            name_version_map[fn] = version
            name_key_file_map[fn] = key = key_from_link(keyfs, releaselink, key_index)
            name_url_map[fn] = releaselink.geturl_nofragment().url
            link_data = data[fn] = CacheLink(relpath=key.name)
            if hash_spec := releaselink.hash_spec:
                link_data["hashes"] = Digests.from_spec(hash_spec)
            if rp := releaselink.requires_python:
                link_data["requires_python"] = rp
            if (
                y := None if releaselink.yanked is False else releaselink.yanked
            ) is not None:
                link_data["yanked"] = y
            del _ext, fn, hash_spec, key, link_data
            del projectname, releaselink, rp, version, y
        del key_index, keyfs, releaselinks
        with self.key_project.with_resolved_parent().update() as projectdata:
            projectdata["name"] = project.original
        del projectdata
        if cache_info is None:
            cache_info = self.get_cache_info()
        stage.key_projectcacheinfo(project).with_resolved_parent().set(
            cast("dict", cache_info)
        )
        key_mirrorfile = stage.key_mirrorfile(project).with_resolved_parent()
        key_simpledata = stage.key_simpledata(project).with_resolved_parent()
        name_key_mirrorfile_map = {}
        old = {}
        seen_names = set()
        for k, v in key_mirrorfile.iter_ulidkey_values():
            name_key_mirrorfile_map[k.name] = k
            if k.name not in name_version_map:
                (projectname, version, _pyversion, _ext) = (
                    split_name_version_pyversion_ext(project, k.name)
                )
                if projectname not in seen_names:
                    assert normalize_name(projectname) == project
                    seen_names.add(projectname)
                name_version_map[k.name] = version
                del _ext, projectname
            old[k.name] = v
            assert v["relpath"].endswith(f"/{k.name}"), (k, v)
        if old != data:
            threadlog.debug(
                "processing changed simplelinks for %s in %s", project, stage.index
            )
            num_unchanged = 0
            num_changed = 0
            num_deleted = 0
            num_new = 0
            for name, v in old.items():
                new_value = data.pop(name, absent)
                if new_value == v:
                    num_unchanged += 1
                    continue
                if isinstance(new_value, Absent):
                    num_deleted += 1
                    name_key_mirrorfile_map[name].delete()
                    key_simpledata(
                        version=name_version_map[name], filename=name
                    ).delete()
                else:
                    num_changed += 1
                    name_key_mirrorfile_map[name].set(cast("dict", new_value))
                    entry = MutableFileEntry(name_key_file_map[name])
                    entry.url = name_url_map[name]
                    if (hashes := new_value.get("hashes")) is not None:
                        entry._hashes = hashes
                        del hashes
                    entry.project = project
                    entry.version = name_version_map[name]
                    del entry
                    key_simpledata(version=name_version_map[name], filename=name).set(
                        cast("dict", new_value)
                    )
                del name
            del old
            new_mirrorfile_keys = [key_mirrorfile(name) for name in data]
            new_file_keys = [name_key_file_map[name] for name in data]
            new_simpledata_keys = []
            for _k, ulid_key in tx.resolve_keys(
                new_mirrorfile_keys, fetch=True, fill_cache=True, new_for_missing=True
            ):
                num_new += 1
                ulid_key.set(
                    {k: v for k, v in data[ulid_key.name].items() if k != "hashes"}
                )
                (projectname, version, _pyver, _ext) = split_name_version_pyversion_ext(
                    project, ulid_key.name
                )
                if projectname not in seen_names:
                    assert normalize_name(projectname) == project
                    seen_names.add(projectname)
                new_simpledata_keys.append(
                    key_simpledata(version=version, filename=ulid_key.name)
                )
            del new_mirrorfile_keys
            for _k, ulid_key in tx.resolve_keys(
                new_file_keys, fetch=True, fill_cache=True, new_for_missing=True
            ):
                entry = MutableFileEntry(ulid_key)
                name = entry.basename
                entry.url = name_url_map[name]
                if (hashes := data[name].get("hashes")) is not None:
                    entry._hashes = hashes
                    del hashes
                entry.project = project
                entry.version = name_version_map[name]
                del entry, name
            del new_file_keys
            for _k, ulid_key in tx.resolve_keys(
                new_simpledata_keys, fetch=True, fill_cache=True, new_for_missing=True
            ):
                ulid_key.set(data[ulid_key.params["filename"]])
            del data, new_simpledata_keys
            threadlog.debug(
                "%s new, %s deleted, %s changed, and %s unchanged simplelinks for %s in %s",
                num_new,
                num_deleted,
                num_changed,
                num_unchanged,
                project,
                stage.index,
            )
            # maintain list of currently cached project names to enable
            # deletion and offline mode
            stage.add_project_name(project)

        def on_commit():
            threadlog.debug("setting projects cache for %r", project)
            stage.cache_retrieve_times.refresh(project, cache_info["etag"])
            # make project appear in projects list even
            # before we next check up the full list with remote
            stage.cache_projectnames.add(project)

        tx.on_commit_success(on_commit)

    @contextlib.contextmanager
    def link_setter(self, filename: str) -> Iterator[dict]:
        project = self.project
        (projectname, version, _pyver, _ext) = split_name_version_pyversion_ext(
            project, filename
        )
        assert normalize_name(projectname) == project
        version = VersionStr(version)
        stage = self.get_stage()
        key_mirrorfile = stage.key_mirrorfile(project, filename).with_resolved_parent()
        key_simpledata = stage.key_simpledata(
            project, (version, filename)
        ).with_resolved_parent()
        with (
            key_mirrorfile.update() as mirrorfiledata,
            key_simpledata.update() as simpledata,
        ):
            assert not mirrorfiledata
            assert not simpledata
            data: dict = {}
            yield data
            mirrorfiledata.update({k: v for k, v in data.items() if k != "hashes"})
            simpledata.update(data)


class MirrorStage(BaseStage):
    _mirrordata: dict[NormalizedName, MirrorData]
    _offline_logging: set[str]

    def __init__(
        self,
        xom: XOM,
        username: str,
        index: str,
        ixconfig: DictViewReadonly[str, Any],
        customizer_cls: type,
    ) -> None:
        super().__init__(
            xom, username, index, ixconfig, customizer_cls)
        self.xom = xom
        self.offline = self.xom.config.offline_mode
        self.timeout = xom.config.request_timeout
        # use a minimum of 30 seconds as timeout for remote server and
        # 60 seconds when running as replica, because the list can be
        # quite large and the primary might take a while to process it
        self.projects_timeout = max(self.timeout, 60 if self.xom.is_replica() else 30)
        # used to log about stale projects only once
        self._offline_logging = set()
        self._mirrordata = {}

    @overload
    def key_mirrorfile(
        self, project: NormalizedName | str, filename: str
    ) -> LocatedKey[dict, DictViewReadonly]: ...

    @overload
    def key_mirrorfile(
        self, project: NormalizedName | str, filename: None = None
    ) -> SearchKey[dict, DictViewReadonly]: ...

    def key_mirrorfile(
        self, project: NormalizedName | str, filename: str | None = None
    ) -> LocatedKey[dict, DictViewReadonly] | SearchKey[dict, DictViewReadonly]:
        key = self.keyfs.schema.MIRRORFILE
        (kw, meth) = (
            ({}, key.search)
            if filename is None
            else (dict(filename=filename), key.locate)
        )
        return meth(
            user=self.username, index=self.index, project=normalize_name(project), **kw
        )

    @overload
    def key_projectcacheinfo(
        self, project: str
    ) -> LocatedKey[dict, DictViewReadonly]: ...

    @overload
    def key_projectcacheinfo(
        self, project: None
    ) -> SearchKey[dict, DictViewReadonly]: ...

    def key_projectcacheinfo(
        self, project: str | None = None
    ) -> LocatedKey[dict, DictViewReadonly] | SearchKey[dict, DictViewReadonly]:
        key = self.keyfs.schema.PROJECTCACHEINFO
        (kw, meth) = (
            ({}, key.search)
            if project is None
            else (dict(project=normalize_name(project)), key.locate)
        )
        return meth(user=self.username, index=self.index, **kw)

    @cached_property
    def http(self) -> MirrorHTTPClient:
        if self.xom.is_replica():
            get_extra_headers = (
                self.xom.replica_thread.connection.http.get_extra_headers
            )
        else:

            def get_extra_headers(extra_headers):
                # make a copy of extra_headers
                extra_headers = {} if extra_headers is None else dict(extra_headers)
                auth = self.mirror_url_authorization_header
                if auth:
                    extra_headers["Authorization"] = auth
                return extra_headers

        return MirrorHTTPClient(
            self.xom.http, get_extra_headers, self._update_auth_candidates
        )

    def _update_auth_candidates(self, auth_header):
        # if we have any auth candidates, the first one has just failed, so
        # discard it, allowing any others in the list to be tried
        # if we didn't have any auth candidates, try and obtain some
        auth_candidates = self.xom.setdefault_singleton(
            self.name, "auth_candidates", factory=list)
        if auth_candidates:
            auth_candidates.pop(0)
        else:
            hook = self.xom.config.hook
            auth_candidates.extend(hook.devpiserver_get_mirror_auth(
                mirror_url=self.mirror_url,
                www_authenticate_header=auth_header))
        # return True if we have any new credentials to try
        return len(auth_candidates) > 0

    @property
    def cache_expiry(self):
        return self.ixconfig.get(
            'mirror_cache_expiry', self.xom.config.mirror_cache_expiry)

    @property
    def ignore_serial_header(self):
        return self.ixconfig.get("mirror_ignore_serial_header", False)

    @property
    def mirror_url(self):
        if self.xom.is_replica():
            url = self.xom.config.primary_url.joinpath(self.name, "+simple")
        else:
            url = URL(self.ixconfig['mirror_url'])
        return url.asdir()

    @property
    def mirror_url_without_auth(self):
        return self.mirror_url.replace(username=None, password=None)

    @property
    def mirror_url_auth(self):
        url = self.mirror_url
        return dict(username=url.username, password=url.password)

    @property
    def mirror_url_authorization_header(self):
        # prefer plugin generated credentials as they will only get generated
        # if the url embedded auth has previously failed
        auth_candidates = self.xom.setdefault_singleton(
            self.name, "auth_candidates", factory=list)
        if auth_candidates:
            return auth_candidates[0]
        url = self.mirror_url
        if url.username or url.password:
            auth = f"{url.username or ''}:{url.password or ''}".encode()
            return f"Basic {b64encode(auth).decode()}"
        return None

    @property
    def provides_core_metadata(self) -> bool:
        return self.ixconfig.get("mirror_provides_core_metadata", False)

    @property
    def no_project_list(self) -> bool:
        return self.ixconfig.get('mirror_no_project_list', False)

    @property
    def use_external_url(self):
        return self.ixconfig.get('mirror_use_external_urls', False)

    def get_possible_indexconfig_keys(self):
        return (
            *(k for k, v in self.get_default_config_items()),
            "custom_data",
            "description",
            "mirror_cache_expiry",
            "mirror_ignore_serial_header",
            "mirror_no_project_list",
            "mirror_provides_core_metadata",
            "mirror_url",
            "mirror_use_external_urls",
            "mirror_web_url_fmt",
            "title",
        )

    def get_default_config_items(self):
        return [("volatile", True)]

    def normalize_indexconfig_value(self, key, value):
        if key == "volatile":
            return ensure_boolean(value)
        if key == "mirror_url":
            if not value.startswith(("http://", "https://")):
                raise self.InvalidIndexconfig([
                    "'mirror_url' option must be a URL."])
            return value
        if key == "mirror_cache_expiry":
            try:
                value = int(value)
            except (TypeError, ValueError) as e:
                raise self.InvalidIndexconfig([
                    "'mirror_cache_expiry' option must be an integer"]) from e
            return value
        if key == "mirror_ignore_serial_header":
            return ensure_boolean(value)
        if key == "mirror_no_project_list":
            return ensure_boolean(value)
        if key == "mirror_provides_core_metadata":
            return ensure_boolean(value)
        if key == "mirror_use_external_urls":
            return ensure_boolean(value)
        if key in ("custom_data", "description", "mirror_web_url_fmt", "title"):
            return value
        return None

    def delete(self) -> None:
        # delete all projects on this index
        key_project = self.key_project.with_resolved_parent()
        for key in list(key_project.iter_ulidkeys()):
            self.del_project(key.name)
            key.delete()
        BaseStage.delete(self)

    def add_project_name(self, project: NormalizedName | str) -> None:
        project = normalize_name(project)
        key_project = self.key_project(project).with_resolved_parent()
        with key_project.update() as projectdata:
            projectdata["name"] = project.original

    def del_project(self, project: NormalizedName | str) -> None:
        if not self.is_project_cached(project):
            raise KeyError("project not found")
        mirrorlinks = self._get_mirrordata(project)
        if (links := mirrorlinks.get_links()) is not None:
            for entry in (self._entry_from_href(x[1]) for x in links):
                if entry is None:
                    continue
                if entry.file_exists():
                    entry.delete()
        key_mirrorfile = self.key_mirrorfile(project).with_resolved_parent()
        key_simpledata = self.key_simpledata(project).with_resolved_parent()
        for key in (
            *key_mirrorfile.iter_ulidkeys(fill_cache=False),
            *key_simpledata.iter_ulidkeys(fill_cache=False),
        ):
            key.delete()
        self.cache_retrieve_times.expire(project)
        self.key_projectcacheinfo(project).with_resolved_parent().delete()
        self.key_project(project).with_resolved_parent().delete()

    def del_versiondata(
        self, project: NormalizedName | str, version: str, *, cleanup: bool = True
    ) -> None:
        project = normalize_name(project)
        if not self.has_project_perstage(project):
            raise self.NotFound("project %r not found on stage %r" %
                                (project, self.name))
        # since this is a mirror, we only have the simple links and no
        # metadata, so only delete the files and keep the simple links
        # for the possibility to re-download a release
        mirrorlinks = self._get_mirrordata(project)
        if (links := mirrorlinks.get_links()) is not None:
            entries_to_check = []
            for entry in (self._entry_from_href(x[1]) for x in links):
                if entry is None:
                    continue
                if entry.version == version and entry.file_exists():
                    entry.delete_file_only()
                elif cleanup:
                    entries_to_check.append(entry)
            if cleanup and not any(x.file_exists() for x in entries_to_check):
                key_mirrorfile = self.key_mirrorfile(project).with_resolved_parent()
                key_simpledata = self.key_simpledata(project).with_resolved_parent()
                for key in (
                    *key_mirrorfile.iter_ulidkeys(fill_cache=False),
                    *key_simpledata.iter_ulidkeys(fill_cache=False),
                ):
                    key.delete()
                self.key_project(project).with_resolved_parent().delete()

    def del_entry(self, entry: BaseFileEntry, *, cleanup: bool = True) -> None:
        project = entry.project
        if project is None:
            raise self.NotFound("no project set on entry %r" % entry)
        if not entry.file_exists():
            raise self.NotFound("entry has no file data %r" % entry)
        entry.delete()
        if cleanup:
            mirrorlinks = self._get_mirrordata(project)
            if (links := mirrorlinks.get_links()) is None:
                return
            if not any(self._is_file_cached(x) for x in links):
                key_mirrorfile = self.key_mirrorfile(project).with_resolved_parent()
                key_simpledata = self.key_simpledata(project).with_resolved_parent()
                for key in (
                    *key_mirrorfile.iter_ulidkeys(fill_cache=False),
                    *key_simpledata.iter_ulidkeys(fill_cache=False),
                ):
                    key.delete()
                self.key_project(project).with_resolved_parent().delete()

    @property
    def _list_projects_perstage_lock(self):
        """ get server wide lock for this index """
        return self.xom.setdefault_singleton(
            self.name, "projects_update_lock", factory=threading.Lock)

    @property
    def cache_projectnames(self) -> ProjectNamesCache:
        """ cache for full list of projectnames. """
        # we could keep this info inside keyfs but pypi.org
        # produces a several MB list of names and it changes often which
        # would spam the database.
        return self.xom.setdefault_singleton(
            self.name, "projectnames", factory=ProjectNamesCache)

    @property
    def cache_retrieve_times(self):
        """ per-xom RAM cache for keeping track when we last updated simplelinks. """
        # we could keep this info in keyfs but it would lead to a write
        # for each remote check.
        return self.xom.setdefault_singleton(
            self.name, "project_retrieve_times", factory=ProjectUpdateCache)

    def get_projects_timeout(self, timeout: float | None) -> float:
        return self.projects_timeout if timeout is None else timeout

    async def _get_remote_projects(
        self, projects_future: asyncio.Future[ProjectsResult]
    ) -> None:
        headers = {"Accept": SIMPLE_API_ACCEPT}
        etag = self.cache_projectnames.get_etag()
        if etag is not None:
            headers["If-None-Match"] = etag
        threadlog.debug(
            "fetching remote projects from %r with etag %r", self.mirror_url, etag
        )
        (response, text) = await self.http.async_get(
            self.mirror_url_without_auth,
            allow_redirects=True,
            extra_headers=headers,
        )
        if response.status_code == 304:
            raise self.UpstreamNotModified(
                f"{response.status_code} status on GET {self.mirror_url!r}", etag=etag
            )
        if response.status_code != 200 or isinstance(response, FatalResponse):
            raise self.UpstreamError(
                "URL %r returned %s %s",
                self.mirror_url,
                response.status_code,
                response.reason_phrase,
            )
        assert text is not None
        parser: ProjectHTMLParser | ProjectJSONv1Parser
        if is_json_v1_api(response, text):
            parser = ProjectJSONv1Parser(response.url)
            parser.feed(json.loads(text))
        else:
            parser = ProjectHTMLParser(response.url)
            parser.feed(text)
        projects_future.set_result(
            ({normalize_name(x) for x in parser.projects}, response.headers.get("ETag"))
        )

    def _stale_list_projects_perstage(self) -> set[NormalizedName]:
        key_project = self.key_project.with_resolved_parent()
        return {
            normalize_name(v["name"])
            for k, v in key_project.iter_ulidkey_values(fill_cache=False)
        }

    def _update_projects(
        self, timeout: float | None = None
    ) -> tuple[set[NormalizedName], bool]:
        projects_timeout = self.get_projects_timeout(timeout)
        projects_future = cast(
            "asyncio.Future[ProjectsResult]", self.xom.create_future()
        )
        try:
            self.xom.run_coroutine_threadsafe(
                self._get_remote_projects(projects_future),
                timeout=projects_timeout,
            )
        except TimeoutError:
            threadlog.warn(
                "serving stale projects for %r, getting data timed out after %s seconds",
                self.index,
                projects_timeout,
            )
            return (self._stale_list_projects_perstage(), True)
        except self.UpstreamNotModified as e:
            # the etag might have changed
            self.cache_projectnames.mark_current(e.etag)
            return (self._stale_list_projects_perstage(), False)
        except self.UpstreamError as e:
            threadlog.warn("upstream error (%s): using stale projects list", e)
            return (self._stale_list_projects_perstage(), True)
        (projects, etag) = projects_future.result()
        old = self.cache_projectnames.get()
        if self.cache_projectnames.exists() and old == projects:
            # mark current without updating contents
            self.cache_projectnames.mark_current(etag)
        else:
            self.cache_projectnames.set(set(projects), etag)

            # trigger an initial-load event on primary
            if not self.xom.is_replica():
                # make sure we are at the current serial
                # this avoids setting the value again when
                # called from the notification thread
                if not self.keyfs.tx.write:
                    self.keyfs.restart_read_transaction()
                k = self.keyfs.schema.MIRRORNAMESINIT.locate(
                    user=self.username, index=self.index
                ).with_resolved_parent()
                # when 0 it is new, when 1 it is pre 6.6.0 with
                # only normalized names
                if k.get() in (0, 1):
                    with self.keyfs.write_transaction(allow_restart=True):
                        k.set(2)
        return (projects, False)

    def _list_projects_perstage(
        self, *, timeout: float | None = None
    ) -> tuple[set[NormalizedName], bool]:
        """ Return the cached project names.

            Only for internal use which makes sure the data isn't modified.
        """
        if self.offline:
            threadlog.warn("offline mode: using stale projects list")
            return (self._stale_list_projects_perstage(), True)
        if self.no_project_list:
            # upstream of mirror configured as not having a project list
            # return only locally known projects
            return (self._stale_list_projects_perstage(), True)
        # try without lock first
        if not self.cache_projectnames.is_expired(self.cache_expiry):
            return (self.cache_projectnames.get(), False)
        lock = self._list_projects_perstage_lock
        projects_timeout = self.get_projects_timeout(timeout)
        threadlog.debug(
            "Acquiring projects list lock (%r) with timeout %s", lock, timeout
        )
        if lock.acquire(timeout=projects_timeout):
            try:
                # retry in case it was updated in another thread
                if not self.cache_projectnames.is_expired(self.cache_expiry):
                    return (self.cache_projectnames.get(), False)
                # no fresh projects or None at all, let's go remote
                return self._update_projects(timeout=timeout)
            finally:
                lock.release()
                threadlog.debug("Released projects list lock (%r)", lock)
        return (self._stale_list_projects_perstage(), True)

    def list_projects_perstage(self) -> dict[str, NormalizedName | str]:
        """ Return the project names. """
        # return a read-only version of the cached data,
        # so it can't be modified accidentally and we avoid a copy
        (projects, _stale) = self._list_projects_perstage()
        return ensure_deeply_readonly({v: v.original for v in projects})

    def is_project_cached(self, project: NormalizedName | str) -> bool:
        """ return True if we have some cached simpelinks information. """
        return self.key_projectcacheinfo(project).exists(resolve_parents=True)

    def _entry_from_href(self, href: str) -> FileEntry | None:
        # extract relpath from href by cutting of the hash
        abspath = AbsPath(re.sub(r"#.*$", "", href))
        return self.filestore.get_file_entry(abspath)

    def _is_file_cached(self, link):
        entry = self._entry_from_href(link[1])
        return entry is not None and entry.file_exists()

    def clear_simplelinks_cache(self, project: NormalizedName | str) -> None:
        # we have to set to an empty dict instead of removing the key, so
        # replicas behave correctly
        self.cache_retrieve_times.expire(project)
        self.key_projectcacheinfo(project).with_resolved_parent().set({})
        threadlog.debug("cleared cache for %s", project)

    async def _async_fetch_releaselinks(
        self,
        newlinks_future: NewLinksFuture,
        project: NormalizedName | str,
        cache_info: CacheInfo,
    ) -> None:
        # get the simple page for the project
        url = self.mirror_url.joinpath(project).asdir()
        get_url = self.mirror_url_without_auth.joinpath(project).asdir()
        threadlog.debug("reading index %r", url)
        headers = {"Accept": SIMPLE_API_ACCEPT}
        etag = self.cache_retrieve_times.get_etag(project) or cache_info["etag"]
        if etag is not None:
            headers["If-None-Match"] = etag
        (response, text) = await self.http.async_get(
            get_url, allow_redirects=True, extra_headers=headers
        )
        if response.status_code == 304:
            raise self.UpstreamNotModified(
                "%s status on GET %r" % (response.status_code, url),
                etag=etag)
        if response.status_code != 200 or isinstance(response, FatalResponse):
            if response.status_code == 404:
                # immediately cache the not found with no ETag
                self.cache_retrieve_times.refresh(project, None)
                raise self.UpstreamNotFoundError(
                    "not found on GET %r" % url)

            # we don't have an old result and got a non-404 code.
            raise self.UpstreamError("%s status on GET %r" % (
                response.status_code, url))

        # pypi.org provides X-PYPI-LAST-SERIAL header in case of 200 returns.
        # devpi-primary may provide a 200 but not supply the header
        # (it's really a 404 in disguise and we should change
        # devpi-server behaviour since pypi.org serves 404
        # on non-existing projects for a longer time now).
        # Returning a 200 with "no such project" was originally meant to
        # provide earlier versions of easy_install/pip to request the full
        # simple page.
        try:
            serial = int(response.headers.get("X-PYPI-LAST-SERIAL"))
        except (TypeError, ValueError):
            # handle missing or invalid X-PYPI-LAST-SERIAL header
            serial = -1

        if serial < (cache_serial := cache_info["serial"]):
            if not self.ignore_serial_header:
                msg = (
                    f"serial mismatch on GET {url!r}, "
                    f"cache_serial {cache_serial} is newer than returned serial {serial}"
                )
                raise self.UpstreamError(msg)
            # reset serial, so when switching back we get correct data
            serial = -1

        threadlog.debug("%s: got response with serial %s", project, serial)

        # check returned url has the same normalized name
        assert project == normalize_name(url.asfile().basename)

        assert text is not None
        # make sure we don't store credential in the database
        response_url = URL(str(response.url)).replace(username=None, password=None)
        # parse simple index's link
        if is_json_v1_api(response, text):
            releaselinks = parse_index_v1_json(response_url, text)
        else:
            releaselinks = parse_index(response_url, text).releaselinks
        newlinks_future.set_result(
            NewLinks(
                cache_info=CacheInfo(serial=serial, etag=response.headers.get("ETag")),
                releaselinks=releaselinks,
                devpi_serial=response.headers.get("X-DEVPI-SERIAL"),
            )
        )

    def _get_mirrordata(self, project: NormalizedName | str) -> MirrorData:
        project = normalize_name(project)
        if project not in self._mirrordata:
            self._mirrordata[project] = MirrorData(self, project)
        return self._mirrordata[project]

    def _update_simplelinks(
        self,
        project: NormalizedName | str,
        info: NewLinks,
        links: JoinedLinkList | None,
        newlinks: JoinedLinkList,
    ) -> SimpleLinks:
        if self.xom.is_replica():
            # on the replica we wait for the changes to arrive (changes were
            # triggered by our http request above) because we have no direct
            # writeaccess to the db other than through the replication thread
            # and we need the current data of the new entries
            _devpi_serial = info.devpi_serial
            if _devpi_serial is None:
                msg = f"no serial header from primary for {project}"
                raise self.UpstreamError(msg)
            devpi_serial = int(_devpi_serial)
            threadlog.debug("get_simplelinks pypi: waiting for devpi_serial %r",
                            devpi_serial)
            links = None
            if self.keyfs.wait_tx_serial(devpi_serial, timeout=self.timeout):
                threadlog.debug("get_simplelinks pypi: finished waiting for devpi_serial %r",
                                devpi_serial)
                # XXX raise TransactionRestart to get a consistent clean view
                self.keyfs.restart_read_transaction()
                mirrorlinks = self._get_mirrordata(project)
                links = mirrorlinks.get_fresh_links()
            if links is not None:
                self.keyfs.tx.on_commit_success(
                    partial(
                        self.cache_retrieve_times.refresh,
                        project,
                        info.cache_info["etag"],
                    )
                )
                return self.SimpleLinks(
                    links, core_metadata=self.provides_core_metadata
                )
            raise self.UpstreamError("no cache links from primary for %s" %
                                     project)

        with self.keyfs.write_transaction(allow_restart=True):
            # on the master we need to write the updated links.
            assert len(newlinks) == len(info.releaselinks)
            self._get_mirrordata(project).save_links(
                info.releaselinks,
                info.cache_info,
            )
            return self.SimpleLinks(newlinks, core_metadata=self.provides_core_metadata)

    async def _update_simplelinks_in_future(
        self,
        newlinks_future: NewLinksFuture,
        project: NormalizedName | str,
        lock: ProjectUpdateInnerLock,
    ) -> None:
        threadlog.debug("Awaiting simple links for %r", project)
        info = await newlinks_future
        threadlog.debug("Got simple links for %r", project)

        newlinks = join_links_data(info.releaselinks, self.key_index)
        with self.keyfs.write_transaction():
            self.keyfs.tx.on_finished(lock.release)
            # fetch current links
            mirrorlinks = self._get_mirrordata(project)
            links = mirrorlinks.get_fresh_links()
            if links is None or set(links) != set(newlinks):
                # we got changes, so store them
                self._update_simplelinks(project, info, links, newlinks)
                threadlog.debug(
                    "Updated simplelinks for %r in background", project)
            else:
                threadlog.debug("Unchanged simplelinks for %r", project)

    def get_simplelinks_perstage(self, project: NormalizedName | str) -> SimpleLinks:  # noqa: PLR0911, PLR0912
        """ return all releaselinks from the index, returning cached entries
        if we have a recent enough request stored locally.

        Raise UpstreamError if the pypi server cannot be reached or
        does not return a fresh enough page although we know it must
        exist.
        """
        project = normalize_name(project)
        lock = self.cache_retrieve_times.acquire(project, self.timeout)
        if lock is not None:
            self.keyfs.tx.on_finished(lock.release)
        mirrorlinks = self._get_mirrordata(project)
        is_expired = mirrorlinks.is_expired()
        if not is_expired and lock is not None:
            lock.release()

        links = mirrorlinks.get_links()
        if lock is None:
            if links is not None:
                threadlog.warn(
                    "serving stale links for %r, waiting for existing request timed out after %s seconds",
                    project, self.timeout)
                return self.SimpleLinks(
                    links, core_metadata=self.provides_core_metadata, stale=True
                )
            raise self.UpstreamError(
                f"timeout after {self.timeout} seconds while getting data for {project!r}")

        if self.offline and links is None:
            raise self.UpstreamError("offline mode")
        if links is not None and (self.offline or not is_expired):
            if self.offline and project not in self._offline_logging:
                threadlog.debug(
                    "using stale links for %r due to offline mode", project)
                self._offline_logging.add(project)
            return self.SimpleLinks(
                links, core_metadata=self.provides_core_metadata, stale=True
            )

        if links is None:
            is_retrieval_expired = self.cache_retrieve_times.is_expired(
                project, self.cache_expiry)
            if not is_retrieval_expired:
                raise self.UpstreamNotFoundError(
                    "cached not found for project %s" % project)
            else:
                exists = self.has_project_perstage(project)
                if exists is unknown and self.no_project_list:
                    pass
                elif not exists:
                    # immediately cache the not found with no ETag
                    self.cache_retrieve_times.refresh(project, None)
                    raise self.UpstreamNotFoundError(
                        "project %s not found" % project)

        newlinks_future = cast("NewLinksFuture", self.xom.create_future())
        try:
            self.xom.run_coroutine_threadsafe(
                self._async_fetch_releaselinks(
                    newlinks_future, project, mirrorlinks.get_cache_info()
                ),
                timeout=self.timeout,
            )
        except TimeoutError as e:
            if not self.xom.is_replica():
                # we process the future in the background
                # but only on primary, the replica will get the update
                # via the replication thread
                self.xom.create_task(
                    self._update_simplelinks_in_future(
                        newlinks_future, project, lock.defer()
                    )
                )
            if links is not None:
                threadlog.warn(
                    "serving stale links for %r, getting data timed out after %s seconds",
                    project,
                    self.timeout,
                )
                return self.SimpleLinks(
                    links, core_metadata=self.provides_core_metadata, stale=True
                )
            raise self.UpstreamError(
                f"timeout after {self.timeout} seconds while getting data for {project!r}"
            ) from e
        except self.UpstreamNotModified as e:
            if links is not None:
                # immediately update the cache
                self.cache_retrieve_times.refresh(project, e.etag)
                return self.SimpleLinks(
                    links, core_metadata=self.provides_core_metadata
                )
            if e.etag is None:
                threadlog.error(
                    "server returned 304 Not Modified, but we have no links"
                )
                raise
            # should not happen, but clear ETag and try again
            self.cache_retrieve_times.expire(project, etag=None)
            return self.get_simplelinks_perstage(project)
        except (self.UpstreamNotFoundError, self.UpstreamError) as e:
            # if we have an old result, return it. While this will
            # miss the rare event of actual project deletions it allows
            # to stay resilient against server misconfigurations.
            if links is not None:
                threadlog.warn(
                    "serving stale links, because of exception %s",
                    lazy_format_exception(e),
                )
                return self.SimpleLinks(
                    links, core_metadata=self.provides_core_metadata, stale=True
                )
            raise

        info = newlinks_future.result()

        newlinks = join_links_data(info.releaselinks, self.key_index)
        if links is not None and set(links) == set(newlinks):
            # no changes
            self.cache_retrieve_times.refresh(project, info.cache_info["etag"])
            return self.SimpleLinks(links, core_metadata=self.provides_core_metadata)

        return self._update_simplelinks(project, info, links, newlinks)

    def has_project_perstage(self, project: NormalizedName | str) -> bool | Unknown:
        project = normalize_name(project)
        if self.key_project(project).exists(resolve_parents=True):
            return True
        if self.no_project_list:
            return unknown
        # recheck full project list while abiding to expiration etc
        # use the internal method to avoid a copy
        if self.offline:
            return unknown
        (projects, stale) = self._list_projects_perstage(timeout=self.timeout)
        if project in projects:
            return True
        if stale:
            return unknown
        return False

    def has_version_perstage(self, project: str, version: str) -> bool:
        return version in self.list_versions_perstage(project)

    def list_versions_perstage(self, project):
        try:
            return set(x.version for x in self.get_simplelinks_perstage(project))
        except self.UpstreamNotFoundError:
            return set()

    def get_last_project_change_serial_perstage(self, project, at_serial=None):
        project = normalize_name(project)
        tx = self.keyfs.tx
        if at_serial is None:
            at_serial = tx.at_serial
        (last_serial, _projectname_ulid, projectname) = tx.get_last_serial_and_value_at(
            self.key_project(project).with_resolved_parent(), at_serial
        )
        if projectname in (absent, deleted):
            # the whole project never existed or was deleted
            return last_serial
        for mirrorfile_key in tx.conn.iter_ulidkeys_at_serial(
            (self.key_mirrorfile(project).with_resolved_parent(),),
            at_serial=at_serial,
            fill_cache=False,
            with_deleted=True,
        ):
            last_serial = max(last_serial, mirrorfile_key.last_serial)
            if last_serial >= at_serial:
                return last_serial
        return last_serial

    def _get_elink_from_entry(self, entry: BaseFileEntry) -> ELink | None:
        return ELink(
            entry,
            dict(
                rel=Rel.ReleaseFile,
                entrypath=entry.relpath,
                relpath=entry.index_relpath,
                hashes=entry.hashes,
            ),
        )

    def _get_elink_dicts(
        self, project: str, version: str, *, rel: Rel | None = None
    ) -> list:
        if rel not in (Rel.ReleaseFile, None):
            return []
        verdata = self.get_versiondata_perstage(project, version, with_elinks=True)
        return verdata["+elinks"]

    def _get_elinks(
        self, project: str, version: str, *, rel: Rel | None = None
    ) -> list:
        elinks = self._get_elink_dicts(project, version, rel=rel)
        entries = {
            e.abspath: e
            for e in self.get_entries_for_entrypaths(l["entrypath"] for l in elinks)
            if e is not None
        }
        return [ELink(entries[l["entrypath"]], l) for l in elinks]

    def get_versiondata_perstage(
        self,
        project: NormalizedName | str,
        version: str,
        *,
        with_elinks: bool = True,
    ) -> DictViewReadonly[str, Any]:
        # we do not use normalize_name name here, so the returned data
        # contains whatever this method was called with, which is hopefully
        # the title from the project list
        verdata: dict[str, Any] = {}
        for sm in self.get_simplelinks_perstage(project):
            link_version = sm.version
            if version == link_version:
                if not verdata:
                    verdata['name'] = project
                    verdata['version'] = version
                if sm.require_python is not None:
                    verdata['requires_python'] = sm.require_python
                if sm.yanked is not None and sm.yanked is not False:
                    verdata['yanked'] = sm.yanked
                if with_elinks:
                    elinks = verdata.setdefault("+elinks", [])
                    elinks.append(
                        dict(
                            rel=Rel.ReleaseFile,
                            relpath=sm.relpath,
                            entrypath=sm.path,
                            hashes=sm.hashes,
                        )
                    )
        return ensure_deeply_readonly(verdata)


class MirrorCustomizer(BaseStageCustomizer):
    pass


@hookimpl
def devpiserver_get_stage_customizer_classes():
    # prevent plugins from installing their own under the reserved names
    return [
        ("mirror", MirrorCustomizer)]


class ProjectNamesCache:
    """ Helper class for maintaining project names from a mirror. """

    _data: set[NormalizedName]
    _etag: str | None
    _lock: threading.RLock
    _timestamp: float

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._timestamp = -1
        self._data = set()
        self._etag = None

    def exists(self) -> bool:
        with self._lock:
            return self._timestamp != -1

    def expire(self) -> None:
        with self._lock:
            self._timestamp = 0

    def is_expired(self, expiry_time: float) -> bool:
        with self._lock:
            return (time.time() - self._timestamp) >= expiry_time

    def get(self) -> set[NormalizedName]:
        return self._data

    def get_etag(self) -> str | None:
        return self._etag

    def add(self, project: NormalizedName | str) -> None:
        """ Add project to cache. """
        with self._lock:
            self._data.add(normalize_name(project))

    def discard(self, project: NormalizedName | str) -> None:
        """ Remove project from cache. """
        with self._lock:
            self._data.discard(normalize_name(project))

    def set(self, data: set[NormalizedName], etag: str | None) -> None:
        """ Set data and update timestamp. """
        with self._lock:
            if data != self._data:
                assert isinstance(data, set)
                if len(data):
                    assert isinstance(next(iter(data)), NormalizedName)
                self._data = data
            self.mark_current(etag)

    def mark_current(self, etag: str | None) -> None:
        with self._lock:
            self._timestamp = time.time()
            self._etag = etag


class ProjectUpdateInnerLock:
    # this is the object which is stored in the cache
    # it is needed to add the is_from_current_thread method
    # and to allow the WeakValueDictionary work correctly

    __slots__ = (
        '__weakref__', 'acquire', 'locked', 'release', 'thread_ident')

    def __init__(self) -> None:
        self.thread_ident = threading.get_ident()
        lock = threading.Lock()
        self.acquire = lock.acquire
        self.locked = lock.locked
        self.release = lock.release

    def is_from_current_thread(self):
        return self.thread_ident == threading.get_ident()


class ProjectUpdateLock:
    # this is a wrapper around ProjectUpdateInnerLock to allow
    # the WeakValueDictionary to work correctly

    lock: ProjectUpdateInnerLock | None
    project: str

    def __init__(self, project: str, lock: ProjectUpdateInnerLock) -> None:
        self.lock = lock
        self.locked = lock.locked
        self.project = project

    def acquire(self, timeout: float) -> bool:
        threadlog.debug(
            "Acquiring lock (%r) for %r with timeout %s",
            self.lock,
            self.project,
            timeout,
        )
        assert self.lock is not None
        return self.lock.acquire(timeout=timeout)

    def defer(self) -> ProjectUpdateInnerLock | None:
        lock = self.lock
        self.lock = None
        return lock

    def is_from_current_thread(self) -> bool:
        if self.lock is not None:
            return self.lock.is_from_current_thread()
        return False

    def release(self) -> None:
        if self.lock is not None:
            self.lock.release()
            threadlog.debug("Released lock (%r) for %r", self.lock, self.project)
            self.lock = None

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} project={self.project!r} lock={self.lock!r}>"


class ProjectUpdateCache:
    """ Helper class to manage when we last updated something project specific. """

    _project2lock: weakref.WeakValueDictionary[str, ProjectUpdateInnerLock]
    _project2time: dict[str, tuple[float, str | None]]

    def __init__(self) -> None:
        self._project2time = {}
        self._project2lock = weakref.WeakValueDictionary()

    def is_expired(self, project: NormalizedName, expiry_time: float) -> bool:
        _project = str(project)
        (ts, _etag) = self._project2time.get(_project, (None, None))
        if ts is not None:
            return (time.time() - ts) >= expiry_time
        return True

    def get_etag(self, project: NormalizedName) -> str | None:
        _project = str(project)
        (_ts, etag) = self._project2time.get(_project, (None, None))
        return etag

    def get_timestamp(self, project: NormalizedName) -> float:
        _project = str(project)
        (ts, _etag) = self._project2time.get(_project, (-1, None))
        return ts

    def refresh(self, project: NormalizedName, etag: str | None) -> None:
        _project = str(project)
        self._project2time[_project] = (time.time(), etag)

    def expire(self, project: NormalizedName, etag: str | None = None) -> None:
        _project = str(project)
        if etag is None:
            self._project2time.pop(_project, None)
        else:
            self._project2time[_project] = (0, etag)

    def acquire(
        self, project: NormalizedName, timeout: float = -1
    ) -> ProjectUpdateLock | None:
        _project = str(project)
        lock = ProjectUpdateLock(
            _project, self._project2lock.setdefault(_project, ProjectUpdateInnerLock())
        )
        if lock.locked() and lock.is_from_current_thread():
            # remove inner lock, so this is just a dummy
            lock.lock = None
            return lock
        if lock.acquire(timeout=timeout):
            return lock
        self._project2lock.pop(_project, None)
        return None

    def release(self, project: NormalizedName) -> None:
        _project = str(project)
        lock = self._project2lock.pop(_project, None)
        if lock is not None and lock.locked():
            lock.release()
