from __future__ import annotations

from .config import ACLList
from .config import ConfigField
from .config import ConfigFields
from .config import RemoveValue
from .config import ensure_acl_list
from .config import ensure_boolean
from .config import ensure_list
from .config import get_principals
from .exceptions import InvalidIndex
from .exceptions import InvalidIndexconfig
from .exceptions import InvalidProjectConfig
from .exceptions import InvalidUser
from .exceptions import MissesRegistration
from .exceptions import MissesVersion
from .exceptions import NonVolatile
from .exceptions import NotFound
from .exceptions import ReadonlyIndex
from .exceptions import UpstreamError
from .exceptions import UpstreamNotFoundError
from .exceptions import UpstreamNotModified
from .inheritance import IndexBases
from .inheritance import apply_filter_iter
from .inheritance import check_upstream_error
from .links import ELink
from .links import LinkStore
from .links import MutableLinkStore
from .links import Rel
from .links import SimpleLinks
from .simpleapi import serial_to_bytes
from abc import abstractmethod
from base64 import b64encode
from devpi_common.metadata import get_latest_version
from devpi_common.types import VersionStr
from devpi_common.types import cached_property
from devpi_server.config import traced_pluggy_call
from devpi_server.filestore import AbsPath
from devpi_server.filestore import FileEntry
from devpi_server.filestore import MutableFileEntry
from devpi_server.log import threadlog
from devpi_server.markers import Absent
from devpi_server.markers import Deleted
from devpi_server.markers import unknown
from devpi_server.normalized import normalize_name
from devpi_server.permission import Permission
from devpi_server.readonly import ensure_deeply_readonly
from devpi_server.readonly import get_mutable_deepcopy
from devpi_server.timeout import Timeout
from hashlib import sha256
from lazy import lazy
from pyramid.authorization import Allow
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import overload
import getpass
import json
import warnings


if TYPE_CHECKING:
    from .customizer import BaseIndexCustomizer
    from .links import SimplelinkMeta
    from .root import RootModel
    from .schema import Schema
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from devpi_server.filestore import BaseFileEntry
    from devpi_server.filestore import Digests
    from devpi_server.interfaces import ContentOrFile
    from devpi_server.keyfs import KeyFS
    from devpi_server.keyfs_types import LocatedKey
    from devpi_server.keyfs_types import SearchKey
    from devpi_server.keyfs_types import ULIDKey
    from devpi_server.main import XOM
    from devpi_server.markers import Unknown
    from devpi_server.normalized import NormalizedName
    from devpi_server.readonly import DictViewReadonly
    from typing import Any
    from typing import Literal


def run_passwd(root, username, password=None, pwhash=None):
    user = root.get_user(username)
    log = threadlog
    if user is None:
        log.error("user %r not found", username)
        return 1
    if password is None and pwhash is None:
        for _i in range(3):
            pwd = getpass.getpass("enter password for %s: " % user.name)
            pwd2 = getpass.getpass("repeat password for %s: " % user.name)
            if pwd != pwd2:
                log.error("password don't match")
            else:
                break
        else:
            log.error("no password set")
            return 1
        password = pwd
    user.modify(password=password, pwhash=pwhash)
    return None


F = TypeVar("F", FileEntry, MutableFileEntry)


class BaseIndex:
    customizer: BaseIndexCustomizer
    keyfs: KeyFS[Schema]
    offline: bool

    def __init__(
        self,
        xom: XOM,
        username: str,
        index: str,
        ixconfig: DictViewReadonly[str, Any],
        customizer_cls: type[BaseIndexCustomizer],
    ) -> None:
        self.xom = xom
        self.username = username
        self.index = index
        self.name = username + "/" + index
        self.ixconfig = ixconfig
        self.customizer = customizer_cls(self)
        # the following attributes are per-xom singletons
        self.keyfs = xom.keyfs
        self.filestore = xom.filestore
        self.key_index = self.keyfs.schema.INDEX.locate(user=username, index=index)
        self.key_project = self.keyfs.schema.PROJECT.search(user=username, index=index)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} {self.name}>"

    @lazy
    def index_bases(self) -> IndexBases:
        return self.get_index_bases()

    @cached_property
    def index_type(self):
        return self.ixconfig["type"]

    @overload
    def key_simpledata(
        self, project: NormalizedName | str, filename: str
    ) -> LocatedKey[dict, DictViewReadonly]: ...

    @overload
    def key_simpledata(
        self, project: NormalizedName | str, filename: None = None
    ) -> SearchKey[dict, DictViewReadonly]: ...

    def key_simpledata(
        self,
        project: NormalizedName | str,
        filename: str | None = None,
    ) -> LocatedKey[dict, DictViewReadonly] | SearchKey[dict, DictViewReadonly]:
        key = self.keyfs.schema.SIMPLEDATA
        (kw, meth) = (
            ({}, key.search)
            if filename is None
            else (dict(filename=filename), key.locate)
        )
        return meth(
            user=self.username, index=self.index, project=normalize_name(project), **kw
        )

    def key_simpledatatag(
        self, project: NormalizedName | str
    ) -> LocatedKey[bytes, bytes]:
        return self.keyfs.schema.SIMPLEDATATAG.locate(
            user=self.username, index=self.index, project=normalize_name(project)
        )

    @overload
    def key_version(
        self, project: NormalizedName | str, version: VersionStr
    ) -> LocatedKey[dict, DictViewReadonly]: ...

    @overload
    def key_version(
        self, project: NormalizedName | str, version: None = None
    ) -> SearchKey[dict, DictViewReadonly]: ...

    def key_version(
        self, project: NormalizedName | str, version: VersionStr | None = None
    ) -> LocatedKey[dict, DictViewReadonly] | SearchKey[dict, DictViewReadonly]:
        if version is not None and not isinstance(version, VersionStr):
            raise TypeError("The 'version' argument needs to be a VersionStr.")
        key = self.keyfs.schema.VERSION
        (kw, meth) = (
            ({}, key.search) if version is None else (dict(version=version), key.locate)
        )
        return meth(
            user=self.username, index=self.index, project=normalize_name(project), **kw
        )

    @property
    def model(self) -> RootModel:
        return self.xom.model

    @abstractmethod
    def add_project_name(self, project: NormalizedName | str) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def no_project_list(self) -> bool:
        raise NotImplementedError

    def _get_devpiserver_indexconfig_fields(
        self,
    ) -> list[tuple[list[ConfigField], str]]:
        results = []
        for defaults, plugin_name in zip(
            *traced_pluggy_call(
                self.xom.config.hook.devpiserver_indexconfig_defaults,
                index_type=self.index_type,
            ),
            strict=True,
        ):
            if not isinstance(plugin_name, str):
                raise TypeError("The {plugin_name!r} is not a string")
            plugin_results = []
            for key, default in defaults.items():
                normalize: Callable[[Any], Any] | None
                match default:
                    case ACLList():
                        normalize = ensure_acl_list
                    case bool():
                        normalize = ensure_boolean
                    case list() | set() | tuple():
                        normalize = ensure_list
                    case _:
                        normalize = None
                plugin_results.append(
                    ConfigField(
                        name=key,
                        missing=default,
                        normalize=normalize,
                        type=type(default),
                    )
                )
            results.append((plugin_results, plugin_name))
        results.extend(
            zip(
                *traced_pluggy_call(
                    self.xom.config.hook.devpiserver_indexconfig_fields,
                    index_type=self.index_type,
                ),
                strict=True,
            )
        )
        return results

    def get_indexconfig_from_kwargs(
        self, **kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Normalizes values and validates keys.

        Returns the parts touched by kwargs as dict.
        This is not the complete index configuration."""
        ixconfig: dict[str, Any] = {}
        # get known keys and validate them
        fields = self.get_indexconfig_fields()
        fields.fill_config_from_kwargs(ixconfig, kwargs)
        ixconfig["type"] = self.index_type
        return (ixconfig, kwargs)

    @abstractmethod
    def _get_indexconfig_fields(self) -> Sequence[ConfigField]:
        raise NotImplementedError

    def get_indexconfig_fields(self) -> ConfigFields:
        fields = ConfigFields([])
        index_type = self.index_type
        fields.extend(
            self._get_indexconfig_fields(),
            f"The {index_type!r} index defines fields which "
            "conflict with standard index configuration fields: {conflicting}",
        )
        fields.extend(
            self.customizer.get_indexconfig_fields(),
            f"The index customizer for {index_type!r} defines fields which "
            "conflict with existing index configuration fields: {conflicting}",
        )
        for new_fields, plugin_name in self._get_devpiserver_indexconfig_fields():
            fields.extend(
                new_fields,
                f"The {plugin_name!r} plugin returned the following fields which "
                f"conflict with existing index configuration fields for {index_type!r}: "
                "{conflicting}",
            )
        return fields

    @abstractmethod
    def _get_projectconfig_fields(self) -> Sequence[ConfigField]:
        raise NotImplementedError

    def get_projectconfig_fields(self) -> ConfigFields:
        fields = ConfigFields([])
        index_type = self.index_type
        fields.extend(
            self._get_projectconfig_fields(),
            f"The {index_type!r} index defines fields which "
            "conflict with standard project configuration fields: {conflicting}",
        )
        fields.extend(
            self.customizer.get_projectconfig_fields(),
            f"The index customizer for {index_type!r} defines fields which "
            "conflict with existing project configuration fields: {conflicting}",
        )
        for new_fields, plugin_name in zip(
            *traced_pluggy_call(
                self.xom.config.hook.devpiserver_projectconfig_fields,
                index_type=self.index_type,
            ),
            strict=True,
        ):
            fields.extend(
                new_fields,
                f"The {plugin_name!r} plugin returned the following fields which "
                f"conflict with existing project configuration fields for {index_type!r}: "
                "{conflicting}",
            )
        return fields

    def get_projectconfig_from_kwargs(
        self, project: NormalizedName, **kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        config: dict[str, Any] = {}
        fields = self.get_projectconfig_fields()
        fields.fill_config_from_kwargs(config, kwargs)
        config["name"] = project
        return (config, kwargs)

    @abstractmethod
    def get_versiondata_perstage(
        self,
        project: NormalizedName | str,
        version: str,
        *,
        with_elinks: bool = True,
    ) -> DictViewReadonly[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def list_projects_perstage(
        self, *, timeout: Timeout | None = None
    ) -> dict[str, NormalizedName | str]:
        raise NotImplementedError

    @abstractmethod
    def has_project_perstage(self, project: NormalizedName | str) -> bool | Unknown:
        raise NotImplementedError

    @abstractmethod
    def has_version_perstage(self, project: str, version: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def _get_elink_from_entry(self, entry: BaseFileEntry) -> ELink | None:
        raise NotImplementedError

    @cached_property
    def user(self):
        # only few methods need the user object.
        return self.model.get_user(self.username)

    @property
    def ixconfig_mutable(self) -> dict:
        return self.key_index.with_resolved_parent().get_mutable()

    def delete(self) -> None:
        self.model.delete_stage(self.username, self.index)

    def del_entry(self, entry: MutableFileEntry, *, cleanup: bool = True) -> None:
        raise NotImplementedError

    def get_releaselinks(
        self, project: NormalizedName | str, *, timeout: Timeout | None = None
    ) -> list[ELink]:
        # compatibility access method used by devpi-web and tests
        if timeout is None:
            timeout = Timeout(self.xom.config.request_timeout)
            timeout.start()
        project = normalize_name(project)
        try:
            return self._make_elinks(self.get_simplelinks(project, timeout=timeout))
        except self.UpstreamNotFoundError:
            return []

    def get_releaselinks_perstage(self, project: NormalizedName | str) -> list[ELink]:
        # compatibility access method for devpi-findlinks and possibly other plugins
        project = normalize_name(project)
        return self._make_elinks(self.get_simplelinks_perstage(project))

    def _make_elinks(self, simplelinks: SimpleLinks) -> list[ELink]:
        entries = {
            e.abspath: e
            for e in self.get_entries_for_entrypaths(l.abspath for l in simplelinks)
            if e is not None
        }
        return [
            ELink(
                entries[l.abspath],
                dict(
                    relpath=l.relpath,
                    hashes=l.hashes,
                    metadata_hashes=l.core_metadata,
                    rel=Rel.ReleaseFile,
                    require_python=l.require_python,
                    upload_time=l.upload_time,
                    yanked=l.yanked,
                ),
            )
            for l in simplelinks
        ]

    def get_linkstore_perstage(
        self, project: NormalizedName | str, version: str
    ) -> LinkStore:
        return LinkStore(self, project, version)

    def get_mutable_linkstore_perstage(
        self, project: NormalizedName | str, version: str
    ) -> MutableLinkStore:
        if self.customizer.readonly:
            threadlog.warn("index is marked read only")
        return MutableLinkStore(self, project, version)

    def get_keys_for_entrypaths(
        self, entrypaths: Iterable[str]
    ) -> list[LocatedKey | None]:
        return [
            key
            if (
                key := self.keyfs.match_key(
                    AbsPath(entrypath.rsplit("#", 1)[0]),
                    self.keyfs.schema.FILE_NOHASH,
                    self.keyfs.schema.FILE,
                )
            )
            is None
            else key.with_resolved_parent()
            for entrypath in entrypaths
        ]

    def _get_entries_for_keys(
        self, cls: type[F], keys: Iterable[LocatedKey | None]
    ) -> list[F | None]:
        key_to_ulidkey: dict[LocatedKey, ULIDKey | Absent | Deleted] = dict(
            self.keyfs.tx.resolve_keys(
                (k for k in keys if k is not None),
                fetch=True,
                fill_cache=True,
                new_for_missing=False,
            )
        )
        return [
            None
            if key is None
            or (ulid_key := key_to_ulidkey.get(key)) is None
            or isinstance(ulid_key, (Absent, Deleted))
            else cls(ulid_key)
            for key in keys
        ]

    def get_entries_for_entrypaths(
        self, entrypaths: Iterable[str]
    ) -> list[FileEntry | None]:
        keys = self.get_keys_for_entrypaths(entrypaths)
        return self._get_entries_for_keys(FileEntry, keys)

    def get_mutable_entries_for_entrypaths(
        self, entrypaths: Iterable[str]
    ) -> list[MutableFileEntry | None]:
        keys = self.get_keys_for_entrypaths(entrypaths)
        return self._get_entries_for_keys(MutableFileEntry, keys)

    def get_link_from_entrypath(self, entrypath):
        relpath = entrypath.rsplit("#", 1)[0]
        entry = self.xom.filestore.get_file_entry(relpath)
        if entry is None or entry.project is None:
            return None
        linkstore = self.get_linkstore_perstage(entry.project, entry.version)
        links = linkstore.get_links(entrypath=relpath)
        assert len(links) < 2
        return links[0] if links else None

    def get_projectconfig(self, project: NormalizedName) -> DictViewReadonly:
        return self.key_project(project).with_resolved_parent().get()

    def get_projectconfig_mutable(self, project: NormalizedName) -> dict:
        return self.key_project(project).with_resolved_parent().get_mutable()

    @abstractmethod
    def get_simplelinks_perstage(
        self, project: NormalizedName | str, *, timeout: Timeout | None = None
    ) -> SimpleLinks:
        raise NotImplementedError

    def get_simplelinks_tag_perstage(
        self, project: NormalizedName, *, ignore_expiration: bool
    ) -> bytes | None:
        return self.customizer.get_simplelinks_tag(
            project, ignore_expiration=ignore_expiration
        )

    def store_toxresult(
        self,
        link: ELink,
        content_or_file: ContentOrFile,
        *,
        filename: str | None = None,
        hashes: Digests,
        last_modified: str | None = None,
        size: int,
    ) -> ELink:
        if self.customizer.readonly:
            raise ReadonlyIndex("index is marked read only")
        assert not isinstance(content_or_file, dict)
        linkstore = self.get_mutable_linkstore_perstage(link.project, link.version)
        return linkstore.new_reflink(
            rel=Rel.ToxResult,
            content_or_file=content_or_file,
            for_link=link,
            filename=filename,
            hashes=hashes,
            last_modified=last_modified,
            size=size,
        )

    def get_toxresults(self, link):
        l = []
        linkstore = self.get_linkstore_perstage(link.project, link.version)
        for reflink in linkstore.get_links(rel=Rel.ToxResult, for_entrypath=link):
            with reflink.entry.file_open_read() as f:
                l.append(json.load(f))
        return l

    def filter_versions(
        self, project: NormalizedName | str, versions: set[str]
    ) -> set[str]:
        iterator = self.customizer.get_versions_filter_iter(project, versions)
        if iterator is None:
            return versions
        return set(apply_filter_iter(versions, iterator))

    def list_versions(self, project: NormalizedName | str) -> set[str]:
        project = normalize_name(project)
        inheritance_info = self.index_bases.get_project_inheritance_info(project)
        result = []
        for traversed_index in inheritance_info.iter_indexes("list_versions"):
            index = traversed_index.index
            with check_upstream_error(self, index) as checker:
                res = index.list_versions_perstage(project)
            if checker.failed:
                continue
            result.append((index, res))
        per_index_result: dict[BaseIndex, list[set[str]]] = (
            inheritance_info.filter_result("get_versions_filter_iter", result)
        )
        versions = set()
        for results in per_index_result.values():
            for res in results:
                versions.update(res)
        return versions

    @abstractmethod
    def list_versions_perstage(self, project: str) -> set:
        raise NotImplementedError

    def get_latest_version(self, name, *, stable=False):
        return get_latest_version(self.list_versions(name), stable=stable)

    def get_latest_version_perstage(self, name, *, stable=False):
        return get_latest_version(
            self.filter_versions(name, self.list_versions_perstage(name)), stable=stable
        )

    def get_versiondata(
        self, project: NormalizedName | str, version: str
    ) -> dict[str, Any]:
        filtered_by = {}
        result: dict[str, Any] = {}
        version_set = {version}
        inheritance_info = self.index_bases.get_project_inheritance_info(
            normalize_name(project)
        )
        for traversed_index in inheritance_info.iter_indexes("get_versiondata"):
            filtered_paths = {}
            for filter_path in inheritance_info.paths:
                filtered_paths[filter_path.path_key] = False
                for filter_index in filter_path:
                    if filter_index not in filtered_by:
                        filtered_by[filter_index] = not filter_index.filter_versions(
                            project, version_set
                        )
                    if filtered_by[filter_index]:
                        filtered_paths[filter_path.path_key] = True
                        break
            if all(filtered_paths.values()):
                return result
            index = traversed_index.index
            with check_upstream_error(self, index) as checker:
                res = index.get_versiondata_perstage(project, version)
            if checker.failed:
                continue
            if res:
                if not result:
                    result.update(res)
                else:
                    l = result.setdefault("+shadowing", [])
                    l.append(res)
        return result

    def get_simplelinks(
        self,
        project: NormalizedName | str,
        *,
        sorted_links: bool = True,
        timeout: Timeout | None = None,
    ) -> SimpleLinks:
        """Return list of (key, href) tuples where "href" is a path
        to a file entry with "#" appended hash-specs or egg-ids
        and "key" is usually the basename of the link or else
        the egg-ID if the link points to an egg.
        """
        all_links = self.SimpleLinks([])
        project = normalize_name(project)
        inheritance_info = self.index_bases.get_project_inheritance_info(project)
        result = []
        seen = set()

        def iter_res(res: list[SimplelinkMeta]) -> Iterator[SimplelinkMeta]:
            for link_info in res:
                key = link_info.key
                if key not in seen:
                    seen.add(key)
                    yield link_info

        for traversed_index in inheritance_info.iter_indexes("get_simplelinks"):
            index = traversed_index.index
            with check_upstream_error(self, index) as checker:
                res = index.get_simplelinks_perstage(project, timeout=timeout)
            if checker.failed:
                continue
            all_links.stale = all_links.stale or res.stale
            result.append((index, list(res)))

        per_index_result: dict[BaseIndex, list[list[SimplelinkMeta]]] = (
            inheritance_info.filter_result("get_simple_links_filter_iter", result)
        )
        for results in per_index_result.values():
            for r in results:
                all_links.extend(iter_res(r))

        if sorted_links:
            all_links.sort(reverse=True)
        return all_links

    def get_simplelinks_etag(
        self, project: NormalizedName, *, ignore_expiration: bool
    ) -> str | None:
        inheritance_info = self.index_bases.get_project_inheritance_info(project)
        result = sha256()
        for traversed_index in inheritance_info.iter_indexes("get_simplelinks_tag"):
            res = traversed_index.index.get_simplelinks_tag_perstage(
                project, ignore_expiration=ignore_expiration
            )
            if res is None:
                return None
            result.update(res)
        return b64encode(result.digest()).rstrip(b"=").decode()

    def get_mirror_whitelist_info(
        self, project: NormalizedName | str
    ) -> dict[str, bool | Unknown | str | None]:
        warnings.warn(
            "The 'get_mirror_whitelist_info' method is deprecated, "
            "use 'index_bases.get_project_inheritance_info()' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        project = normalize_name(project)
        project_inheritance_info = self.index_bases.get_project_inheritance_info(
            project
        )
        return dict(
            has_mirror_base=project_inheritance_info.has_project_from_remote,
            blocked_by_mirror_whitelist=project_inheritance_info.blocked_remote_name,
        )

    def filter_projects(
        self, projects: Mapping[str, NormalizedName | str]
    ) -> dict[str, NormalizedName | str]:
        iterator = self.customizer.get_projects_filter_iter(projects)
        if iterator is None:
            return dict(projects)
        return dict(apply_filter_iter(projects.items(), iterator))

    def has_project(self, project: NormalizedName | str) -> bool | Unknown:
        filtered_by = {}
        n_project = normalize_name(project)
        inheritance_info = self.index_bases.get_project_inheritance_info(n_project)
        project_dict = {n_project.original: n_project}
        for traversed_index in self.index_bases.iter_indexes():
            filtered_paths = {}
            for filter_path in inheritance_info.paths:
                filtered_paths[filter_path.path_key] = False
                for filter_index in filter_path:
                    if filter_index not in filtered_by:
                        filtered_by[filter_index] = not filter_index.filter_projects(
                            project_dict
                        )
                    if filtered_by[filter_index]:
                        filtered_paths[filter_path.path_key] = True
                        break
            if all(filtered_paths.values()):
                return False
            res = traversed_index.index.has_project_perstage(project)
            if res is unknown:
                return res
            if res:
                return True
        return False

    def list_projects(
        self, *, timeout: Timeout | None = None
    ) -> list[tuple[BaseIndex, dict[str, NormalizedName | str]]]:
        inheritance_info = self.index_bases.inheritance_info
        raw_result = []
        for traversed_index in inheritance_info.iter_indexes():
            index = traversed_index.index
            projects = index.list_projects_perstage(timeout=timeout)
            raw_result.append((index, projects))
        per_index_result: dict[BaseIndex, list[dict[str, NormalizedName | str]]] = (
            inheritance_info.filter_result("get_projects_filter_iter", raw_result)
        )
        result = []
        for result_index, _projects in raw_result:
            projects = {}
            for result_projects in per_index_result[result_index]:
                projects.update(result_projects)
            result.append((result_index, projects))
        return result

    def _modify(self, **kw):
        if "type" in kw and self.index_type != kw["type"]:
            raise InvalidIndexconfig(["the 'type' of an index can't be changed"])
        kw.pop("type", None)
        kw.pop("projects", None)  # we never modify this from the outside
        keep_unknown = kw.pop("_keep_unknown", False)
        (ixconfig, unknown) = self.get_indexconfig_from_kwargs(**kw)
        if unknown:
            if keep_unknown:
                # used to import data when plugins aren't installed anymore
                ixconfig.update(unknown)
            else:
                raise InvalidIndexconfig(
                    [
                        "indexconfig got unexpected keyword arguments: %s"
                        % ", ".join("%s=%s" % x for x in unknown.items())
                    ]
                )
        # modify indexconfig
        key_index = self.key_index.with_resolved_parent()
        with key_index.update() as newconfig:
            oldconfig = dict(self.ixconfig)
            for key, value in list(ixconfig.items()):
                if value is RemoveValue:
                    newconfig.pop(key, None)
                    ixconfig.pop(key)
            newconfig.update(ixconfig)
            self.customizer.validate_config(oldconfig, newconfig)
            self.ixconfig = ensure_deeply_readonly(newconfig)
            lazy.invalidate(self, "index_bases")
            return newconfig

    def modify(self, **kw):
        newconfig = self._modify(**kw)
        threadlog.info("modified index %s: %s", self.name, newconfig)
        return newconfig

    def _modify_project(self, project: NormalizedName, **kw: Any) -> dict[str, Any]:
        if "name" in kw and project.original != kw["name"]:
            raise InvalidIndexconfig(["the 'name' of a project can't be changed"])
        kw.pop("name", None)
        keep_unknown = kw.pop("_keep_unknown", False)
        (config, unknown) = self.get_projectconfig_from_kwargs(project, **kw)
        if unknown:
            if keep_unknown:
                # used to import data when plugins aren't installed anymore
                config.update(unknown)
            else:
                raise InvalidProjectConfig(
                    [
                        "project config got unexpected keyword arguments: %s"
                        % ", ".join("%s=%s" % x for x in unknown.items())
                    ]
                )
        # modify project config
        key_project = self.key_project(project).with_resolved_parent()
        with key_project.update() as newconfig:
            oldconfig = get_mutable_deepcopy(newconfig)
            for key, value in list(config.items()):
                if value is RemoveValue:
                    newconfig.pop(key, None)
                    config.pop(key)
            newconfig.update(config)
            self.customizer.validate_project_config(oldconfig, newconfig)
            lazy.invalidate(self, "index_bases")
            return newconfig

    def modify_project(self, project: NormalizedName, **kw: Any) -> dict[str, Any]:
        newconfig = self._modify_project(project, **kw)
        threadlog.info(
            "modified project %r on index %r: %r", project, self.name, newconfig
        )
        return newconfig

    def get_index_bases(self) -> IndexBases:
        return IndexBases(
            self,
            devpiserver_sro_skip=self.xom.config.hook.devpiserver_sro_skip,
            model=self.model,
        )

    def op_sro(self, opname, **kw):
        warnings.warn(
            "The 'op_sro' method is deprecated, "
            "use 'index_bases.iter_indexes()' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        project_dict = None
        if "project" in kw:
            project = normalize_name(kw["project"])
            project_dict = {project.original: project}
        for stage in self.sro():
            if project_dict and not stage.filter_projects(project_dict):
                return False
            yield stage, getattr(stage, opname)(**kw)

    def op_sro_check_mirror_whitelist(self, opname, **kw):
        warnings.warn(
            "The 'op_sro_check_mirror_whitelist' method is deprecated, "
            "use 'index_bases.iter_mergeable_indexes' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        project = normalize_name(kw["project"])
        for traversed_index in self.index_bases.iter_mergeable_indexes(project, opname):
            index = traversed_index.index
            with check_upstream_error(self, index) as checker:
                res = getattr(index, opname)(**kw)
            if checker.failed:
                continue
            yield index, res

    def set_simpledatatag(
        self, project: NormalizedName, tag: bytes | None = None
    ) -> None:
        if tag is None:
            tag = serial_to_bytes(self.keyfs.tx.at_serial)
        self.key_simpledatatag(project).with_resolved_parent().set(tag)

    def sro(self) -> Iterator[BaseIndex]:
        """return stage resolution order."""
        for traversed_index in self.index_bases.iter_indexes():
            yield traversed_index.index

    def yank_releasefile(
        self, link: ELink, reason: Literal[False] | str
    ) -> ELink | None:
        raise NotImplementedError

    def yank_version(
        self, project: NormalizedName, version: str, reason: Literal[False] | str
    ) -> list[ELink]:
        raise NotImplementedError

    def __acl__(self):
        permissions = (
            Permission.DelEntry,
            Permission.DelProject,
            Permission.DelVerdata,
            Permission.IndexDelete,
            Permission.IndexModify,
            Permission.PkgRead,
            Permission.ToxresultUpload,
            Permission.Upload,
            Permission.Yank,
        )
        restrict_modify = self.xom.config.restrict_modify
        acl: list[tuple] = []
        for permission in permissions:
            method_name = "get_principals_for_%s" % permission
            method = getattr(self.customizer, method_name, None)
            if not callable(method):
                msg = f"The attribute {method_name} with value {method!r} of {self.customizer!r} is not callable."
                raise AttributeError(msg)  # noqa: TRY004
            acl.extend(
                (Allow, principal, permission)
                for principal in get_principals(method(restrict_modify=restrict_modify))
            )
        return acl

    InvalidIndex = InvalidIndex
    InvalidIndexconfig = InvalidIndexconfig
    InvalidUser = InvalidUser
    NotFound = NotFound
    UpstreamError = UpstreamError
    UpstreamNotFoundError = UpstreamNotFoundError
    UpstreamNotModified = UpstreamNotModified
    MissesRegistration = MissesRegistration
    MissesVersion = MissesVersion
    NonVolatile = NonVolatile
    SimpleLinks = SimpleLinks
