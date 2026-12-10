"""``manifest.json`` schema for ``.mrbot`` packages.

Manifests come from other users, so every field is validated as untrusted input. ``Manifest.from_dict`` must
keep reading every version in ``SCHEMA_VERSIONS``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monorobot.api_keys import ApiKeyError, check_env_name, check_slug, env_for
from monorobot.packaging.remote import (
    MAX_REMOTE_ENTRIES,
    MAX_REMOTE_FILE_BYTES,
    MAX_REMOTE_TOTAL_BYTES,
    RemoteRefError,
    check_weight_path,
    parse_pinned_url,
    path_key,
)

SCHEMA_VERSION = "monorobot/1.0"
# 1.1 adds a ``url`` per weight entry. Builds write it only when a package references weights, so older clients
# refuse those packages and no others.
SCHEMA_REMOTE_WEIGHTS = "monorobot/1.1"
# 1.2 adds ``also_uses`` and includes 1.1's weight ``url``. Builds write it only when ``also_uses`` is set: an
# older client must refuse an app it would run without its second robot.
SCHEMA_ALSO_USES = "monorobot/1.2"
SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION, SCHEMA_REMOTE_WEIGHTS, SCHEMA_ALSO_USES})
_URL_SCHEMAS = frozenset({SCHEMA_REMOTE_WEIGHTS, SCHEMA_ALSO_USES})
MANIFEST_FILENAME = "manifest.json"

# Names become directory segments on install, so they must be portable and unable to traverse.
APP_NAME_PATTERN = r"[a-z][a-z0-9_-]{0,63}"
VERSION_MAX = 64
VERSION_PATTERN = rf"[0-9A-Za-z][0-9A-Za-z.+-]{{0,{VERSION_MAX - 1}}}"
_NAME_RE = re.compile(rf"^{APP_NAME_PATTERN}$")
_VERSION_RE = re.compile(VERSION_PATTERN)

ROBOT_TYPE_PATTERN = r"[a-z0-9_]{1,64}"
PEER_NAME_PATTERN = r"[a-z][a-z0-9_]{0,31}"
ROBOT_TYPE_RE = re.compile(rf"^{ROBOT_TYPE_PATTERN}$")
_PEER_NAME_RE = re.compile(rf"^{PEER_NAME_PATTERN}$")
MAX_ALSO_USES = 1

REMIX_OF_RE = re.compile(rf"^[A-Za-z0-9-]+/{APP_NAME_PATTERN}@{VERSION_PATTERN}$")
MAX_WHATS_NEW = 500         # characters

# The `permissions.filesystem_write` entry that means the app's own data folder only.
APP_DATA = "app_data"


class ManifestError(ValueError):
    pass


def _require_mapping(value: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{ctx}: expected a mapping, got {type(value).__name__}")
    return value


def _require_list(value: Any, ctx: str) -> list[Any]:
    if not isinstance(value, list):
        raise ManifestError(f"{ctx}: expected a list, got {type(value).__name__}")
    return value


def _require_str(value: Any, ctx: str) -> str:
    if not isinstance(value, str):
        raise ManifestError(f"{ctx}: expected a string, got {type(value).__name__}")
    return value


def _validate_safe_relative_path(text: str, *, ctx: str) -> str:
    """Reject absolute paths and empty, ``.`` or ``..`` segments: these paths are joined onto the install dir."""
    if not text:
        raise ManifestError(f"{ctx}: path cannot be empty")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ManifestError(f"{ctx}: absolute paths are not allowed: {text!r}")
    # Split on raw slashes: PurePosixPath would normalise `.` away.
    raw_parts = text.replace("\\", "/").split("/")
    for part in raw_parts:
        if part in ("", ".", ".."):
            raise ManifestError(
                f"{ctx}: path {text!r} traverses (contains {part!r} segment)"
            )
    return text


def _validate_name(name: str) -> str:
    if not _NAME_RE.fullmatch(name):
        raise ManifestError(
            f"manifest 'name' must match {_NAME_RE.pattern!r} (got {name!r})"
        )
    return name


def _validate_version(version: str) -> str:
    if len(version) > VERSION_MAX:
        raise ManifestError(f"manifest 'version' is over {VERSION_MAX} characters ({len(version)})")
    if not _VERSION_RE.fullmatch(version):
        raise ManifestError(
            f"manifest 'version' may only hold letters, digits, '.', '-' and '+' (got {version!r})"
        )
    return version


@dataclass
class WeightEntry:
    """One weight file: path inside the app, size in bytes, sha256 hex. ``url`` is set when the file is referenced
    on the Hugging Face Hub instead of bundled."""
    path: str
    size: int
    sha256: str
    url: str = ""

    @property
    def remote(self) -> bool:
        return bool(self.url)

    def to_dict(self) -> dict[str, Any]:
        # Not asdict(): a bundled entry must not gain a "url" key (1.0 manifests have none).
        out: dict[str, Any] = {"path": self.path, "size": self.size, "sha256": self.sha256}
        if self.url:
            out["url"] = self.url
        return out

    @classmethod
    def from_dict(cls, data: Any, *, schema: str = SCHEMA_VERSION) -> WeightEntry:
        m = _require_mapping(data, "weight entry")
        for key in ("path", "size", "sha256"):
            if key not in m:
                raise ManifestError(f"weight entry missing '{key}': {dict(m)}")
        raw_path = _require_str(m["path"], "weight entry 'path'")
        path = _validate_safe_relative_path(raw_path, ctx="weight entry")
        size = m["size"]
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"weight entry 'size' must be a non-negative int (got {size!r})")
        sha256 = _require_str(m["sha256"], "weight entry 'sha256'")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
            raise ManifestError(f"weight entry 'sha256' must be 64 hex chars (got {sha256!r})")
        url = ""
        if "url" in m:
            if schema not in _URL_SCHEMAS:
                raise ManifestError(
                    f"weight {path!r}: 'url' requires manifest schema {SCHEMA_REMOTE_WEIGHTS} or newer"
                )
            try:
                url = parse_pinned_url(m["url"]).url
            except RemoteRefError as exc:
                raise ManifestError(f"weight {path!r}: {exc}") from exc
            if size > MAX_REMOTE_FILE_BYTES:
                raise ManifestError(
                    f"weight {path!r} is {size} bytes; Hugging Face serves at most {MAX_REMOTE_FILE_BYTES} per file"
                )
        try:
            check_weight_path(path, remote=bool(url))
        except RemoteRefError as exc:
            raise ManifestError(str(exc)) from exc
        return cls(path=path, size=size, sha256=sha256.lower(), url=url)


def _check_weights(weights: list[WeightEntry]) -> None:
    """Bound the number and total size of referenced files before anything is downloaded: a signature proves who
    published, not that the sizes are sane. Packages without referenced weights keep the schema 1.0 rules."""
    if not any(w.remote for w in weights):
        return
    seen: dict[str, str] = {}
    for w in weights:
        key = path_key(w.path)
        if key in seen:
            raise ManifestError(f"weight paths {seen[key]!r} and {w.path!r} name the same file")
        seen[key] = w.path
    for w in weights:
        parent = path_key(w.path).rsplit("/", 1)[0]
        while "/" in parent:
            if parent in seen:
                raise ManifestError(f"weight {w.path!r} would live inside the file {seen[parent]!r}")
            parent = parent.rsplit("/", 1)[0]
    remote = [w for w in weights if w.remote]
    if len(remote) > MAX_REMOTE_ENTRIES:
        raise ManifestError(f"{len(remote)} referenced weight files — at most {MAX_REMOTE_ENTRIES} are allowed")
    total = sum(w.size for w in remote)
    if total > MAX_REMOTE_TOTAL_BYTES:
        raise ManifestError(
            f"referenced weights total {total} bytes — more than the {MAX_REMOTE_TOTAL_BYTES}-byte limit"
        )


@dataclass
class Compat:
    robots: list[str] = field(default_factory=list)
    python: str = ""       # PEP 440-ish version specifier (e.g. ">=3.12")
    monorobot: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> Compat:
        m = _require_mapping(data, "compat")
        robots_raw = _require_list(m.get("robots", []), "compat.robots")
        robots = [_require_str(r, "compat.robots[i]") for r in robots_raw]
        return cls(
            robots=robots,
            python=_require_str(m.get("python", ""), "compat.python"),
            monorobot=_require_str(m.get("monorobot", ""), "compat.monorobot"),
        )


@dataclass
class Devices:
    required: list[str] = field(default_factory=list)
    optional: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> Devices:
        m = _require_mapping(data, "devices")
        required = [
            _require_str(x, "devices.required[i]")
            for x in _require_list(m.get("required", []), "devices.required")
        ]
        optional = [
            _require_str(x, "devices.optional[i]")
            for x in _require_list(m.get("optional", []), "devices.optional")
        ]
        return cls(required=required, optional=optional)


@dataclass
class Permissions:
    network: bool = False
    filesystem_write: list[str] = field(default_factory=list)
    gpu: str = "no"

    @classmethod
    def from_dict(cls, data: Any) -> Permissions:
        m = _require_mapping(data, "permissions")
        network = m.get("network", False)
        if not isinstance(network, bool):
            raise ManifestError(
                f"permissions.network must be a bool (got {type(network).__name__})"
            )
        writes = [
            _require_str(x, "permissions.filesystem_write[i]")
            for x in _require_list(m.get("filesystem_write", []), "permissions.filesystem_write")
        ]
        gpu = _require_str(m.get("gpu", "no"), "permissions.gpu")
        if gpu not in ("no", "optional", "required"):
            raise ManifestError(
                f"permissions.gpu must be 'no'|'optional'|'required' (got {gpu!r})"
            )
        return cls(network=network, filesystem_write=writes, gpu=gpu)


@dataclass
class Author:
    handle: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> Author:
        m = _require_mapping(data, "author")
        return cls(handle=_require_str(m.get("handle", ""), "author.handle"))


def check_peer_name(value: Any, ctx: str) -> str:
    name = _require_str(value, ctx)
    if not _PEER_NAME_RE.fullmatch(name):
        raise ManifestError(f"{ctx} must match {_PEER_NAME_RE.pattern!r} (got {name!r})")
    return name


def check_robot_type(value: Any, ctx: str) -> str:
    slug = _require_str(value, ctx)
    if not ROBOT_TYPE_RE.fullmatch(slug):
        raise ManifestError(f"{ctx} must be a robot type like 'hf_so101_leader' (got {slug!r})")
    return slug


@dataclass
class AlsoUses:
    """A second robot the app drives besides its main one, such as a teleop leader arm."""
    name: str
    type: str
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "required": self.required}

    @classmethod
    def from_dict(cls, data: Any, *, ctx: str = "also_uses[i]") -> AlsoUses:
        m = _require_mapping(data, ctx)
        for key in ("name", "type", "required"):
            if key not in m:
                raise ManifestError(f"{ctx} missing '{key}'")
        required = m["required"]
        if not isinstance(required, bool):
            raise ManifestError(f"{ctx}.required must be true or false (got {required!r})")
        return cls(
            name=check_peer_name(m["name"], f"{ctx}.name"),
            type=check_robot_type(m["type"], f"{ctx}.type"),
            required=required,
        )


def check_also_uses(
    peers: list[tuple[str, str]], *, main_type: str | None, ctx: str = "also_uses",
) -> None:
    """Rules across ``(name, type)`` entries. Run settings bind robots by type, so a second robot of the main
    robot's type could not be told apart from it."""
    if len(peers) > MAX_ALSO_USES:
        raise ManifestError(f"{ctx} has {len(peers)} entries. At most {MAX_ALSO_USES} is allowed.")
    names: set[str] = set()
    types: set[str] = set()
    for name, slug in peers:
        if name in names:
            raise ManifestError(f"{ctx} names {name!r} twice")
        if slug in types:
            raise ManifestError(f"{ctx} lists the robot type {slug!r} twice")
        if main_type and slug == main_type:
            raise ManifestError(f"{ctx} entry {name!r} has the main robot's type {slug!r}")
        names.add(name)
        types.add(slug)


def also_uses_from_list(
    data: Any, *, main_type: str | None = None, ctx: str = "also_uses",
) -> list[AlsoUses]:
    raw = _require_list(data, ctx)
    entries = [AlsoUses.from_dict(item, ctx=f"{ctx}[{i}]") for i, item in enumerate(raw)]
    check_also_uses([(e.name, e.type) for e in entries], main_type=main_type, ctx=ctx)
    return entries


def check_remix_of(value: Any, ctx: str = "remix_of") -> str:
    text = _require_str(value, ctx)
    if text and not REMIX_OF_RE.fullmatch(text):
        raise ManifestError(f"{ctx} must look like <handle>/<app>@<version> (got {text!r})")
    return text


def check_whats_new(value: Any, ctx: str = "whats_new") -> str:
    text = _require_str(value, ctx)
    if len(text) > MAX_WHATS_NEW:
        raise ManifestError(f"{ctx} is {len(text)} characters. At most {MAX_WHATS_NEW} are allowed.")
    return text


CAMERA_DESCRIPTION_MAX = 120
MAX_CAMERA_ROLES = 32
_CAMERA_ROLE_NAME_MAX = 64


def check_device_description(value: Any, ctx: str) -> str:
    if value is None:
        return ""
    text = _require_str(value, ctx).strip()
    if len(text) > CAMERA_DESCRIPTION_MAX:
        raise ManifestError(f"{ctx} is {len(text)} characters. At most {CAMERA_DESCRIPTION_MAX} are allowed.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ManifestError(f"{ctx} must be one line, with no control characters")
    return text


@dataclass
class CameraRole:
    """A camera the app names in its robot.yaml by role, such as ``wrist``."""
    name: str
    required: bool = True
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "required": self.required, "description": self.description}

    @classmethod
    def from_dict(cls, data: Any, *, ctx: str = "cameras[i]") -> CameraRole:
        m = _require_mapping(data, ctx)
        name = _require_str(m.get("name"), f"{ctx}.name")
        if not name or len(name) > _CAMERA_ROLE_NAME_MAX or any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
            raise ManifestError(f"{ctx}.name must be 1 to {_CAMERA_ROLE_NAME_MAX} characters of one line")
        required = m.get("required", True)
        if not isinstance(required, bool):
            raise ManifestError(f"{ctx}.required must be true or false (got {required!r})")
        return cls(name=name, required=required,
                   description=check_device_description(m.get("description", ""), f"{ctx}.description"))


def cameras_from_list(value: Any, ctx: str = "cameras") -> list[CameraRole]:
    entries = [CameraRole.from_dict(item, ctx=f"{ctx}[{i}]") for i, item in enumerate(_require_list(value, ctx))]
    if len(entries) > MAX_CAMERA_ROLES:
        raise ManifestError(f"{ctx} has {len(entries)} entries. At most {MAX_CAMERA_ROLES} are allowed.")
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        raise ManifestError(f"{ctx} names a camera role twice")
    return entries


def _lenient_cameras(value: Any) -> list[CameraRole]:
    """The manifest's ``cameras`` are only shown: a value this engine can't read reads as none and never makes
    the package unreadable."""
    if value is None:
        return []
    try:
        return cameras_from_list(value, "manifest.cameras")
    except ManifestError:
        return []


def declared_cameras(manifest: Manifest) -> list[CameraRole] | None:
    """The camera roles a manifest declares, or None when it names the camera kind and no role."""
    if not manifest.cameras and "camera" in (*manifest.devices.required, *manifest.devices.optional):
        return None
    return list(manifest.cameras)


# What an app reads from the person while it runs: "text" typed in the Run view, "speech" (later) said into it.
INPUT_KINDS: tuple[str, ...] = ("text", "speech")


def _lenient_inputs(value: Any) -> list[str]:
    """The manifest's ``inputs`` grant nothing: an unknown value is dropped and a bad shape reads as none."""
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item in INPUT_KINDS and item not in out:
            out.append(item)
    return out


MAX_API_KEY_SLOTS = 8
MAX_API_KEY_PROVIDERS = 8


@dataclass
class ApiKeySlot:
    """An API key the app asks for. Any one of ``providers`` fills it.

    From a terminal the first whose variable is set wins; in Robot App Store the person picks.
    """
    name: str
    providers: list[str]
    required: bool = True
    description: str = ""
    env: str | None = None       # only with exactly one provider

    def env_for(self, provider: str) -> str:
        return env_for(provider, self.env)

    @property
    def variables(self) -> list[str]:
        return [self.env_for(provider) for provider in self.providers]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name, "providers": list(self.providers), "required": self.required,
            "description": self.description,
        }
        if self.env:
            out["env"] = self.env
        return out

    @classmethod
    def from_dict(cls, data: Any, *, ctx: str = "api_keys[i]") -> ApiKeySlot:
        """A slot in the long form, or a string: the short form, one required slot named like its provider."""
        try:
            if isinstance(data, str):
                name = check_slug(data, ctx)
                return cls._checked(name, [name], True, "", None, ctx)
            m = _require_mapping(data, ctx)
            name = check_slug(m.get("name"), f"{ctx}.name")
            raw = m.get("providers", [name])
            providers = [
                check_slug(p, f"{ctx}.providers[{i}]") for i, p in enumerate(_require_list(raw, f"{ctx}.providers"))
            ]
            required = m.get("required", True)
            if not isinstance(required, bool):
                raise ManifestError(f"{ctx}.required must be true or false (got {required!r})")
            description = check_device_description(m.get("description", ""), f"{ctx}.description")
            env = m.get("env")
            return cls._checked(name, providers, required, description, env, ctx)
        except ApiKeyError as exc:
            raise ManifestError(str(exc)) from exc

    @classmethod
    def _checked(
        cls, name: str, providers: list[str], required: bool, description: str, env: Any, ctx: str,
    ) -> ApiKeySlot:
        if not 1 <= len(providers) <= MAX_API_KEY_PROVIDERS:
            raise ManifestError(f"{ctx}.providers must list 1 to {MAX_API_KEY_PROVIDERS} services")
        if len(set(providers)) != len(providers):
            raise ManifestError(f"{ctx}.providers names a service twice")
        if env is not None:
            env = check_env_name(env, f"{ctx}.env")
            if len(providers) != 1:
                raise ManifestError(f"{ctx}.env is allowed only with exactly one provider")
        for provider in providers if env is None else ():
            derived = env_for(provider)
            try:
                check_env_name(derived, f"{ctx}.env")
            except ApiKeyError:
                raise ManifestError(
                    f"{ctx}: the service {provider!r} would get the variable {derived!r}, which the engine keeps "
                    'for itself. Give the slot its own env, like env = "MY_SERVICE_API_KEY"'
                ) from None
        return cls(name=name, providers=providers, required=required, description=description, env=env)


def api_key_slots_from_list(value: Any, ctx: str = "api_keys") -> list[ApiKeySlot]:
    """Every rule of a slot list. Strict: a manifest that breaks one doesn't install (unlike ``cameras``)."""
    slots = [ApiKeySlot.from_dict(item, ctx=f"{ctx}[{i}]") for i, item in enumerate(_require_list(value, ctx))]
    if len(slots) > MAX_API_KEY_SLOTS:
        raise ManifestError(f"{ctx} has {len(slots)} slots. At most {MAX_API_KEY_SLOTS} are allowed.")
    names: set[str] = set()
    seen: dict[str, str] = {}
    for slot in slots:
        if slot.name in names:
            raise ManifestError(f"{ctx} names the slot {slot.name!r} twice")
        names.add(slot.name)
        # Two slots that always end on one variable can't both be filled.
        variables = ",".join(sorted(set(slot.variables)))
        if variables in seen:
            raise ManifestError(f"{ctx}: the slots {seen[variables]!r} and {slot.name!r} use the same variable")
        seen[variables] = slot.name
    return slots


@dataclass
class Manifest:
    name: str
    version: str
    author: Author = field(default_factory=Author)
    compat: Compat = field(default_factory=Compat)
    devices: Devices = field(default_factory=Devices)
    permissions: Permissions = field(default_factory=Permissions)
    weights: list[WeightEntry] = field(default_factory=list)
    description: str = ""
    license: str = ""
    created: str = ""           # ISO-8601 UTC: SOURCE_DATE_EPOCH, else when its newest file changed
    schema: str = SCHEMA_VERSION
    also_uses: list[AlsoUses] = field(default_factory=list)
    remix_of: str = ""          # "<handle>/<app>@<version>" the app was copied from
    whats_new: str = ""
    cameras: list[CameraRole] = field(default_factory=list)
    api_keys: list[ApiKeySlot] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)

    @property
    def remote_weights(self) -> list[WeightEntry]:
        return [w for w in self.weights if w.remote]

    @property
    def bundled_weights(self) -> list[WeightEntry]:
        return [w for w in self.weights if not w.remote]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "author": asdict(self.author),
            "compat": asdict(self.compat),
            "devices": asdict(self.devices),
            "permissions": asdict(self.permissions),
            "weights": [w.to_dict() for w in self.weights],
            "description": self.description,
            "license": self.license,
            "created": self.created,
        }
        # Written only when set, so a manifest without them reads back byte for byte.
        if self.also_uses:
            out["also_uses"] = [peer.to_dict() for peer in self.also_uses]
        if self.remix_of:
            out["remix_of"] = self.remix_of
        if self.whats_new:
            out["whats_new"] = self.whats_new
        if self.cameras:
            out["cameras"] = [camera.to_dict() for camera in self.cameras]
        if self.api_keys:
            out["api_keys"] = [slot.to_dict() for slot in self.api_keys]
        if self.inputs:
            out["inputs"] = list(self.inputs)
        return out

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Any) -> Manifest:
        m = _require_mapping(data, "manifest")
        schema = _require_str(m.get("schema", SCHEMA_VERSION), "manifest.schema")
        if schema not in SCHEMA_VERSIONS:
            readable = ", ".join(sorted(SCHEMA_VERSIONS))
            if schema.startswith("monorobot/"):
                raise ManifestError(
                    f"this app was built for a newer monorobot (package format {schema!r}) — upgrade monorobot "
                    f"(this one reads {readable})"
                )
            raise ManifestError(f"unknown manifest schema {schema!r} — this monorobot reads {readable}")

        for required in ("name", "version"):
            if not m.get(required):
                raise ManifestError(f"manifest missing required field '{required}'")

        name = _validate_name(_require_str(m["name"], "manifest.name"))
        version = _validate_version(_require_str(m["version"], "manifest.version"))
        weights = [
            WeightEntry.from_dict(w, schema=schema)
            for w in _require_list(m.get("weights", []), "manifest.weights")
        ]
        _check_weights(weights)
        compat = Compat.from_dict(m.get("compat") or {})

        also_uses: list[AlsoUses] = []
        if "also_uses" in m:
            also_uses = also_uses_from_list(
                m["also_uses"], main_type=compat.robots[0] if compat.robots else None, ctx="manifest.also_uses",
            )
            if also_uses and schema != SCHEMA_ALSO_USES:
                raise ManifestError(f"manifest.also_uses requires manifest schema {SCHEMA_ALSO_USES}")

        return cls(
            name=name,
            version=version,
            author=Author.from_dict(m.get("author") or {}),
            compat=compat,
            devices=Devices.from_dict(m.get("devices") or {}),
            permissions=Permissions.from_dict(m.get("permissions") or {}),
            weights=weights,
            description=_require_str(m.get("description", ""), "manifest.description"),
            license=_require_str(m.get("license", ""), "manifest.license"),
            created=_require_str(m.get("created", ""), "manifest.created"),
            schema=schema,
            also_uses=also_uses,
            remix_of=check_remix_of(m.get("remix_of", ""), "manifest.remix_of"),
            whats_new=check_whats_new(m.get("whats_new", ""), "manifest.whats_new"),
            cameras=_lenient_cameras(m.get("cameras")),
            # No schema bump: an older engine ignores the field, and compat.monorobot keeps new apps off it.
            api_keys=api_key_slots_from_list(m["api_keys"], "manifest.api_keys") if "api_keys" in m else [],
            inputs=_lenient_inputs(m.get("inputs")),
        )

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ManifestError("manifest root must be a JSON object")
        return cls.from_dict(data)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ManifestError(f"cannot read manifest at {path}: {exc}") from exc
        return cls.from_json(text)

    def save(self, path: Path) -> None:
        path.write_text(self.to_json() + "\n", encoding="utf-8")
