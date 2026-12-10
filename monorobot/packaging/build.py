"""Build a ``.mrbot`` package from an app project.

A package may be published, so build never packs a file that looks like a secret and refuses symlinks.

Builds are repeatable: the same sources give the same bytes, so publishing again can tell the release on GitHub is
this very package. The build time comes from the sources, not the clock.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tarfile
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from ruamel.yaml import YAML

from monorobot import __version__ as MONOROBOT_VERSION
from monorobot.devices.registry import device_kind
from monorobot.packaging.hashing import sha256_file
from monorobot.packaging.manifest import (
    INPUT_KINDS,
    MANIFEST_FILENAME,
    MAX_WHATS_NEW,
    ROBOT_TYPE_RE,
    SCHEMA_ALSO_USES,
    SCHEMA_REMOTE_WEIGHTS,
    SCHEMA_VERSION,
    VERSION_MAX,
    VERSION_PATTERN,
    AlsoUses,
    ApiKeySlot,
    Author,
    CameraRole,
    Compat,
    Devices,
    Manifest,
    ManifestError,
    Permissions,
    WeightEntry,
    api_key_slots_from_list,
    cameras_from_list,
    check_also_uses,
    check_remix_of,
)
from monorobot.packaging.remote import (
    CANONICAL_ENDPOINT,
    LARGE_BUNDLED_WEIGHT_BYTES,
    MAX_REMOTE_FILE_BYTES,
    WEIGHTS_DIR,
    HFRef,
    RemoteRefError,
    check_weight_path,
    parse_reference,
    path_key,
)
from monorobot.redact import _EDGE as _REDACT_EDGE
from monorobot.units import format_size

Log = Callable[[str], None]


class BuildError(RuntimeError):
    pass


_VERSION_RE = re.compile(rf"^{VERSION_PATTERN}$")

_ROOT_FILES: tuple[str, ...] = (
    "main.py",
    "robot.yaml",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENSE",
    "NOTICE",
    ".gitignore",
)
_ROOT_DIRS: tuple[str, ...] = (
    "modules",
    "weights",
)

_SKIP_COMPONENTS: frozenset[str] = frozenset({
    "__pycache__",
    ".DS_Store",
    ".venv",
    "dist",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
    ".git",
})

_SKIP_SUFFIXES: tuple[str, ...] = (".pyc",)

_SECRET_NAMES: frozenset[str] = frozenset({".netrc", ".pypirc", ".npmrc", ".git-credentials"})
_SECRET_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".ppk")
# How a private key file starts, whatever its name: PEM (PKCS#1, PKCS#8, EC, encrypted), OpenSSH, PGP, PuTTY.
_PRIVATE_KEY_START = re.compile(rb"(?:\xef\xbb\xbf)?\s*(-----BEGIN [A-Z0-9 ]*PRIVATE KEY|PuTTY-User-Key-File-)")
_PRIVATE_KEY_BEGIN = re.compile(rb"-----BEGIN ((?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?)-----")
# Real tokens are long after their prefix (GitHub 36 characters, fine-grained 82, Hugging Face 34, OpenRouter 64).
# The minimum lengths keep a name in code such as ghp_count or hf_so101_follower from matching.
_TOKEN_SHAPES: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("a GitHub token", re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("a GitHub token", re.compile(rb"github_pat_[A-Za-z0-9_]{30,}")),
    ("a store sign-in token", re.compile(rb"rass_[A-Za-z0-9_-]{30,}")),
    ("a Hugging Face token", re.compile(rb"hf_[A-Za-z0-9]{20,}")),
    ("an OpenRouter key", re.compile(rb"sk-or-v[0-9]+-[A-Za-z0-9]{40,}")),
    # The shapes of redact.PATTERNS (gitleaks' anthropic-api-key, openai-api-key and gcp-api-key rules).
    ("an Anthropic key", re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("an OpenAI key", re.compile(rb"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}")),
    ("an OpenAI key", re.compile(rb"sk-[A-Za-z0-9]{40,}")),
    ("a Google API key", re.compile(rb"AIza[0-9A-Za-z_-]{35}")),
)
_TOKEN_PREFIX = re.compile(
    rb"^(?:(?:github_pat|gh[pousr]|rass|hf)_|sk-or-v[0-9]+-|sk-ant-(?:[a-z]+[0-9]+-)?|sk-(?:proj|svcacct|admin)-|sk-"
    rb"|AIza)"
)
# A real token looks random after its prefix: both letter cases, or letters and digits for an OpenRouter key, which
# is lower-case hex. So ghp_xxxx... or sk-or-v1-0000... is a placeholder.
_HAS_LETTER = re.compile(rb"[A-Za-z]")
_HAS_DIGIT = re.compile(rb"[0-9]")
_TOKEN_EDGE = re.compile(_REDACT_EDGE.encode())
# Each read is scanned with the last _SCAN_KEEP bytes before it in front, so a key line or a token that two reads
# cut in two is seen whole. The first _SCAN_CONTEXT bytes of a later scan serve the edge rule only.
_SCAN_BYTES = 1 << 20
_SCAN_KEEP = 4096
_SCAN_CONTEXT = 64

_PYTHON_FLOOR = ">=3.12"

# Fixed so the bytes don't depend on a default that could change.
_GZIP_LEVEL = 9


def _hf_download_debris(rel: Path) -> bool:
    """``hf download --local-dir weights/x`` leaves locks, metadata and multi-GB partials in
    ``weights/x/.cache/huggingface/``."""
    parts = rel.parts
    return len(parts) > 2 and parts[0] == WEIGHTS_DIR and any(
        parts[i] == ".cache" and parts[i + 1] == "huggingface" for i in range(1, len(parts) - 1)
    )


def _is_skipped(project: Path, path: Path) -> bool:
    try:
        rel = path.relative_to(project)
    except ValueError:
        return True
    if any(part in _SKIP_COMPONENTS for part in rel.parts) or _hf_download_debris(rel):
        return True
    return path.name.endswith(_SKIP_SUFFIXES)


class _Secret(NamedTuple):
    what: str
    offset: int
    line: int


class _Begin(NamedTuple):
    at: int
    end: int
    line: int


def _looks_secret(path: Path) -> bool:
    """``id_`` with no extension is an SSH private key such as ``id_rsa``; ``id_rsa.pub`` and ``id_map.py`` stay."""
    name = path.name.lower()
    if name.startswith(".env") or name in _SECRET_NAMES or name.endswith(_SECRET_SUFFIXES):
        return True
    if name.startswith("id_") and "." not in name:
        return True
    return _secret_in_file(path) is not None


def _secret_in_file(path: Path) -> _Secret | None:
    """``(what, offset, line)`` of the first secret, or None, also when the file can't be read."""
    try:
        with path.open("rb") as stream:
            return _secret_in_parts(iter(lambda: stream.read(_SCAN_BYTES), b""))
    except OSError:
        return None


def _secret_inside(data: bytes) -> tuple[str, int] | None:
    found = _secret_in_parts([data])
    return None if found is None else (found[0], found[1])


def _secret_in_parts(parts: Iterable[bytes]) -> _Secret | None:
    begun: dict[bytes, _Begin] = {}
    window, start, line = b"", 0, 1
    for part in parts:
        window += part
        found = _secret_in_window(window, start, line, begun)
        if found is not None:
            return found
        cut = max(len(window) - _SCAN_KEEP, 0)
        line += window.count(b"\n", 0, cut)
        start += cut
        window = window[cut:]
    return None


def _secret_in_window(
    window: bytes, start: int, line: int, begun: dict[bytes, _Begin],
) -> _Secret | None:
    def line_of(at: int) -> int:
        return line + window.count(b"\n", 0, at)

    if start == 0 and (key := _PRIVATE_KEY_START.match(window)):
        return _Secret("a private key", key.start(1), line_of(key.start(1)))
    found: list[tuple[int, int, str]] = []
    for begin in _PRIVATE_KEY_BEGIN.finditer(window):
        # Only the first BEGIN of a kind counts: no END after it means none after a later one either.
        if begin.group(1) not in begun:
            begun[begin.group(1)] = _Begin(start + begin.start(), start + begin.end(), line_of(begin.start()))
    for kind, (at, end, on) in begun.items():
        if window.find(b"-----END " + kind + b"-----", max(end - start, 0)) != -1:
            found.append((at, on, "a private key"))
    for what, shape in _TOKEN_SHAPES:
        for token in shape.finditer(window, 0 if start == 0 else _SCAN_CONTEXT):
            if not _TOKEN_EDGE.match(window, token.start()):
                continue
            body = _TOKEN_PREFIX.sub(b"", token.group(), count=1)
            if (body != body.lower() and body != body.upper()) or (
                what == "an OpenRouter key" and _HAS_LETTER.search(body) and _HAS_DIGIT.search(body)
            ):
                found.append((start + token.start(), line_of(token.start()), what))
                break
    if not found:
        return None
    at, on, what = min(found)
    return _Secret(what, at, on)


def _refuse_root_secrets(project: Path) -> None:
    """Root files are always packed, so a secret in one fails the build. Packing refuses a symlink anyway."""
    for name in _ROOT_FILES:
        path = project / name
        if path.is_symlink() or not path.is_file():
            continue
        found = _secret_in_file(path)
        if found is not None:
            what, _offset, line = found
            raise BuildError(
                f"{name} line {line} holds what looks like {what}, and a package may be published. "
                f"Take it out of {name}, then build again."
            )


def _load_pyproject(project: Path) -> dict:
    py = project / "pyproject.toml"
    if not py.is_file():
        raise BuildError(f"missing {py} — not a scaffolded monorobot project")
    try:
        with py.open("rb") as stream:
            return tomllib.load(stream)
    except tomllib.TOMLDecodeError as exc:
        hint = ""
        try:
            if "[tool.monorobot.weights]" in py.read_text(encoding="utf-8", errors="replace"):
                hint = ' (paths in [tool.monorobot.weights] must be quoted: "weights/model.pt" = "hf://...")'
        except OSError:
            pass
        raise BuildError(f"{py} is not valid TOML: {exc}{hint}") from exc


def _read_project_meta(project: Path) -> tuple[str, str, dict, dict]:
    doc = _load_pyproject(project)
    proj = doc.get("project") or {}
    name = proj.get("name")
    version = proj.get("version")
    if name is None or (isinstance(name, str) and not name.strip()):
        raise BuildError("pyproject.toml: `[project] name` is missing or empty")
    if not isinstance(name, str):
        raise BuildError(
            f"pyproject.toml: `[project] name` must be a string (got {type(name).__name__})"
        )
    if version is None or (isinstance(version, str) and not version.strip()):
        raise BuildError("pyproject.toml: `[project] version` is missing or empty")
    if not isinstance(version, str):
        raise BuildError(
            f"pyproject.toml: `[project] version` must be a string (got {type(version).__name__})"
        )
    if len(version.strip()) > VERSION_MAX:
        raise BuildError(
            f"pyproject.toml: `[project] version` {version.strip()!r} is over {VERSION_MAX} characters"
        )
    if not _VERSION_RE.fullmatch(version.strip()):
        raise BuildError(
            f"pyproject.toml: `[project] version` {version.strip()!r} may only contain letters, digits, "
            "'.', '-' and '+' (it becomes part of the .mrbot filename)"
        )
    tool = ((doc.get("tool") or {}).get("monorobot") or {})
    return name.strip(), version.strip(), proj, tool


@dataclass(frozen=True)
class _RobotYaml:
    robot: str
    devices: Devices
    also_uses: list[AlsoUses]
    cameras: list[CameraRole] = field(default_factory=list)


def _read_devices(raw: Any, *, path: Path) -> Devices:
    """A device kind that one entry requires is required, even when another entry of that kind is optional."""
    required: list[str] = []
    optional: list[str] = []
    if not isinstance(raw, list):
        return Devices()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue
        needed = entry.get("required", True)
        if not isinstance(needed, bool):
            raise BuildError(f"{path}: `devices[{i}].required` must be true or false (got {needed!r})")
        kind = device_kind(str(entry.get("type") or ""))
        if kind is None:
            continue
        kinds = required if needed else optional
        if kind not in kinds:
            kinds.append(kind)
    return Devices(required=required, optional=[k for k in optional if k not in required])


def _read_cameras(raw: Any, *, path: Path) -> list[CameraRole]:
    if not isinstance(raw, list):
        return []
    roles: list[CameraRole] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict) or device_kind(str(entry.get("type") or "")) != "camera":
            continue
        try:
            roles.append(CameraRole.from_dict(
                {"name": entry.get("name"), "required": entry.get("required", True),
                 "description": entry.get("description")}, ctx=f"devices[{i}]"))
        except ManifestError as exc:
            raise BuildError(f"{path}: {exc}") from exc
    try:
        return cameras_from_list([role.to_dict() for role in roles], "devices")
    except ManifestError as exc:
        raise BuildError(f"{path}: {exc}") from exc


def _read_also_uses(raw: Any, *, path: Path, main_type: str) -> list[AlsoUses]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise BuildError(f"{path}: `also_uses:` must be a list (got {type(raw).__name__})")
    entries: list[AlsoUses] = []
    try:
        for i, item in enumerate(raw):
            ctx = f"also_uses[{i}]"
            if not isinstance(item, dict):
                raise ManifestError(f"{ctx} must be a mapping (got {type(item).__name__})")
            entries.append(AlsoUses.from_dict({"required": True, **item}, ctx=ctx))
        check_also_uses([(e.name, e.type) for e in entries], main_type=main_type)
    except ManifestError as exc:
        raise BuildError(f"{path}: {exc}") from exc
    return entries


def _read_robot_type(raw: Any, *, path: Path) -> str:
    raw = raw or {}
    if not isinstance(raw, dict):
        like = raw.strip() if isinstance(raw, str) and ROBOT_TYPE_RE.fullmatch(raw.strip()) else "<robot type>"
        raise BuildError(
            f"{path}: `robot:` must be a mapping with `type:`, like robot: {{type: {like}}} (got {type(raw).__name__})"
        )
    slug = raw.get("type") or ""
    if not isinstance(slug, str):
        raise BuildError(
            f"{path}: `robot.type:` must be a robot type, like type: hf_so101_follower (got {type(slug).__name__})"
        )
    if not slug.strip():
        raise BuildError(f"{path}: `robot.type:` is required")
    return slug.strip()


def _read_robot_yaml(project: Path) -> _RobotYaml:
    path = project / "robot.yaml"
    if not path.is_file():
        raise BuildError(f"missing {path} — every app must have a robot.yaml")
    try:
        data = YAML(typ="safe").load(path)
    except Exception as exc:  # noqa: BLE001
        raise BuildError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise BuildError(f"{path}: root must be a mapping (got {type(data).__name__})")

    robot_slug = _read_robot_type(data.get("robot"), path=path)
    devices = _read_devices(data.get("devices") or [], path=path)
    cameras = _read_cameras(data.get("devices") or [], path=path)
    also_uses = _read_also_uses(data.get("also_uses"), path=path, main_type=robot_slug)
    return _RobotYaml(robot=robot_slug, devices=devices, also_uses=also_uses, cameras=cameras)


def _known_robot_types() -> set[str]:
    try:
        from monorobot.hal.registry import list_robots
        return set(list_robots())
    except Exception:  # noqa: BLE001
        return set()


def _compat_robots(main: str, tool: dict, log: Log) -> list[str]:
    raw = tool.get("robots")
    if raw is None:
        return [main]
    if not isinstance(raw, list):
        raise BuildError(
            '`[tool.monorobot] robots` in pyproject.toml must be a list, like robots = ["lynxmotion_al5d"]'
        )
    out = [main]
    known: set[str] | None = None
    for slug in raw:
        if not isinstance(slug, str) or not ROBOT_TYPE_RE.fullmatch(slug):
            raise BuildError(
                f"`[tool.monorobot] robots` in pyproject.toml: {slug!r} is not a robot type. "
                "Robot types use lowercase letters, digits and '_'."
            )
        if slug in out:
            continue
        if known is None:
            known = _known_robot_types()
        if slug not in known:
            log(f"warning: `[tool.monorobot] robots`: {slug} is not a robot type this monorobot knows. "
                "It is listed anyway.")
        out.append(slug)
    return out


def _remix_of(tool: dict) -> str:
    value = tool.get("remix_of", "")
    try:
        return check_remix_of(value, "`[tool.monorobot] remix_of`")
    except ManifestError as exc:
        raise BuildError(f"pyproject.toml: {exc}") from exc


_API_KEYS_WHERE = "`[tool.monorobot] api_keys` in pyproject.toml"


def api_keys_of_tool(tool: dict) -> list[ApiKeySlot]:
    """``[tool.monorobot] api_keys``: strings (one required slot each, named like its provider) or tables."""
    value = tool.get("api_keys")
    if value is None:
        return []
    if not isinstance(value, list):
        raise BuildError(f'{_API_KEYS_WHERE} must be a list, like api_keys = ["openrouter"]')
    try:
        slots = api_key_slots_from_list(value, "api_keys")
    except ManifestError as exc:
        raise BuildError(f"{_API_KEYS_WHERE}: {exc}") from exc
    if slots and not bool(tool.get("network", False)):
        raise BuildError(
            "`[tool.monorobot] api_keys` needs network = true: an app that uses a key calls a service online"
        )
    return slots


def _inputs(tool: dict) -> list[str]:
    raw = tool.get("inputs")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise BuildError('`[tool.monorobot] inputs` in pyproject.toml must be a list, like inputs = ["text"]')
    out: list[str] = []
    for value in raw:
        shown = json.dumps(value) if isinstance(value, str) else repr(value)
        if not isinstance(value, str) or value not in INPUT_KINDS:
            raise BuildError(f'`[tool.monorobot] inputs` in pyproject.toml: {shown} is not an input. Use "text".')
        if value in out:
            raise BuildError(f"`[tool.monorobot] inputs` in pyproject.toml lists {shown} twice.")
        out.append(value)
    return out


def _whats_new(tool: dict, log: Log) -> str:
    value = tool.get("whats_new", "")
    if not isinstance(value, str):
        raise BuildError(f"pyproject.toml: `[tool.monorobot] whats_new` must be a string (got {type(value).__name__})")
    text = value.strip()
    if len(text) > MAX_WHATS_NEW:
        log(f"note: `[tool.monorobot] whats_new` is {len(text)} characters, so only the first "
            f"{MAX_WHATS_NEW} are kept.")
        text = text[:MAX_WHATS_NEW].rstrip()
    return text


def _hash_weights(project: Path, left_out: frozenset[str] = frozenset()) -> list[WeightEntry]:
    """Symlinks are refused: dereferencing would ship whatever the link points at."""
    root = project / WEIGHTS_DIR
    _refuse_linked_dir(root)
    if not root.is_dir():
        return []
    out: list[WeightEntry] = []
    for path in sorted(_walk_no_symlinks(root, project=project, skip=left_out)):
        if _is_skipped(project, path):
            continue
        if path.is_symlink():
            raise BuildError(
                f"{path.relative_to(project)}: refusing to build — weight is a symlink. "
                "Replace with the actual file."
            )
        rel = path.relative_to(project).as_posix()
        digest, size = sha256_file(path)
        out.append(WeightEntry(path=rel, size=size, sha256=digest))
    return out


def _refuse_linked_dir(root: Path) -> None:
    """The walk never checks the folder it starts from, so a ``modules`` link to ``~/.ssh`` would pack private keys."""
    if root.is_symlink():
        raise BuildError(
            f"{root}: refusing to build, {root.name}/ is a symlink. "
            "Move the files inside or clear the link."
        )


def _inside(path: Path, project: Path) -> bool:
    try:
        path.resolve().relative_to(project)
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def _walk_no_symlinks(root: Path, *, project: Path | None = None, skip: frozenset[str] = frozenset()):
    """Paths in ``skip`` (relative to ``project``) are passed over before the symlink check."""
    for entry in sorted(root.iterdir()):
        if project is not None and skip and entry.relative_to(project).as_posix() in skip:
            continue
        if entry.is_symlink():
            raise BuildError(
                f"{entry}: refusing to build — path is a symlink. "
                "Replace with the actual file/directory or exclude it."
            )
        if entry.is_dir():
            yield from _walk_no_symlinks(entry, project=project, skip=skip)
        elif entry.is_file():
            yield entry


def _secret_files(project: Path, referenced: frozenset[str] = frozenset()) -> list[str]:
    found: list[str] = []
    for dirname in _ROOT_DIRS:
        root = project / dirname
        _refuse_linked_dir(root)
        if not root.is_dir():
            continue
        for path in sorted(_walk_no_symlinks(root, project=project, skip=referenced)):
            if not _is_skipped(project, path) and _looks_secret(path):
                found.append(path.relative_to(project).as_posix())
    return found


def _iter_project_members(project: Path, left_out: frozenset[str] = frozenset()):
    inside = project.resolve()

    def checked(p: Path, arcname: str) -> tuple[Path, str]:
        if not _inside(p, inside):
            raise BuildError(f"{arcname} is outside the app's folder, so it can't be packaged")
        return p, arcname

    for name in _ROOT_FILES:
        p = project / name
        if p.is_file():
            if p.is_symlink():
                raise BuildError(f"{name} is a symlink — refusing to package")
            yield checked(p, name)

    for dirname in _ROOT_DIRS:
        root = project / dirname
        _refuse_linked_dir(root)
        if not root.is_dir():
            continue
        for p in sorted(_walk_no_symlinks(root, project=project, skip=left_out)):
            if _is_skipped(project, p):
                continue
            if p.is_symlink():
                raise BuildError(
                    f"{p.relative_to(project)} is a symlink — refusing to package"
                )
            yield checked(p, p.relative_to(project).as_posix())


_TABLE = "pyproject.toml [tool.monorobot.weights]"


def _read_weight_refs(tool: dict) -> dict[str, HFRef]:
    raw = tool.get("weights")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise BuildError(
            f'{_TABLE} must be a table of lines like "weights/model.pt" = "hf://<owner>/<repo>/model.pt"'
        )
    refs: dict[str, HFRef] = {}
    seen: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            raise BuildError(
                f'{_TABLE}: `{key}` is a table, not a link — TOML splits unquoted keys at dots. '
                f'Quote the whole path, e.g. "weights/{key}.pt" = "hf://<owner>/<repo>/{key}.pt"'
            )
        try:
            path = check_weight_path(key, remote=True)
        except RemoteRefError as exc:
            raise BuildError(f"{_TABLE}: {exc}") from exc
        try:
            ref = parse_reference(value)
        except RemoteRefError as exc:
            raise BuildError(f'{_TABLE} "{key}": {exc}') from exc
        folded = path_key(path)
        if folded in seen:
            raise BuildError(f'{_TABLE}: "{seen[folded]}" and "{key}" name the same file')
        seen[folded] = key
        refs[path] = ref
    return refs


def _upload_hint(path: str, ref: HFRef) -> str:
    flags = (" --repo-type dataset" if ref.repo_type == "dataset" else "") + (
        f" --revision {ref.revision}" if ref.revision != "main" and not ref.pinned else ""
    )
    return f"  hf upload {ref.repo_id} {path} {ref.path}{flags}"


def _hub_failure(path: str, ref: HFRef, exc: Exception) -> BuildError:
    code = getattr(exc, "code", "")
    text = f"{path} → {ref.short()}: {exc}"
    if code == "EntryNotFound":
        text += f"\nUpload it, then build again:\n{_upload_hint(path, ref)}"
    elif code == "Offline":
        text = (
            f"can't reach Hugging Face to check {path} ({exc}) — building an app that references "
            "weights on Hugging Face needs internet"
        )
    return BuildError(text)


def _resolve_remote_weights(project: Path, refs: dict[str, HFRef], log: Log) -> list[WeightEntry]:
    if not refs:
        return []
    # Lazy: packaging must not import the store (and its network stack) eagerly.
    from monorobot.store import hub
    from monorobot.store.errors import HubError

    try:
        if hub.offline():
            raise BuildError(
                "HF_HUB_OFFLINE is set, but this app references weights on Hugging Face — "
                "building has to check them online"
            )
        token = hub.find_token()
        base = hub.endpoint()
    except HubError as exc:
        raise BuildError(str(exc)) from exc

    entries: list[WeightEntry] = []
    for path, ref in sorted(refs.items()):
        try:
            res = hub.resolve(ref, token=token)
        except HubError as exc:
            raise _hub_failure(path, ref, exc) from exc
        if res.renamed_from:
            log(f"  note: {res.renamed_from} moved to {res.ref.repo_id} on Hugging Face — "
                "update [tool.monorobot.weights]")
        if res.sha256 is None:
            if res.git_sha1 is not None:
                auth = ' -H "Authorization: Bearer $HF_TOKEN"' if token is not None else ""
                raise BuildError(
                    f"{path} → {ref.short()} is a small file kept in git on Hugging Face, so there is no "
                    f"sha256 to pin. Put it in your app instead (this saves the exact version), then remove "
                    f"the reference:\n"
                    f"  curl -fL{auth} --create-dirs -o {path} {res.ref.url}"
                )
            raise BuildError(f"{path} → {ref.short()}: Hugging Face did not report the file's sha256")
        if res.size is None:
            raise BuildError(f"{path} → {ref.short()}: Hugging Face did not report the file's size")
        if res.size > MAX_REMOTE_FILE_BYTES:
            raise BuildError(
                f"{path} is {format_size(res.size)}; Hugging Face serves at most "
                f"{MAX_REMOTE_FILE_BYTES // 1_000_000_000} GB per file over HTTPS — split it into shards"
            )
        if ref.pinned and res.commit != ref.revision:
            raise BuildError(f"{path}: asked for commit {ref.revision} but Hugging Face served {res.commit}")

        local = project / path
        if os.path.lexists(local):
            target = local.resolve() if local.is_symlink() else local
            if not target.is_file():
                raise BuildError(f"{path} exists but is not a file")
            if res.size >= LARGE_BUNDLED_WEIGHT_BYTES:
                log(f"  checking {path} against Hugging Face ({format_size(res.size)})")
            digest, size = sha256_file(target)
            if (digest, size) != (res.sha256, res.size):
                rev = ref.revision if ref.pinned else f"{ref.revision} = {res.commit[:7]}"
                raise BuildError(
                    f"{path} is not the same file as {ref.short()} ({rev}):\n"
                    f"  this project   {format_size(size):>9}  sha256 {digest[:12]}…\n"
                    f"  Hugging Face   {format_size(res.size):>9}  sha256 {res.sha256[:12]}…\n"
                    f"To ship your local file, upload it and build again:\n{_upload_hint(path, ref)}\n"
                    f"To ship the Hugging Face file instead, delete {path}."
                )
            source = "matches your local copy"
        else:
            source = "no local copy — size and sha256 from Hugging Face"
            if base != CANONICAL_ENDPOINT:
                log(f"  warning: {path}: size and sha256 come from HF_ENDPOINT={base}, not huggingface.co")
        pin = res.commit[:7] if ref.pinned else f"{ref.revision} → {res.commit[:7]}"
        log(f"  {path} ← {res.ref.short()}  {format_size(res.size)}  ({pin}, {source}; not in the package)")
        entries.append(WeightEntry(path=path, size=res.size, sha256=res.sha256, url=res.ref.url))
    return entries


def large_weight_advice(entry: WeightEntry, app_name: str) -> str:
    in_repo = entry.path[len(WEIGHTS_DIR) + 1:]
    return (
        f"{entry.path} is {format_size(entry.size)} and travels inside the package. Weights of 100 MB or more "
        "install and update faster from Hugging Face:\n"
        "  1. Upload it:\n"
        f"       hf upload <your-hf-username>/{app_name} {entry.path} {in_repo}\n"
        "  2. Add to pyproject.toml:\n"
        "       [tool.monorobot.weights]\n"
        f'       "{entry.path}" = "hf://<your-hf-username>/{app_name}/{in_repo}"\n'
        "  3. Build or push again. Your code keeps loading the same path."
    )


def folder_manifest(project: Path) -> Manifest:
    """The manifest fields an app folder's Python environment depends on, read as a build reads them, without
    hashing or packing. A folder with no ``pyproject.toml`` is named after itself. Raises ``BuildError`` for a
    file a build would refuse."""
    project = project.resolve()
    if (project / "pyproject.toml").is_file():
        doc = _load_pyproject(project)
        project_meta = doc.get("project") or {}
        tool = doc.get("tool") or {}
        tool_meta = tool.get("monorobot") or {} if isinstance(tool, dict) else None
    else:
        project_meta, tool_meta = {}, {}
    if not isinstance(project_meta, dict) or not isinstance(tool_meta, dict):
        raise BuildError("pyproject.toml: `[project]` and `[tool.monorobot]` must be tables")
    name = project_meta.get("name")
    robot_yaml = _read_robot_yaml(project)
    return Manifest(
        name=name.strip() if isinstance(name, str) and name.strip() else project.name,
        version="0.0.0",
        compat=Compat(
            robots=_compat_robots(robot_yaml.robot, tool_meta, lambda _msg: None),
            python=str(tool_meta.get("python") or project_meta.get("requires-python") or _PYTHON_FLOOR),
            monorobot=f">={MONOROBOT_VERSION}",
        ),
        devices=robot_yaml.devices,
        also_uses=robot_yaml.also_uses,
    )


def build_mrbot(
    project: Path,
    *,
    out_dir: Path | None = None,
    author_handle: str = "",
    log: Log | None = None,
    build_time: int | None = None,
) -> Path:
    """Build ``<out_dir>/<name>-<version>.mrbot`` for the app rooted at ``project`` and return its path.

    ``out_dir`` defaults to ``<project>/dist/``. ``log`` receives progress lines and warnings. ``build_time``
    (Unix seconds) replaces the time taken from ``SOURCE_DATE_EPOCH`` or the files, e.g. an earlier build's.
    """
    say: Log = log or (lambda _msg: None)
    project = project.resolve()
    if not project.is_dir():
        raise BuildError(f"project path is not a directory: {project}")

    name, version, project_meta, tool_meta = _read_project_meta(project)
    robot_yaml = _read_robot_yaml(project)
    robots = _compat_robots(robot_yaml.robot, tool_meta, say)
    if robot_yaml.also_uses:
        known = _known_robot_types()
        for peer in robot_yaml.also_uses:
            if peer.type not in known:
                say(f"warning: robot.yaml `also_uses`: {peer.type} is not a robot type this monorobot knows.")
    remix_of = _remix_of(tool_meta)
    api_keys = api_keys_of_tool(tool_meta)
    inputs = _inputs(tool_meta)
    whats_new = _whats_new(tool_meta, say)
    refs = _read_weight_refs(tool_meta)
    referenced = frozenset(refs)
    _refuse_root_secrets(project)
    secrets = _secret_files(project, referenced)
    for rel in secrets:
        say(f"warning: left out {rel}, which looks like a secret (a key, a password or an .env file).")
    left_out = referenced | frozenset(secrets)
    bundled = _hash_weights(project, left_out)
    remote = _resolve_remote_weights(project, refs, say)
    for entry in bundled:
        if entry.size >= LARGE_BUNDLED_WEIGHT_BYTES:
            say("warning: " + large_weight_advice(entry, name))

    members = list(_iter_project_members(project, left_out))
    stamp = _build_time(members, say) if build_time is None else build_time

    python_spec = str(
        tool_meta.get("python")
        or project_meta.get("requires-python")
        or _PYTHON_FLOOR
    )

    manifest = Manifest(
        name=name,
        version=version,
        author=Author(handle=(author_handle or str(tool_meta.get("author", "")))),
        compat=Compat(
            robots=robots,
            python=python_spec,
            monorobot=f">={MONOROBOT_VERSION}",
        ),
        devices=robot_yaml.devices,
        cameras=list(robot_yaml.cameras),
        permissions=Permissions(
            network=bool(tool_meta.get("network", False)),
            filesystem_write=list(tool_meta.get("filesystem_write", [])),
            gpu=str(tool_meta.get("gpu", "no")),
        ),
        # Sorted by path components, like the weights/ walk.
        weights=sorted(bundled + remote, key=lambda w: PurePosixPath(w.path)),
        description=str(tool_meta.get("description") or project_meta.get("description", "")),
        license=str(tool_meta.get("license") or _extract_license(project_meta.get("license"))),
        created=datetime.fromtimestamp(stamp, UTC).isoformat(timespec="seconds"),
        # The oldest format that holds the package, so older clients refuse only what they can't run.
        schema=(
            SCHEMA_ALSO_USES if robot_yaml.also_uses
            else SCHEMA_REMOTE_WEIGHTS if remote
            else SCHEMA_VERSION
        ),
        also_uses=robot_yaml.also_uses,
        remix_of=remix_of,
        whats_new=whats_new,
        api_keys=api_keys,
        inputs=inputs,
    )
    # Install validates the manifest strictly; never produce one it would reject.
    try:
        Manifest.from_dict(manifest.to_dict())
    except ManifestError as exc:
        raise BuildError(f"the manifest for {name} {version} would not install: {exc}") from exc

    out_dir = (out_dir or (project / "dist")).resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise BuildError(f"cannot create output dir {out_dir}: {exc}") from exc
    out_path = out_dir / f"{name}-{version}.mrbot"
    # A signature from a previous build would no longer match the new bytes.
    out_path.with_name(out_path.name + ".sig").unlink(missing_ok=True)

    # Per-pid tmp so two concurrent builds of the same project don't race.
    tmp = out_dir / f".{name}-{version}.{os.getpid()}.mrbot.tmp"
    try:
        # The gzip header gets the build time and no file name: tarfile would write the clock and the tmp name.
        # dereference=True stores files that share an inode as regular files. Without it tarfile writes hardlink
        # members, which install refuses.
        with (
            open(tmp, "wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=_GZIP_LEVEL, mtime=stamp) as gz,
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT, dereference=True) as tar,
        ):
            manifest_bytes = (manifest.to_json() + "\n").encode("utf-8")
            info = tarfile.TarInfo(name=MANIFEST_FILENAME)
            info.size = len(manifest_bytes)
            info.mode = 0o644
            tar.addfile(_normalised(info, stamp), BytesIO(manifest_bytes))

            for src, arc in members:
                tar.add(src, arcname=arc, filter=lambda info: _normalised(info, stamp))
        tmp.replace(out_path)
    except PermissionError as exc:
        tmp.unlink(missing_ok=True)
        raise BuildError(f"cannot write {out_path}: {exc}") from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    return out_path


def _build_time(members: list[tuple[Path, str]], say: Log) -> int:
    """When the package was built, in Unix seconds: ``SOURCE_DATE_EPOCH`` when set (the reproducible-builds.org
    convention), else when its newest file last changed. Never the clock, so building again gives the same bytes."""
    env = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if env:
        # The gzip header holds 32 bits: 10 digits at most.
        if not env.isascii() or not env.isdigit() or len(env) > 10 or int(env) >= 1 << 32:
            raise BuildError(f"SOURCE_DATE_EPOCH must be a whole number of seconds since 1970, not {env[:40]!r}")
        stamp = int(env)
        # Nix shells set it to 1980 for everything: say so, it would go unnoticed.
        say(f"build time from SOURCE_DATE_EPOCH ({datetime.fromtimestamp(stamp, UTC).isoformat(timespec='seconds')})")
        return stamp
    newest = 0
    for src, _arc in members:
        try:
            newest = max(newest, int(src.stat().st_mtime))
        except OSError as exc:
            raise BuildError(f"cannot read {src}: {exc}") from exc
    return min(newest, (1 << 32) - 1)


def _normalised(info: tarfile.TarInfo, stamp: int) -> tarfile.TarInfo:
    """What ``tar.add`` records beyond the bytes, made the same on every machine: no owner (a published package
    would show the builder's user), the build time, and 0o755 or 0o644 whatever the umask or checkout gave."""
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = stamp
    info.mode = 0o755 if info.mode & 0o100 else 0o644
    return info


def _extract_license(value: Any) -> str:
    """PEP 621 ``license``: a string (``"MIT"``) or a ``{text = ...}`` / ``{file = ...}`` table."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("text") or value.get("file") or "")
    return ""


__all__ = ["BuildError", "ManifestError", "api_keys_of_tool", "build_mrbot", "large_weight_advice"]
