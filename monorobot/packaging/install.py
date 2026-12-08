"""Install a ``.mrbot`` package into ``~/.monorobot/apps/<name>/``.

Packages are untrusted: sizes are capped, paths and links are checked before extraction, and every weight is
verified against its manifest sha256. An app is never removed or replaced while it runs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import functools
import gzip
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from monorobot import __version__ as MONOROBOT_VERSION
from monorobot.packaging.hashing import sha256_file
from monorobot.packaging.manifest import APP_NAME_PATTERN, MANIFEST_FILENAME, Manifest, ManifestError, WeightEntry
from monorobot.packaging.remote import parse_pinned_url, path_key
from monorobot.paths import apps_root as _default_apps_root
from monorobot.paths import cache_root, ensure_private_dir, tilde
from monorobot.units import format_size

try:
    import fcntl
except ImportError:   # Windows has no fcntl, so no run lock there
    fcntl = None  # type: ignore[assignment]

Log = Callable[[str], None]
Progress = Callable[[int, int | None], None]

_SPACE_MARGIN = 64 * 1024**2


class InstallError(RuntimeError):
    pass


class CompatError(InstallError):
    """The package was built for another monorobot, or for robots this host doesn't know."""


class NameClashError(InstallError):
    """An app of the same name from another owner or source is already installed."""

    def __init__(self, message: str, *, installed: InstallOrigin, incoming: InstallOrigin, name: str = "") -> None:
        super().__init__(message)
        self.installed = installed
        self.incoming = incoming
        self.name = name


class AppRunningError(InstallError):
    def __init__(self, message: str, *, name: str = "") -> None:
        super().__init__(message)
        self.name = name


class NoBackupError(InstallError):
    def __init__(self, message: str, *, name: str = "") -> None:
        super().__init__(message)
        self.name = name


class NotInstalledError(InstallError):
    def __init__(self, message: str, *, name: str = "") -> None:
        super().__init__(message)
        self.name = name


# Gzip-bomb guard: a cap on the sum of declared member sizes.
_MAX_UNCOMPRESSED_BYTES = 8 * 1024**3

# A hostile package must not make install buffer gigabytes of manifest.json before parsing.
_MAX_MANIFEST_BYTES = 1 * 1024**2


def _open_tarball(tarball: Path) -> tarfile.TarFile:
    try:
        return tarfile.open(tarball, "r:gz")
    except (tarfile.ReadError, tarfile.CompressionError, gzip.BadGzipFile, OSError) as exc:
        raise InstallError(f"{tarball.name}: not a valid .mrbot tarball ({exc})") from exc


def _read_manifest_from_tarball(tarball: Path) -> Manifest:
    with _open_tarball(tarball) as tar:
        manifest_members = [m for m in tar.getmembers() if m.name == MANIFEST_FILENAME]
        if not manifest_members:
            raise InstallError(
                f"{tarball.name}: no {MANIFEST_FILENAME} at the root — "
                "not a monorobot .mrbot package"
            )
        if len(manifest_members) > 1:
            raise InstallError(
                f"{tarball.name}: multiple {MANIFEST_FILENAME} members — "
                "malformed or malicious archive"
            )
        member = manifest_members[0]
        if not member.isfile():
            raise InstallError(f"{tarball.name}: {MANIFEST_FILENAME} is not a regular file")
        if member.size > _MAX_MANIFEST_BYTES:
            raise InstallError(
                f"{tarball.name}: {MANIFEST_FILENAME} is suspiciously large "
                f"({member.size} bytes > {_MAX_MANIFEST_BYTES})"
            )
        stream = tar.extractfile(member)
        if stream is None:
            raise InstallError(f"{tarball.name}: cannot read {MANIFEST_FILENAME} bytes")
        raw = stream.read()
    try:
        payload = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InstallError(
            f"{tarball.name}: {MANIFEST_FILENAME} is not valid UTF-8: {exc}"
        ) from exc
    try:
        return Manifest.from_json(payload)
    except ManifestError as exc:
        raise InstallError(f"{tarball.name}: {exc}") from exc


def read_manifest(tarball: Path) -> Manifest:
    tarball = Path(tarball).resolve()
    if not tarball.is_file():
        raise InstallError(f"{tarball}: file not found")
    return _read_manifest_from_tarball(tarball)


def _sum_member_sizes(tarball: Path) -> int:
    """Sum of declared file sizes, stopping as soon as it passes the cap."""
    total = 0
    with _open_tarball(tarball) as tar:
        for m in tar.getmembers():
            if m.isfile():
                total += m.size
                if total > _MAX_UNCOMPRESSED_BYTES:
                    return total
    return total


def _parse_version_tuple(text: str) -> tuple[int, ...]:
    release, _prerelease = parse_release(text)
    return release


def parse_release(text: str) -> tuple[tuple[int, ...], bool]:
    """Return ``(release_tuple, is_prerelease)``. A pre-release ("1.0.0a1", "1.0.0-alpha") shares its release
    tuple with the stable "1.0.0", and build metadata after ``+`` is ignored (PEP 440)."""
    parts: list[int] = []
    chunks = text.split("+", 1)[0].split(".")
    is_prerelease = False
    for chunk in chunks:
        if not chunk:
            is_prerelease = True
            break
        if chunk.isdigit():
            parts.append(int(chunk))
            continue
        prefix = ""
        for ch in chunk:
            if ch.isdigit():
                prefix += ch
            else:
                break
        if prefix:
            parts.append(int(prefix))
        is_prerelease = True
        break
    return tuple(parts), is_prerelease


def _pad(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)), b + (0,) * (n - len(b))


def _satisfies_min(installed: str, required: str) -> bool:
    """Check ``installed`` against a ``">=X.Y.Z"`` requirement (empty means no constraint). Any other operator is
    refused, and a pre-release never satisfies the matching stable requirement."""
    spec = required.strip()
    if not spec:
        return True
    if not spec.startswith(">="):
        raise InstallError(
            f"unsupported version specifier {spec!r} — only '>=X.Y.Z' is understood"
        )
    installed_r, installed_pre = parse_release(installed)
    required_r, required_pre = parse_release(spec[2:].strip())
    a, b = _pad(installed_r, required_r)
    if a > b:
        return True
    if a < b:
        return False
    if installed_pre and not required_pre:
        return False
    return True


def _compat_check(manifest: Manifest, *, force: bool) -> list[str]:
    problems: list[str] = []

    try:
        if not _satisfies_min(MONOROBOT_VERSION, manifest.compat.monorobot):
            problems.append(
                f"needs monorobot {manifest.compat.monorobot} "
                f"(installed: {MONOROBOT_VERSION})"
            )
    except InstallError as exc:
        problems.append(str(exc))

    if manifest.compat.robots or manifest.also_uses:
        try:
            from monorobot.hal.registry import list_robots
            known = set(list_robots())
        except Exception:  # noqa: BLE001
            known = set()
        robots = manifest.compat.robots
        if robots and not any(slug in known for slug in robots):
            problems.append(
                "target robot slug(s) not registered on this host: "
                + ", ".join(robots)
            )
        missing_peers = [peer for peer in manifest.also_uses if peer.required and peer.type not in known]
        if missing_peers:
            problems.append(
                "second robot type(s) not registered on this host: "
                + ", ".join(f"{peer.type} ({peer.name})" for peer in missing_peers)
            )

    return problems if not force else []


def _resolved_child_of(parent: Path, rel: str) -> Path:
    """Return ``parent / rel`` resolved, or raise if it escapes ``parent``."""
    if rel.startswith("/") or (len(rel) > 1 and rel[1] == ":"):
        raise InstallError(f"weight path {rel!r} is absolute — refusing")
    parts = PurePosixPath(rel).parts
    for p in parts:
        if p in ("", ".", ".."):
            raise InstallError(f"weight path {rel!r} traverses — refusing")
    resolved = (parent / rel).resolve()
    if parent.resolve() not in resolved.parents and resolved != parent.resolve():
        raise InstallError(f"weight path {rel!r} escapes install dir — refusing")
    return resolved


def _verify_weights(project_dir: Path, entries: list[WeightEntry]) -> None:
    for entry in entries:
        weight_path = _resolved_child_of(project_dir, entry.path)
        if not weight_path.is_file():
            raise InstallError(f"declared weight {entry.path!r} is missing after unpack")
        digest, size = sha256_file(weight_path)
        if digest != entry.sha256:
            raise InstallError(
                f"weight {entry.path!r}: sha256 mismatch "
                f"(manifest={entry.sha256}, on-disk={digest}) — tampered or corrupt"
            )
        if size != entry.size:
            raise InstallError(
                f"weight {entry.path!r}: size mismatch "
                f"(manifest={entry.size}, on-disk={size})"
            )


def _link_refusal(member: tarfile.TarInfo, *, allow_hardlinks: bool) -> str | None:
    """Why ``member`` may not be extracted (None when it may). An internal link would let a later write (a
    referenced weight) land outside the app. Older packages may hold internal tar hardlinks: those stay
    installable when the package references no weights."""
    if member.isfile() or member.isdir():
        return None
    if member.islnk() and allow_hardlinks:
        return None
    kind = "symlink" if member.issym() else "hardlink" if member.islnk() else "special file"
    return f"links are not allowed in a .mrbot — refusing {kind} {member.name!r}"


def _safe_extractall(tar: tarfile.TarFile, dest: Path, *, allow_hardlinks: bool = False) -> None:
    """Extract every member, refusing links and paths that escape ``dest``. Refusing links up front removes any
    dependence on the ``data`` filter, which had path-resolution bypasses before Python 3.12.11."""
    dest_resolved = dest.resolve()
    for member in tar.getmembers():
        refusal = _link_refusal(member, allow_hardlinks=allow_hardlinks)
        if refusal:
            raise InstallError(refusal)
        target = (dest / member.name).resolve()
        if dest_resolved not in target.parents and target != dest_resolved:
            raise InstallError(
                f"refusing to extract path outside install dir: {member.name!r}"
            )
        if member.islnk():
            # POSIX: a hardlink's linkname is relative to the archive root.
            link_target = (dest / member.linkname).resolve()
            if dest_resolved not in link_target.parents:
                raise InstallError(
                    f"refusing hardlink pointing outside install dir: {member.name!r} -> {member.linkname!r}"
                )
    tar.extractall(dest, filter="data")


@dataclass
class WeightsPlan:
    needed: list[WeightEntry] = field(default_factory=list)
    cached: list[WeightEntry] = field(default_factory=list)
    missing: list[WeightEntry] = field(default_factory=list)
    # Referenced paths the package also carries: verified by sha256, not downloaded.
    bundled_copies: frozenset[str] = frozenset()

    @property
    def download_bytes(self) -> int:
        return sum(w.size for w in self.missing)


def _scan_members(tarball: Path, manifest: Manifest) -> frozenset[str]:
    """Refuse links and anything that collides with a referenced weight; return referenced paths bundled too.
    Runs before any download, so a hostile package is refused without fetching gigabytes."""
    remote_paths = {w.path for w in manifest.remote_weights}
    remote = {path_key(w.path): w.path for w in manifest.remote_weights}
    bundled: set[str] = set()
    with _open_tarball(tarball) as tar:
        for member in tar.getmembers():
            refusal = _link_refusal(member, allow_hardlinks=not remote)
            if refusal:
                raise InstallError(refusal)
            if not remote:
                continue
            name = PurePosixPath(member.name).as_posix()
            key = path_key(name)
            if key in remote:
                if name != remote[key]:
                    raise InstallError(
                        f"the package has {member.name!r}, which collides with the weight {remote[key]!r} "
                        "on case-insensitive disks"
                    )
                if not member.isfile():
                    raise InstallError(f"the package has a folder where the weight {remote[key]!r} goes")
                if name in remote_paths:
                    bundled.add(name)
                continue
            for folded, path in remote.items():
                if folded.startswith(key + "/") and member.isfile():
                    raise InstallError(f"the package has a file {member.name!r} where the folder of {path!r} goes")
                if key.startswith(folded + "/"):
                    raise InstallError(f"the package puts {member.name!r} inside the weight file {path!r}")
    return frozenset(bundled)


def _hub():
    # Lazy: the store (network stack) is only needed when weights are referenced.
    from monorobot.store import hub
    return hub


def plan_weights(
    manifest: Manifest, *, cache_dir: Path, bundled_copies: frozenset[str] = frozenset(), log: Log | None = None,
) -> WeightsPlan:
    """Sort the manifest's referenced weights into already cached and still to download."""
    plan = WeightsPlan(bundled_copies=bundled_copies)
    if not manifest.remote_weights:
        return plan
    hub = _hub()
    seen: set[str] = set()
    for entry in manifest.remote_weights:
        if entry.path in bundled_copies:
            continue
        # A weight is placed once per path but checked and fetched once per file.
        plan.needed.append(entry)
        if entry.sha256 in seen:
            continue
        seen.add(entry.sha256)
        (plan.cached if hub.cached_blob(entry, cache_dir, log=log) is not None else plan.missing).append(entry)
    return plan


def _free_and_device(path: Path) -> tuple[int, int, Path]:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free, os.stat(probe).st_dev, probe


def _partial_bytes(cache_dir: Path, entry: WeightEntry) -> int:
    part = cache_dir / "weights" / f"{entry.sha256}.part"
    try:
        st = os.stat(part)
    except OSError:
        return 0
    blocks = getattr(st, "st_blocks", None)
    # Allocated bytes, not the length: a parallel download preallocates a sparse file.
    return min(entry.size, blocks * 512 if blocks is not None else st.st_size)


def _check_space(manifest: Manifest, plan: WeightsPlan, *, cache_dir: Path, apps_dir: Path, unpacked: int) -> None:
    need_cache = sum(max(0, w.size - _partial_bytes(cache_dir, w)) for w in plan.missing)
    cache_free, cache_dev, cache_probe = _free_and_device(cache_dir)
    apps_free, apps_dev, apps_probe = _free_and_device(apps_dir)
    if cache_dev == apps_dev:
        # As root or on Windows each app gets its own copy: count it too.
        copies = sum(w.size for w in plan.needed) if _copies_instead_of_links() else 0
        checks = [(need_cache + copies + unpacked, cache_free, cache_probe)]
    else:
        # Different disks: hardlinks fall back to copies, so the app's disk needs the weights too.
        copies = sum(w.size for w in plan.needed)
        checks = [(need_cache, cache_free, cache_probe), (copies + unpacked, apps_free, apps_probe)]
    for need, free, where in checks:
        if need and need + _SPACE_MARGIN > free:
            from monorobot.store.errors import DiskFullError

            message = (
                f"{manifest.name} needs {format_size(need)} for the app and its weights but only "
                f"{format_size(free)} is free on the disk holding {where}. Free some space and run the same "
                "command again."
            )
            # The cause carries the size, for callers that say how much room the app needs.
            raise InstallError(message) from DiskFullError(message, needed_bytes=need)


def _sentence(exc: Exception) -> str:
    return str(exc).strip().rstrip(".")


def _fetch_failure(manifest: Manifest, entry: WeightEntry, exc: Exception) -> InstallError:
    from monorobot.store.errors import DiskFullError, HubError, IntegrityError

    ref = parse_pinned_url(entry.url)
    code = getattr(exc, "code", "")
    nothing = "Nothing was changed."
    if isinstance(exc, HubError) and code == "Offline":
        return InstallError(
            f"{manifest.name} downloads {entry.path} ({format_size(entry.size)}) from huggingface.co during "
            f"install, and Hugging Face can't be reached. {nothing} Connect this machine to the internet and run "
            "the same command again — the download picks up where it stopped."
        )
    if isinstance(exc, HubError) and code in ("EntryNotFound", "RevisionNotFound"):
        return InstallError(
            f"the weights for {manifest.name} ({ref.short()}) are no longer available on Hugging Face — "
            f"ask the publisher to republish. {nothing}"
        )
    if isinstance(exc, HubError) and code in ("RepoNotFound", "TokenRejected", "GatedRepo", "Forbidden"):
        return InstallError(f"{entry.path} comes from {ref.repo_id} on Hugging Face: {_sentence(exc)}. {nothing}")
    if isinstance(exc, DiskFullError | IntegrityError | HubError):
        return InstallError(f"{entry.path}: {_sentence(exc)}. {nothing}")
    return InstallError(f"could not fetch {entry.path} from Hugging Face: {_sentence(exc)}. {nothing}")


def fetch_weights(
    manifest: Manifest,
    plan: WeightsPlan,
    *,
    cache_dir: Path,
    progress: Progress | None = None,
    log: Log | None = None,
) -> None:
    """Download every missing referenced weight into the cache (verified against the manifest)."""
    if not plan.missing:
        return
    hub = _hub()
    from monorobot.store.errors import StoreError

    if hub.offline():
        first = plan.missing[0]
        raise InstallError(
            f"HF_HUB_OFFLINE is set and {first.path} ({format_size(first.size)}) isn't in the cache yet — "
            "unset it and run the same command again"
        )
    try:
        token = hub.find_token()
    except StoreError as exc:
        raise InstallError(str(exc)) from exc
    ensure_private_dir(cache_dir / "weights")
    for entry in plan.missing:
        if log is not None:
            already = _partial_bytes(cache_dir, entry)
            if already:
                log(f"  resuming {entry.path}: {format_size(already)} of {format_size(entry.size)} "
                    "already downloaded")
            else:
                log(f"  downloading {entry.path} ({format_size(entry.size)}) from huggingface.co")
        try:
            hub.fetch_weight(entry, cache_dir, token=token, progress=progress, log=log)
        except (StoreError, OSError) as exc:
            raise _fetch_failure(manifest, entry, exc) from exc


def prefetch_weights(
    tarball: Path, *, cache_dir: Path | None = None, progress: Progress | None = None, log: Log | None = None,
) -> tuple[Manifest, WeightsPlan]:
    """Fetch a package's referenced weights into the cache without installing it (for offline installs later)."""
    tarball = Path(tarball).resolve()
    manifest = read_manifest(tarball)
    cache_dir = cache_dir or cache_root()
    plan = plan_weights(manifest, cache_dir=cache_dir, bundled_copies=_scan_members(tarball, manifest), log=log)
    _check_space(manifest, plan, cache_dir=cache_dir, apps_dir=cache_dir, unpacked=0)
    fetch_weights(manifest, plan, cache_dir=cache_dir, progress=progress, log=log)
    return manifest, plan


def _check_blob(blob: Path, entry: WeightEntry) -> None:
    """The cache blob we are about to link must be a plain file that only we can change."""
    try:
        st = os.lstat(blob)
    except OSError as exc:
        raise InstallError(f"{entry.path}: the cached download disappeared — run the same command again") from exc
    if not stat.S_ISREG(st.st_mode) or st.st_size != entry.size:
        raise InstallError(f"{entry.path}: the cached download is not a plain file of the right size — refusing")
    if os.name != "nt" and (st.st_uid != os.getuid() or st.st_mode & 0o022):
        raise InstallError(
            f"{entry.path}: the cached download {blob} is writable by other users — delete it and run the "
            "same command again"
        )


# link() errors that mean "copy instead": another disk, no permission, link limit, unsupported filesystem.
_COPY_INSTEAD = {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EACCES, getattr(errno, "ENOTSUP", -1),
                 getattr(errno, "EOPNOTSUPP", -1)}


def _copies_instead_of_links() -> bool:
    return os.name == "nt" or os.geteuid() == 0


def _can_share(blob: Path) -> bool:
    """Hard-link only when nobody can write through the shared inode. Mode 0444 stops one app from rewriting the
    weights of every other app. It means nothing to root, and Windows has no equivalent, so there each app gets
    its own copy."""
    if _copies_instead_of_links():
        return False
    try:
        return os.lstat(blob).st_mode & 0o222 == 0
    except OSError:
        return False


def _place(blob: Path, root: Path, entry: WeightEntry) -> None:
    """Hard-link (or copy) ``blob`` to ``root/entry.path`` without following any link and never overwriting."""
    parts = entry.path.split("/")
    parent = root
    try:
        for name in parts[:-1]:
            nxt = parent / name
            try:
                st = os.lstat(nxt)
            except FileNotFoundError:
                os.mkdir(nxt, 0o755)
            else:
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    raise InstallError(f"weight {entry.path!r}: {name!r} in the package is not a plain folder")
            parent = nxt
        target = parent / parts[-1]
        if _can_share(blob):
            try:
                os.link(blob, target)
                return
            except FileExistsError as exc:
                raise InstallError(f"the package also contains a file at {entry.path!r}") from exc
            except OSError as exc:
                if exc.errno not in _COPY_INSTEAD:
                    raise
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(target, flags, 0o444)
        except FileExistsError as exc:
            raise InstallError(f"the package also contains a file at {entry.path!r}") from exc
        with os.fdopen(fd, "wb") as out, blob.open("rb") as src:
            shutil.copyfileobj(src, out, 1024 * 1024)
    except InstallError:
        raise
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise InstallError(f"the disk filled up while placing {entry.path} — free some space and retry") from exc
        raise InstallError(f"could not place {entry.path}: {exc}") from exc


INSTALL_RECORD = ".monorobot-install.json"
_RECORD_SCHEMA = "monorobot-install/1"
_APP_NAME_RE = re.compile(rf"^{APP_NAME_PATTERN}$")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
VIA_APP = "app"
VIA_CLI = "cli"
_VIAS = (VIA_APP, VIA_CLI)
_ROBOT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class InstallOrigin:
    """Where an installed app came from, kept in its folder as ``.monorobot-install.json``.

    ``source`` is "store", "file", or "unknown" for an app installed without this record. ``owner`` is the
    publisher's GitHub handle for a store app and the manifest's author for a file. ``via`` is "app" when the
    desktop app installed it and "cli" for the command line. ``robot_id`` is the robot it was installed for.
    """

    source: str
    owner: str = ""
    version: str = ""
    # Store apps only: the GitHub login whose key signed the package, and the sha256 of the .mrbot.
    signed_by: str = ""
    sha256: str = ""
    installed_at: str = ""
    via: str = VIA_CLI
    robot_id: str = ""

    def same_app(self, other: InstallOrigin) -> bool:
        """True when ``other`` updates or reinstalls this app; False when it is another app with its name."""
        if self.owner.lower() != other.owner.lower():
            return False
        # An install without a record has only its manifest's author to compare.
        return "unknown" in (self.source, other.source) or self.source == other.source

    def describe(self, name: str) -> str:
        # A file's author is whatever its manifest says.
        owner = _CONTROL_CHARS.sub("", self.owner)
        if self.source == "store":
            return f"from {owner}/{name}"
        if self.source == "file":
            return f"from a .mrbot file by {owner}" if owner else "from a .mrbot file"
        return f"by {owner}" if owner else "from an unknown source"


def read_origin(app_dir: Path) -> InstallOrigin:
    """Where the app in ``app_dir`` came from. An install without a record gives "unknown" and its manifest's
    author. A missing or unreadable ``via`` reads as "cli", and ``robot_id`` as ""."""
    try:
        data = json.loads((app_dir / INSTALL_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and data.get("schema") == _RECORD_SCHEMA:
        values = {f.name: data.get(f.name, "") for f in dataclasses.fields(InstallOrigin)}
        if values["via"] not in _VIAS:
            values["via"] = VIA_CLI
        if not (isinstance(values["robot_id"], str) and _ROBOT_ID_RE.fullmatch(values["robot_id"])):
            values["robot_id"] = ""
        if all(isinstance(v, str) for v in values.values()) and values["source"] in ("store", "file"):
            return InstallOrigin(**values)
    try:
        manifest = Manifest.load(app_dir / MANIFEST_FILENAME)
    except ManifestError:
        return InstallOrigin("unknown")
    return InstallOrigin("unknown", owner=manifest.author.handle, version=manifest.version)


def _write_record(app_dir: Path, origin: InstallOrigin) -> None:
    record = app_dir / INSTALL_RECORD
    if os.path.lexists(record):
        raise InstallError(f"the package contains {INSTALL_RECORD}, a name monorobot keeps for itself. Refusing it")
    payload = {"schema": _RECORD_SCHEMA, **dataclasses.asdict(origin)}
    # Mode "x" never writes through a planted link.
    with open(record, "x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2) + "\n")


RUN_LOCK_DIR = "run"


def _run_lock_path(name: str, root: Path) -> Path:
    """``~/.monorobot/run/<name>.lock``: next to ``apps/``, not in it, and keyed by name so renames don't move it."""
    return root.parent / RUN_LOCK_DIR / f"{name}.lock"


def _open_lock(name: str, root: Path, *, create: bool) -> int | None:
    if fcntl is None or not _APP_NAME_RE.fullmatch(name):
        return None
    path = _run_lock_path(name, root)
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | (os.O_CREAT if create else 0)
    try:
        if create:
            ensure_private_dir(path.parent)
        return os.open(path, flags, 0o600)
    except OSError:
        # The lock is a safeguard: a home it can't write to must not block installs or runs.
        return None


def _try_lock(fd: int, mode: int) -> bool:
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError:
        # A filesystem without locks: carry on unlocked.
        pass
    return True


def _running_message(name: str) -> str:
    return f"{name} is running. Stop it, then run the same command again. Nothing was changed"


@contextlib.contextmanager
def app_running(name: str, *, apps_root: Path | None = None) -> Iterator[None]:
    """Mark the installed app ``name`` as running for as long as the block runs.

    The mark is a shared lock on ``~/.monorobot/run/<name>.lock``: several runs can hold it at once, and the OS
    drops it when the process ends. Windows has no such lock, so nothing is marked there.
    """
    fd = _open_lock(name, apps_root or _default_apps_root(), create=True)
    if fd is None:
        yield
        return
    try:
        if not _try_lock(fd, fcntl.LOCK_SH):
            raise AppRunningError(
                f"{name} is being installed or removed right now. Try again when that finishes", name=name,
            )
        yield
    finally:
        os.close(fd)


def is_running(name: str, *, apps_root: Path | None = None) -> bool:
    fd = _open_lock(name, apps_root or _default_apps_root(), create=False)
    if fd is None:
        return False
    try:
        return not _try_lock(fd, fcntl.LOCK_EX)
    finally:
        os.close(fd)


def refuse_if_running(name: str, *, apps_root: Path | None = None) -> None:
    if is_running(name, apps_root=apps_root):
        raise AppRunningError(_running_message(name), name=name)


@contextlib.contextmanager
def _not_running(name: str, root: Path) -> Iterator[None]:
    """Hold the app's lock alone while removing or replacing it, so it can't start meanwhile."""
    fd = _open_lock(name, root, create=True)
    if fd is None:
        yield
        return
    try:
        if not _try_lock(fd, fcntl.LOCK_EX):
            raise AppRunningError(_running_message(name), name=name)
        yield
    finally:
        os.close(fd)


def check_install_target(
    name: str,
    incoming: InstallOrigin,
    *,
    apps_root: Path | None = None,
    force: bool = False,
    replace: bool = False,
    replace_other: bool = False,
) -> InstallOrigin | None:
    """Raise if installing ``incoming`` as ``name`` would be refused; return the installed app's origin, if any.

    The same app (same owner and source) is replaced only with ``force`` or ``replace``, another owner's or
    source's app of that name only with ``replace_other``, and neither while it is running.
    """
    root = apps_root or _default_apps_root()
    installed = _check_target(name, incoming, root, force=force, replace=replace, replace_other=replace_other)
    if installed is not None:
        refuse_if_running(name, apps_root=root)
    return installed


def _check_target(
    name: str,
    incoming: InstallOrigin,
    root: Path,
    *,
    force: bool,
    replace_other: bool,
    replace: bool = False,
    appeared: bool = False,
) -> InstallOrigin | None:
    """``check_install_target`` without the running check (install holds the lock itself while it swaps)."""
    dest = root / name
    if not os.path.lexists(dest):
        return None
    installed = read_origin(dest)
    if not installed.same_app(incoming):
        if replace_other:
            return installed
        have = " ".join(filter(None, [name, installed.version]))
        raise NameClashError(
            f"you already have {have} {installed.describe(name)}, and this one is {incoming.describe(name)}. "
            f"Both install to {tilde(dest)}, so only one can be installed. Nothing was changed. "
            f"Pass --replace to replace the installed one (it is kept as {name}.backup).",
            installed=installed,
            incoming=incoming,
            name=name,
        )
    if force or replace:
        return installed
    if appeared:
        raise InstallError(
            f"{dest} appeared while this install was running. Pass --force to overwrite "
            "(the existing directory will be moved aside)."
        )
    raise InstallError(
        f"{dest} already exists. Pass --force to overwrite (the existing directory will be moved aside)."
    )


@dataclass(frozen=True)
class InstalledApp:
    name: str
    path: Path
    origin: InstallOrigin
    manifest: Manifest | None = None
    backup: Path | None = None

    @property
    def version(self) -> str:
        return self.manifest.version if self.manifest else self.origin.version


def installed_app(name: str, *, apps_root: Path | None = None) -> InstalledApp | None:
    """The app installed as ``name``, or None. Names that aren't app names are never installed."""
    if not _APP_NAME_RE.fullmatch(name):
        return None
    root = apps_root or _default_apps_root()
    path = root / name
    if not (path.is_dir() or path.is_symlink()):
        return None
    try:
        manifest: Manifest | None = Manifest.load(path / MANIFEST_FILENAME)
    except ManifestError:
        manifest = None
    backup = root / f"{name}.backup"
    return InstalledApp(
        name=name, path=path, origin=read_origin(path), manifest=manifest,
        backup=backup if os.path.lexists(backup) else None,
    )


def installed_apps(*, apps_root: Path | None = None) -> list[InstalledApp]:
    """Every installed app, by name (backups and unfinished installs are not apps)."""
    root = apps_root or _default_apps_root()
    try:
        names = sorted(os.listdir(root))
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [app for name in names if (app := installed_app(name, apps_root=root)) is not None]


def _make_writable_and_retry(
    func: Callable[..., Any], path: str, exc: BaseException, *, opened: frozenset[str] = frozenset(),
) -> None:
    """``rmtree`` hook: an app may have made one of its folders read-only, or unreadable. ``func`` is not called
    again: it can be ``os.open`` or ``os.scandir``, which take more than a path."""
    if isinstance(exc, FileNotFoundError):
        return
    if not isinstance(exc, PermissionError):
        raise exc
    os.chmod(os.path.dirname(path), stat.S_IRWXU)
    if func is os.rmdir:
        os.rmdir(path)
    elif not os.path.isdir(path) or os.path.islink(path):
        os.unlink(path)
    elif path in opened:
        # Still refused after it was made ours: give up.
        raise exc
    else:
        os.chmod(path, stat.S_IRWXU)
        shutil.rmtree(path, onexc=functools.partial(_make_writable_and_retry, opened=opened | {path}))


def _rmtree(path: Path) -> None:
    shutil.rmtree(path, onexc=_make_writable_and_retry)


def _remove(path: Path, name: str) -> None:
    """Delete an app folder, or only the link when it is a symlink (its target is never touched)."""
    if path.is_symlink():
        path.unlink()
        return
    # One rename takes it out of `apps/` first, so nothing ever sees a half-deleted app.
    trash = Path(tempfile.mkdtemp(prefix=f".{name}.", suffix=".removing", dir=path.parent))
    try:
        path.replace(trash / path.name)
    except BaseException:
        os.rmdir(trash)
        raise
    try:
        _rmtree(trash)
    except OSError as exc:
        raise InstallError(f"{name} is uninstalled, but {tilde(trash)} could not be fully deleted: {exc}") from exc


def uninstall_app(name: str, *, apps_root: Path | None = None) -> InstalledApp:
    """Remove the app installed as ``name`` and the copy of its previous version; return what was removed. The
    app's data folder (``~/.monorobot/data/<name>/``) is never touched. Raises ``AppRunningError`` while it runs."""
    root = apps_root or _default_apps_root()
    app = installed_app(name, apps_root=root)
    if app is None:
        raise NotInstalledError(f"{name} is not installed", name=name)
    with _not_running(name, root):
        for path in (app.path, app.backup):
            if path is None:
                continue
            try:
                _remove(path, name)
            except OSError as exc:
                raise InstallError(f"could not remove {tilde(path)}: {exc}") from exc
    return app


def rollback_app(name: str, *, apps_root: Path | None = None) -> InstalledApp:
    """Go back to the version before the last update: swap ``<name>`` and ``<name>.backup``; return the app now.

    The newer version stays in ``<name>.backup``, so a second rollback undoes the first. When a rename fails, the
    renames already done are undone in reverse. Raises ``NotInstalledError``, ``NoBackupError`` when there is no
    earlier version, and ``AppRunningError`` while the app runs.
    """
    root = apps_root or _default_apps_root()
    if installed_app(name, apps_root=root) is None:
        raise NotInstalledError(f"{name} is not installed", name=name)
    with _not_running(name, root):
        # Read again, now that it can't start or change.
        app = installed_app(name, apps_root=root)
        if app is None:
            raise NotInstalledError(f"{name} is not installed", name=name)
        if app.backup is None:
            raise NoBackupError(
                f"{name} has no earlier version to go back to: only an update keeps one", name=name,
            )
        current, backup = app.path, app.backup
        parking = Path(tempfile.mkdtemp(prefix=f".{name}.", suffix=".swapping", dir=root))
        parked = parking / "current"
        moves = ((current, parked), (backup, current), (parked, backup))
        done: list[tuple[Path, Path]] = []
        try:
            for source, target in moves:
                source.replace(target)
                done.append((source, target))
        except OSError as exc:
            undone = True
            for source, target in reversed(done):
                try:
                    target.replace(source)
                except OSError:
                    undone = False
            after = "Nothing was changed" if undone else f"Some of it is left in {tilde(parking)}"
            raise InstallError(f"could not go back to the earlier version of {name}: {exc}. {after}") from exc
        finally:
            try:
                parking.rmdir()
            except OSError:
                # An undo that failed left the app parked there: never delete it.
                pass
    restored = installed_app(name, apps_root=root)
    if restored is None:
        raise InstallError(f"{name} disappeared while going back to its earlier version")
    return restored


def install_mrbot(
    tarball: Path,
    *,
    apps_root: Path | None = None,
    force: bool = False,
    replace: bool = False,
    replace_other: bool = False,
    origin: InstallOrigin | None = None,
    cache_dir: Path | None = None,
    progress: Progress | None = None,
    log: Log | None = None,
    on_step: Callable[[str], None] | None = None,
) -> tuple[Path, Manifest]:
    """Unpack a ``.mrbot`` into ``apps_root/<name>/`` (defaults to ``~/.monorobot/apps/``).

    Referenced weights are fetched into ``cache_dir`` first. ``on_step`` hears ``"weights"`` when the package
    references some, then ``"install"``. ``origin`` says where the package came from and is recorded in the
    app's folder. An installed app of the same name is replaced only as ``check_install_target`` allows, and
    the replaced copy becomes ``<name>.backup``. ``replace`` is an update: it replaces the same app like
    ``force`` but keeps the compat check, which ``force`` skips.
    """
    tarball = tarball.resolve()
    if not tarball.is_file():
        raise InstallError(f"{tarball}: file not found")

    total_size = _sum_member_sizes(tarball)
    if total_size > _MAX_UNCOMPRESSED_BYTES:
        raise InstallError(
            f"{tarball.name}: uncompressed size ({total_size} bytes) exceeds cap "
            f"({_MAX_UNCOMPRESSED_BYTES}) — refusing to unpack"
        )

    manifest = _read_manifest_from_tarball(tarball)
    if origin is None:
        origin = InstallOrigin("file", owner=manifest.author.handle)
    origin = dataclasses.replace(origin, version=manifest.version)

    problems = _compat_check(manifest, force=force)
    if problems:
        raise CompatError(
            f"compat check failed for {manifest.name}=={manifest.version}: "
            + "; ".join(problems)
            + " (pass --force to install anyway)"
        )

    target_root = (apps_root or _default_apps_root()).resolve()
    ensure_private_dir(target_root)
    # `manifest.name` was validated in Manifest.from_dict (safe path segment).
    dest = target_root / manifest.name
    existed = check_install_target(
        manifest.name, origin, apps_root=target_root, force=force, replace=replace, replace_other=replace_other,
    ) is not None

    # Everything slow or fallible happens before anything under apps/ changes.
    step = on_step or (lambda _name: None)
    bundled_copies = _scan_members(tarball, manifest)
    cache_dir = cache_dir or cache_root()
    if manifest.remote_weights:
        step("weights")
    plan = plan_weights(manifest, cache_dir=cache_dir, bundled_copies=bundled_copies, log=log)
    if plan.needed:
        _check_space(manifest, plan, cache_dir=cache_dir, apps_dir=target_root, unpacked=total_size)
    fetch_weights(manifest, plan, cache_dir=cache_dir, progress=progress, log=log)

    # Unpack into a fresh dir from mkdtemp, never a pre-existing path: a local attacker could have planted one to
    # make the cleanup rmtree their target.
    step("install")
    tmp = Path(tempfile.mkdtemp(
        prefix=f".{manifest.name}.", suffix=".installing", dir=target_root,
    ))
    backup: Path | None = None
    try:
        with _open_tarball(tarball) as tar:
            _safe_extractall(tar, tmp, allow_hardlinks=not manifest.remote_weights)
        if plan.needed:
            hub = _hub()
            for entry in plan.needed:
                blob = hub.blob_path(cache_dir, entry.sha256)
                _check_blob(blob, entry)
                _place(blob, tmp, entry)
        # Bundled files and bundled copies of referenced ones are hashed here. Placed blobs were verified when
        # downloaded or found in the cache.
        _verify_weights(tmp, [w for w in manifest.weights if not w.remote or w.path in bundled_copies])
        _write_record(tmp, dataclasses.replace(origin, installed_at=datetime.now(UTC).isoformat(timespec="seconds")))

        # The downloads may have taken hours: whatever is installed now passes the same checks again, and can't
        # start until the swap is done.
        with _not_running(manifest.name, target_root):
            _check_target(
                manifest.name, origin, target_root,
                force=force, replace=replace, replace_other=replace_other, appeared=not existed,
            )
            if os.path.lexists(dest):
                backup = dest.with_name(dest.name + ".backup")
                if backup.is_symlink():
                    # A linked app's backup is the link: never follow it.
                    backup.unlink()
                elif backup.exists():
                    _rmtree(backup)
                dest.replace(backup)
            tmp.replace(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        # Undo the --force move so the previous install isn't left renamed away.
        if backup is not None and os.path.lexists(backup) and not os.path.lexists(dest):
            try:
                backup.replace(dest)
            except OSError:
                pass
        raise

    return dest, manifest


__all__ = [
    "INSTALL_RECORD",
    "AppRunningError",
    "CompatError",
    "InstallError",
    "InstallOrigin",
    "VIA_APP",
    "VIA_CLI",
    "InstalledApp",
    "NameClashError",
    "NoBackupError",
    "NotInstalledError",
    "WeightsPlan",
    "app_running",
    "check_install_target",
    "fetch_weights",
    "install_mrbot",
    "installed_app",
    "installed_apps",
    "is_running",
    "plan_weights",
    "prefetch_weights",
    "read_manifest",
    "read_origin",
    "refuse_if_running",
    "rollback_app",
    "uninstall_app",
]
