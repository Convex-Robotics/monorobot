"""Installing store apps from the window: the install sheet, and the install and update jobs.

The fields an app declares are shown, never trusted: the install checks the verified package again, and asks the
user again when its digest differs from the one accepted.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot import __version__
from monorobot.cancel import JobCancelled
from monorobot.detect.types import driver_size_hint, robot_type
from monorobot.fileio import write_private_atomic
from monorobot.packaging.envs import (
    AppEnv,
    app_type_of,
    build_env,
    check_python,
    default_robot,
    env_python,
    kept_robots,
    left_out,
    picks_robots,
    remove_envs,
)
from monorobot.packaging.install import (
    VIA_APP,
    AppRunningError,
    CompatError,
    InstallError,
    InstallOrigin,
    _satisfies_min,
    check_install_target,
    install_mrbot,
    installed_app,
    is_running,
    rollback_app,
    uninstall_app,
)
from monorobot.packaging.manifest import APP_NAME_PATTERN, Manifest, declared_cameras
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.serve.api import ApiError
from monorobot.serve.body import ID_PATTERN
from monorobot.store import peek
from monorobot.store.catalog import HANDLE_RE, VERSION_RE, AppEntry, VersionEntry, version_sort_key
from monorobot.store.errors import NotFoundError, NotInstallableRelease, ResponseTooLarge
from monorobot.store.pull import Resolved, listed_private, pull, refuse_private, resolve_release
from monorobot.store.ref import HANDLE_PATTERN, AppRef
from monorobot.units import format_size

if TYPE_CHECKING:
    from monorobot.serve.drivers import DriversService
    from monorobot.serve.jobs import Job, JobContext
    from monorobot.serve.server import EngineServer

log = logging.getLogger("monorobot.serve")

INSTALLED_ONCE_FILENAME = ".installed-once"
# confirm.reasons are listed in this order.
CONFIRM_REASONS = ("first_install", "network", "gpu", "weights", "not_declared")
SOURCES = ("catalog", "manifest", "none")

_APP_NAME_RE = re.compile(rf"^{APP_NAME_PATTERN}$")
_ID_RE = re.compile(rf"^{ID_PATTERN}$")


def installed_once_path() -> Path:
    return monorobot_home() / INSTALLED_ONCE_FILENAME


def first_install() -> bool:
    return not os.path.lexists(installed_once_path())


@dataclass(frozen=True)
class Declared:
    """What an app version says it uses, as the sheet shows it and its digest covers.

    ``robots`` is sorted, so a listing and the package it lists give the same digest.
    """

    source: str
    robots: list[str]
    also_uses: list[dict[str, Any]] | None
    permissions: dict[str, Any] | None
    devices: dict[str, Any] | None
    weights_download: dict[str, Any] | None
    # Shown, not in the digest.
    cameras: list[dict[str, Any]] | None = None
    # None: the listing doesn't say. In the digest only when non-empty, so every older digest stays the same.
    api_keys: list[dict[str, Any]] | None = None
    # The app's robot types in its own order, its main robot first, as far as known: a listing's are sorted, so
    # only a manifest gives the app's order. ``robots`` is sorted. Not in the digest.
    order: list[str] | None = None

    def fields(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "also_uses": self.also_uses,
            "devices": self.devices,
            "permissions": self.permissions,
            "robots": self.robots,
            "weights_download": self.weights_download,
        }
        if self.api_keys:
            out["api_keys"] = api_keys_digest_part(self.api_keys)
        return out

    @property
    def main(self) -> str | None:
        """The robot type an install with no target robot sets up the driver of (``default_robot_for``)."""
        return default_robot_for(self)

    @property
    def digest(self) -> str | None:
        return None if self.source == "none" else digest_of(self.fields())


def api_keys_digest_part(slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Name, sorted providers and required of each slot, sorted by name: ``description`` and ``env`` aren't in it."""
    part = [
        {"name": slot.get("name"), "providers": sorted(slot.get("providers") or []), "required": slot.get("required")}
        for slot in slots
    ]
    return sorted(part, key=lambda slot: str(slot["name"]))


def digest_of(fields: Mapping[str, Any]) -> str:
    """SHA-256 hex of the canonical JSON (sorted keys, no spaces) of the declared fields. The window echoes it back
    as ``accepted``."""
    text = json.dumps(dict(fields), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _asdict(value: Any) -> dict[str, Any] | None:
    return dataclasses.asdict(value) if value is not None else None


def declared_from_listing(entry: AppEntry, version: VersionEntry) -> Declared | None:
    """None when the listing recorded nothing. A listing that predates ``also_uses`` has no second robot:
    manifests before schema 1.2 can't have one."""
    if version.permissions is None:
        return None
    also_uses, cameras, api_keys = version.also_uses, version.cameras, version.api_keys
    return Declared(
        source="catalog",
        robots=sorted(entry.robots),
        also_uses=[peer.to_dict() for peer in also_uses] if also_uses is not None else [],
        permissions=_asdict(version.permissions),
        devices=_asdict(version.devices),
        weights_download=_asdict(version.weights_download),
        cameras=[camera.to_dict() for camera in cameras] if cameras is not None else None,
        api_keys=[slot.to_dict() for slot in api_keys] if api_keys is not None else None,
        order=list(entry.robots),
    )


def declared_from_manifest(manifest: Manifest, *, source: str = "manifest") -> Declared:
    remote = manifest.remote_weights
    return Declared(
        source=source,
        robots=sorted(manifest.compat.robots),
        also_uses=[peer.to_dict() for peer in manifest.also_uses],
        permissions=dataclasses.asdict(manifest.permissions),
        devices=dataclasses.asdict(manifest.devices),
        weights_download={"files": len(remote), "size": sum(w.size for w in remote)} if remote else None,
        cameras=manifest_cameras(manifest),
        api_keys=[slot.to_dict() for slot in manifest.api_keys],
        order=list(manifest.compat.robots),
    )


def manifest_cameras(manifest: Manifest) -> list[dict[str, Any]] | None:
    cameras = declared_cameras(manifest)
    return [camera.to_dict() for camera in cameras] if cameras is not None else None


def undeclared(robots: list[str]) -> Declared:
    return Declared(
        source="none", robots=sorted(robots), also_uses=None, permissions=None, devices=None,
        weights_download=None, order=list(robots),
    )


def confirm_reasons(declared: Declared, *, first: bool) -> list[str]:
    found: set[str] = set()
    if first:
        found.add("first_install")
    permissions = declared.permissions or {}
    if permissions.get("network") is True:
        found.add("network")
    if permissions.get("gpu") not in (None, "no"):
        found.add("gpu")
    weights = declared.weights_download or {}
    if isinstance(weights.get("files"), int) and weights["files"] > 0:
        found.add("weights")
    if declared.source == "none":
        found.add("not_declared")
    return [reason for reason in CONFIRM_REASONS if reason in found]


def default_robot_for(declared: Declared) -> str | None:
    """The app robot type an install with no target robot sets up the driver of, for an app whose robots need
    more than one driver: the same choice the environment makes (``default_robot``)."""
    order = [slug for slug in declared.order or [] if slug in declared.robots]
    return default_robot(order or declared.robots)


def driver_for(
    declared: Declared, drivers: DriversService | None = None, *, target_type: str | None = None,
    held: Sequence[str] = (),
) -> dict[str, Any] | None:
    """The robot driver the app's environment downloads, or None. It follows the app's robots, and skips a robot
    type that doesn't work on this OS, as the environment does. For an app whose robots need more than one driver,
    it follows the install target (``target_type``); else, on an update, the robots whose drivers the installed
    app's environment holds and keeps (``held``, ``kept_robots``); else, on a new install, the first of its robots
    whose driver works on this OS (main robot first), whose driver alone the environment gets
    (``default_robot_for``)."""
    peers = [str(peer.get("type", "")) for peer in declared.also_uses or []]
    extras = {rt.extra for slug in declared.robots if (rt := robot_type(slug)) is not None and rt.extra}
    if len(extras) > 1:
        played = app_type_of(target_type, declared.robots) if target_type else None
        kept = [slug for slug in held if slug in declared.robots]
        main = default_robot_for(declared)
        if played:
            slugs = [played, *peers]
        elif kept:
            slugs = [*kept, *peers]
        else:
            slugs = [main, *peers] if main else peers
    else:
        slugs = [*declared.robots, *peers]
    for slug in slugs:
        rt = robot_type(slug)
        if rt is not None and rt.extra and rt.works_on():
            state = drivers.driver(rt.family)["state"] if drivers is not None else "missing"
            return {"family": rt.family, "state": state, "size_hint": driver_size_hint(rt.family)}
    return None


def left_out_for(declared: Declared) -> list[str]:
    """The app's robot types (its robots, then its other robots) whose driver doesn't work on this OS, so its
    environment is set up without them, as the environment does."""
    slugs = list(declared.robots) + [str(peer.get("type", "")) for peer in declared.also_uses or []]
    found = [s for s in slugs if (rt := robot_type(s)) is not None and rt.extra and not rt.works_on()]
    return list(dict.fromkeys(found))


def needs_engine(spec: str) -> bool:
    try:
        return not _satisfies_min(__version__, spec)
    except InstallError:
        return True


def installed_info(entry: AppEntry) -> dict[str, Any] | None:
    found = installed_app(entry.name)
    if found is None:
        return None
    incoming = InstallOrigin("store", owner=entry.handle)
    return {"name": found.name, "version": found.version or None, "same_app": found.origin.same_app(incoming)}


def _field(robot: Any, key: str) -> Any:
    return robot.get(key) if isinstance(robot, Mapping) else getattr(robot, key, None)


def target_for(server: EngineServer, robot_id: str | None) -> dict[str, Any] | None:
    if not robot_id or not _ID_RE.fullmatch(robot_id):
        return None
    robots = getattr(server, "robots", None)
    if robots is None:
        return None
    robot = robots.get(robot_id)
    if robot is None:
        return None
    return {"robot_id": robot_id, "name": _field(robot, "name"), "type": _field(robot, "type")}


@dataclass(frozen=True)
class Offer:
    """One version of an app the store offers: listed in the catalog, or a release of an app it doesn't list."""

    entry: AppEntry
    version: VersionEntry
    release: Resolved | None = None

    @property
    def listed(self) -> bool:
        return self.release is None

    @property
    def private(self) -> bool:
        """The catalog lists the app and its latest listed version says private, whatever version this offer is."""
        return self.listed and listed_private(self.entry)

    @property
    def key(self) -> str:
        return self.entry.key

    def with_manifest(self, manifest: Manifest) -> Offer:
        if self.listed:
            return self
        extra = {**self.version.extra, "notes": manifest.whats_new} if manifest.whats_new else self.version.extra
        version = dataclasses.replace(self.version, monorobot=manifest.compat.monorobot, extra=extra)
        entry = dataclasses.replace(
            self.entry, robots=sorted(manifest.compat.robots), versions={version.version: version},
        )
        return Offer(entry, version, self.release)


def held_for(name: str, declared: Declared) -> tuple[str, ...]:
    """For an update of an installed app whose robots need more than one driver: the robots whose drivers its
    environment holds and keeps (``kept_robots``), in the app's order as far as known. ``()`` for a new install."""
    if installed_app(name) is None:
        return ()
    extras = {rt.extra for slug in declared.robots if (rt := robot_type(slug)) is not None and rt.extra}
    if len(extras) < 2:
        return ()
    order = [slug for slug in declared.order or [] if slug in declared.robots]
    return kept_robots(name, order or declared.robots)


def build_sheet(server: EngineServer, offer: Offer, declared: Declared, *, robot_id: str | None) -> dict[str, Any]:
    reasons = confirm_reasons(declared, first=first_install())
    entry, version = offer.entry, offer.version
    target = target_for(server, robot_id)
    driver = driver_for(
        declared, getattr(server, "drivers", None), target_type=(target or {}).get("type"),
        held=held_for(entry.name, declared),
    )
    return {
        "app": entry.key,
        "version": version.version,
        "source": declared.source,
        "listed": offer.listed,
        "private": offer.private,
        "signed_by": version.signed_by if version.signed else "",
        "size": version.size,
        "robots": list(declared.robots),
        "also_uses": declared.also_uses,
        "permissions": declared.permissions,
        "devices": declared.devices,
        "cameras": declared.cameras,
        "api_keys": declared.api_keys,
        "weights_download": declared.weights_download,
        "target": target,
        "driver": driver,
        "left_out": left_out_for(declared),
        "needs_engine": needs_engine(version.monorobot),
        "installed": installed_info(entry),
        "confirm": {"required": bool(reasons), "reasons": reasons},
        "digest": declared.digest,
    }


def _not_found(key: str, detail: str) -> ApiError:
    return ApiError(404, "not_found", "This app is not in the store.", detail or f"{key} is not in the catalog")


def _github(server: EngineServer) -> Any:
    return server.deps.github_factory(server.session.token())


def _peeked(server: EngineServer, entry: AppEntry, version: VersionEntry) -> Declared:
    try:
        manifest = peek.listed_manifest(_github(server), entry.handle, entry.name, version)
        if manifest.name != entry.name or manifest.version != version.version:
            raise peek.PeekError(f"the package is {manifest.name} {manifest.version}, not the one listed")
    except peek.PeekError as exc:
        log.info("the install sheet for %s %s says nothing was declared: %s", entry.key, version.version, exc)
        return undeclared(entry.robots)
    return declared_from_manifest(manifest)


def _release_manifest(server: EngineServer, offer: Offer) -> Manifest | None:
    assert offer.release is not None
    try:
        manifest = peek.release_manifest(_github(server), offer.release)
        if manifest.name != offer.entry.name or manifest.version != offer.version.version:
            raise peek.PeekError(f"the package is {manifest.name} {manifest.version}, not the one released")
    except peek.PeekError as exc:
        log.info("the install sheet for %s %s says nothing was declared: %s", offer.key, offer.version.version, exc)
        return None
    return manifest


def _from_releases(server: EngineServer, handle: str, app: str, version: str | None) -> Offer:
    key = f"{handle}/{app}"
    gh = _github(server)
    try:
        found = resolve_release(AppRef(handle, app, version), gh)
    except (NotFoundError, NotInstallableRelease, ResponseTooLarge) as exc:
        raise _not_found(key, str(exc)) from exc
    listed = VersionEntry(
        version=found.version, mrbot_url=found.mrbot_url, sha256=found.sha256 or "", size=found.size or 0,
        sig_url=found.sig_url, published_at=found.published_at, signed_by=found.signer if found.sig_url else "",
    )
    entry = AppEntry(
        handle=found.handle, name=app, repo=gh.repo_url(found.handle, app), latest=found.version,
        versions={found.version: listed},
    )
    return Offer(entry, listed, release=found)


def find(server: EngineServer, handle: str, app: str, version: str | None = None) -> Offer:
    """The catalog's listing of ``<handle>/<app>`` at ``version`` (None: the latest), else its repo's release."""
    key = f"{handle}/{app}"
    if not HANDLE_RE.fullmatch(handle) or not _APP_NAME_RE.fullmatch(app):
        raise _not_found(key, f"{key!r} is not a store app id")
    if version is not None and not VERSION_RE.fullmatch(version):
        raise _not_found(key, f"{version!r} is not a version")
    loaded = server.catalog.load(refresh=False)
    entry = loaded.catalog.get(key)
    if entry is None:
        return _from_releases(server, handle, app, version)
    try:
        return Offer(entry, entry.resolve(version))
    except NotFoundError as exc:
        raise _not_found(key, str(exc)) from exc


def _sheet(
    server: EngineServer, offer: Offer, *, robot_id: str | None,
) -> tuple[dict[str, Any], Offer, Declared]:
    if offer.listed:
        declared = declared_from_listing(offer.entry, offer.version) or _peeked(server, offer.entry, offer.version)
    else:
        manifest = _release_manifest(server, offer)
        if manifest is None:
            declared = undeclared([])
        else:
            offer, declared = offer.with_manifest(manifest), declared_from_manifest(manifest)
    return build_sheet(server, offer, declared, robot_id=robot_id), offer, declared


def preview(
    server: EngineServer, handle: str, app: str, *, version: str | None = None, robot_id: str | None = None,
) -> dict[str, Any]:
    return _sheet(server, find(server, handle, app, version), robot_id=robot_id)[0]


INSTALL_STEPS = ("resolve", "download", "verify", "weights", "install", "python")
ENV_MESSAGE = "Setting up its Python environment"
_REF_RE = re.compile(rf"^(?P<handle>{HANDLE_PATTERN})/(?P<app>{APP_NAME_PATTERN})$")
_ENV_PARTS = {
    "venv": "Making its Python environment",
    "install": "Installing its packages from the download cache",
    "download": "Downloading the packages it needs",
    "verify": "Checking its Python environment",
}


def _steps(*, weights: bool) -> list[str]:
    return [s for s in INSTALL_STEPS if weights or s != "weights"]


@dataclass(frozen=True)
class _Plan:
    kind: str
    handle: str
    name: str
    version: str
    robot_id: str
    replace_other: bool
    accepted: str | None

    @property
    def key(self) -> str:
        return f"{self.handle}/{self.name}"


def parse_ref(ref: str) -> tuple[str, str]:
    found = _REF_RE.fullmatch(ref)
    if found is None:
        raise ApiError(400, "bad_request", "Bad request.", "$.ref: expected <handle>/<app>")
    return found.group("handle"), found.group("app")


def _check_target(plan: _Plan) -> bool:
    """True when this updates the installed app."""
    incoming = InstallOrigin("store", owner=plan.handle)
    found = installed_app(plan.name)
    update = found is not None and found.origin.same_app(incoming)
    check_install_target(plan.name, incoming, replace=update, replace_other=plan.replace_other)
    return update


def start_install(
    server: EngineServer,
    *,
    ref: str,
    version: str | None,
    robot_id: str | None,
    replace: bool,
    accepted: str | None,
) -> Job:
    handle, app = parse_ref(ref)
    if version is not None and not VERSION_RE.fullmatch(version):
        raise ApiError(400, "bad_request", "Bad request.", "$.version: expected a version like 0.1.0")
    offer = find(server, handle, app, version)
    refuse_private_offer(server, offer)
    plan = _Plan(
        kind="install", handle=offer.entry.handle, name=offer.entry.name, version=offer.version.version,
        robot_id=robot_id if robot_id and _ID_RE.fullmatch(robot_id) else "", replace_other=replace,
        accepted=accepted,
    )
    refuse_running(server, plan.name)
    _check_target(plan)
    return _start(server, plan, target=offer.key, weights=_listing_weights(offer))


def start_update(server: EngineServer, name: str, *, accepted: str | None) -> Job:
    found = installed_app(name)
    if found is None:
        raise not_installed(name)
    refuse_running(server, name)
    origin = found.origin
    if origin.source != "store" or not origin.owner or found.manifest is None:
        raise ApiError(409, "not_from_store", "This app was not installed from the store.",
                       f"{name} is installed {origin.describe(name)}")
    offer = find(server, origin.owner, name)
    latest = offer.version
    if version_sort_key(latest.version) <= version_sort_key(found.version):
        raise ApiError(409, "up_to_date", "This app is up to date.",
                       f"{name} {found.version} is the newest version the store has")
    refuse_private_offer(server, offer)
    plan = _Plan(
        kind="update", handle=offer.entry.handle, name=name, version=latest.version, robot_id=origin.robot_id,
        replace_other=False, accepted=accepted,
    )
    return _start(server, plan, target=name, weights=_listing_weights(offer))


def refuse_private_offer(server: EngineServer, offer: Offer) -> None:
    """``403 app_private`` for a listed private app while the engine holds no GitHub token: no request reaches its
    release."""
    if offer.listed:
        refuse_private(offer.entry, token=server.session.token())


def refuse_running(server: EngineServer, name: str) -> None:
    """The run lock is held (serve's run, or a terminal's), or a run of serve's hasn't taken it yet."""
    active_runs = getattr(getattr(server, "runs", None), "active_runs", None)
    if is_running(name) or (active_runs is not None and any(run.app == name for run in active_runs())):
        raise AppRunningError(f"{name} is running", name=name)


def not_installed(name: str) -> ApiError:
    return ApiError(404, "not_installed", "This app is not installed.", f"{name[:64]!r} is not installed")


def _listing_weights(offer: Offer) -> bool:
    declared = declared_from_listing(offer.entry, offer.version) if offer.listed else None
    return declared is None or bool((declared.weights_download or {}).get("files"))


def _start(server: EngineServer, plan: _Plan, *, target: str, weights: bool) -> Job:
    return server.jobs.start(
        plan.kind, target, lambda ctx: _install(server, ctx, plan),
        steps=_steps(weights=weights), exclusive_key=f"app:{plan.name}",
    )


def _install(server: EngineServer, ctx: JobContext, plan: _Plan) -> dict[str, Any]:
    ctx.step("resolve", f"Resolving {plan.key} {plan.version}")
    offer = find(server, plan.handle, plan.name, plan.version)
    refuse_private_offer(server, offer)   # signed out since the route checked
    existed = installed_app(plan.name) is not None
    update = _check_target(plan)
    sheet, offer, shown = _sheet(server, offer, robot_id=plan.robot_id or None)
    listed = offer.version
    if sheet["needs_engine"]:
        raise CompatError(f"{offer.key} {listed.version} needs monorobot {listed.monorobot}; this is {__version__}")
    ctx.set_steps(_steps(weights=sheet["source"] == "none" or bool((sheet["weights_download"] or {}).get("files"))))
    listed_digest: str | None = sheet["digest"]
    agreed = plan.accepted if plan.accepted is not None else listed_digest
    if sheet["confirm"]["required"] and listed_digest is not None and plan.accepted != listed_digest:
        # Before any download: the sheet, unless the window already showed this very listing.
        ctx.confirm({"kind": "install_sheet", "reasons": list(sheet["confirm"]["reasons"]), "sheet": sheet})
        agreed = listed_digest

    pulled = pull(
        f"{offer.key}@{listed.version}",
        gh=_github(server),
        require_signed=True, install=False, progress=ctx.progress, log=ctx.log,
        on_step=lambda name: ctx.step(name, _step_message(name, plan, listed)), workers=4,
    )
    manifest = pulled.manifest
    _check_python(manifest)
    ctx.set_steps(_steps(weights=bool(manifest.remote_weights)))
    verified = declared_from_manifest(manifest)
    if agreed is None or verified.digest != agreed:
        # The signed package declares something the window did not show, or nothing was declared before.
        reason = "not_declared" if listed_digest is None else "permissions_changed"
        changed = build_sheet(server, offer.with_manifest(manifest), verified, robot_id=plan.robot_id or None)
        ctx.confirm({"kind": "install_sheet", "reasons": [reason], "sheet": changed})
        shown = verified
    ctx.check()

    origin = dataclasses.replace(pulled.origin, via=VIA_APP, robot_id=plan.robot_id)
    path, manifest = install_mrbot(
        pulled.tarball, replace=update, replace_other=plan.replace_other, origin=origin,
        progress=ctx.progress, log=ctx.log, on_step=lambda name: ctx.step(name, _step_message(name, plan, listed)),
    )
    try:
        ctx.check()
        ctx.step("python", ENV_MESSAGE)
        robots = _target_robots(server, plan.robot_id, manifest) or _shown_robots(shown, manifest, existed=existed)
        build_app_env(server, ctx, plan.name, path, robots=robots)
    except JobCancelled:
        # A cancelled install leaves nothing behind.
        _undo(plan.name, existed=existed, ctx=ctx)
        raise
    except Exception:
        if update:
            _undo(plan.name, existed=True, ctx=ctx)
        raise   # a new app stays installed, its env `failed`: Set up tries again without a download
    _mark_installed_once()
    return {"name": plan.name, "key": f"{origin.owner}/{plan.name}", "version": manifest.version, "path": str(path),
            "left_out": left_out(path)}


def _check_python(manifest: Manifest) -> None:
    """A Python that doesn't answer is left to the ``python`` step, which says so as an env failure."""
    python = env_python()
    if python.version is not None:
        check_python(manifest, python)


def build_app_env(
    server: EngineServer, ctx: JobContext, name: str, app_dir: Path, *, robots: tuple[str, ...] = (),
) -> AppEnv:
    with ctx.env_slot():
        return build_env(
            name, app_dir, log=ctx.log, progress=ctx.progress, cancelled=ctx.cancelled,
            on_cancel=ctx.on_cancel, on_step=lambda part: ctx.message(_ENV_PARTS.get(part, part)),
            clock_ms=server.deps.clock_ms, robots=robots,
        )


def _target_robots(server: EngineServer, robot_id: str, manifest: Manifest) -> tuple[str, ...]:
    """The app robot type the install target runs as: an app whose robots need more than one driver gets that
    robot's driver, not every robot's."""
    target = target_for(server, robot_id) if robot_id else None
    played = app_type_of(str(target.get("type") or ""), manifest.compat.robots) if target else None
    return (played,) if played else ()


def _shown_robots(shown: Declared, manifest: Manifest, *, existed: bool) -> tuple[str, ...]:
    """For a new app whose robots need more than one driver, installed with no target robot it runs as: the robot
    whose driver the sheet showed. A listing sorts its robots, so the sheet may not have known the app's main robot;
    recording this choice keeps the environment on the driver the sheet named. An update keeps its env's robots."""
    if existed or not picks_robots(manifest):
        return ()
    chosen = default_robot_for(shown)
    return (chosen,) if chosen in manifest.compat.robots else ()


def _step_message(name: str, plan: _Plan, listed: VersionEntry) -> str:
    if name == "download":
        return f"Downloading {format_size(listed.size)}"
    if name == "verify":
        return f"Checking it was signed by @{listed.signed_by}" if listed.signed else "Checking the package"
    if name == "weights":
        return "Getting its model"
    if name == "install":
        return f"Installing {plan.name} {plan.version}"
    return ""


def _undo(name: str, *, existed: bool, ctx: JobContext) -> None:
    """A failure here is logged, never raised: the job ends with what stopped it."""
    try:
        if existed:
            rollback_app(name)
            ctx.log(f"went back to the {name} that was installed before")
        else:
            uninstall_app(name)
            remove_envs(name)
            ctx.log(f"removed {name} again")
    except (InstallError, OSError) as exc:
        log.warning("could not take the install of %s back: %s", name, exc)
        ctx.log(f"could not take the install back: {exc}")


def _mark_installed_once() -> None:
    path = installed_once_path()
    if os.path.lexists(path):
        return
    ensure_private_dir(path.parent)
    write_private_atomic(path, "")


__all__ = [
    "CONFIRM_REASONS",
    "ENV_MESSAGE",
    "INSTALLED_ONCE_FILENAME",
    "INSTALL_STEPS",
    "SOURCES",
    "Declared",
    "Offer",
    "build_app_env",
    "build_sheet",
    "confirm_reasons",
    "declared_from_listing",
    "declared_from_manifest",
    "digest_of",
    "driver_for",
    "find",
    "first_install",
    "installed_info",
    "installed_once_path",
    "needs_engine",
    "not_installed",
    "parse_ref",
    "preview",
    "refuse_private_offer",
    "refuse_running",
    "start_install",
    "start_update",
    "target_for",
    "undeclared",
]
