"""Installed apps: what ``GET /v0/apps`` says about each, the updates the store has, and the rollback, uninstall
and env jobs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot.cancel import JobCancelled
from monorobot.packaging import envs
from monorobot.packaging.envs import AppEnv, env_status, remove_envs, switch_to_previous
from monorobot.packaging.install import (
    InstalledApp,
    InstallError,
    InstallOrigin,
    NoBackupError,
    NotInstalledError,
    installed_app,
    installed_apps,
    is_running,
    read_origin,
    rollback_app,
    uninstall_app,
)
from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest, ManifestError
from monorobot.paths import app_data_dir, apps_root
from monorobot.serve.api import BACKUP_SUFFIX, _ms, version_dict
from monorobot.serve.app_cameras import roles_of_folder
from monorobot.serve.errors import api_error_for, require_uv
from monorobot.serve.install import ENV_MESSAGE, build_app_env, needs_engine, not_installed, refuse_running
from monorobot.serve.topics import APPS
from monorobot.store.catalog import VersionEntry, version_sort_key
from monorobot.store.errors import StoreError
from monorobot.store.pull import newest_release, release_version
from monorobot.store.ref import AppRef

if TYPE_CHECKING:
    from monorobot.serve.events import EventBus
    from monorobot.serve.jobs import Job, JobContext
    from monorobot.serve.server import EngineServer

log = logging.getLogger("monorobot.serve")

ROLLBACK_STEPS = ["swap", "python"]
UNINSTALL_STEPS = ["remove"]
ENV_STEPS = ["python"]


def is_app_folder(name: str) -> bool:
    """``apps/`` also holds ``<name>.backup`` and the ``.<name>.*.installing`` folders install leaves."""
    return not name.startswith(".") and not name.endswith(BACKUP_SUFFIX)


def _backup_version(folder: Path) -> str | None:
    backup = folder.with_name(folder.name + BACKUP_SUFFIX)
    try:
        return Manifest.load(backup / MANIFEST_FILENAME).version
    except ManifestError:
        return None


def _described(folder: Path) -> tuple[dict[str, Any], Manifest | None]:
    out: dict[str, Any] = {
        "name": folder.name,
        "path": str(folder),
        "ok": True,
        "problem": "",
        "version": None,
        "description": "",
        "author": "",
        "robots": [],
        "devices": {"required": [], "optional": []},
        "cameras": roles_of_folder(folder),
        "api_keys": [],
        "inputs": [],
        "permissions": {"network": False, "filesystem_write": [], "gpu": "no"},
        "weights": {"files": 0, "bytes": 0, "from_hugging_face": 0},
        "compat": {"python": "", "monorobot": ""},
        "license": "",
        "built_at": "",
        "backup_version": _backup_version(folder),
    }
    manifest: Manifest | None = None
    manifest_path = folder / MANIFEST_FILENAME
    if not manifest_path.is_file():
        out.update(ok=False, problem="It has no manifest.json, so it was not installed from a package.")
    else:
        try:
            manifest = Manifest.load(manifest_path)
        except ManifestError as exc:
            out.update(ok=False, problem=f"Its manifest.json can't be read: {exc}")
        else:
            m = manifest
            out.update(
                version=m.version,
                description=m.description,
                author=m.author.handle,
                robots=list(m.compat.robots),
                devices={"required": list(m.devices.required), "optional": list(m.devices.optional)},
                permissions={
                    "network": m.permissions.network,
                    "filesystem_write": list(m.permissions.filesystem_write),
                    "gpu": m.permissions.gpu,
                },
                weights={
                    "files": len(m.weights),
                    "bytes": sum(w.size for w in m.weights),
                    "from_hugging_face": len(m.remote_weights),
                },
                compat={"python": m.compat.python, "monorobot": m.compat.monorobot},
                license=m.license,
                built_at=m.created,
                api_keys=[slot.to_dict() for slot in m.api_keys],
                inputs=list(m.inputs),
            )
    if out["ok"]:
        missing = [f for f in ("main.py", "robot.yaml") if not (folder / f).is_file()]
        if missing:
            out.update(ok=False, problem=f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing.")
    return out, manifest


def store_key(origin: InstallOrigin, name: str) -> str | None:
    return f"{origin.owner}/{name}" if origin.source == "store" and origin.owner else None


def origin_dict(origin: InstallOrigin) -> dict[str, Any]:
    return {
        "source": origin.source,
        "owner": origin.owner,
        "signed_by": origin.signed_by,
        "via": origin.via,
        "robot_id": origin.robot_id,
        "installed_at": origin.installed_at,
    }


def env_dict(env: AppEnv) -> dict[str, Any]:
    return env.to_dict(error=lambda exc: api_error_for(exc).to_dict()["error"])


def _run_fields(server: EngineServer, name: str) -> dict[str, Any]:
    fields: dict[str, Any] = {"run_ids": [], "ran_on": [], "last_run": None}
    runs = getattr(server, "runs", None)
    for_app = getattr(runs, "app_fields", None)
    if for_app is not None:
        fields.update(for_app(name))
    return fields


def app_payload(server: EngineServer, folder: Path) -> dict[str, Any]:
    out, manifest = _described(folder)
    name = folder.name
    origin = read_origin(folder)
    data_dir = app_data_dir(name)
    runs = _run_fields(server, name)
    out.update(
        key=store_key(origin, name),
        origin=origin_dict(origin),
        also_uses=[peer.to_dict() for peer in manifest.also_uses] if manifest is not None else [],
        remix_of=manifest.remix_of if manifest is not None else "",
        whats_new=manifest.whats_new if manifest is not None else "",
        env=env_dict(env_status(name, apps_root=folder.parent)),
        # The run lock (serve's run, or a terminal's), or a run of serve's that hasn't taken it yet.
        running=is_running(name, apps_root=folder.parent) or bool(runs["run_ids"]),
        **runs,
        data_dir=str(data_dir) if data_dir.is_dir() else None,
    )
    return out


def list_apps(server: EngineServer, root: Path | None = None) -> dict[str, Any]:
    root = root or apps_root()
    try:
        names = sorted(e.name for e in os.scandir(root) if is_app_folder(e.name) and e.is_dir())
    except (FileNotFoundError, NotADirectoryError):
        names = []
    return {"root": str(root), "apps": [app_payload(server, root / n) for n in names]}


RELEASE_CHECK_EVERY_MS = 60 * 60 * 1000


class ReleaseChecks:
    """The newest release of each installed store app the catalog doesn't list, asked of its repo."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[tuple[str, str], tuple[int, VersionEntry | None]] = {}

    def newest(self, server: EngineServer, origin: InstallOrigin, name: str, *, token: str) -> VersionEntry | None:
        owner = origin.owner
        now = server.deps.clock_ms()
        account = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        key = (account, f"{owner.lower()}/{name}")
        with self._lock:
            seen = self._seen.get(key)
        if seen is not None and now - seen[0] < RELEASE_CHECK_EVERY_MS:
            return seen[1]
        gh = server.deps.github_factory(token)
        try:
            release = newest_release(gh.list_releases(owner, name, limit=100), name)
        except StoreError as exc:
            log.info("could not ask %s/%s for its newest release: %s", owner, name, exc)
            return seen[1] if seen is not None else None
        # Signed by its owner, the app is a personal one: an organization can't sign.
        personal = origin.signed_by.lower() == owner.lower() if origin.signed_by else None
        latest = release_version(release, AppRef(owner, name), gh, personal=personal) if release is not None else None
        with self._lock:
            self._seen[key] = (now, latest)
        return latest


def updates(server: EngineServer, *, refresh: bool) -> dict[str, Any]:
    loaded = server.catalog.load(refresh=refresh)
    token = server.session.token()
    checks: ReleaseChecks = server.release_checks
    found: list[dict[str, Any]] = []
    for app in installed_apps():
        key = store_key(app.origin, app.name)
        if key is None or app.manifest is None:
            continue
        entry = loaded.catalog.get(key)
        if entry is not None:
            latest: VersionEntry | None = entry.versions[entry.latest]
        elif token:
            latest = checks.newest(server, app.origin, app.name, token=token)
        else:
            continue
        if latest is None or version_sort_key(latest.version) <= version_sort_key(app.version):
            continue
        found.append({
            "name": app.name,
            "key": key,
            "installed": app.version,
            "latest": version_dict(latest),
            "notes": latest.notes or "",
            "needs_engine": needs_engine(latest.monorobot),
            "running": is_running(app.name),
        })
    return {
        "source": loaded.source,
        "fetched_at": _ms(loaded.fetched_at),
        "checked_at": server.deps.clock_ms(),
        "updates": found,
    }


def _installed(name: str) -> InstalledApp:
    found = installed_app(name)
    if found is None:
        raise not_installed(name)
    return found


def start_rollback(server: EngineServer, name: str) -> Job:
    found = _installed(name)
    if found.backup is None:
        raise NoBackupError(f"{name} has no earlier version to go back to: only an update keeps one", name=name)
    refuse_running(server, name)
    return server.jobs.start(
        "rollback", name, lambda ctx: _rollback(server, ctx, name), steps=ROLLBACK_STEPS,
        exclusive_key=f"app:{name}",
    )


def _rollback(server: EngineServer, ctx: JobContext, name: str) -> dict[str, Any]:
    ctx.step("swap", f"Going back to the version of {name} before the last update")
    current = installed_app(name)
    newer = current.version if current is not None else ""
    restored = rollback_app(name)
    ctx.log(f"{name} is back to {restored.version or 'its earlier version'}; {newer or 'the newer one'} is kept "
            f"as {name}{BACKUP_SUFFIX}")
    try:
        ctx.check()
        ctx.step("python", ENV_MESSAGE)
        if switch_to_previous(name, restored.path):
            ctx.log("switched back to the Python environment it had")
        else:
            ctx.log("its earlier Python environment is gone, so it is set up again")
            build_app_env(server, ctx, name, restored.path)
    except BaseException as exc:
        # Undo the swap, so the job changed nothing and trying again goes back again, not forward.
        _swap_back(server, ctx, name, cancelled=isinstance(exc, JobCancelled))
        raise
    return {"name": name, "key": store_key(restored.origin, name), "version": restored.version or None}


def _swap_back(server: EngineServer, ctx: JobContext, name: str, *, cancelled: bool) -> None:
    """Publishes the env the app has again: the last env event said how the failed build ended."""
    try:
        rollback_app(name)
    except (InstallError, OSError) as exc:
        log.warning("could not undo the rollback of %s: %s", name, exc)
        ctx.log(f"could not undo the rollback: {exc}")
        return
    ctx.log(f"{'cancelled' if cancelled else 'failed'}: {name} is the version it was before")
    server.bus.publish(APPS, {"event": "env", "name": name, "env": env_dict(env_status(name))})


def start_uninstall(server: EngineServer, name: str) -> Job:
    _installed(name)
    refuse_running(server, name)
    return server.jobs.start(
        "uninstall", name, lambda ctx: _uninstall(ctx, name), steps=UNINSTALL_STEPS, exclusive_key=f"app:{name}",
    )


def _uninstall(ctx: JobContext, name: str) -> dict[str, Any]:
    ctx.step("remove", f"Removing {name}")
    removed = uninstall_app(name)
    ctx.log(f"removed {name}{' and its earlier version' if removed.backup is not None else ''}")
    try:
        if remove_envs(name):
            ctx.log("removed its Python environments")
    except OSError as exc:
        raise InstallError(f"{name} is uninstalled, but its Python environments could not be fully deleted: {exc}") \
            from exc
    data_kept = app_data_dir(name).is_dir()
    if data_kept:
        ctx.log(f"kept its data folder {app_data_dir(name)}")
    return {
        "name": name, "key": store_key(removed.origin, name), "version": removed.version or None,
        "data_kept": data_kept,
    }


def start_env(server: EngineServer, name: str) -> Job:
    _installed(name)
    require_uv()
    return server.jobs.start(
        "env", name, lambda ctx: _env(server, ctx, name), steps=ENV_STEPS, exclusive_key=f"app:{name}",
    )


def _env(server: EngineServer, ctx: JobContext, name: str) -> dict[str, Any]:
    ctx.step("python", ENV_MESSAGE)
    app = installed_app(name)
    if app is None:
        raise NotInstalledError(f"{name} is not installed", name=name)
    env = build_app_env(server, ctx, name, app.path)
    return {"name": name, "key": store_key(app.origin, name), "env_key": env.key, "left_out": envs.left_out(app.path)}


class EnvEvents:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    def start(self) -> None:
        envs.add_listener(self._publish)

    def stop(self) -> None:
        envs.remove_listener(self._publish)

    def _publish(self, name: str, env: AppEnv) -> None:
        self._bus.publish(APPS, {"event": "env", "name": name, "env": env_dict(env)})


__all__ = [
    "ENV_STEPS",
    "RELEASE_CHECK_EVERY_MS",
    "ROLLBACK_STEPS",
    "UNINSTALL_STEPS",
    "EnvEvents",
    "ReleaseChecks",
    "app_payload",
    "env_dict",
    "is_app_folder",
    "list_apps",
    "origin_dict",
    "start_env",
    "start_rollback",
    "start_uninstall",
    "store_key",
    "updates",
]
