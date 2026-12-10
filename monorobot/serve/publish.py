"""Publishing an app from a folder on this computer: the check, the description, the publish itself,
making an app public and taking it out of the store.

A check that fails never fails the publish check job: it ends ``done`` with ``ready: false``.
"""

from __future__ import annotations

import logging
import re
import tarfile
import tempfile
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot.cancel import JobCancelled
from monorobot.packaging.build import BuildError, _known_robot_types, _read_robot_yaml, _RobotYaml, build_mrbot
from monorobot.packaging.envs import EnvBuildFailed, _app_dependencies
from monorobot.packaging.install import InstallError, read_manifest
from monorobot.packaging.manifest import (
    APP_NAME_PATTERN,
    ROBOT_TYPE_RE,
    Manifest,
    ManifestError,
    check_remix_of,
)
from monorobot.packaging.pyproject_edit import PyprojectEditError, set_tool_value
from monorobot.packaging.signing import SigningError, sign_file
from monorobot.packaging.store_media import read_store_images
from monorobot.paths import tilde
from monorobot.redact import redact
from monorobot.serve.api import ApiError
from monorobot.serve.errors import _causes, api_error_for
from monorobot.store.catalog import HANDLE_RE, VERSION_RE, pick_latest
from monorobot.store.errors import AuthError, PushError, StoreError, TokenRejected, VerifyError
from monorobot.store.keys import read_local_key
from monorobot.store.members import current_login, repo_permissions
from monorobot.store.orgs import ACTIVE, ORG_SUSPENDED, org_standing
from monorobot.store.publish import publish as list_publicly
from monorobot.store.push import _configured_publisher, _validate_version, push
from monorobot.store.remove import listed_catalog
from monorobot.store.remove import remove as remove_listing
from monorobot.store.storeapi import store_url
from monorobot.units import format_size
from monorobot.words import this_computer

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from packaging.requirements import Requirement

    from monorobot.serve.api import CatalogService
    from monorobot.serve.deps import ServeDeps
    from monorobot.serve.jobs import Job, JobContext, JobManager
    from monorobot.serve.session import Session
    from monorobot.store.auth import Credentials
    from monorobot.store.github import GitHubClient

log = logging.getLogger("monorobot.serve")

CHECK_KIND = "publish_check"
CHECK_STEPS = ("build", "manifest", "key", "robots", "online")
PUBLISH_KIND = "publish"
PUBLISH_STEPS = ("pack", "release", "upload")
MAKE_PUBLIC_KIND = "make_public"
MAKE_PUBLIC_STEPS = ("repo", "catalog")
REMOVE_KIND = "store_remove"
REMOVE_STEPS = ("catalog", "release")
# A publish can be cancelled until its upload starts. Once the release is live it goes on to the end.
_CANCEL_BEFORE = frozenset({"release", "upload"})
_LOCAL_CHECKS = ("files", "name_version", "dependencies", "remix")
CHECK_ORDER = (
    "files", "name_version", "robots", "also_uses", "declared", "dependencies", "remix", "store", "built",
    "signed", "description", "org", "online",
)
REQUIRED_FILES = ("pyproject.toml", "robot.yaml", "main.py")
MAX_DESCRIPTION = 300
MAX_CHECK_TEXT = 500

FIX_KEY = "Set up publishing."
FIX_SIGN_IN = "Sign in with GitHub."
_REPO_FIXES: dict[str, str] = {
    "repo_is_public": "It is public on GitHub now. Publish it as public.",
    "repo_is_private": "It is private on GitHub. Make it public from your account first, or publish it privately.",
    "repo_empty": "Its repository on GitHub has no commits. Add a README to it there, or delete it, then publish.",
    "repo_not_ready": "GitHub is still setting up its repository. Try again in a moment.",
}
_ONLINE_FIXES: dict[str, str | None] = {
    "already_published": "Raise the version in pyproject.toml to publish your changes.",
    "weights_private": "Make the model public on Hugging Face, or publish this app privately.",
    "store_is_public": "Publish it without listing it in the store.",
    "forbidden": "Publish under your own account, or an organization you can publish to.",
    "key_missing": FIX_KEY,
    "auth_required": FIX_SIGN_IN,
    "rate_limited": "Try again in a few minutes.",
}
_NO_GITHUB = frozenset({"offline", "auth_required", "rate_limited"})

_NAME_RE = re.compile(APP_NAME_PATTERN)


def publish_key(folder: Path) -> str:
    return f"publish:{folder}"


def plain(text: Any) -> str:
    out = redact(str(text)).replace(" — ", ", ").replace("—", "-")
    out = " ".join(out.split())
    if len(out) > MAX_CHECK_TEXT:
        out = out[: MAX_CHECK_TEXT - 3].rstrip() + "..."
    return out


def check_line(check_id: str, state: str, message: str, *, code: str | None = None, fix: str | None = None) -> dict:
    return {"id": check_id, "state": state, "code": code, "message": plain(message), "fix": plain(fix) if fix else None}


def _pinned(req: Requirement) -> bool:
    specs = list(req.specifier)
    return len(specs) == 1 and specs[0].operator in ("==", "===") and "*" not in specs[0].version


def _key_state(creds: Credentials | None) -> tuple[str, Path | None]:
    if creds is None or creds.signing_key is None:
        return "missing", None
    key = creds.signing_key
    if read_local_key(key) is None:
        return "missing", key
    if creds.signing_key_registered:
        return "ready", key
    if creds.signing_key_needs_upload:
        return "needs_upload", key
    return "unregistered", key


_KEY_NOT_READY = {
    "unregistered": "The signing key is not on your GitHub account yet",
    "needs_upload": "The signing key could not be added to your GitHub account",
}


def key_not_ready(state: str) -> str:
    if state == "missing":
        return f"No signing key is set up on {this_computer()} yet"
    return _KEY_NOT_READY.get(state, state)


@dataclass
class _Project:
    folder: Path
    missing: list[str]
    doc: dict[str, Any] | None
    doc_error: str | None
    robot: _RobotYaml | None

    @classmethod
    def read(cls, folder: Path) -> _Project:
        missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
        doc: dict[str, Any] | None = None
        doc_error: str | None = None
        if "pyproject.toml" not in missing:
            try:
                doc = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                doc_error = f"pyproject.toml can't be read: {exc}"
        robot: _RobotYaml | None = None
        if "robot.yaml" not in missing:
            try:
                robot = _read_robot_yaml(folder)
            except Exception:  # noqa: BLE001 - any robot.yaml it can't read: the build says why, under `built`
                robot = None
        return cls(folder, missing, doc, doc_error, robot)

    @property
    def project(self) -> dict[str, Any]:
        value = (self.doc or {}).get("project")
        return value if isinstance(value, dict) else {}

    @property
    def tool(self) -> dict[str, Any]:
        tool = (self.doc or {}).get("tool")
        value = tool.get("monorobot") if isinstance(tool, dict) else None
        return value if isinstance(value, dict) else {}

    def text(self, table: dict[str, Any], key: str) -> str:
        value = table.get(key)
        return value.strip() if isinstance(value, str) else ""

    @property
    def publisher(self) -> str:
        value = self.text(self.tool, "publisher")
        return value if HANDLE_RE.fullmatch(value) else ""


class _CheckRun:
    def __init__(self, ctx: JobContext | None, folder: Path, *, signing: dict[str, str]) -> None:
        self._ctx = ctx
        self.checks: dict[str, dict[str, Any]] = {}
        self.fields: dict[str, Any] = {
            "folder": str(folder), "name": "", "version": "", "owner": "", "description": "",
            "robots": [], "also_uses": [], "devices": {"required": [], "optional": []},
            "permissions": {"network": False, "filesystem_write": [], "gpu": "no"}, "remix_of": "",
            # Always false: the store is public. Kept for the 0.5.0 desktop app, which reads it.
            "list_private": False, "package": None, "store": {"icon": None, "screenshots": []},
            "signing": signing, "existing": None,
        }

    def add(self, check: dict[str, Any]) -> None:
        self.checks[check["id"]] = check
        self.publish()

    def publish(self) -> None:
        if self._ctx is not None:
            self._ctx.partial_result(self.result(final=False))

    def state(self, check_id: str) -> str | None:
        check = self.checks.get(check_id)
        return check["state"] if check is not None else None

    def result(self, *, final: bool) -> dict[str, Any]:
        checks = [self.checks[c] for c in CHECK_ORDER if c in self.checks]
        ready = (
            final and not any(c["state"] == "fail" for c in checks)
            and self.state("online") in ("ok", "warn")
        )
        return {**self.fields, "checks": checks, "ready": ready}


class PublishService:
    def __init__(
        self, *, jobs: JobManager, session: Session, catalog: CatalogService, deps: ServeDeps,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self._jobs = jobs
        self._session = session
        self._catalog = catalog
        self._deps = deps
        self._on_change = on_change

    def save_description(self, folder: Path, description: str) -> dict[str, Any]:
        path = folder / "pyproject.toml"
        if not path.is_file():
            raise ApiError(400, "bad_folder", "Pick a folder in your home folder.", f"{folder} has no pyproject.toml")
        try:
            set_tool_value(path, "description", description)
        except PyprojectEditError as exc:
            raise ApiError(400, "bad_request", "pyproject.toml can't be changed.", str(exc)) from exc
        log.info("publish: saved the description of %s", folder)
        return {"saved": True, "path": str(path)}

    def start_check(self, folder: Path, *, visibility: str | None, online: bool, owner: str | None = None) -> Job:
        return self._jobs.start(
            CHECK_KIND, str(folder),
            lambda ctx: self._check(ctx, folder, visibility=visibility, online=online, owner=owner),
            steps=list(CHECK_STEPS), exclusive_key=publish_key(folder),
        )

    def _check(
        self, ctx: JobContext, folder: Path, *, visibility: str | None, online: bool, owner: str | None = None,
    ) -> dict[str, Any]:
        creds = self._session.credentials()
        key_state, key_path = _key_state(creds)
        run = _CheckRun(ctx, folder, signing={"state": key_state, "login": creds.login if creds is not None else ""})
        project = _Project.read(folder)
        with tempfile.TemporaryDirectory(prefix="monorobot-publish-check-") as tmp:
            ctx.check()
            ctx.step("build", "Packing the app")
            self._files(run, project)
            self._name_version(run, project)
            run.fields["owner"] = owner or project.publisher or (creds.login if creds is not None else "")
            tarball, manifest = self._built(ctx, run, project, Path(tmp) / "package", author=run.fields["owner"])

            ctx.check()
            ctx.step("manifest", "Checking what the app declares")
            self._fill(run, project, manifest)
            self._declared(run, manifest)
            self._dependencies(run, project)
            self._remix(run, project, manifest)
            self._store(run, project)
            self._description(run, project)

            ctx.check()
            ctx.step("key", "Checking the signing key")
            signed = self._signed(run, creds, key_state, key_path, tarball)

            ctx.check()
            ctx.step("robots", "Checking the robots it runs on")
            self._robots(run)

            ctx.check()
            ctx.step("online", "Checking with the store" if online else "Offline")
            self._online(
                ctx, run, project, tarball, manifest, Path(tmp),
                visibility=visibility, online=online, key_path=key_path if signed else None, owner=owner,
            )
            ctx.check()
        result = run.result(final=True)
        ctx.log(f"ready: {'yes' if result['ready'] else 'no'}")
        return result

    def _files(self, run: _CheckRun, project: _Project) -> None:
        if not project.missing:
            run.add(check_line("files", "ok", "Found pyproject.toml, robot.yaml and main.py"))
            return
        run.add(check_line(
            "files", "fail", f"Missing {', '.join(project.missing)}", code="missing_files",
            fix="pyproject.toml, robot.yaml and main.py must be in the folder.",
        ))

    def _name_version(self, run: _CheckRun, project: _Project) -> None:
        if project.doc is None:
            why = project.doc_error or "There is no pyproject.toml"
            run.add(check_line("name_version", "skipped", why))
            return
        name = project.text(project.project, "name")
        version = project.text(project.project, "version")
        run.fields["name"], run.fields["version"] = name, version
        if not _NAME_RE.fullmatch(name):
            run.add(check_line(
                "name_version", "fail", f"{name!r} can't be an app name" if name else "pyproject.toml has no name",
                code="bad_name",
                fix="Set [project] name in pyproject.toml: start with a lowercase letter and use only lowercase "
                    "letters, numbers, dashes and underscores.",
            ))
            return
        try:
            if not version or not VERSION_RE.fullmatch(version):
                raise StoreError(f"version {version!r} can't be used")
            _validate_version(version)
        except StoreError:
            run.add(check_line(
                "name_version", "fail",
                f"{version!r} can't be a version" if version else "pyproject.toml has no version",
                code="bad_version", fix="Set [project] version in pyproject.toml to a version like 0.1.0.",
            ))
            return
        run.add(check_line("name_version", "ok", f"{name} {version}"))

    def _built(
        self, ctx: JobContext, run: _CheckRun, project: _Project, out_dir: Path, *, author: str,
    ) -> tuple[Path | None, Manifest | None]:
        if "pyproject.toml" in project.missing or "robot.yaml" in project.missing:
            run.add(check_line("built", "skipped", "Nothing to pack until pyproject.toml and robot.yaml are there"))
            return None, None
        shown = run.fields["name"] or project.folder.name
        try:
            tarball = build_mrbot(project.folder, out_dir=out_dir, author_handle=author, log=ctx.log)
            manifest = read_manifest(tarball)
            with tarfile.open(tarball, "r:gz") as tar:
                files = sum(1 for member in tar.getmembers() if member.isfile())
        except (BuildError, InstallError, OSError, tarfile.TarError) as exc:
            run.add(check_line("built", "fail", f"Packing {shown} failed", code="build_failed", fix=str(exc)))
            return None, None
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a folder build didn't foresee fails `built`, never the job
            log.exception("publish check: packing %s stopped on an error build didn't foresee", project.folder)
            run.add(check_line("built", "fail", f"Packing {shown} failed", code="build_failed",
                               fix=f"The engine could not pack it: {type(exc).__name__}: {exc}"))
            return None, None
        size = tarball.stat().st_size
        run.fields["package"] = {"file": tarball.name, "size": size, "files": files}
        run.add(check_line("built", "ok", f"Packed {tarball.name} ({format_size(size)}, {files} files)"))
        return tarball, manifest

    def _fill(self, run: _CheckRun, project: _Project, manifest: Manifest | None) -> None:
        fields = run.fields
        if manifest is not None:
            fields["description"] = manifest.description.strip()
            fields["robots"] = list(manifest.compat.robots)
            fields["also_uses"] = [peer.to_dict() for peer in manifest.also_uses]
            fields["devices"] = asdict(manifest.devices)
            fields["permissions"] = asdict(manifest.permissions)
            fields["remix_of"] = manifest.remix_of
            return
        fields["description"] = project.text(project.tool, "description") or project.text(project.project,
                                                                                          "description")
        if project.robot is not None:
            robots = [project.robot.robot]
            extra = project.tool.get("robots")
            for slug in extra if isinstance(extra, list) else []:
                if isinstance(slug, str) and ROBOT_TYPE_RE.fullmatch(slug) and slug not in robots:
                    robots.append(slug)
            fields["robots"] = robots
            fields["also_uses"] = [peer.to_dict() for peer in project.robot.also_uses]
            fields["devices"] = asdict(project.robot.devices)

    def _declared(self, run: _CheckRun, manifest: Manifest | None) -> None:
        if manifest is None:
            run.add(check_line("declared", "skipped", "What it declares shows once it packs"))
            return
        asks: list[str] = []
        perms = manifest.permissions
        if perms.network:
            asks.append("the network")
        if perms.filesystem_write:
            asks.append("writing to " + ", ".join(perms.filesystem_write))
        if perms.gpu != "no":
            asks.append(f"a GPU ({perms.gpu})")
        devices = manifest.devices
        asks.extend(devices.required)
        asks.extend(f"{kind} (optional)" for kind in devices.optional)
        run.add(check_line("declared", "ok", "Asks for " + ", ".join(asks) if asks else "Asks for nothing more"))

    def _dependencies(self, run: _CheckRun, project: _Project) -> None:
        if project.doc is None:
            run.add(check_line("dependencies", "skipped", project.doc_error or "There is no pyproject.toml"))
            return
        try:
            _extras, lines = _app_dependencies(project.folder)
        except EnvBuildFailed as exc:
            if exc.reason == "bad_requirement":
                run.add(check_line(
                    "dependencies", "fail", str(exc), code="bad_dependency",
                    fix="Use a package from the Python package index.",
                ))
            else:
                run.add(check_line("dependencies", "skipped", str(exc)))
            return
        from packaging.requirements import Requirement

        unpinned = [req.name for req in (Requirement(line) for line in lines) if not _pinned(req)]
        if unpinned:
            run.add(check_line(
                "dependencies", "warn", f"Not pinned to one version: {', '.join(unpinned)}",
                code="unpinned_dependency", fix="Pin them with == in pyproject.toml.",
            ))
        elif lines:
            run.add(check_line("dependencies", "ok", f"{len(lines)} more package(s), each pinned to one version"))
        else:
            run.add(check_line("dependencies", "ok", "Needs no packages beyond the engine"))

    def _remix(self, run: _CheckRun, project: _Project, manifest: Manifest | None) -> None:
        raw = project.tool.get("remix_of")
        if manifest is not None and manifest.remix_of:
            run.add(check_line("remix", "ok", f"A remix of {manifest.remix_of}"))
            return
        if raw is None or raw == "":
            return
        try:
            value = check_remix_of(raw, "[tool.monorobot] remix_of")
        except ManifestError as exc:
            run.add(check_line(
                "remix", "fail", str(exc), code="build_failed",
                fix='Write remix_of as "<owner>/<app>@<version>", the way a remix sets it.',
            ))
            return
        run.fields["remix_of"] = value
        run.add(check_line("remix", "ok", f"A remix of {value}"))

    def _store(self, run: _CheckRun, project: _Project) -> None:
        images = read_store_images(project.folder, project.tool)
        if not images.declared:
            return
        run.fields["store"] = {
            "icon": images.icon.path if images.icon is not None else None,
            "screenshots": [shot.path for shot in images.screenshots],
        }
        if images.left_out:
            run.add(check_line(
                "store", "warn", "Left out of the store page: " + "; ".join(images.left_out), code="bad_store_image",
                fix="Use a PNG of 2 MB or less, and at most 5 screenshots.",
            ))
            return
        shots = len(images.screenshots)
        parts = (["an icon"] if images.icon is not None else []) + ([f"{shots} screenshot(s)"] if shots else [])
        run.add(check_line("store", "ok", "Store page: " + " and ".join(parts) if parts else "No store images"))

    def _description(self, run: _CheckRun, project: _Project) -> None:
        text = run.fields["description"]
        if project.doc is None and run.fields["package"] is None:
            run.add(check_line("description", "skipped", project.doc_error or "There is no pyproject.toml"))
            return
        if not text:
            run.add(check_line("description", "warn", "No description yet", code="no_description",
                               fix="Add a description."))
            return
        run.add(check_line("description", "ok", f"{len(text)} characters"))

    def _signed(
        self, run: _CheckRun, creds: Credentials | None, state: str, key: Path | None, tarball: Path | None,
    ) -> bool:
        if creds is None:
            run.add(check_line("signed", "skipped", "Sign in to sign the app", code="auth_required", fix=FIX_SIGN_IN))
            return False
        if state != "ready" or key is None:
            run.add(check_line("signed", "fail", key_not_ready(state), code="key_missing", fix=FIX_KEY))
            return False
        if tarball is None:
            run.add(check_line("signed", "skipped", "Nothing to sign until it packs"))
            return False
        try:
            sign_file(tarball, key)
        except SigningError as exc:
            run.add(check_line("signed", "fail", str(exc), code="key_missing", fix=FIX_KEY))
            return False
        run.add(check_line("signed", "ok", f"Signed with {tilde(key)}"))
        return True

    def _robots(self, run: _CheckRun) -> None:
        robots: list[str] = run.fields["robots"]
        known = _known_robot_types()
        if not robots:
            run.add(check_line("robots", "skipped", "robot.yaml can't be read"))
        else:
            unknown = [slug for slug in robots if slug not in known]
            if unknown:
                run.add(check_line(
                    "robots", "warn", f"Not a robot type this engine knows: {', '.join(unknown)}", code="unknown_robot",
                ))
            else:
                run.add(check_line("robots", "ok", f"Runs on {', '.join(robots)}"))
        for peer in run.fields["also_uses"][:1]:
            if peer["type"] in known:
                run.add(check_line("also_uses", "ok", f"Also uses {peer['name']} ({peer['type']})"))
            else:
                run.add(check_line(
                    "also_uses", "warn", f"Not a robot type this engine knows: {peer['type']}", code="unknown_robot",
                ))

    def _online(
        self, ctx: JobContext, run: _CheckRun, project: _Project, tarball: Path | None, manifest: Manifest | None,
        tmp: Path, *, visibility: str | None, online: bool, key_path: Path | None, owner: str | None = None,
    ) -> None:
        if not online:
            run.add(check_line("online", "skipped", "Offline, so the store checks did not run", code="offline"))
            return
        if tarball is None or manifest is None:
            run.add(check_line("online", "skipped", "The store checks run once the app packs"))
            return
        token = self._session.token()
        if not token:
            run.add(check_line("online", "fail", "Not signed in", code="auth_required", fix=FIX_SIGN_IN))
            return
        gh = self._deps.github_factory(token)
        wanted = owner
        owner = ""
        try:
            login = current_login(gh)
            run.fields["signing"] = {**run.fields["signing"], "login": login}
            owner = wanted or _configured_publisher(project.folder) or login
            run.fields["owner"] = owner
            if manifest.author.handle.lower() != owner.lower():
                tarball = build_mrbot(project.folder, out_dir=tmp / "online", author_handle=owner, log=ctx.log)
            if owner.lower() != login.lower() and visibility != "private":
                self._org(run, token, owner)
            result = push(
                tarball, gh=gh, owner=owner, sign=None if key_path is not None else False, key_path=key_path,
                dry_run=True, visibility=visibility, log=ctx.log,
                sleep=lambda seconds: self._sleep(ctx, seconds), check_org=False, project=project.folder,
            )
        except (StoreError, BuildError, OSError) as exc:
            run.add(self._online_failure(exc))
        else:
            run.fields["owner"] = result.handle
            owner = result.handle
            if not result.uploaded and result.relist:
                run.add(check_line(
                    "online", "ok", f"Version {manifest.version} is released but not listed yet: publishing lists it",
                ))
            elif not result.uploaded:
                run.add(check_line(
                    "online", "fail", f"Version {manifest.version} is already published", code="already_published",
                    fix=_ONLINE_FIXES["already_published"],
                ))
            elif result.warnings:
                run.add(check_line(
                    "online", "warn", "; ".join(result.warnings), code="weights_private",
                    fix=_ONLINE_FIXES["weights_private"],
                ))
            else:
                where = "private" if result.private else "public"
                run.add(check_line("online", "ok", f"Ready to publish {result.ref} ({where})"))
        if owner and run.checks["online"]["code"] not in _NO_GITHUB:
            run.fields["existing"] = self._existing(gh, owner, manifest.name)
            run.publish()

    @staticmethod
    def _org(run: _CheckRun, token: str, owner: str) -> None:
        """The ``org`` check: whether the store takes a version of this account for ``owner``.

        Nothing when the store is off or doesn't know ``owner`` as an organization (GitHub's rule holds then).
        """
        base = store_url()
        if base is None:
            return
        standing = org_standing(token, owner, base=base)
        shown = standing.shown
        if standing.unknown:
            run.add(check_line(
                "org", "warn", f"The store couldn't be asked whether you are a member of @{shown}",
                code="store_unavailable", fix="Try again in a moment, or publish now: the store may not list it.",
            ))
            return
        refusal = standing.refusal
        if refusal is not None:
            words = (
                f"@{shown} is suspended in the store" if refusal.code == ORG_SUSPENDED
                else f"You're not a member of @{shown} in the store"
            )
            fix = (
                f"Ask the Robot App Store team about @{shown}." if refusal.code == ORG_SUSPENDED
                else f"Ask to join @{shown} in Robot App Store."
            )
            run.add(check_line("org", "fail", words, code=refusal.code, fix=fix))
            return
        if standing.org is None:
            return
        if standing.state == ACTIVE:
            what = "an admin" if standing.role == "admin" else "a member"
            run.add(check_line("org", "ok", f"You're {what} of @{shown} in the store"))
        else:
            run.add(check_line("org", "ok", f"@{shown} waits for a check by the Robot App Store team"))

    @staticmethod
    def _sleep(ctx: JobContext, seconds: float) -> None:
        if ctx.cancelled.wait(max(0.0, seconds)):
            raise JobCancelled(f"job {ctx.id} was cancelled")

    def _online_failure(self, exc: BaseException) -> dict[str, Any]:
        if isinstance(exc, PushError) and exc.reason in _ONLINE_FIXES:
            code = exc.reason
        elif isinstance(exc, VerifyError):
            code = "key_missing"
        elif isinstance(exc, AuthError):
            if isinstance(exc, TokenRejected):
                self._session.mark_expired()
            code = "auth_required"
        elif isinstance(exc, BuildError):
            code = "build_failed"
        else:
            code = api_error_for(exc).code
        if code == "offline":
            return check_line("online", "skipped", str(exc), code="offline")
        log.info("publish check: the dry run stopped (%s): %s", code, redact(str(exc)))
        if isinstance(exc, PushError) and exc.reason in _REPO_FIXES:
            fix = _REPO_FIXES[exc.reason]
        elif code in _ONLINE_FIXES:
            fix = _ONLINE_FIXES[code]
        else:
            fix = str(exc)
        return check_line("online", "fail", str(exc), code=code, fix=fix)

    def _existing(self, gh: GitHubClient, owner: str, name: str) -> dict[str, Any] | None:
        try:
            repo = gh.get_repo(owner, name)
            releases = gh.list_releases(owner, name, limit=100) if repo is not None else []
        except StoreError as exc:
            log.info("publish check: could not read %s/%s on GitHub: %s", owner, name, exc)
            return None
        versions: dict[str, Any] = {}
        for release in releases:
            if not isinstance(release, dict) or release.get("draft"):
                continue
            tag = str(release.get("tag_name") or "")
            if tag.startswith("v") and VERSION_RE.fullmatch(tag[1:]):
                versions[tag[1:]] = release
        entry = None
        try:
            entry = self._catalog.load(refresh=False).catalog.get(f"{owner}/{name}")
        except (ApiError, StoreError, OSError, ValueError) as exc:
            log.info("publish check: the catalog can't be read: %s", getattr(exc, "code", exc))
        latest = entry.latest if entry is not None and entry.latest else pick_latest(versions)
        return {
            "published": latest is not None,
            "private": bool(repo.get("private")) if repo is not None else False,
            "listed": entry is not None,
            "latest_version": latest,
        }

    def start_publish(self, folder: Path, *, visibility: str | None, owner: str | None) -> Job:
        self._require_token()
        last = "share" if visibility == "private" else "list"
        return self._jobs.start(
            PUBLISH_KIND, str(folder),
            lambda ctx: self._publish(ctx, folder, visibility=visibility, owner=owner),
            steps=[*PUBLISH_STEPS, last], exclusive_key=publish_key(folder), on_end=self._ended,
        )

    def _publish(
        self, ctx: JobContext, folder: Path, *, visibility: str | None, owner: str | None,
    ) -> dict[str, Any]:
        ctx.step("pack", f"Packing {folder.name}")
        creds = self._session.credentials()
        token = self._session.token()
        if creds is None or not token:
            raise ApiError(401, "auth_required", "Sign in with GitHub to do this.", "not signed in")
        project = _Project.read(folder)
        refusal = self._local_refusal(project)
        if refusal is not None:
            raise refusal
        state, key_path = _key_state(creds)
        if state != "ready" or key_path is None:
            raise ApiError(409, "key_missing", FIX_KEY, key_not_ready(state))
        name, version = project.text(project.project, "name"), project.text(project.project, "version")
        words = {
            "pack": f"Packing {name}-{version}.mrbot",
            "release": f"Creating the v{version} release",
            "upload": "Uploading the package and its signature",
            "list": "Listing it in the store",
            "share": "Ready to install for you and the people you invite",
        }
        ctx.message(words["pack"])
        gh = self._deps.github_factory(token)
        try:
            result = push(
                folder, gh=gh, owner=owner, sign=True, key_path=key_path,
                visibility=visibility if visibility is not None else _ask_visibility,
                log=_say(ctx), sleep=lambda seconds: self._sleep(ctx, seconds),
                on_step=self._reporter(ctx, [*PUBLISH_STEPS, ctx.job.steps[-1]], words),
                new_version_only=True,
            )
        except (StoreError, BuildError, OSError) as exc:
            raise self._failure(exc) from exc
        for warning in result.warnings:
            ctx.log(f"warning: {warning}")
        if result.catalog_note:
            ctx.log(f"catalog: {result.catalog_note}")
        if result.listed_now:
            self._catalog_changed()
        return {
            "ref": f"{result.handle}/{result.name}",
            "version": result.version,
            "release_url": result.release_url,
            # Always null: no pull request lists an app any more. Kept for the 0.5.0 desktop app, which reads it.
            "catalog_pr_url": None,
            "private": result.private,
            "listed": result.listed,
            "listed_now": result.listed_now,
            "held": result.held,
        }

    def _catalog_changed(self) -> None:
        try:
            self._catalog.load(refresh=True)
        except Exception as exc:  # noqa: BLE001 - the change is made; only the early refresh is lost
            log.info("the catalog was not read again after a store change: %s", getattr(exc, "code", exc))

    def _local_refusal(self, project: _Project) -> ApiError | None:
        run = _CheckRun(None, project.folder, signing={})
        self._files(run, project)
        self._name_version(run, project)
        self._dependencies(run, project)
        self._remix(run, project, None)
        for check_id in _LOCAL_CHECKS:
            check = run.checks.get(check_id)
            if check is not None and check["state"] == "fail":
                return ApiError(422, check["code"] or "build_failed", check["fix"] or check["message"],
                                check["message"])
        return None

    @staticmethod
    def _reporter(ctx: JobContext, planned: list[str], words: dict[str, str]) -> Callable[[str], None]:
        """A step the job didn't plan takes the last place of the plan (a publish ends with ``list`` or ``share``)."""
        planned = list(planned)

        def on_step(name: str) -> None:
            if name in _CANCEL_BEFORE:
                ctx.check()
            if name not in planned:
                planned[-1] = name
                ctx.set_steps(list(planned))
            if ctx.job.step != name:
                ctx.step(name, words.get(name, ""))

        return on_step

    def _failure(self, exc: BaseException) -> ApiError:
        if isinstance(exc, AuthError) and isinstance(exc, TokenRejected):
            self._session.mark_expired()
        if isinstance(exc, VerifyError):
            mapped = api_error_for(exc)
            if mapped.code == "not_trusted":
                return ApiError(409, "key_missing", FIX_KEY, mapped.detail)
            return mapped
        if isinstance(exc, BuildError) or any(isinstance(cause, BuildError) for cause in _causes(exc)):
            return ApiError(422, "build_failed", "Packing the app failed.", redact(str(exc)))
        return api_error_for(exc)

    def _ended(self, _job: Job) -> None:
        if self._on_change is not None:
            self._on_change()

    def start_make_public(self, handle: str, app: str) -> Job:
        gh, login, _token = self._github()
        _check_ref(handle, app)
        repo = gh.get_repo(handle, app)
        if repo is None:
            raise ApiError(404, "not_found", "This app is no longer in the store.",
                           f"{handle}/{app} is not on GitHub, or this account can't see it")
        owner_obj = repo.get("owner")
        owner = str(owner_obj.get("login") or handle) if isinstance(owner_obj, dict) else handle
        name = str(repo.get("name") or app)
        if not _may_change(gh, login, owner, repo):
            raise _forbidden(login, owner, name)
        key = self._store_key(handle, app)
        return self._jobs.start(
            MAKE_PUBLIC_KIND, key, lambda ctx: self._make_public(ctx, gh, key), steps=list(MAKE_PUBLIC_STEPS),
            exclusive_key=_app_lock(key), on_end=self._ended,
        )

    def _store_key(self, handle: str, app: str) -> str:
        try:
            entry = self._catalog.load(refresh=False).catalog.get(f"{handle}/{app}")
        except (ApiError, StoreError, OSError, ValueError) as exc:
            log.info("make public: the catalog can't be read (%s)", getattr(exc, "code", exc))
            entry = None
        return entry.key if entry is not None else f"{handle}/{app}"

    def _make_public(self, ctx: JobContext, gh: GitHubClient, key: str) -> dict[str, Any]:
        words = {"repo": f"Making {key} public on GitHub", "catalog": f"Listing {key} in the store"}
        try:
            result = list_publicly(
                key, gh=gh, make_public=True, log=_say(ctx), sleep=lambda seconds: self._sleep(ctx, seconds),
                on_step=self._reporter(ctx, list(MAKE_PUBLIC_STEPS), words),
            )
        except StoreError as exc:
            raise self._failure(exc) from exc
        if result.catalog_note:
            ctx.log(f"catalog: {result.catalog_note}")
        if result.listed_now:
            self._catalog_changed()
        public = f"{key} is public on GitHub now" if result.made_public else f"{key} is public on GitHub"
        if result.unavailable:
            raise ApiError(503, "store_unavailable",
                           "The app is public now, but the store couldn't list it. Make it public again in a few "
                           "minutes to list it.", f"{public}; {result.catalog_note}")
        if result.refusal is not None:
            raise ApiError(403, "forbidden", f"The app is public now, but the store didn't list it: "
                           f"{result.refusal.reason}", f"{public}; {result.catalog_note}")
        return {
            "ref": key,
            "catalog_pr_url": None,
            "listed": result.listed,
            "listed_now": result.listed_now,
            "held": result.held,
        }

    def start_remove(self, handle: str, app: str, *, version: str | None, delete_release: bool) -> Job:
        gh, login, _token = self._github()
        _check_ref(handle, app)
        entry = listed_catalog().get(f"{handle}/{app}")
        if entry is None or (version is not None and version not in entry.versions):
            what = f"{handle}/{app}" + (f" {version}" if version is not None else "")
            raise ApiError(404, "not_found", "This app is no longer in the store.", f"the catalog does not list {what}")
        removed = [version] if version is not None else list(entry.versions)
        signers = {entry.versions[v].signed_by.lower() for v in removed}
        repo = gh.get_repo(entry.handle, entry.name)
        if not _may_change(gh, login, entry.handle, repo, signers=signers, store_decides=True):
            raise _forbidden(login, entry.handle, entry.name)
        key = entry.key
        ref = key + (f"@{version}" if version is not None else "")
        return self._jobs.start(
            REMOVE_KIND, key,
            lambda ctx: self._remove(ctx, gh, ref, key, delete_release=delete_release),
            steps=list(REMOVE_STEPS), exclusive_key=_app_lock(key), on_end=self._ended,
        )

    def _remove(
        self, ctx: JobContext, gh: GitHubClient, ref: str, key: str, *, delete_release: bool,
    ) -> dict[str, Any]:
        words = {
            "catalog": f"Taking {ref} out of the store",
            "release": "Deleting its release on GitHub" if delete_release else "Keeping its release on GitHub",
        }
        try:
            result = remove_listing(
                ref, gh=gh, delete_release=delete_release, log=_say(ctx),
                sleep=lambda seconds: self._sleep(ctx, seconds),
                on_step=self._reporter(ctx, list(REMOVE_STEPS), words),
            )
        except StoreError as exc:
            raise self._failure(exc) from exc
        if result.catalog_note:
            ctx.log(f"catalog: {result.catalog_note}")
        if result.removed_now:
            self._catalog_changed()
        if result.unavailable:
            raise ApiError(503, "store_unavailable",
                           "The store can't be reached, so nothing was removed. Try again in a few minutes.",
                           result.catalog_note or "")
        if result.refusal is not None:
            raise ApiError(403, "forbidden", f"The store didn't take it out: {result.refusal.reason}",
                           result.catalog_note or "")
        return {
            "ref": f"{result.handle}/{result.name}" if result.name else key,
            "catalog_pr_url": None,
            "release_deleted": bool(result.deleted_releases),
            "removed_now": result.removed_now,
        }

    def _require_token(self) -> str:
        token = self._session.token()
        if not token:
            raise ApiError(401, "auth_required", "Sign in with GitHub to do this.", "not signed in")
        return token

    def _github(self) -> tuple[GitHubClient, str, str]:
        """Returns a client with the saved token, the login it belongs to, and that token."""
        token = self._require_token()
        gh = self._deps.github_factory(token)
        try:
            return gh, current_login(gh), token
        except TokenRejected:
            self._session.mark_expired()
            raise


def _say(ctx: JobContext) -> Callable[[str], None]:
    def say(line: str) -> None:
        ctx.log(line)
        ctx.message(plain(line))

    return say


def _ask_visibility() -> str:
    raise ApiError(400, "bad_request", "Say whether the new app is private or public.",
                   "$.visibility: a new app needs private or public")


def _app_lock(key: str) -> str:
    return f"app:{key.lower()}"


def _check_ref(handle: str, app: str) -> None:
    if not HANDLE_RE.fullmatch(handle) or not _NAME_RE.fullmatch(app):
        raise ApiError(404, "not_found", "This app is no longer in the store.",
                       f"{(handle + '/' + app)[:120]!r} is not a store app id")


def _may_change(
    gh: GitHubClient, login: str, owner: str, repo: dict[str, Any] | None, *, signers: Collection[str] = (),
    store_decides: bool = False,
) -> bool:
    """True for the app's owner, or an organization's member with admin, maintain or push on the repo
    (or, for a listing, who signed the versions it takes out). Another user's app is never this account's.

    ``store_decides`` (taking a listing out while the store is on): any organization's app goes on to the store,
    which knows its members and roles.
    """
    if login.lower() == owner.lower():
        return True
    owner_obj = repo.get("owner") if repo is not None else None
    kind = owner_obj.get("type") if isinstance(owner_obj, dict) else None
    if not kind:
        account = gh.get_account(owner)
        kind = account.get("type") if account is not None else None
    if kind != "Organization":
        return False
    if store_decides:
        return True
    perms = repo_permissions(repo) if repo is not None else {}
    return bool(perms.get("admin") or perms.get("maintain") or perms.get("push")) or login.lower() in signers


def _forbidden(login: str, owner: str, name: str) -> ApiError:
    return ApiError(403, "forbidden", "Only the app's owner can do this.",
                    f"{login} is not {owner}, and has no admin or push right on {owner}/{name}")


__all__ = [
    "CHECK_KIND",
    "CHECK_ORDER",
    "CHECK_STEPS",
    "MAKE_PUBLIC_KIND",
    "MAKE_PUBLIC_STEPS",
    "MAX_DESCRIPTION",
    "PUBLISH_KIND",
    "PUBLISH_STEPS",
    "REMOVE_KIND",
    "REMOVE_STEPS",
    "PublishService",
    "check_line",
    "plain",
    "publish_key",
]
