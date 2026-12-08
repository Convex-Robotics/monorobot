"""The fixture store: real packages, signed with real keys, released on fakegh and listed in its fake store.

    python -m tests.e2e.store_fixture --state DIR [--profile full|ui]

The catalog links ``https://github.com/...`` like the real one; fakegh rewrites those links to itself, so the
store can be built before fakegh picks a port. Two builds give the same catalog, byte for byte.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monorobot.packaging.build import build_mrbot
from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest
from monorobot.packaging.signing import sign_file, ssh_keygen
from monorobot.store import endpoints
from monorobot.store.catalog import Catalog, VersionEntry
from monorobot.store.push import catalog_version_entry
from tests.e2e.fakegh import STORE_CATALOG, GHState

APPS_DIR = Path(__file__).resolve().parent / "apps"
PROFILES = ("full", "ui")

ORG = "convex-robotics"
OTHER = "other-maker"
STORE_PATH = "store"         # the fake store's base under fakegh: <fakegh>/store/v1/catalog
WEB = endpoints.DEFAULT_WEB_BASE    # the catalog links github.com, as the real one does
APP_TOPIC = "monorobot-app"

DATES = {"0.1.0": "2026-10-20T09:00:00+00:00", "0.2.0": "2026-10-21T09:00:00+00:00"}
OTHER_BYTES = b"not the package that was released"


@dataclass(frozen=True)
class Account:
    login: str
    token: str
    scopes: tuple[str, ...]
    access: str          # what the tests use it for


ACCOUNTS = (
    Account("e2e-maker", "gho_e2e_maker_0000000000", ("repo", "admin:ssh_signing_key"),
            "Member of convex-robotics: every repo, lists in the store. Signs every convex-robotics fixture"),
    Account("e2e-maker", "gho_e2e_maker_noscope_00", ("repo",), "The same account without admin:ssh_signing_key"),
    Account("e2e-friend", "gho_e2e_friend_000000000", ("repo", "admin:ssh_signing_key"), "Can see nothing private"),
    Account("e2e-collab", "gho_e2e_collab_000000000", ("repo", "admin:ssh_signing_key"),
            "Read collaborator on convex-robotics/teleop"),
    Account("other-maker", "gho_other_maker_00000000", ("repo", "admin:ssh_signing_key"), "Owns other-maker/*"),
)
TOKENS = {  # a short name for each token, as StoreInfo lists them
    "e2e-maker": "gho_e2e_maker_0000000000",
    "e2e-maker-noscope": "gho_e2e_maker_noscope_00",
    "e2e-friend": "gho_e2e_friend_000000000",
    "e2e-collab": "gho_e2e_collab_000000000",
    "other-maker": "gho_other_maker_00000000",
}
SIGNER_LOGIN = {ORG: "e2e-maker", OTHER: "other-maker"}


@dataclass(frozen=True)
class Fixture:
    """One app in the fixture store, and what is wrong with it on purpose (if anything)."""

    key: str                     # <handle>/<app>
    folder: str                  # under tests/e2e/apps/
    description: str             # profile "full"
    ui_description: str          # profile "ui": longer, for screens
    use: str                     # what the tests use it for
    code: str | None = None      # the error code it is meant to produce
    versions: tuple[str, ...] = ("0.1.0",)
    staged: tuple[str, ...] = ()            # released and listed later, by POST /_control/publish
    unsigned: tuple[str, ...] = ()          # released without a signature (listed with no sig_url)
    whats_new: Mapping[str, str] = field(default_factory=lambda: {"0.1.0": "First version."})
    private: bool = True
    listed: bool = True
    collaborators: Mapping[str, str] = field(default_factory=dict)
    manifest: Mapping[str, Any] = field(default_factory=dict)  # merged into manifest.json before signing
    listing: str = ""            # a defect in the catalog entry: "legacy", "perm-drift" or "tampered"
    pick: str | None = None
    blob_bytes: int = 0          # seeded random bytes in modules/blob.bin

    @property
    def handle(self) -> str:
        return self.key.split("/", 1)[0]

    @property
    def name(self) -> str:
        return self.key.split("/", 1)[1]


FIXTURES: tuple[Fixture, ...] = (
    Fixture(f"{ORG}/wave-hello", "wave-hello",
            "Waves hello, then folds back to rest.",
            "Your arm waves hello, then folds back to rest. A gentle first app.",
            "install, update, rollback, runs", staged=("0.2.0",),
            whats_new={"0.1.0": "First version.", "0.2.0": "Waves both ways."}, pick="starter"),
    Fixture(f"{ORG}/teleop", "teleop",
            "Move the leader arm and the follower copies it.",
            "Move the leader arm and the follower copies it, as you move.",
            "preview, teleop runs", collaborators={"e2e-collab": "read"}),
    Fixture(f"{ORG}/replay", "replay",
            "Record a motion with the leader arm, then play it back on the follower.",
            "Record a motion with the leader arm, then play it back on the follower as often as you like.",
            "multi-robot, optional peer, data kept"),
    Fixture(f"{ORG}/wave-when-seen", "wave-when-seen",
            "Waves when someone steps in front of the camera.",
            "Waves when someone steps in front of the camera. It needs a camera that sees the room.",
            "a required camera", code="no_camera"),
    Fixture(f"{ORG}/sway", "sway",
            "Sways the arm from side to side until you stop it.",
            "Sways the arm gently from side to side until you stop it. Good for trying Stop.",
            "Stop, hold, park, attach, busy"),
    Fixture(f"{ORG}/oops", "oops",
            "Stops with an error after a moment.",
            "A test app that stops with an error after a moment, so you can see what a crash looks like.",
            "a crash", code="app_error"),
    Fixture(f"{ORG}/net-gpu", "net-gpu",
            "Uses the network, and a graphics card when there is one.",
            "Talks to a service on the network, and uses a graphics card when your computer has one.",
            "install sheet reasons (network, gpu)"),
    Fixture(f"{ORG}/bulky", "bulky",
            "A large package.",
            "A large download, about 4 MB, to show install progress.",
            "progress, cancel, resume", blob_bytes=4 * 1024 * 1024),
    Fixture(f"{ORG}/legacy", "plain",
            "Listed before the store recorded what apps use.",
            "An older listing that does not say what the app uses, so the store reads it from the package.",
            "preview read from the package", listing="legacy"),
    Fixture(f"{ORG}/perm-drift", "plain",
            "Its package asks for more than its listing says.",
            "Its package asks for the network, but its listing says it does not.",
            "the install pauses to ask again", code="permissions_changed",
            manifest={"permissions": {"network": True}}, listing="perm-drift"),
    Fixture(f"{ORG}/tampered", "plain",
            "Its listing names other bytes.",
            "Its listing names different bytes than the package, so the download fails its check.",
            "a download that fails its check", code="damaged_download", listing="tampered"),
    Fixture(f"{ORG}/unsigned", "plain",
            "Released without a signature.",
            "Released without a signature, so the store refuses it.",
            "an unsigned release", code="not_signed", unsigned=("0.1.0",)),
    Fixture(f"{ORG}/signer-changed", "plain",
            "Its newest version lost its signature.",
            "Its first version was signed. Its newest version was not, so the store refuses it.",
            "a signed app that stops signing", code="signer_changed", versions=("0.1.0", "0.2.0"),
            unsigned=("0.2.0",), whats_new={"0.1.0": "First version.", "0.2.0": "Second version."}),
    Fixture(f"{ORG}/needs-newer", "plain",
            "Needs a newer engine than this one.",
            "Needs a newer version of Robot App Store than this one.",
            "an app for a newer engine", code="needs_update", manifest={"compat": {"monorobot": ">=99.0"}}),
    Fixture(f"{OTHER}/wave-hello", "wave-hello",
            "Another maker's wave hello.",
            "Another maker's app with the same name as Wave hello.",
            "two apps with one name", code="name_clash", private=False),
    Fixture(f"{OTHER}/secret-arm", "plain",
            "Shared privately with a few people.",
            "A private app its maker shared with a few people.",
            "Shared with me; its update comes from its repo's releases", listed=False,
            collaborators={"e2e-maker": "read"}, staged=("0.2.0",),
            whats_new={"0.1.0": "First version.", "0.2.0": "Second version."}),
)


@dataclass(frozen=True)
class StoreInfo:
    state: str
    profile: str
    org: str
    catalog: dict[str, str]          # store (fakegh's area for the fake store) and path (its file in the state)
    logins: list[str]
    tokens: dict[str, str]           # short name -> token
    accounts: list[dict[str, Any]]   # login, token, scopes, access
    keys: dict[str, str]             # login -> private key path
    fixtures: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_png(width: int, height: int, seed: int | str) -> bytes:
    """A real RGB PNG of seeded random pixels: the same bytes for the same arguments.

    Random pixels don't compress, so it is about ``3 * width * height`` bytes (1024 x 1024 is past the 2 MB limit).
    """
    if width < 1 or height < 1:
        raise ValueError("a PNG needs at least one pixel")
    pixels = random.Random(f"png:{seed}").randbytes(3 * width * height)
    row = 3 * width
    raw = b"".join(b"\x00" + pixels[y * row:(y + 1) * row] for y in range(height))   # filter 0 on each row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")

    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])   # 8 bit RGB
    return PNG_MAGIC + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b"")


def _make_key(keys_dir: Path, login: str) -> tuple[Path, str]:
    """A new ed25519 key with no passphrase; ``(private key path, public key line)``."""
    keys_dir.mkdir(parents=True, exist_ok=True)
    path = keys_dir / login
    subprocess.run(
        [ssh_keygen(), "-q", "-t", "ed25519", "-N", "", "-C", login, "-f", str(path)],
        check=True, stdin=subprocess.DEVNULL, capture_output=True,
    )
    return path, path.with_name(f"{login}.pub").read_text(encoding="utf-8").strip()


def _set_pyproject(path: Path, **values: str) -> None:
    """Change ``key = "..."`` lines of the fixture's pyproject.toml (each must appear once)."""
    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        text, count = re.subn(rf'(?m)^{key} = ".*"$', f"{key} = {json.dumps(value)}", text)
        if count != 1:
            raise ValueError(f"{path}: expected one `{key} = ...` line, found {count}")
    path.write_text(text, encoding="utf-8")


def _merge(target: dict[str, Any], changes: Mapping[str, Any]) -> None:
    for key, value in changes.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value


def _repack(mrbot: Path, *, created: str, changes: Mapping[str, Any]) -> Manifest:
    """Rewrite ``mrbot`` the same way every time, with ``created`` and ``changes`` in its manifest."""
    with tarfile.open(mrbot, "r:gz") as tar:
        members = []
        for info in tar.getmembers():
            stream = tar.extractfile(info) if info.isfile() else None
            members.append((info, stream.read() if stream is not None else None))
    head, raw_manifest = members[0]
    if head.name != MANIFEST_FILENAME or raw_manifest is None:
        raise ValueError(f"{mrbot}: the first member is not {MANIFEST_FILENAME}")
    data = json.loads(raw_manifest)
    data["created"] = created
    _merge(data, changes)
    manifest = Manifest.from_dict(data)
    members[0] = (head, (manifest.to_json() + "\n").encode("utf-8"))

    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for info, payload in members:
            clean = tarfile.TarInfo(info.name)
            clean.type = info.type
            clean.mode = 0o755 if info.isdir() else 0o644
            clean.mtime = 0
            clean.uid = clean.gid = 0
            clean.uname = clean.gname = ""
            if payload is None:
                tar.addfile(clean)
            else:
                clean.size = len(payload)
                tar.addfile(clean, io.BytesIO(payload))
    mrbot.write_bytes(out.getvalue())
    return manifest


@dataclass
class _Built:
    manifest: Manifest
    assets: dict[str, bytes]
    sha256: str
    size: int
    signed: bool


def _build(fixture: Fixture, version: str, *, profile: str, work: Path, key: Path) -> _Built:
    project = work / f"{fixture.handle}__{fixture.name}-{version}"
    shutil.copytree(APPS_DIR / fixture.folder, project, ignore=shutil.ignore_patterns("__pycache__", "dist"))
    _set_pyproject(
        project / "pyproject.toml",
        name=fixture.name, version=version,
        description=fixture.ui_description if profile == "ui" else fixture.description,
        whats_new=fixture.whats_new.get(version, ""),
    )
    if fixture.blob_bytes:
        blob = project / "modules" / "blob.bin"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(random.Random(f"{fixture.key}@{version}").randbytes(fixture.blob_bytes))
    mrbot = build_mrbot(project, out_dir=work / "dist", author_handle=fixture.handle)
    manifest = _repack(mrbot, created=DATES[version], changes=fixture.manifest)
    data = mrbot.read_bytes()
    assets = {mrbot.name: data}
    signed = version not in fixture.unsigned
    if signed:
        assets[f"{mrbot.name}.sig"] = sign_file(mrbot, key).read_bytes()
    return _Built(manifest, assets, hashlib.sha256(data).hexdigest(), len(data), signed)


def _list(catalog: Catalog | None, fixture: Fixture, built: _Built, version: str) -> dict[str, Any]:
    """The version entry push lists for this release, with the fixture's defect; added to ``catalog`` when given."""
    mrbot_name = next(name for name in built.assets if name.endswith(".mrbot"))
    base = f"{WEB}/{fixture.handle}/{fixture.name}/releases/download/v{version}"
    mrbot_url = f"{base}/{mrbot_name}"
    sig_url = f"{base}/{mrbot_name}.sig" if built.signed else None
    signed_by = SIGNER_LOGIN[fixture.handle]
    entry = catalog_version_entry(
        built.manifest, mrbot_url=mrbot_url, sig_url=sig_url, sha256=built.sha256, size=built.size,
        signed_by=signed_by, private=fixture.private, published_at=DATES[version],
    )
    if not built.signed:
        entry["signed_by"] = ""   # push never lists an unsigned release; this fixture is listed anyway
    if fixture.listing == "legacy":
        for name in ("permissions", "devices", "weights_download", "also_uses"):
            entry.pop(name, None)
    elif fixture.listing == "perm-drift":
        entry["permissions"] = {**entry["permissions"], "network": False}
    elif fixture.listing == "tampered":
        entry["sha256"] = hashlib.sha256(OTHER_BYTES).hexdigest()
    elif fixture.listing:
        raise ValueError(f"{fixture.key}: unknown listing defect {fixture.listing!r}")
    if catalog is not None:
        app = catalog.upsert_version(
            built.manifest, handle=fixture.handle, repo_url=f"{WEB}/{fixture.handle}/{fixture.name}",
            mrbot_url=mrbot_url, sha256=built.sha256, size=built.size, sig_url=sig_url,
            published_at=DATES[version], signed_by=signed_by,
        )
        app.versions[version] = VersionEntry.from_dict(version, entry, f"{fixture.key}@{version}")
    return entry


def build_store(state_dir: Path, *, profile: str = "full") -> StoreInfo:
    """Fill ``state_dir`` (missing or empty) with the fixture store and return what is in it."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
    state_dir = Path(state_dir).resolve()
    if state_dir.exists() and any(state_dir.iterdir()):
        raise ValueError(f"{state_dir} is not empty")
    gh = GHState(state_dir)

    keys = {login: _make_key(state_dir / "keys", login) for login in ("e2e-maker", "other-maker")}
    gh.user("e2e-maker", keys=[keys["e2e-maker"][1]], signing_keys=[keys["e2e-maker"][1]])
    gh.user("e2e-friend")
    gh.user("e2e-collab")
    gh.user("other-maker", keys=[keys["other-maker"][1]], signing_keys=[keys["other-maker"][1]])
    gh.org(ORG, members=["e2e-maker"], public_members=["e2e-maker"])
    for account in ACCOUNTS:
        gh.token(account.token, account.login, account.scopes)
    gh.device(login="e2e-maker", polls_before_ok=1)

    catalog = Catalog()
    with tempfile.TemporaryDirectory(prefix="e2e-store-") as tmp:
        work = Path(tmp)
        for fixture in FIXTURES:
            owner, name = fixture.handle, fixture.name
            signer = SIGNER_LOGIN[owner]
            gh.repo(owner, name, private=fixture.private, collaborators=fixture.collaborators,
                    topics=[APP_TOPIC], description=fixture.description)
            for version in (*fixture.versions, *fixture.staged):
                built = _build(fixture, version, profile=profile, work=work, key=keys[signer][0])
                created = DATES[version].replace("+00:00", "Z")
                if version in fixture.staged:
                    # Released later; listed then too, unless the store doesn't list the app.
                    listing = _list(None, fixture, built, version) if fixture.listed else None
                    gh.stage(fixture.key, version, owner=owner, repo=name, assets=built.assets, author=signer,
                             catalog_app=fixture.key if fixture.listed else None, catalog_entry=listing,
                             created_at=created)
                    continue
                gh.release(owner, name, f"v{version}", built.assets, author=signer, created_at=created)
                if fixture.listed:
                    _list(catalog, fixture, built, version)
            if fixture.listed and fixture.pick:
                app = catalog.get(fixture.key)
                assert app is not None
                app.extra["pick"] = fixture.pick
    gh.store_catalog(catalog.to_dict())

    return StoreInfo(
        state=str(state_dir),
        profile=profile,
        org=ORG,
        catalog={"store": STORE_PATH, "path": STORE_CATALOG},
        logins=sorted({account.login for account in ACCOUNTS}),
        tokens=dict(TOKENS),
        accounts=[{"login": a.login, "token": a.token, "scopes": list(a.scopes), "access": a.access}
                  for a in ACCOUNTS],
        keys={login: str(path) for login, (path, _public) in keys.items()},
        fixtures={
            f.key: {
                "versions": list(f.versions), "staged": list(f.staged), "unsigned": list(f.unsigned),
                "private": f.private, "listed": f.listed, "pick": f.pick, "code": f.code, "use": f.use,
                "listing": f.listing or None,
            }
            for f in FIXTURES
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.e2e.store_fixture",
                                     description="Build the end-to-end fixture store into a fakegh state folder.")
    parser.add_argument("--state", type=Path, required=True, help="state folder to fill (missing or empty)")
    parser.add_argument("--profile", choices=PROFILES, default="full",
                        help="ui: the same apps with longer descriptions, for screens")
    args = parser.parse_args(argv)
    try:
        info = build_store(args.state, profile=args.profile)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"store_fixture: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
