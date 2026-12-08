"""Parse ``<handle>/<app>[@<version>]`` app references; a ``github.com/<handle>/<app>`` URL works too."""

from __future__ import annotations

import re
from dataclasses import dataclass

from monorobot.packaging.manifest import APP_NAME_PATTERN, VERSION_PATTERN
from monorobot.store.errors import StoreError

# GitHub login: alphanumerics and single hyphens, no leading/trailing hyphen, max 39.
HANDLE_PATTERN = r"[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}"

_REF_RE = re.compile(
    rf"^(?P<handle>{HANDLE_PATTERN})/(?P<app>{APP_NAME_PATTERN})(?:@(?P<version>{VERSION_PATTERN}))?$"
)
_URL_PREFIX_RE = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/", re.IGNORECASE)


@dataclass(frozen=True)
class AppRef:
    handle: str
    app: str
    version: str | None = None

    @property
    def key(self) -> str:
        return f"{self.handle}/{self.app}"

    @property
    def tag(self) -> str | None:
        return f"v{self.version}" if self.version else None

    def __str__(self) -> str:
        return self.key + (f"@{self.version}" if self.version else "")

    @classmethod
    def parse(cls, text: str) -> AppRef:
        raw = text.strip()
        raw = _URL_PREFIX_RE.sub("", raw)
        raw = raw.rstrip("/")
        if raw.endswith(".git"):
            raw = raw[: -len(".git")]
        match = _REF_RE.match(raw)
        if not match:
            raise StoreError(
                f"invalid app reference {text!r} — expected <handle>/<app> or "
                "<handle>/<app>@<version> (e.g. acme/pick-and-place@0.3.1)"
            )
        version = match.group("version")
        if version is not None:
            if version == "latest":
                version = None
            elif version.startswith("v") and len(version) > 1 and version[1].isdigit():
                version = version[1:]
        return cls(handle=match.group("handle"), app=match.group("app"), version=version)


__all__ = ["AppRef"]
