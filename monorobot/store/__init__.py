"""The monorobot app store: publish and fetch ``.mrbot`` packages through GitHub, listed by the hosted store.

Entry points (``push.push``, ``pull.pull``, ...) are not re-exported here, so the submodule names stay importable.
"""

from monorobot.store.errors import (
    AuthError,
    CatalogError,
    DiskFullError,
    ForbiddenError,
    GitHubError,
    HubError,
    IntegrityError,
    NetworkError,
    NotFoundError,
    SignerChangedError,
    StoreError,
    StoreOff,
    StoreRefused,
    StoreUnavailable,
    TokenRejected,
    UnsignedError,
    VerifyError,
)
from monorobot.store.ref import AppRef

__all__ = [
    "AppRef",
    "AuthError",
    "CatalogError",
    "DiskFullError",
    "ForbiddenError",
    "GitHubError",
    "HubError",
    "IntegrityError",
    "NetworkError",
    "NotFoundError",
    "SignerChangedError",
    "StoreError",
    "StoreOff",
    "StoreRefused",
    "StoreUnavailable",
    "TokenRejected",
    "UnsignedError",
    "VerifyError",
]
