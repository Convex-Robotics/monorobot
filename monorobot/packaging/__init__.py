"""``.mrbot`` app packages: a ``tar.gz`` of an app project with a ``manifest.json`` at the root."""

from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallError, install_mrbot
from monorobot.packaging.manifest import (
    MANIFEST_FILENAME,
    SCHEMA_VERSION,
    Author,
    Compat,
    Devices,
    Manifest,
    ManifestError,
    Permissions,
    WeightEntry,
)

__all__ = [
    "MANIFEST_FILENAME",
    "SCHEMA_VERSION",
    "Author",
    "Compat",
    "Devices",
    "InstallError",
    "Manifest",
    "ManifestError",
    "Permissions",
    "WeightEntry",
    "build_mrbot",
    "install_mrbot",
]
