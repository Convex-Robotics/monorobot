"""Where the store finds GitHub: the API, the website and release uploads.

A base is overridden only with ``MONOROBOT_TEST_SEAMS=1`` and only to plain ``http`` on loopback,
so a token never goes to another machine.
"""

from __future__ import annotations

from monorobot import switches
from monorobot.switches import LOOPBACK_HOSTS, is_loopback_http

DEFAULT_API_BASE = switches.GITHUB.api
DEFAULT_WEB_BASE = switches.GITHUB.web
DEFAULT_UPLOAD_BASE = switches.GITHUB.upload

API_ENV = switches.GITHUB_API_URL_ENV
WEB_ENV = switches.GITHUB_WEB_URL_ENV
UPLOAD_ENV = switches.GITHUB_UPLOAD_URL_ENV
ENV_VARS = switches.GITHUB_URL_VARS


def api_base() -> str:
    return switches.github_endpoints().api


def web_base() -> str:
    return switches.github_endpoints().web


def upload_base() -> str:
    return switches.github_endpoints().upload


def overridden() -> bool:
    return switches.github_overridden()


__all__ = [
    "API_ENV",
    "DEFAULT_API_BASE",
    "DEFAULT_UPLOAD_BASE",
    "DEFAULT_WEB_BASE",
    "ENV_VARS",
    "LOOPBACK_HOSTS",
    "UPLOAD_ENV",
    "WEB_ENV",
    "api_base",
    "is_loopback_http",
    "overridden",
    "upload_base",
    "web_base",
]
