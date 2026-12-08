"""Thin GitHub REST client covering only the calls the store needs (tests subclass it as ``FakeGitHub``).

Methods return parsed JSON (None for a 404 where absence is a normal answer) and raise otherwise.
"""

from __future__ import annotations

import json
import mimetypes
import re
import time
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from monorobot.store import endpoints
from monorobot.store.endpoints import api_base, upload_base, web_base
from monorobot.store.errors import AuthError, GitHubError, NetworkError, NotFoundError, SignerKeysUnavailable
from monorobot.store.http import DEFAULT_TIMEOUT, request, request_json, request_no_redirect

API_BASE = endpoints.DEFAULT_API_BASE
UPLOAD_BASE = endpoints.DEFAULT_UPLOAD_BASE
WEB_BASE = endpoints.DEFAULT_WEB_BASE
API_VERSION = "2022-11-28"
REPOS_PER_PAGE = 100
MAX_REPO_PAGES = 50
_LINK_RE = re.compile(r'<([^>]*)>\s*;\s*rel="([^"]*)"')


def _header(headers: Mapping[str, str], name: str) -> str:
    """A response header, whatever its case (urllib's headers ignore case; a plain dict doesn't)."""
    value = headers.get(name)
    if value is None:
        value = next((v for k, v in headers.items() if k.lower() == name.lower()), None)
    return str(value or "").strip()


def _busy(status: int, headers: Mapping[str, str], body: Any) -> bool:
    """GitHub limited the request (429, or a 403 for the rate limit) or failed it (a 5xx)."""
    if status == 429 or 500 <= status <= 599:
        return True
    if status != 403:
        return False
    if _header(headers, "x-ratelimit-remaining") == "0" or _header(headers, "retry-after"):
        return True
    return "rate limit" in GitHubClient._message(body).lower()


def retry_after(headers: Mapping[str, str] | None, *, now: float | None = None) -> float | None:
    """The seconds GitHub asks to wait before trying again, or None when it doesn't say.

    Its ``retry-after`` header, else, once ``x-ratelimit-remaining`` is 0, the time until ``x-ratelimit-reset``.
    """
    if not headers:
        return None
    after = _header(headers, "retry-after")
    if after:
        try:
            return max(0.0, float(after))
        except ValueError:
            pass        # an HTTP date: GitHub sends seconds
    if _header(headers, "x-ratelimit-remaining") == "0":
        try:
            reset = float(_header(headers, "x-ratelimit-reset"))
        except ValueError:
            return None
        return max(0.0, reset - (time.time() if now is None else now))
    return None


def next_page_url(link_header: str | None) -> str | None:
    """The ``rel="next"`` URL of a ``Link`` header (GitHub's pagination), or None on the last page."""
    for url, rels in _LINK_RE.findall(link_header or ""):
        if "next" in rels.split():
            return url
    return None


class GitHubClient:
    def __init__(
        self,
        token: str | None = None,
        *,
        api_base: str | None = None,
        upload_base: str | None = None,
        web_base: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.token = token
        # The parameters shadow this module's api_base(), upload_base() and web_base().
        self.api_base = (api_base or endpoints.api_base()).rstrip("/")
        self.upload_base = (upload_base or endpoints.upload_base()).rstrip("/")
        self.web_base = (web_base or endpoints.web_base()).rstrip("/")
        self.timeout = timeout

    def _headers(self, accept: str = "application/vnd.github+json") -> dict[str, str]:
        return {"Accept": accept, "X-GitHub-Api-Version": API_VERSION}

    def _url(self, path: str) -> str:
        return path if path.startswith("http") else f"{self.api_base}/{path.lstrip('/')}"

    @staticmethod
    def _message(body: Any) -> str:
        if isinstance(body, dict):
            msg = str(body.get("message") or "")
            errors = body.get("errors")
            if isinstance(errors, list) and errors:
                details = []
                for err in errors:
                    if isinstance(err, dict):
                        details.append(str(err.get("message") or err.get("code") or err))
                    else:
                        details.append(str(err))
                msg += " — " + "; ".join(details)
            return msg or "unexpected response"
        return "unexpected response"

    def _raise(self, status: int, body: Any, url: str, headers: Mapping[str, str] | None = None) -> None:
        message = self._message(body)
        wait = retry_after(headers)
        if status == 401:
            raise AuthError("GitHub rejected the token — run `monorobot login` again")
        if status == 429 or (status == 403 and (
            "rate limit" in message.lower() or _busy(status, headers or {}, body)
        )):
            raise GitHubError(
                status, "API rate limit hit — log in to raise the limit, or retry later", url, rate_limited=True,
                retry_after=wait,
            )
        if status == 403:
            raise GitHubError(
                status,
                f"{message} (classic tokens need the `repo` scope; fine-grained tokens need "
                "Contents and Administration: write)",
                url,
            )
        if status == 404:
            raise NotFoundError(f"GitHub: not found ({url})")
        raise GitHubError(status, message, url, retry_after=wait)

    def _json(
        self,
        method: str,
        path: str,
        *,
        payload: Any | None = None,
        ok: tuple[int, ...] = (200, 201, 202, 204),
        accept: str = "application/vnd.github+json",
    ) -> Any:
        url = self._url(path)
        status, body, headers = request_json(
            method, url, payload=payload, headers=self._headers(accept),
            token=self.token, timeout=self.timeout,
        )
        if status not in ok:
            self._raise(status, body, url, headers)
        return body

    def _json_or_none(self, path: str) -> Any | None:
        try:
            return self._json("GET", path)
        except NotFoundError:
            return None

    def get_user(self) -> dict[str, Any]:
        if not self.token:
            raise AuthError("not logged in, run `monorobot login`")
        return self._json("GET", "/user")

    def get_account(self, login: str) -> dict[str, Any] | None:
        """The user or organization named ``login`` (``type`` is "User" or "Organization"), or None."""
        return self._json_or_none(f"/users/{urllib.parse.quote(login)}")

    def get_repo(self, owner: str, repo: str) -> dict[str, Any] | None:
        return self._json_or_none(f"/repos/{owner}/{repo}")

    @staticmethod
    def _new_repo_payload(name: str, description: str, private: bool) -> dict[str, Any]:
        return {
            "name": name,
            "description": description[:350],
            "private": private,
            "auto_init": True,
            "has_wiki": False,
            "has_projects": False,
        }

    def create_repo(self, name: str, *, description: str = "", private: bool = False) -> dict[str, Any]:
        return self._json("POST", "/user/repos", payload=self._new_repo_payload(name, description, private))

    def create_org_repo(
        self, org: str, name: str, *, description: str = "", private: bool = False,
    ) -> dict[str, Any]:
        return self._json(
            "POST", f"/orgs/{urllib.parse.quote(org)}/repos",
            payload=self._new_repo_payload(name, description, private),
        )

    def set_repo_visibility(self, owner: str, repo: str, *, private: bool) -> dict[str, Any]:
        return self._json("PATCH", f"/repos/{owner}/{repo}", payload={"private": private})

    def list_user_repos(self, affiliation: str) -> list[dict[str, Any]]:
        """The signed-in account's repositories of ``affiliation``, every page of them.

        The ``Link`` header's next page is followed only while it stays on this client's API base,
        so the token never goes anywhere else.
        """
        if not self.token:
            raise AuthError("not logged in, run `monorobot login`")
        query = urllib.parse.urlencode({"affiliation": affiliation, "per_page": REPOS_PER_PAGE})
        url = self._url(f"/user/repos?{query}")
        repos: list[dict[str, Any]] = []
        for _page in range(MAX_REPO_PAGES):
            body, headers = self._page(url)
            repos.extend(item for item in body if isinstance(item, dict))
            following = next_page_url(headers.get("Link"))
            if following is None:
                return repos
            if not following.startswith(f"{self.api_base}/"):
                raise GitHubError(200, f"GitHub's next page is not on {self.api_base}: {following}", url)
            url = following
        raise GitHubError(200, f"more than {MAX_REPO_PAGES} pages of repositories", url)

    def _page(self, url: str) -> tuple[list[Any], Mapping[str, str]]:
        status, body, headers = request_json(
            "GET", url, headers=self._headers(), token=self.token, timeout=self.timeout,
        )
        if status != 200:
            self._raise(status, body, url, headers)
        if not isinstance(body, list):
            raise GitHubError(status, "expected a list", url)
        return body, headers

    def get_topics(self, owner: str, repo: str) -> list[str]:
        body = self._json("GET", f"/repos/{owner}/{repo}/topics")
        names = body.get("names") if isinstance(body, dict) else None
        return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []

    def add_topic(self, owner: str, repo: str, topic: str) -> list[str]:
        """Add ``topic`` to the repository's topics and return them all.

        GitHub's API replaces every topic at once, so this reads them first and puts back the union.
        """
        topic = topic.strip().lower()
        names = self.get_topics(owner, repo)
        if topic in names:
            return names
        names = [*names, topic]
        body = self._json("PUT", f"/repos/{owner}/{repo}/topics", payload={"names": names})
        written = body.get("names") if isinstance(body, dict) else None
        return [n for n in written if isinstance(n, str)] if isinstance(written, list) else names

    def get_release_by_tag(self, owner: str, repo: str, tag: str) -> dict[str, Any] | None:
        return self._json_or_none(f"/repos/{owner}/{repo}/releases/tags/{urllib.parse.quote(tag)}")

    def list_releases(self, owner: str, repo: str, *, limit: int = 30) -> list[dict[str, Any]]:
        body = self._json_or_none(f"/repos/{owner}/{repo}/releases?per_page={int(limit)}")
        return body if isinstance(body, list) else []

    def create_release(
        self,
        owner: str,
        repo: str,
        *,
        tag: str,
        name: str,
        body: str,
        prerelease: bool = False,
        draft: bool = False,
    ) -> dict[str, Any]:
        return self._json(
            "POST", f"/repos/{owner}/{repo}/releases",
            payload={
                "tag_name": tag,
                "name": name,
                "body": body,
                "draft": draft,
                "prerelease": prerelease,
                "generate_release_notes": False,
            },
        )

    def publish_release(self, owner: str, repo: str, release_id: int, *, tag: str | None = None) -> dict[str, Any]:
        """Flip a draft to published: this is the moment GitHub creates the tag."""
        payload: dict[str, Any] = {"draft": False}
        if tag:
            payload["tag_name"] = tag
        return self._json("PATCH", f"/repos/{owner}/{repo}/releases/{int(release_id)}", payload=payload)

    def delete_release(self, owner: str, repo: str, release_id: int) -> None:
        self._json("DELETE", f"/repos/{owner}/{repo}/releases/{int(release_id)}", ok=(204,))

    def upload_release_asset(
        self,
        owner: str,
        repo: str,
        release_id: int,
        path: Path,
        *,
        name: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        asset_name = name or path.name
        ctype = content_type or mimetypes.guess_type(asset_name)[0] or "application/octet-stream"
        url = (
            f"{self.upload_base}/repos/{owner}/{repo}/releases/{release_id}/assets"
            f"?name={urllib.parse.quote(asset_name)}"
        )
        size = path.stat().st_size
        headers = self._headers()
        headers["Content-Type"] = ctype
        headers["Content-Length"] = str(size)
        with path.open("rb") as stream:
            # urllib streams a file-like body when Content-Length is set, so a multi-GB asset never sits in memory.
            result = request(
                "POST", url, headers=headers, data=stream,  # type: ignore[arg-type]
                token=self.token, timeout=max(self.timeout, 600.0),
            )
        try:
            body = json.loads(result.body.decode("utf-8")) if result.body else None
        except ValueError:
            body = None
        if result.status not in (200, 201):
            self._raise(result.status, body, url)
        return body if isinstance(body, dict) else {}

    def asset_api_prefix(self, owner: str, repo: str) -> str:
        return f"{self.api_base}/repos/{owner}/{repo}/releases/assets/"

    def resolve_asset_download(self, asset_api_url: str) -> tuple[str, dict[str, str]]:
        """Turn a private asset's API URL into ``(download_url, extra_headers)``.

        GitHub answers a credentialed ``Accept: application/octet-stream`` request with a redirect to a short-lived
        pre-signed CDN URL, or streams the bytes itself. The redirect target is returned with no headers: the CDN
        refuses a request with both a signature and a token.
        """
        if not asset_api_url.startswith(f"{self.api_base}/repos/"):
            raise GitHubError(400, f"not a GitHub asset API URL: {asset_api_url}")
        if not self.token:
            raise AuthError("this app is private — run `monorobot login` as a collaborator to install it")
        headers = self._headers("application/octet-stream")
        result = request_no_redirect(
            "GET", asset_api_url, headers=headers, token=self.token, timeout=self.timeout,
        )
        if result.status in (301, 302, 303, 307, 308):
            location = str(result.headers.get("Location") or "")
            parts = urllib.parse.urlsplit(location)
            # A fake GitHub on this computer (tests) keeps its storage on plain http there too.
            loopback = (
                endpoints.is_loopback_http(self.api_base)
                and parts.scheme == "http" and (parts.hostname or "") in endpoints.LOOPBACK_HOSTS
            )
            if not (parts.scheme == "https" or loopback) or not parts.netloc:
                raise GitHubError(result.status, f"unexpected redirect target {location!r}", asset_api_url)
            return location, {}
        if result.status in (200, 206):
            return asset_api_url, {**headers, "Authorization": f"Bearer {self.token}"}
        if result.status == 404:
            raise NotFoundError("asset not found — or your account has no access to this private app")
        self._raise(result.status, None, asset_api_url)
        return asset_api_url, {}

    def get_branch_sha(self, owner: str, repo: str, branch: str) -> str | None:
        """Tip sha of a branch, or None when the branch, or any commit at all, doesn't exist yet.

        The git-database endpoints answer 409, not 404, while a repository is still empty.
        """
        try:
            body = self._json("GET", f"/repos/{owner}/{repo}/git/ref/heads/{urllib.parse.quote(branch)}")
        except NotFoundError:
            return None
        except GitHubError as exc:
            if exc.status == 409:
                return None
            raise
        if not isinstance(body, dict):
            return None
        obj = body.get("object") or {}
        sha = obj.get("sha")
        return str(sha) if sha else None

    def fetch_ssh_keys(self, handle: str) -> list[str]:
        """Return the account's public SSH keys (may be empty).

        ``github.com/<handle>.keys`` lists only authentication keys; signing keys show up only through the API,
        so both sources are merged. The API call is best effort.
        """
        return self._ssh_keys(handle, strict=False)

    def fetch_signer_keys(self, handle: str) -> list[str]:
        """The keys install checks a signature against: ``fetch_ssh_keys``'s two sources, and both must answer.

        A rate limit, a 5xx or no answer from either source raises ``SignerKeysUnavailable``, which carries what
        the other source gave, so the caller can say GitHub is busy instead of "not trusted".
        """
        return self._ssh_keys(handle, strict=True)

    def _ssh_keys(self, handle: str, *, strict: bool) -> list[str]:
        url = f"{self.web_base}/{urllib.parse.quote(handle)}.keys"
        try:
            result = request("GET", url, headers={"Accept": "text/plain"}, timeout=self.timeout, max_bytes=1024**2)
        except NetworkError as exc:
            if strict:
                raise SignerKeysUnavailable(0, f"no answer from GitHub ({exc})", url, offline=True) from exc
            raise
        if result.status == 404:
            raise NotFoundError(f"no GitHub user or org named {handle!r}")
        if strict and _busy(result.status, result.headers, None):
            raise SignerKeysUnavailable(result.status, "GitHub is busy: the public keys page", url)
        if result.status != 200:
            raise GitHubError(result.status, "could not fetch public keys", url)
        text = result.body.decode("utf-8", errors="replace")
        keys = [line.strip() for line in text.splitlines() if line.strip()]

        api_url = self._url(f"/users/{urllib.parse.quote(handle)}/ssh_signing_keys")
        try:
            status, body, headers = request_json(
                "GET", api_url, headers=self._headers(), token=self.token, timeout=self.timeout,
            )
        except NetworkError as exc:
            if strict:
                raise SignerKeysUnavailable(0, f"no answer from GitHub's API ({exc})", api_url, partial=keys) from exc
            return keys
        if strict and _busy(status, headers, body):
            raise SignerKeysUnavailable(status, "GitHub is busy: the signing keys", api_url, partial=keys)
        if status == 200 and isinstance(body, list):
            for entry in body:
                key = entry.get("key") if isinstance(entry, dict) else None
                if isinstance(key, str) and key.strip() and key.strip() not in keys:
                    keys.append(key.strip())
        return keys

    def add_ssh_signing_key(self, *, title: str, key: str) -> dict[str, Any]:
        """Register a public key as an SSH signing key on the authenticated account.

        Needs the ``admin:ssh_signing_key`` scope (classic) or "Git SSH keys: write" (fine-grained).
        A key that is already on the account is fine.
        """
        url = self._url("/user/ssh_signing_keys")
        status, body, _ = request_json(
            "POST", url, payload={"title": title[:100], "key": key}, headers=self._headers(),
            token=self.token, timeout=self.timeout,
        )
        if status == 201:
            return body if isinstance(body, dict) else {}
        if status == 422 and "already" in self._message(body).lower():
            return {}
        if status in (401, 403, 404):
            # GitHub answers 404, not 403, when the token lacks the scope.
            raise GitHubError(status, "this token is not allowed to add SSH keys (needs admin:ssh_signing_key)", url)
        self._raise(status, body, url)
        return {}

    def repo_url(self, owner: str, repo: str) -> str:
        return f"{self.web_base}/{owner}/{repo}"

    def release_asset_url(self, owner: str, repo: str, tag: str, asset_name: str) -> str:
        return f"{self.web_base}/{owner}/{repo}/releases/download/{tag}/{urllib.parse.quote(asset_name)}"


__all__ = [
    "API_BASE", "UPLOAD_BASE", "WEB_BASE", "GitHubClient", "api_base", "next_page_url", "upload_base", "web_base",
]
