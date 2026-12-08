"""``monorobot/serve/README.md`` keeps up with serve: every endpoint, every error code, the health words."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import monorobot.serve
from monorobot.serve.errors import _ROWS
from monorobot.serve.request import METHOD_ORDER, Route
from monorobot.serve.routes import all_capabilities, all_routes

pytestmark = pytest.mark.unit

SERVE = Path(monorobot.serve.__file__).parent
README = SERVE / "README.md"

_ENDPOINT_RE = re.compile(rf"`((?:{'|'.join(METHOD_ORDER)}) /v0/[^`?\s]*)(?:\?[^`]*)?`")
_CODE_CELL_RE = re.compile(r"`([a-z][a-z_]*)`")
# How serve's own code names an error code: `ApiError(409, "busy", ...)`, or `code="too_large"`.
_RAISED_RE = re.compile(r'ApiError\(\s*\d{3},\s*"([a-z_]+)"|\bcode="([a-z_]+)"')
_REGEX_CHARS = set("[](){}*+?^$|\\.")


def _readme() -> list[str]:
    return README.read_text(encoding="utf-8").splitlines()


def _section(lines: list[str], heading: str) -> list[str]:
    start = lines.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    out: list[str] = []
    for line in lines[start + 1:]:
        if line.startswith("#") and len(line) - len(line.lstrip("#")) <= level:
            break
        out.append(line)
    return out


def _tables(lines: list[str]) -> list[list[str]]:
    """Each Markdown table in ``lines`` as its rows, header first, without the ``|---|`` line."""
    tables: list[list[str]] = []
    rows: list[str] = []
    for line in [*lines, ""]:
        if line.startswith("|"):
            rows.append(line)
        elif rows:
            tables.append([rows[0], *rows[2:]])
            rows = []
    return tables


def _first_cell(row: str) -> str:
    return row.split("|")[1].strip()


def template(route: Route) -> str:
    """``METHOD /v0/...`` with each named group written ``{name}``, as the README writes paths."""
    path, out, i = route.path, [], 0
    while i < len(path):
        if path.startswith("(?P<", i):
            close = path.index(">", i)
            out.append("{" + path[i + 4:close] + "}")
            depth, i, in_class = 1, close + 1, False
            while depth:
                char = path[i]
                if char == "\\":
                    i += 2
                    continue
                if in_class:
                    in_class = char != "]"
                elif char == "[":
                    in_class = True
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                i += 1
        elif path[i] == "\\":
            out.append(path[i + 1])
            i += 2
        else:
            assert path[i] not in _REGEX_CHARS, f"{route.method} {route.path}: only named groups can be written down"
            out.append(path[i])
            i += 1
    return f"{route.method} {''.join(out)}"


def _routes() -> list[str]:
    return [template(route) for route in all_routes()]


def test_the_template_of_a_route() -> None:
    assert template(Route("GET", r"/v0/jobs/(?P<id>[A-Za-z0-9_-]{1,64})", None)) == "GET /v0/jobs/{id}"
    assert template(Route("POST", r"/v0/a/(?P<b>[^/]+)/(?P<c>(x|y))/d", None)) == "POST /v0/a/{b}/{c}/d"
    with pytest.raises(AssertionError, match="only named groups"):
        template(Route("GET", r"/v0/a/[0-9]+", None))


def test_every_route_is_in_the_endpoint_table_and_nothing_else_is() -> None:
    header, *rows = _tables(_section(_readme(), "## Endpoints"))[0]
    assert _first_cell(header) == "Endpoint"
    table = [m.group(1) for row in rows for m in [_ENDPOINT_RE.search(_first_cell(row))] if m]
    assert len(table) == len(rows), "each row of the endpoint table names one endpoint"
    routes = _routes()
    assert len(routes) == len(set(routes)), "a route is mounted twice"
    missing = [r for r in routes if r not in table]
    assert not missing, f"add these to the endpoint table in {README}: {missing}"
    unknown = [r for r in table if r not in routes]
    assert not unknown, f"the endpoint table lists routes serve doesn't have: {unknown}"
    assert len(table) == len(set(table)), "an endpoint is listed twice"


def test_every_route_has_its_own_section() -> None:
    headings = {m.group(1) for line in _readme() if line.startswith("#") for m in _ENDPOINT_RE.finditer(line)}
    missing = [r for r in _routes() if r not in headings]
    assert not missing, f"give each of these its own section in {README}: {missing}"


def _documented_codes() -> set[str]:
    tables = [t for t in _tables(_section(_readme(), "## Conventions")) if _first_cell(t[0]) == "Code"]
    assert len(tables) >= 2, "the error list is two tables: the request errors, then the store and install ones"
    return {code for table in tables for row in table[1:] for code in _CODE_CELL_RE.findall(_first_cell(row))}


def test_every_code_of_the_error_table_is_documented() -> None:
    codes = {row.code for row in _ROWS}
    missing = sorted(codes - _documented_codes())
    assert not missing, f"add these error codes to the error list in {README}: {missing}"


@pytest.mark.source_tree
def test_every_code_serve_raises_itself_is_documented() -> None:
    raised: dict[str, str] = {}
    for path in sorted(SERVE.rglob("*.py")):
        for match in _RAISED_RE.finditer(path.read_text(encoding="utf-8")):
            raised.setdefault(match.group(1) or match.group(2), path.relative_to(SERVE).as_posix())
    assert {"busy", "not_found", "bad_origin", "shutting_down", "too_large"} <= set(raised)
    missing = {code: where for code, where in raised.items() if code not in _documented_codes()}
    assert not missing, f"add these error codes to the error list in {README}: {missing}"


def test_health_lists_the_m2_words_and_the_readme_shows_them_all() -> None:
    words = list(all_capabilities())
    assert {"catalog", "apps", "jobs", "install", "envs", "account"} <= set(words)
    example = "\n".join(_section(_readme(), "### `GET /v0/health`"))
    found = re.search(r'"capabilities": (\[[^\]]*\])', example)
    assert found is not None, "the health example has no capabilities"
    assert json.loads(found.group(1)) == words


M8_WORDS = {"catalog", "apps", "envs", "jobs", "install", "account", "robots", "cameras", "sim", "runs", "stop",
            "park", "drivers", "clips", "publish", "remix", "shutdown"}
REVISION_9_WORDS = M8_WORDS | {"video", "recordings"}
CAMERA_ROLES_WORDS = REVISION_9_WORDS | {"camera_roles"}
API_KEYS_WORDS = CAMERA_ROLES_WORDS | {"api_keys"}
PUBLISH_OWNER_WORDS = API_KEYS_WORDS | {"publish_owner"}
RUN_INPUT_WORDS = PUBLISH_OWNER_WORDS | {"run_input"}
ADDRESS_WORDS = RUN_INPUT_WORDS | {"robots_by_address"}
RELEASE_WORDS = ADDRESS_WORDS | {"release"}
LOWER_KINDS_WORDS = RELEASE_WORDS | {"lower_kinds"}
ROBOT_SETS_WORDS = LOWER_KINDS_WORDS | {"robot_sets"}


def test_health_lists_all_twenty_seven_words_of_the_contract_once() -> None:
    words = all_capabilities()
    assert len(M8_WORDS) == 17 and len(REVISION_9_WORDS) == 19 and len(CAMERA_ROLES_WORDS) == 20
    assert len(API_KEYS_WORDS) == 21 and len(PUBLISH_OWNER_WORDS) == 22 and len(RUN_INPUT_WORDS) == 23
    assert len(ADDRESS_WORDS) == 24 and len(RELEASE_WORDS) == 25 and len(LOWER_KINDS_WORDS) == 26
    assert len(ROBOT_SETS_WORDS) == 27
    assert len(words) == len(set(words)) == 27
    assert set(words) == ROBOT_SETS_WORDS


def test_the_readme_documents_typing_to_a_running_app() -> None:
    text = "\n".join(_readme())
    section = "\n".join(_section(_readme(), "### Typing to a running app"))
    for words in ("`POST /v0/runs/{id}/input`", "input_not_read", "input_full", "MONOROBOT_RUN_INPUT",
                  "`run_input`", ".input.jsonl", "0600"):
        assert words in text, words
    assert "MONOROBOT_RUN_INPUT" in section and "deletes the file" in section


def test_the_readme_documents_the_drivers_own_reason_for_a_failed_lower() -> None:
    park = "\n".join(_section(_readme(), "#### `POST /v0/robots/{id}/park`"))
    for words in ("`info.lower_words`", "again in `lower_words`", '"detail": "ParkFailed: ', "`internal`",
                  "`robot_offline`", "an exception's text"):
        assert words in park, words
    assert "`info.lower_words`" in "\n".join(_section(_readme(), "#### Lowering a set"))
