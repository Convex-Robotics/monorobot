"""Fixtures and options for the end-to-end tests (see README.md and harness.py).

``e2e`` is the session's ``Harness``, started on first use; ``engine`` starts serves that are stopped after
the test; ``@pytest.mark.requires(*words)`` skips a test, or fails it when required, if health lacks a capability.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from tests.e2e.harness import (
    NOTES,
    REQUIRED_FILE,
    TAIL_LINES,
    BundledEngine,
    Harness,
    Options,
    not_listed_here,
    note,
    tail,
)

HERE = Path(__file__).resolve().parent

_harness: Harness | None = None
_engines_before: dict[str, int] = {}


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("e2e", "end-to-end tests (tests/e2e)")
    group.addoption("--e2e-require", default="", metavar="WORDS",
                    help="comma list of capability words whose stages must run (a skip fails)")
    group.addoption("--e2e-required-file", default=str(REQUIRED_FILE), metavar="FILE",
                    help="capability words that must be present, one per line (default: tests/e2e/required.txt)")
    group.addoption("--e2e-engine", default="", metavar="PATH",
                    help="the monorobot executable to run as serve (default: this environment's)")
    group.addoption("--e2e-engine-env", default="", metavar="FILE",
                    help="KEY=VALUE lines added to the engine's environment")
    group.addoption("--e2e-real-uv", action="store_true", default=False,
                    help="build app environments with the real uv instead of the fake one")
    group.addoption("--e2e-uv-cache", default="", metavar="DIR",
                    help="uv's cache folder (default: under the temp root)")
    group.addoption("--e2e-keep", action="store_true", default=False,
                    help="keep the temp root (homes, logs, fixture store) after the run")
    group.addoption("--e2e-bundled", default="", metavar="SUPPORT_DIR",
                    help="run the engine the desktop app set up in this Application Support folder "
                         "(<support>/engine/current), with every capability word required")


def pytest_configure(config: pytest.Config) -> None:
    bundled = str(_option(config, "--e2e-bundled", "") or "")
    if bundled:
        if _option(config, "--e2e-engine", ""):
            raise pytest.UsageError("--e2e-bundled runs the bundled engine: leave out --e2e-engine")
        try:
            BundledEngine.find(Path(bundled))
        except ValueError as exc:
            raise pytest.UsageError(f"--e2e-bundled: {exc}") from exc
    config.addinivalue_line("markers", "e2e: end-to-end tests against fakegh and a real serve (tests/e2e)")
    config.addinivalue_line(
        "markers", "requires(*words): skip unless the engine's health lists these capabilities (fail if required)",
    )


def _option(config: pytest.Config, name: str, default):
    # This conftest's options exist only when pytest was started on tests/e2e (or a path in it).
    return config.getoption(name, default=default)


def _options(config: pytest.Config) -> Options:
    def path(name: str) -> Path | None:
        value = str(_option(config, name, "") or "")
        return Path(value).expanduser().resolve() if value else None

    return Options(
        require=tuple(w.strip() for w in str(_option(config, "--e2e-require", "")).split(",") if w.strip()),
        required_file=path("--e2e-required-file") or REQUIRED_FILE,
        engine=str(_option(config, "--e2e-engine", "") or ""),
        engine_env=path("--e2e-engine-env"),
        real_uv=bool(_option(config, "--e2e-real-uv", False)),
        uv_cache=path("--e2e-uv-cache"),
        keep=bool(_option(config, "--e2e-keep", False)),
        bundled=path("--e2e-bundled"),
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if HERE in Path(str(item.fspath)).resolve().parents:
            item.add_marker(pytest.mark.e2e)


@pytest.fixture(scope="session")
def e2e(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    global _harness
    options = _options(request.config)
    base = os.environ.get("E2E_TMP", "")
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="e2e-", dir=base))
    else:
        root = tmp_path_factory.mktemp("e2e")
    harness = Harness(root, options)
    _harness = harness
    try:
        yield harness
        escapes = harness.fakegh.escapes()
    finally:
        _harness = None
        if options.keep:
            print(f"\ne2e: kept {harness.root}")
        harness.close()
    if escapes:
        lines = "\n".join(f"  {e['method']} {e['target']}" for e in escapes)
        pytest.fail(f"requests tried to leave the machine through fakegh's proxy:\n{lines}", pytrace=False)


@pytest.fixture
def fakegh(e2e: Harness):
    return e2e.fakegh


@pytest.fixture
def engine(e2e: Harness):
    started = []

    def start(*, signed_in: str | None = None, env: dict[str, str] | None = None, token: str | None = None,
              hooks: dict[str, str] | None = None):
        eng = e2e.engine(signed_in=signed_in, env=env, token=token, hooks=hooks)
        started.append(eng)
        return eng

    try:
        yield start
    finally:
        e2e.close_streams()
        for eng in started:
            eng.stop()


@pytest.fixture(scope="module", autouse=True)
def _fresh_fakegh():
    if _harness is not None:
        _harness.fakegh.reset()


@pytest.fixture(autouse=True)
def _requires(request: pytest.FixtureRequest) -> None:
    marker = request.node.get_closest_marker("requires")
    if marker is None:
        return
    harness: Harness = request.getfixturevalue("e2e")
    words = [str(word) for word in marker.args]
    have = harness.capabilities()
    missing = [word for word in words if word not in have]
    if not missing:
        return
    must = sorted(set(missing) & harness.required)
    if must:
        pytest.fail(f"the engine lacks required capabilities: {', '.join(must)}", pytrace=False)
    why = "; ".join(not_listed_here(word) or f"the engine has no {word} yet" for word in missing)
    if any(not_listed_here(word) for word in missing):
        note(f"{request.node.name} skipped: {why}")
    pytest.skip(why)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    _engines_before[item.nodeid] = len(_harness.engines) if _harness is not None else 0


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report = outcome.get_result()
    harness = _harness
    if not report.failed or harness is None:
        return
    engines = harness.engines[_engines_before.get(item.nodeid, 0):] or harness.engines[-1:]
    for engine in engines:
        report.sections.append((f"serve-{engine.n}.log (last {TAIL_LINES} lines)", tail(engine.log_path)))
    report.sections.append((f"fakegh.log (last {TAIL_LINES} lines)", tail(harness.fakegh.log_path)))


def pytest_terminal_summary(terminalreporter) -> None:
    if NOTES:
        terminalreporter.section("e2e notes")
        for line in NOTES:
            terminalreporter.write_line(line)
