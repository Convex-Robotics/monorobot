# End-to-end tests

These tests run the real engine (`monorobot serve`) against a fake GitHub and a fake store, with no
hardware and no network. Three parts:

- `fakegh.py`: a fake GitHub over HTTP, with a call log and a proxy that refuses everything, and
  under `/store` a fake of the hosted store: its catalog and its listing calls.
- `store_fixture.py`: the fixture store, real packages signed with real keys, served by fakegh.
- `harness.py` and `conftest.py`: start fakegh and serve as real processes, each serve in a
  sandbox home, and run the stages (`test_w<wave>_*.py`).

## Run

```bash
uv run pytest tests/e2e -q
uv run pytest tests/e2e -q --e2e-keep          # keep homes, logs and the store; the path is printed
```

The suite takes a few minutes. It is not part of `tests/unit tests/integration`.

| Option | What it does |
|---|---|
| `--e2e-require a,b` | These capability words must be present: a stage that needs them fails instead of skipping |
| `--e2e-required-file FILE` | The same, from a file (default `tests/e2e/required.txt`) |
| `--e2e-engine PATH` | Run this `monorobot` as serve (default: the one in this environment) |
| `--e2e-engine-env FILE` | `KEY=VALUE` lines added to serve's environment, over the harness's own |
| `--e2e-real-uv` | Build app environments with the real `uv` instead of the fake one |
| `--e2e-uv-cache DIR` | uv's cache folder (default: under the temp root) |
| `--e2e-keep` | Keep the temp root after the run |
| `--e2e-bundled SUPPORT_DIR` | Run the engine the desktop app set up in this folder instead of this checkout's (see [A bundled engine](#a-bundled-engine)) |

`E2E_TMP=<dir>` puts the temp root under `<dir>` instead of pytest's temp folder.

## The harness

One session builds the fixture store once and starts fakegh once (reset at the start of each
test module). Each stage starts its own serve with the `engine` fixture:

```python
def test_something(engine, fakegh):
    eng = engine(signed_in="e2e-maker")      # or None: signed out
    answer = eng.get("/v0/catalog")          # Response(status, body, headers); also post, patch, delete
    stream = eng.events(["jobs"])            # an EventStream; stream.wait("jobs", where=..., timeout=...)
    calls = fakegh.calls(since_ms)           # what serve asked GitHub
    eng.restart(signed_in=None)              # the same home, signed out
    eng.restart(env={"FAKE_UV_FAIL": "build"})   # the same home, another environment (None removes)
```

For the install and lifecycle stages (`test_w2_*.py`) the engine also has job and app helpers:

```python
    job = eng.install("convex-robotics/wave-hello")   # accepts the sheet's digest, waits for the job
    job = eng.start_job("POST", "/v0/apps/wave-hello/env")
    job = eng.wait_job(job["id"], states={"done", "failed", "cancelled"})   # polls; the job with its log
    eng.confirm(job["id"], accept=True)               # answers the waiting confirmation by its id
    eng.apps()["wave-hello"]["env"]["state"]          # GET /v0/apps, by name
    eng.cli("install", str(mrbot))                    # monorobot in the same sandbox, to its end
    eng.fake_uv_calls()                               # what this serve's fake uv was asked
```

For the run stages (`test_w4_*.py`) it starts and follows runs, and reads the simulated arms:

```python
    run = eng.start_run("sway", "sim-follower-1")          # POST /v0/runs; also={"leader": ...} for a peer
    run = eng.wait_run(run["id"], states={"running"})      # polls; a run that ended returns too
    eng.run_log(run["id"])                                 # its last lines, for a failure's message
    eng.sim_state("sim-follower-1")                        # sim/<id>.json: joints_deg, torque, held
    eng.kill()                                             # SIGKILL serve, as a crash would
    note("Stop: 2.1 ms")                                   # printed in the summary at the end ("e2e notes")
```

For the publish stages (`test_w6_publish.py`) it lays out app folders to publish, and the stages read what GitHub holds:

```python
    eng = engine(signed_in="e2e-maker", token=e2e.store.tokens["e2e-maker-noscope"])   # fewer scopes
    folder = eng.copy_app("publish-me")                     # apps/publish-me -> <home_dir>/robots/publish-me
    other = eng.copy_app("publish-me", as_name="publish-me-2")   # the same app, [project] name changed
    eng.home_dir                                            # serve's HOME: it takes app folders in it only
    status, repo = fakegh.api("/repos/convex-robotics/publish-me", token=token)   # straight to /api, no proxy
    status, data = fakegh.api(".../contents/README.md?ref=main", token=token, raw=True)   # the file's bytes
    fakegh.store_catalog()                                  # what the fake store lists now
    fakegh.store_listing("unavailable")                     # listing calls answer 503 until "live" again
```

What each serve gets:

- `HOME`: a fresh sandbox home under the temp root (`homes/engine-<n>`), and `MONOROBOT_HOME` in it
  (`homes/engine-<n>/.monorobot`). Both are checked to be under the root before serve starts, so serve
  never reaches the real `~/.ssh`. Signed in means `credentials.json` there, written before start.
- `MONOROBOT_SIM_ONLY=1`, the interlock. After the ready line the harness reads `GET /v0/health`: it
  must say `"sim_only": true` (an engine with no `robots` capability may leave the field out), or
  the serve is stopped and the start fails with "serve is not in sim-only mode". `RAS_E2E_HARDWARE=1`
  skips that check, for hardware runs only.
- `MONOROBOT_TEST_SEAMS=1`, which the GitHub and store address overrides need.
- The store and every GitHub address on fakegh: `MONOROBOT_STORE_URL=<fakegh>/store`, the three
  `MONOROBOT_GITHUB_*_URL` and `MONOROBOT_GITHUB_CLIENT_ID=e2e-client`.
- `MONOROBOT_UV`: its own fake `uv` (`<root>/bin/uv-<n>`, see below), unless `--e2e-real-uv`.
- `HTTPS_PROXY`, `HTTP_PROXY` and `ALL_PROXY` point at fakegh's proxy, with
  `NO_PROXY=127.0.0.1,localhost`. Any request that tries to leave the machine is refused and
  recorded, and fails the session at the end.
- No token: `MONOROBOT_GITHUB_TOKEN`, `MONOROBOT_SIGNING_KEY`, `GH_TOKEN`, `GITHUB_TOKEN` and
  `HF_TOKEN` are removed, every other inherited `MONOROBOT_*` variable is dropped, and
  `GH_CONFIG_DIR` is an empty folder. Then `GH_TOKEN`, `GITHUB_TOKEN` and `HF_TOKEN` get harmless
  dummy values on purpose (`gho_e2e_leak`, `hf_e2e_leak`), so the install stage can check that
  serve's child allowlist, not the harness, keeps them from uv.
- `MONOROBOT_USB_WATCH=0` and `MONOROBOT_FAKE_CAMERAS=0`: no serial port and no
  camera. A stage that needs a camera sets `MONOROBOT_FAKE_CAMERAS=1` (`engine(env=...)`) and gets one
  synthetic camera, "Test camera 1". No real camera is ever opened.
- `--clips-dir <root>/clips-<n>` (`eng.clips_dir`) once `monorobot serve --help` lists the option,
  so no clip video lands in a default folder.

A bundled engine's serve (`--e2e-bundled`) gets the same, on top of the variables the app gives
its engine: see [A bundled engine](#a-bundled-engine).

Serve's log is `<root>/logs/serve-<n>.log` and fakegh's is `<root>/logs/fakegh.log`. When a
test fails, the last 80 lines of both are added to its report.

### Stages and capability words

A stage is marked with the health capability words it needs:
`@pytest.mark.requires("catalog")`. When the engine's `GET /v0/health` lacks a word, the stage
is skipped, unless the word is in `required.txt` (or `--e2e-require`): then it fails. Each
wave's last end-to-end package adds that wave's words, so a capability that disappears is
caught.

A word health lists only on some OSes is required only there (`harness.LISTED_ONLY_ON`);
there is none now. Health lists `clips` on every OS once the video
codec is ready, and every serve here runs with `MONOROBOT_FAKE_ENCODER=1`: clips are
a gray H.264 stream made with no codec, and nothing is downloaded or loaded. `video` is listed by
every engine that serves `/v0/video`.

| File | Words | Covers |
|---|---|---|
| `test_w1_foundations.py` | `catalog`, `apps`, `jobs` | Health, request bodies, the error shape, jobs, events and the topic filter, the store's catalog read without the token signed out and signed in, a copy an older engine read with the token dropped, a busy store and offline |
| `test_w2_install.py` | `install`, `envs`, `account` | Sign-in (approved, declined, expired), sign-out, the token for the shell, the install sheet (from the listing and from the package), an install step by step with its environment (wheels only, the engine's constraints, no token reaches uv), when the sheet asks and when it doesn't, a failed environment build, and the real uv (`test_real_env`, only with `--e2e-real-uv`) |
| `test_w2_lifecycle.py` | `install` | Installs that must fail and leave nothing (unsigned, signer changed, damaged, needs a newer engine), a name clash and Replace, a package that asks for more than its listing, cancel and resume, offline, update with one backup, rollback both ways, a running app left alone, an app from a file, uninstall that keeps the data folder |
| `test_w3_robots.py` | `robots`, `cameras`, `sim` | The robot types and their names, the simulated pair added by hand, a rename kept in `robots.json` across a restart, a simulated unplug, a calibration step by step with live ranges, a calibration cancelled, refused or unplugged that keeps the old one, forget, ports, cameras and a camera scan, the catalog for a simulated arm, robots outside the simulated pair refused before anything is reached, and the sim-only interlock (real robots saved earlier stay offline, no camera unless `MONOROBOT_FAKE_CAMERAS` makes one) |
| `test_w4_runs.py` | `runs`, `stop`, `park`, `shutdown` | Wave hello from start to its end, Sway's telemetry and health, Stop at once with the arm holding (the median of three Stops is printed), Keep holding kept across a restart, Lower and release from a work pose, a held arm taken over where it holds, Stop for two arms, the log tail and the run history, runs refused with their reason (the interlock included), shutdown, a Stop during Lower and release (the arm holds where it is), a Stop during the environment step (nothing starts), and Stop under load (20 Teleop runs with an environment build, four camera previews and every run stream; p50 and p99 printed, p99 over 300 ms fails, over 200 ms warns) |
| `test_w4_teleop.py` | `runs` | Teleop on the simulated pair with the leader found by itself, a missing leader, a busy arm, unplugging the follower or the leader during a run, Replay with and without its leader and its data folder kept, a camera the arm doesn't have, an app that crashes, and serve killed during a run (the app ends, the arm holds) |
| `test_w5_first60.py` | `drivers`, `clips` | The robot drivers listed (the SO-101's missing, no family whose driver installs nothing), the SO-101 driver prepared once in its own environment (busy while it builds, a `drivers` event when ready, ready in Teleop's install sheet, never a setup step for the simulated pair), a driver that can't be downloaded (`offline`), the starter pick (Wave hello alone; a pick the engine doesn't know shows as none), a clip of a running synthetic camera (saved in the serve's clips folder and nowhere else, listed, its video served by range and its poster, marked posted and back, deleted with its files), and clips refused (no camera, the run over, a length out of range) |
| `test_w5_recordings.py` | `recordings`, `clips`, `video`, `runs`, `stop`, `envs`, `cameras`, `sim` | Run recordings: a run of the camera app recorded for 2 minutes, with the last 30 s saved at 1:00, a part to "now" read by range during the run, a part and a summary saved after it, each decoded frame by frame with OpenCV's reader and its MP4 boxes read (a keyframe each second); the Recording's fields, the folder's 0700 and 0600, the backup and search mark, the size per minute and the recorder child's CPU; the events' order against the run's; the cap, the next run and the retention with short test values (`MONOROBOT_RECORDING_CAP_S`, `_KEEP_S`), a deletion due while serve is down done at its next start; the Stop with recording on and with a recorder that hangs (p50, p95, p99 and max printed, p99 over 300 ms fails); runs stopped as they start, each followed at once by the next (serve never opens the camera itself); a Stop then a run at once still deleting the unsaved recording; and the recorder child fed noise at 10 a second (its CPU and its size at their worst). The stages marked `openh264` load the real library (below) |
| `test_w6_publish.py` | `publish`, `remix` | The publishing key made in the serve's own `~/.ssh` and put on the account (`scope_missing` and `needs_upload` without the key scope; the real `~/.ssh` only listed, never changed), the publish check in the order serve's README lists its lines (a missing description warns, a folder outside the home is refused, offline it is not ready), an app published and listed in the store and then published once only, a listing the store can't take (done, not listed), the wizard's "Private" (not listed) and My apps with both, `list_private: true` refused before any job, make public, remove (the release and the installed copy stay), refusals for anyone but the owner (an organization's listing goes to the store, which refuses), a remix that credits its original, apps the store doesn't list (shared with me, my own) installed from their repo and updated from its releases, store images kept once read and an icon over 2 MB left out, sign-out keeping the key unless asked and deleting only the key monorobot made, and no token sent anywhere but GitHub's API (the store's calls carry its own sessions) |
| `test_acc1_signed_out.py` | `catalog`, `install`, `runs`, `sim` | Accounts, signed out of GitHub on a store set up for it (Wave hello made public with `POST /_control/make-public`): the catalog read anonymously, a private listing's sheet saying `private` and its install refused with `app_private` before any job or download, a public app previewed, installed, run on the simulated pair, updated while GitHub rate-limits every signer key lookup (the kept copy of the keys checks it) and uninstalled, and no call carrying a token |

A simulated arm's first run compiles Python's caches for its driver (numpy, scipy, ikpy), which
can take longer than a stage gives a run to start, so the `test_w4_*` and `test_w5_*` modules load that code once per
session in a sandboxed child first (`Harness.warm_sim`).

The clip stages encode with the fake encoder (`MONOROBOT_FAKE_ENCODER=1`), on every OS. A clip
refused with `clips_unavailable` fails the stage: `clips` is a required word.

### The real encoder and the hooks

The recording stages have legs that load the real OpenH264 library: the two-minute recording
(`[openh264]`) and the recorder child on noise. The library is the `MONOROBOT_OPENH264` the session
was started with, the pinned file (it is checked against this platform's pin, so a leg never loads
another); the harness reads it once and gives it by name to those legs' serve, with
`MONOROBOT_FAKE_ENCODER=0`. Without it the legs skip, and with `RAS_REQUIRE_OPENH264=1` they fail.
Nothing in the suite downloads it: engine CI's e2e job fetches it in one step before
the suite, as `test.yml` does.

```bash
MONOROBOT_OPENH264=/path/to/libopenh264-2.7.0-mac-arm64.dylib uv run pytest tests/e2e/test_w5_recordings.py -q
```

On the Mac the recorder child's CPU is held to 10 % of one core at 10 pictures a second
with the real library; elsewhere, and with the fake encoder, the number is printed
in the summary only (on Linux a separate Linux check decides). The synthetic camera's pattern is an
easy scene, so the noise stage is the one that checks the budget.

`engine(hooks={"recorder": "tests.e2e.recorder_hang"})` runs serve through `serve_hooks.py`, which
swaps the recorder child for a module of this suite before the command line starts: `ServeDeps`
takes no environment variable, so this is how a real serve gets a recorder that hangs. A bundled
engine takes no hooks.

The publish stages publish only to fakegh, from copies of `apps/publish-me/` and `apps/publish-media/`
in the maker's sandbox home. They share one maker, a serve signed in as `e2e-maker` with its
publishing key set up; a stage that needs an app an earlier one published publishes it itself
when it runs alone. Every listing goes to fakegh's fake store and is in its catalog at once. The
store images are written at run time with `store_fixture.make_png(width, height, seed)`, so no
binary is kept in the repo.

Every stage runs under the sim-only interlock. So the robots stage that adds a robot by its address, a
robot computer or a USB port checks the interlock's answer (`409 robot_not_runnable`, "sim only")
and that nothing was reached. What serve does with those when the interlock is off is checked
with fake ports, fake servos and a local listener, in process, by
`tests/integration/test_serve_robots.py`.

## The fake uv

`fake_uv.py` answers exactly the uv commands `monorobot/packaging/envs.py` sends, so app
environments build in a moment with no network:

| Command | Does |
|---|---|
| `--version` | prints `uv 0.13.0 (fake)` |
| `venv <env>` | makes `<env>/bin/python` (a `/bin/sh` wrapper that runs the harness interpreter), `python3`, `python3.12` and a `pyvenv.cfg` with `fake-uv = true` |
| `pip install --python <env>/bin/python ...`, `pip sync` | installs nothing; appends the requirement lines (of each `-r` file, each `-e`, each argument) to `<env>/fake-uv-requirements.txt` |
| `pip list --python <env>/bin/python --format json` | monorobot and the recorded requirements, as uv's JSON |
| `python find` | the harness interpreter |

Anything else exits 2 with "fake uv: unsupported: <args>". An env's Python runs the harness
interpreter as it is, except that `-c` code made only of `import` lines naming a module the
harness doesn't have (the SO-101 driver, `lerobot`) is answered as installed.

Serve hands uv only its allowlisted environment, so each serve gets its own wrapper,
`<root>/bin/uv-<n>`, with the interpreter (`FAKE_UV_PYTHON`), its call log
(`<root>/logs/fake-uv-<n>.log`: each call's `argv` and the names, never the values, of its
environment) and these switches written in. A stage sets them in the engine's environment
(`engine(env=...)`, `restart(env=...)`) and the wrapper picks them up at the next start:

| Switch | Effect |
|---|---|
| `FAKE_UV_DELAY_S=<s>` | `pip install` and `pip sync` sleep first (a SIGTERM ends them) |
| `FAKE_UV_FAIL=network` | they print uv's own text for a failed download and exit 2 (`env_failed`, reason `network`) |
| `FAKE_UV_FAIL=build` | they fail and exit 1 (`env_failed`, reason `other`) |
| `FAKE_UV_STRICT=1` | a requirement the harness interpreter can't import fails the install, and the env's Python imports for real |

`bin/uv` is the one entry point: `FAKE_UV_PYTHON=$(which python3) tests/e2e/bin/uv --version`.

### The real uv

`--e2e-real-uv` builds environments with the uv on the `PATH` instead. fakegh's proxy then
tunnels to the package index, `pypi.org` and `files.pythonhosted.org` on port 443, and to
nothing else; each tunnel is recorded as allowed, never as an escape. A bundled engine's real-uv
lane tunnels to nothing (see [A bundled engine](#a-bundled-engine)). Only `test_real_env`
needs it: it installs Wave hello with no robot driver (`MONOROBOT_ENV_NO_ROBOT_EXTRAS=1`), checks
that the env imports monorobot and holds one OpenCV at most, then switches the proxy off and
rebuilds the env from the uv cache alone. It downloads monorobot's own dependencies once:

```bash
uv run pytest tests/e2e -q --e2e-real-uv -k real_env
```

## A bundled engine

`--e2e-bundled <support dir>` runs every stage on the engine the desktop app set up, instead of
this checkout's: the app's own Python, the monorobot wheel it carries and the wheels beside it.
`<support dir>` is the app's Application Support folder after a sandboxed launch of a built app
that carries the engine: `$S/Library/Application Support/ai.convexrobotics.robotappstore`, where
`$S` is the sandbox's `HOME`. The desktop app's test scripts make one: a sandboxed launch with
the store server at a dead port. This account's own folder,
`~/Library/Application Support/ai.convexrobotics.robotappstore`, is refused, and a folder with no
usable engine is a usage error before any test runs.

```bash
SUPPORT="$S/Library/Application Support/ai.convexrobotics.robotappstore"
uv run pytest tests/e2e -q --e2e-bundled "$SUPPORT"
uv run pytest tests/e2e -q --e2e-bundled "$SUPPORT" --e2e-real-uv -k real_env
```

The engine is the folder `engine/current` names when the session starts. It is read once, so an
engine set up later can't take its place during a run. Serve is `<engine>/bin/python -m
monorobot serve --port 0`, and its environment is built in this order, a later value winning:

1. From the harness's own environment, only what the app passes to its engine: `PATH` (without
   this checkout's `.venv/bin`), `USER`, `LOGNAME`, `SHELL`, `TERM`, `TMPDIR`, `TZ`, `LANG`,
   `LC_*`, `SSL_CERT_FILE` and `SSL_CERT_DIR`. Never another Python's settings: no `PYTHON*`,
   `UV_*`, `VIRTUAL_ENV` or `CONDA*`.
2. `engine.env`'s variables, read as text and never run: its `export NAME='value'` lines and
   its plain `export A=x B=y` line (`MONOROBOT_UV`, `MONOROBOT_PYTHON`, `MONOROBOT_ENGINE_WHEEL`,
   `MONOROBOT_ENGINE_ID`, `UV_PYTHON_INSTALL_DIR`, `UV_PYTHON_DOWNLOADS`, `UV_PYTHON_PREFERENCE`,
   `UV_NO_CONFIG`). Its default for `UV_CACHE_DIR` needs a shell and is skipped; any other line
   that needs a shell fails the run. Then the Python settings the app adds: `PYTHONUNBUFFERED`,
   `PYTHONFAULTHANDLER`, `PYTHONNOUSERSITE` and `NO_COLOR`.
3. The harness's own, as for any serve: the sandbox homes, the interlock, the GitHub seam, the
   proxies, `UV_CACHE_DIR`, no token. `MONOROBOT_ENGINE_SOURCE` is not set, so app environments
   install the bundled engine's wheel.

`MONOROBOT_UV` is the serve's fake uv, run by the bundled engine's Python, so every app run uses
the bundled engine's code. With `--e2e-real-uv` it is the bundled uv,
`MONOROBOT_ENV_NO_ROBOT_EXTRAS=1` is set, and fakegh's proxy tunnels to nothing, not even the
package index. `test_real_env` then also checks that the environment holds the bundled wheel
(`engine_source` `wheel`, the bundled engine id) and that no request tried to leave the machine:
every package came from the wheels beside the engine.

Each start reads the engine's health before a stage gets it, and stops the engine unless health
says `"sim_only": true` (`RAS_E2E_HARDWARE` doesn't change that), names the engine id and the
version in `.ready`, and lists every capability word serve's README lists (see `capabilities` under GET /v0/health) that this computer has
(every one, `video` included). Every such word is required as well, so no
stage can skip for a missing one. The summary at the end ("e2e notes") names the
engine.

## fakegh: a fake GitHub over HTTP

`fakegh.py` is a small web server (standard library only) that answers the GitHub calls
the engine makes. It serves everything from one port on `127.0.0.1`:

| Path | Stands in for |
|---|---|
| `/api` | `api.github.com`: user, accounts, repos, contents, releases, release assets, signing keys, org members, and the writes below |
| `/web` | `github.com`: `<login>.keys`, release downloads (public repos only), the device login |
| `/raw` | `raw.githubusercontent.com` (public repos only) |
| `/uploads` | `uploads.github.com`: release asset uploads |
| `/cdn` | the storage behind release downloads: `Range`, `ETag`, `If-Range`; refuses a request that carries `Authorization` |
| `/_control` | the test's handle (below) |

A private repo is visible to its owner, the members of its owner organization and its
collaborators, and only with a token that has the `repo` scope. Everyone else gets 404.

It also works as a proxy that refuses everything: point `HTTPS_PROXY`, `HTTP_PROXY` and
`ALL_PROXY` at it (with `NO_PROXY=127.0.0.1,localhost`) and any request for another host is
answered 403 and recorded in the escapes list. `--allow-host a,b` (the real-uv lane only) is
the one exception: a `CONNECT` to exactly those hosts on port 443 is tunnelled and recorded as
allowed.

### Start it

```bash
uv run python -m tests.e2e.fakegh --state "$(mktemp -d)"
```

It prints `FAKEGH_READY <port>` when it listens, logs one line per request on stderr, and
exits when its stdin closes. In a test, `FakeGH(state_dir).start()` runs it on a thread.

### State folder

fakegh reads the folder on every request. `GHState` writes one from Python.

| Path | What |
|---|---|
| `accounts.json` | `{"users": {"<login>": {"id", "name", "keys", "signing_keys"}}, "orgs": {"<login>": {"id", "members", "public_members"}}}` |
| `tokens.json` | `{"<token>": {"login", "scopes"}}`. Only these tokens work |
| `device.json` | `{"login", "mode", "polls_before_ok", "token"}`; mode is `ok`, `deny`, `expire` or `pending` |
| `repos/<owner>/<repo>/repo.json` | `{"private", "default_branch", "collaborators", "topics", "archived"}`, and `fork`, `parent`, `pushed_at` for what fakegh made |
| `repos/<owner>/<repo>/files/<branch>/<path>` | file contents per branch (a `/` in a branch name is `%2F`) |
| `repos/<owner>/<repo>/refs.json` and `objects/<sha>/` | where each branch started, and the files of each sha fakegh handed out |
| `repos/<owner>/<repo>/releases/<tag>/release.json` and `assets/` | a release and its files (one made through the API: `releases/<id>/`) |
| `store/catalog.json` | what the fake store lists (`monorobot-catalog/1.0`); `GHState.store_catalog(doc)` writes it |
| `staged/<id>/stage.json` and `release/` | a version that `POST /_control/publish` releases later |

`collaborators` is a list of logins (read access) or `{"<login>": "read" | "write" | "admin"}`.
A token entry may add `"read_only": true` (it never writes) and `"owners": ["<owner>"]` (a
fine-grained token: it reads every repo of those owners and no other private one).
Owner names and repo names match in any case, as on GitHub. A snapshot is taken at start.

Repo files (`/raw` and the contents API) and the fake store's catalog are served with
`https://github.com/` replaced by fakegh's own `/web` base. So a catalog written for github.com,
before fakegh picked its port, links release downloads that fakegh answers. Release assets are
served as they are.

### Control

| Call | Does |
|---|---|
| `GET /_control/info` | the base URL of each area |
| `GET /_control/calls?since=<ms>` | the call log: `{seq, ts, method, area, path, auth, status, range}`. `auth` is the login, `"session:<login>"` for a fake store session, `"invalid"` or `null`, never a token. `since` is inclusive |
| `POST /_control/calls/reset` | empties the call log |
| `POST /_control/reset` | puts the snapshot back and clears every switch, the fake store's sessions and the call log (escapes are kept) |
| `POST /_control/offline {"on"}` | closes every non-control connection with no answer |
| `POST /_control/ratelimit {"prefix", "count"}` | the next `count` requests whose path starts with `prefix` (default `/api/`) get 403 with rate-limit headers. A negative count lasts until cleared; 0 clears |
| `POST /_control/throttle {"bytes_per_s"}` | slows the CDN; 0 turns it off |
| `POST /_control/device {"mode", "login", "polls_before_ok"}` | changes the device login |
| `POST /_control/publish {"key", "version"}` | moves a staged version into its repo's releases and, when it is listed, into the fake store's catalog, which gets a new ETag. A version staged with no listing (`GHState.stage(..., catalog_app=None)`) leaves the catalog alone |
| `POST /_control/catalog-patch {"key", "set"}` | merges `set` into one app entry of the fake store's catalog (a null value removes that field; `versions` can't be patched), which gets a new ETag: a moderator's edit, such as the starter pick |
| `POST /_control/make-public {"key"}` | makes the app's repo public and drops `"private"` from its versions in the fake store's catalog and in its staged versions |
| `GET /_control/store`, `POST /_control/store {"listing"}` | `{"listing", "catalog"}`; `listing` is `live` (the default: listings are listed), `held` (every listing held for review, `202`) or `unavailable` (listing and removal calls answer `503`). A reset puts `live` back |
| `POST /_control/repo {"owner", "repo", "private"}` | makes a repo private or public |
| `GET /_control/escapes` | every refused outbound request |
| `GET /_control/proxy` | `{"allow", "hosts", "allowed"}`: whether the `--allow-host` hosts are tunnelled, which, and every tunnel opened (kept across a reset, like escapes) |
| `POST /_control/proxy {"allow"}` | `false` refuses the `--allow-host` hosts too (an offline rebuild); a reset allows them again |

### Writes

The calls `monorobot push`, `store publish`, `store remove`, the publishing key and the account
routes make, as GitHub answers them:

| Call | Does |
|---|---|
| `POST /user/repos`, `POST /orgs/{org}/repos` | a new repo (`auto_init` commits a README to `main`); `422` when the name is taken; `404` for an organization you are not a member of |
| `PATCH /repos/{o}/{r}` | `private`, `description`; needs admin |
| `GET`, `PUT /repos/{o}/{r}/topics` | `{"names"}`, replaced as a whole |
| `GET /user/repos?affiliation=&visibility=&per_page=&page=` | the user's repos by name, with a `Link` header for the next pages |
| `GET /repos/{o}/{r}/git/ref/heads/{b}`, `POST /repos/{o}/{r}/git/refs`, `PATCH /repos/{o}/{r}/git/refs/heads/{b}` | branches; a sha is the hash of a branch's files, so a branch can be made from any sha fakegh handed out. An empty repo is `409` |
| `PUT /repos/{o}/{r}/contents/{path}` | one file on a branch; updating needs the file's current `sha` (`422` without it, `409` when stale) |
| `POST /repos/{o}/{r}/releases`, `PATCH`, `DELETE /repos/{o}/{r}/releases/{id}`, `DELETE /repos/{o}/{r}/releases/assets/{id}` | releases: a draft owns no tag (its downloads say `untagged-...`) until `draft: false`; a published tag is taken once (`422`) |
| `POST /uploads/repos/{o}/{r}/releases/{id}/assets?name=` | the raw body; `411` without `Content-Length`, `422` for a name the release has. Every asset lists its `digest` (`sha256:<hex>`), as GitHub does |
| `POST /user/ssh_signing_keys` | needs the `admin:ssh_signing_key` scope, else GitHub's `404`; `422` for a key already there. The key then shows in `GET /users/{login}/ssh_signing_keys` and on `/web/<login>.keys` |

A write needs a token with the `repo` scope (`public_repo` will do for a public repo) and the
owner, a member of the owning organization or a collaborator with push (admin to change
visibility). Anyone else gets `404` on a private repo and `403` on a public one; no token is `401`.

### The fake store

Under `/store`, fakegh answers what the engine asks the hosted store, from `store/catalog.json`:

| Call | Does |
|---|---|
| `GET /store/v1/catalog` | the catalog, public, with an `ETag` (a `304` to `If-None-Match`) |
| `POST /store/v1/auth/github {"github_token"}` | a session for a token fakegh knows (`401 github_rejected` otherwise); the token is never logged |
| `POST /store/v1/auth/logout` | ends the session (`204`) |
| `POST /store/v1/listings` | lists one version for the owner or a member of the owning organization (`403 forbidden` otherwise), signed only (`422 listing_refused`); `201` listed, `200` already listed with the same bytes, `409 conflict` for other bytes |
| `DELETE /store/v1/listings/{handle}/{app}[/{version}]` | takes it out for the owner, a member or the signer; `404 not_found` when nothing is listed |
| any `/store/v1/orgs/...` | `404 not_found`: the fake store holds no organization |

### Pointing the engine at it

The engine reads loopback overrides for the GitHub hosts and the store: `MONOROBOT_GITHUB_API_URL=<url>/api`,
`MONOROBOT_GITHUB_WEB_URL=<url>/web`, `MONOROBOT_GITHUB_UPLOAD_URL=<url>/uploads` and
`MONOROBOT_STORE_URL=<url>/store`. They count only with `MONOROBOT_TEST_SEAMS=1`: without it the
engine ignores them, logs one warning, and talks to the real GitHub and store. Release
asset redirects point at `<url>/cdn`, which is plain `http` on `127.0.0.1`.

## The fixture store

`store_fixture.py` builds the store every test uses into a fakegh state folder:

```bash
uv run python -m tests.e2e.store_fixture --state "$(mktemp -d)" --profile full
```

It prints a StoreInfo as JSON: the tokens and logins, where the fake store's catalog is, and each
fixture with what it is for and the error code it is meant to produce. `--profile ui` gives
the same apps with longer descriptions, for screens. In Python: `build_store(state_dir)`.

Every package is built by monorobot's own `build_mrbot` from `apps/<folder>/`, signed with a
real ed25519 key made by `ssh-keygen` into `<state>/keys/`, released on fakegh and listed the
way `monorobot push` lists it, with push's own `catalog_version_entry`, in the fake store. Two
builds give the same catalog, byte for byte. The fixtures are listed private (as older engines
listed private apps while the store was private), unless written.

Accounts (fakegh accepts only these tokens). Each token is token-shaped, 20 to 255 printable ASCII
characters with no space, so the same token passes on `ras-server` too:

| Login | Token | Access |
|---|---|---|
| `e2e-maker` | `gho_e2e_maker_0000000000` | Member of `convex-robotics` (every repo); scopes `repo admin:ssh_signing_key`. Signs every `convex-robotics` fixture |
| `e2e-maker` | `gho_e2e_maker_noscope_00` | The same account, scope `repo` only |
| `e2e-friend` | `gho_e2e_friend_000000000` | Can see nothing private |
| `e2e-collab` | `gho_e2e_collab_000000000` | Read collaborator on `convex-robotics/teleop` |
| `other-maker` | `gho_other_maker_00000000` | Owns `other-maker/*` |

Apps (`convex-robotics` unless written; private unless written).

| App | Versions | What it declares or does | Meant to produce |
|---|---|---|---|
| `wave-hello` | 0.1.0; 0.2.0 staged ("Waves both ways.") | follower; camera optional; waves for 2 s, then ends; `pick: "starter"` | |
| `teleop` | 0.1.0 | follower; `also_uses` leader, required; copies the leader as it reads it, no glide (the e2e test of the follower driver's start cut) | |
| `replay` | 0.1.0 | follower and `lynxmotion_al5d`; leader optional; `filesystem_write: ["app_data"]`; writes `e2e.txt` in its data folder, then ends | |
| `wave-when-seen` | 0.1.0 | camera required | `no_camera` |
| `sway` | 0.1.0 | sways the base 10 degrees each way until stopped | |
| `oops` | 0.1.0 | raises `RuntimeError("e2e crash")` after 20 ticks | `app_error` |
| `net-gpu` | 0.1.0 | `network: true`, `gpu: "optional"` | |
| `bulky` | 0.1.0 | 4 MB of seeded random bytes in `modules/blob.bin` | |
| `legacy` | 0.1.0 | listing without `permissions`, `devices`, `weights_download`, `also_uses` | |
| `perm-drift` | 0.1.0 | the package says `network: true`, the listing says false | `permissions_changed` |
| `tampered` | 0.1.0 | the listing's `sha256` is of other bytes | `damaged_download` |
| `unsigned` | 0.1.0 | no signature, listed with no `sig_url` and no `signed_by` | `not_signed` |
| `signer-changed` | 0.1.0 signed, 0.2.0 unsigned (latest) | | `signer_changed` |
| `needs-newer` | 0.1.0 | `compat.monorobot` `>=99.0` | `needs_update` |
| `other-maker/wave-hello` | 0.1.0 | public, signed by `other-maker` | `name_clash` |
| `other-maker/secret-arm` | 0.1.0; 0.2.0 staged ("Second version.") | not listed; `e2e-maker` is a collaborator | |

Release `0.2.0` of Wave hello goes live with `POST /_control/publish {"key":
"convex-robotics/wave-hello", "version": "0.2.0"}`, and is listed then. Release `0.2.0` of Secret
arm goes live the same way, in its repo only: the store doesn't list the app, so its update comes
from the repo's releases. The packages with one defect share `apps/plain/`; the builder names them.

`apps/publish-me/` and `apps/publish-media/` are not in the store: the publish stages copy them into a
sandbox home and publish them. `make_png(width, height, seed)` writes a real PNG of seeded random
pixels, the same bytes each time; its size follows the area (1024 by 1024 is over 2 MB).

## In CI

`.github/workflows/e2e.yml` runs this suite with the fake `uv`:

| Job | Runner | When |
|---|---|---|
| `e2e` | `ubuntu-22.04` | Pull requests to `main` and pushes to `main`, unless only `*.md` or `docs/` changed |
| `e2e-macos` | `macos-14` | Only by hand: Actions, e2e, Run workflow. macOS minutes count ten times |

Each job installs `uv sync --locked --extra dev --extra camera` (on Linux after the system libraries of
`test.yml`; `--locked` fails when `uv.lock` does not match `pyproject.toml`), then runs `uv run pytest tests/e2e -q --e2e-keep` with `E2E_TMP` under the
runner's temp folder. A job stops after 30 minutes (the recording stages take about 10).

- **The real encoder.** The `e2e` job fetches the pinned OpenH264 library before the suite, with
  `scripts/fetch_openh264.py` as `test.yml` does, and sets `MONOROBOT_OPENH264` and
  `RAS_REQUIRE_OPENH264=1`, so the recording stages' real-encoder legs run and can't skip. The
  `e2e-macos` job fetches nothing: those legs skip there.

- **No secret** reaches either job: every listing goes to fakegh's fake store.
- **On a failure**, the job uploads the `logs/` folder of the temp root (serve, fakegh and the
  fake `uv`) as `e2e-logs-ubuntu` or `e2e-logs-macos`, kept 7 days. Never the fixture store:
  it holds the fixture signing keys.
- **Never in CI:** the real-uv lane (`--e2e-real-uv`), a bundled engine (`--e2e-bundled`), the
  live check against the real store, and anything that needs hardware. They run by hand: on a
  Mac, and on a Linux machine (Ubuntu 22.04) in a separate build account, with no device of the
  machine reachable; the hardware checks are run by a person with the robots.
