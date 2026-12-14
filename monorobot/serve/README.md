# monorobot serve

`monorobot serve` is the local engine service the Robot App Store desktop app talks to. It is open, like the
rest of monorobot, so anyone can see what reaches their robot and build another front end on it.

This is API v0: health, the store catalog and its store images, installing, updating, going back a version and
uninstalling apps, their Python environments, jobs, the GitHub account, robots and their cameras, runs and Stop,
robot drivers, clips of a run's camera, publishing and remix, and an events stream. Later versions add to it on the
same paths.

It uses only the Python standard library. No extra to install.

## Run it

```bash
monorobot serve
python -m monorobot serve     # the same; the desktop app's bundled engine starts it this way
```

It listens on `127.0.0.1` only, on a free port, and prints one line on stdout:

```
MONOROBOT_SERVE_READY <port> <token>
```

Logs go to stderr. Before that line, serve loads NumPy and, when its Python has it, OpenCV, so the first camera
preview, clip or simulated park never holds serve up while macOS checks a new library (a Stop could come then). A
missing or broken OpenCV is logged once and changes nothing else. Then, from another terminal:

```bash
curl -H "Authorization: Bearer <token>" http://127.0.0.1:<port>/v0/catalog
```

| Option | What it does |
|---|---|
| `--port N` | Use this port instead of a free one |
| `--allow-origin ORIGIN` | Also accept browser requests from this origin, such as a UI dev server (`http://localhost:1420`). Only origins on this computer: `http(s)://localhost`, `http(s)://127.0.0.1` or `tauri://localhost`, with any port. Repeat for more |
| `-v`, `--verbose` | Log every request (method, path, status and time; never a body or a header) |
| `--shell-key-stdin` | Read the desktop shell's key from the first line of stdin. The shell-only paths then also need it (see "Security"). The desktop app always starts serve this way |
| `--clips-dir PATH` | Save clips in this folder (see "Clips"), made 0700 when missing. A leading `~` is your home folder. The desktop app passes `~/Movies/Robot App Store`. Default: `~/.monorobot/clips` |

### How long it runs

- **Started by an app** (stdin is a pipe or a socket): serve exits as soon as stdin closes. The desktop app
  holds the other end, so serve never outlives it, even when the app crashes. Whatever is written to stdin is
  ignored. A non-blocking pipe works too: an empty pipe is not a closed one.
- **With `--shell-key-stdin`**, the first line on stdin is the shell key: 43 URL-safe characters, new at each
  launch. Serve reads exactly that line before anything else, and keeps the key in memory only: never in
  `serve.json`, the environment or a log. Without a good line within 10 seconds (or when stdin closes first),
  serve exits with code 1 and never prints the ready line. After the line, stdin is the lifeline as above.
- **In a terminal**, or with stdin from `/dev/null`: serve runs until Ctrl+C.
- SIGTERM, SIGINT and SIGHUP stop it cleanly in every case, and so does `POST /v0/shutdown` (from the desktop
  shell). Open event streams get a `stopping` event and close with code 1001.
- However it stops, serve first stops every run safely (each robot latched where it is and holding, see
  "Stopping a run") and cancels every park, and waits up to 7 seconds for the apps to end.

Exit code 0 after a clean stop, 1 when it can't start (port in use, bad `--allow-origin`, no good shell key, a
`--clips-dir` that is a file).

### serve.json

While it runs, serve writes `~/.monorobot/serve.json`, readable by you only (0600):

```json
{"url": "http://127.0.0.1:52011", "port": 52011, "token": "...", "pid": 4242,
 "api": "v0", "version": "0.5.3", "started_at": 1791800000}
```

It is removed on exit, unless a newer serve has replaced it. A file left by a serve that was killed is simply
overwritten by the next one.

## Security

Every request passes the same checks, in this order, before anything else happens:

1. **Host.** The `Host` header must be exactly `127.0.0.1:<port>`. A web page that points its own domain at
   127.0.0.1 (DNS rebinding) still sends its domain here, so it is refused: `403 bad_host`.
2. **Origin.** Browsers send `Origin`. When present, it must be an allowed origin: `tauri://localhost` (the
   desktop app) and any `--allow-origin`. Anything else, including `null`, is refused: `403 bad_origin`.
   Requests without `Origin` (the desktop shell, curl) pass this check.
3. **Token.** `Authorization: Bearer <token>`, compared in constant time: `401 unauthorized`. The token is
   random per launch (32 bytes) and is never read from the URL.
4. **Shell key**, on the shell-only paths only, when serve was started with `--shell-key-stdin`:
   `X-Shell-Key: <key>`, compared in constant time, checked after the route is known and before the body is
   read: `401 unauthorized` without it or with another key. The shell-only paths are those only the desktop
   shell may call, never its window: `POST /v0/account/token`, `POST /v0/runs/{id}/stop`, `POST /v0/stop` and
   `POST /v0/shutdown`. Without the flag (a serve started by hand), they need the token only. The key keeps these paths from anything that has only the engine token, such as a program that read
   `serve.json`.

More rules:

- An allowed origin gets its own origin back in `Access-Control-Allow-Origin`, with `Vary: Origin`. Never `*`,
  never credentials.
- CORS preflights (`OPTIONS` with `Access-Control-Request-Method`) from an allowed origin are answered without
  the token: `204`, the methods the endpoints use (`GET, POST, PATCH, DELETE`, in that order, those that exist),
  headers `Authorization, Content-Type`, cached 600 s. They also allow Private Network Access when asked. The
  real request still needs the token.
- Serve has no file routes. It answers the paths below with JSON, and a few binary routes with bytes. Unknown
  paths get `404 not_found`, wrong methods `405 method_not_allowed`, and absolute URLs in the request line `400`.
- A request body is read only after Host, Origin, the token and the route are known. Until then, and for `GET`,
  a request that carries a body gets its answer and the connection is closed. See "Requests with a body".
- Every JSON response has `Content-Type: application/json; charset=utf-8`, `Cache-Control: no-store` and
  `X-Content-Type-Options: nosniff`. Binary responses have the last two.
- At most 16 event streams at once (`503 busy`).
- At most 256 connections at once (fewer if the open-file limit is low); past that, new connections are closed
  without an answer. A connection that sends nothing for 10 seconds is closed. At start, serve raises its own
  open-file limit to 4096 where it can (a Mac app opened from Finder starts with 256), so idle connections can't
  use up the files serve itself needs.
- Refused requests (bad Host, Origin or request) are logged as one warning per kind per minute; the rest are
  counted and the count is logged with the next warning, or when serve stops. Use `--verbose` to see each one.
- Text in the catalog and in manifests is written by app makers. Show it as text, never as markup.

Known limit: a process on this computer that keeps 256 connections open, sending a byte now and then, keeps
new connections out until it stops. Serve keeps running and recovers by itself. A deadline for the whole request
head would close this; it is left for later.

## Known risks

Three risks are known and kept for now. All three need a program that already runs as you on this computer: serve listens on
127.0.0.1 only, and nothing here is reachable from the network.

- **Robot driver sockets have no authentication.** During a run, each robot's driver runs in its own process and
  takes commands on a TCP port on 127.0.0.1 (on Linux, a socket file in `$XDG_RUNTIME_DIR` or `/tmp`). Serve's
  Stop goes through that port too (`stop_and_latch`, see "Stopping a run"). Any program running as you can connect
  to the port and send the driver commands while the run lasts. The fix is a socket file (`ipc://`) in a folder
  only you can open (mode 0700) on every system; it is left for after v0 because the Stop latch and the watchdog
  depend on this transport.
- **A key a run gets stays in serve's memory.** Serve registers each API key a run is given for redaction, so no
  log, error or job text shows it, and that list is never emptied: the key stays in serve's memory until serve
  exits. It is never written to a file. The app that gets it can use or send it as it likes, as any program you
  run with a key can.
- **Installed apps run as you.** An app is a Python program with your permissions. It can read what you can,
  including the engine's token in `~/.monorobot/serve.json` and the store sign-in in
  `~/.monorobot/credentials.json`, both readable by you only. Serve never hands either to an app (a run gets only
  the allowlisted variables, see "Runs"), but it can't keep an app from reading your files. The shell-only paths
  also need the shell key, which never touches a file (see "Security"). Every store app is signed and checked
  before it installs, and its install sheet says what it asks for: install apps from makers you trust.

## Conventions

- Paths start with `/v0`.
- JSON is sent as ASCII: other characters come as `\uXXXX` escapes, which every JSON parser reads back. This
  way a lone surrogate in a maker's text (JSON allows `"\ud800"`) can't break a response.
- Times are Unix milliseconds (`ts`, `fetched_at`), except text dates that come from the catalog or a manifest
  as they are (`published_at`, `built_at`).
- Errors look like this:

  ```json
  {"error": {"code": "not_found", "message": "This app is not in the store.", "detail": "acme/nothing is not in the catalog"}}
  ```

  `message` is plain text a front end can show. `detail` keeps the engine's own words for logs, and never holds a
  token: GitHub tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`), store sessions (`rass_`), Hugging
  Face tokens (`hf_` and 20 or more letters and digits; robot slugs such as `hf_so101_follower` stay), OpenRouter
  keys (`sk-or-` and 20 or more letters, digits, dashes or underscores: `sk-or-v1-` and 64 hex characters today),
  anything after `Bearer`, and serve's own token are written `[token]` (`monorobot/redact.py` has the one list).
  Some codes add `info`, an object of machine fields (names, ids) the UI fills into its own words for that code:

  ```json
  {"error": {"code": "name_clash", "message": "You already have an app with this name.",
             "detail": "you already have pick 0.1.0 from acme/pick, and this one is from lowtorque/pick. ...",
             "info": {"name": "pick", "installed_owner": "acme", "incoming_owner": "lowtorque"}}}
  ```

  `info` is sent only for the codes that have one. One function, `serve/errors.py:api_error_for`, turns engine
  exceptions into these errors for every route and job: a route that raises a store or install error answers
  with that error's code, not `500 internal`. Serve's log blanks out tokens the same way, in messages and in
  tracebacks.

| Code | Status | When |
|---|---|---|
| `unauthorized` | 401 | Missing or wrong token, or a missing or wrong shell key on a shell-only path |
| `bad_host` | 403 | `Host` is not `127.0.0.1:<port>` |
| `bad_origin` | 403 | `Origin` is not allowed, or any `Origin` at all on `POST /v0/account/token` |
| `bad_request` | 400 | Bad query, bad body or body field, malformed request (also 411 and 415 for a body, 416 for a `Range` a clip file can't answer, and 431, 501, 505 for what the HTTP parser refuses) |
| `too_large` | 413 | A body over 64 KB |
| `not_found` | 404 | No such endpoint, no such app in the store, or no such job, run or clip (or a clip whose video or poster is gone) |
| `method_not_allowed` | 405 | The path exists with another method |
| `upgrade_required` | 426 | `/v0/events` without a WebSocket upgrade |
| `busy` | 503 | Too many event streams, or too many binary streams |
| `busy` | 409 | Another job is already working on the same thing. `info.job_id` names it. `info.job_id` is `null` when no job of this engine does: `info.reason` is `"another_program"` when another program on this computer is setting up that app's Python environment |
| `job_not_waiting` | 409 | A confirmation for a job that is not waiting for one |
| `job_finished` | 409 | A cancel for a job that has already ended |
| `shutting_down` | 503 | A job or a run started while serve is stopping |
| `offline` | 503 | The catalog can't be reached and nothing is cached; also a `driver` job's `error` when the download failed |
| `store_unavailable` | 503 | The store answers no catalog (404), a broken one or one over 16 MB, or is busy, and nothing usable is cached; also a store call that got no usable answer. With no store to ask (`MONOROBOT_STORE_URL` is `off`, or with the test seams not a loopback store) the catalog, a publish that would list, make public and remove answer it too, with the message "The store is off on this computer." (released apps know this code, not one of its own) |
| `rate_limited` | 503 | GitHub's rate limit ran out, and nothing usable is cached; also an install's `verify` while GitHub is busy (below) |
| `internal` | 500 | A bug in serve. `detail` has the exception (tokens blanked out), and the log its traceback |

Store and install errors, with their `info` (the table gives the codes; the words the window shows for each are the desktop app's):

| Code | Status | `info` |
|---|---|---|
| `auth_required` | 401 | |
| `app_private` | 403 | |
| `login_expired`, `login_denied` | (a sign-in job's `error`) | |
| `scope_missing` | (a publishing key job's `error`; 403) | |
| `not_trusted`, `not_signed`, `signer_changed` | 422 | |
| `damaged_download` | 502 | |
| `disk_full` | 507 | `needed_bytes`, when known |
| `rate_limited` | 503 | |
| `weights_unavailable` | 502 | |
| `needs_update` | 409 | |
| `name_clash` | 409 | `name`, `installed_owner`, `incoming_owner` |
| `app_running` | 409 | `name` |
| `not_installed` | 404 | |
| `no_backup` | 409 | |
| `up_to_date`, `not_from_store` | 409 | |
| `env_failed` | (a job's `error`) | `reason` (`bad_requirement`, `sdist_only`, `resolve`, `network`, `verify` or `other`), and `package` when known |
| `python_mismatch` | 409 | |
| `no_uv` | 503 | |

Robot and camera errors:

| Code | Status | `info` |
|---|---|---|
| `robot_unknown` | 404 | |
| `robot_not_runnable` | 409 | `robot_id` from the run checks (so a peer that can't run names the peer), from calibrate and from park, the jobs' own failures included. The probe and the adds by USB or address name no robot yet, so they send none |
| `robot_exists` | 409 | `robot_id` |
| `robot_in_use` | 409 | `job_id`, `run_id`: the calibrate or park job, and the run, that hold the robot (each `null` when there is none) |
| `robot_holding` | 409 | |
| `robot_hold_unknown` | 409 | `robot_id`: its motors stopped answering, so whether it holds can't be told (Forget, calibrate) |
| `not_holding` | 409 | |
| `motors_unreachable` | 409 (a park job's `error`) | `robot_id`: the port opens but the motors don't answer (power supply, cable) |
| `motors_answer` | 409 | `robot_id`: released by hand is refused while every motor answers; Lower and release is the way |
| `partly_released` | 409 (a park job's `error`) | `robot_id`: after a Lower's release some motors read off and some on, so the arm may still hold in part |
| `robot_offline` | 409 | `robot_id`; for a robot added by its address that did not answer a run's check, also `host`, `net_port` and `reason` (`no_answer`) |
| `no_calibration` | 409 | |
| `no_park` | 409 | |
| `no_release` | 409 | `robot_id`: no driver holds it, so there is nothing to release |
| `confirm_release` | 400 | `robot_id`: `confirmed` was not `true` |
| `release_failed` | 409 | `robot_id`: its holding driver didn't answer, or refused because it is lowering the arm (a lower from the terminal); it may still hold, so support the arm |
| `driver_missing` | 409 | `family`: the driver to get ready (`POST /v0/drivers/{family}/prepare`) |
| `port_busy` | 409 | `robot_id` from the run checks (so a peer's port names the peer), from calibrate's refusal and from a calibrate or park job's failure. On Linux and macOS, when the run checks or calibrate's role re-check find another process of this account with the port open (plain lerobot, a serial terminal, `cat`: no lock taken; `detect/holders.py`), also `program` and `pid` of that process, and `detail` names it. On macOS a process that has the port's twin node open counts too (`/dev/tty.<name>` beside serve's `/dev/cu.<name>`) |
| `port_denied` | 409 | `fix`: `rule` (Linux, no `70-robot-app-store.rules` installed), `dialout` (Linux, the rule is installed but this session isn't the seat's, as over SSH) or `replug` (macOS); `command`: the one line for this computer (`monorobot/detect/access.py`), `null` for `replug`; and `robot_id` where `port_busy` has one |
| `port_gone` | 404 | |
| `probe_failed` | 422 | `reason`, `missing`, `models`; for a two-arm set also `setting` |
| `same_board` | 422 | `setting`: a two-arm set named one board for both arms |
| `not_this_arm` | 409 | `robot_id`, `setting`: a robot a two-arm set was to absorb is not a single SO-101 of the set's kind on one of its boards |
| `no_answer` | 422 | |
| `bad_address` | 400 | |
| `coming_soon` | 501 | |
| `not_simulated` | 409 | |
| `camera_in_use` | 409 | |
| `no_camera` | 404 | A camera preview of a robot camera or a camera slot that has no camera, or whose camera doesn't open. Also `PATCH /v0/robots/{id}/app-cameras/{app}` naming a camera the robot doesn't have: `info` `role`, `camera`, `reason` (`unknown`) |

Run errors (the checks before a run, in the order of "Runs" below):

| Code | Status | `info` |
|---|---|---|
| `app_broken` | 409 | |
| `env_missing` | 409 | `name`, `state` |
| `robot_needs_setup` | 409 | `robot_id`, `reason` (`role` or `calibration`) |
| `wrong_robot` | 409 | `robots` |
| `needs_robot` | 409 | `role`, `type`, `candidates`, `reason` (`none` or `choose`) |
| `robot_busy` | 409 | `robot_id`, `run_id`, `app` |
| `no_camera` | 409 | `role`, `camera`, `reason`: a required camera role of the app has no camera of the robot (`none`), its camera isn't plugged in (`unplugged`), or the run's `cameras` names one the robot doesn't have (`unknown`); or `record_camera` names one the robot doesn't have (`unknown`), the run doesn't use (`not_in_run`) or isn't plugged in (`unplugged`), with `role` `null` (also `404` from a camera preview) |
| `needs_api_key` | 409 | `slots` (each missing required slot, `name` and `providers`, in the manifest's order), `reason` (`missing`) |

Why a run failed: a run's `cause` (see "Runs"), an error object like the ones above, never an HTTP answer:

| Code | Status | `info` |
|---|---|---|
| `robot_failed` | (a run's `cause`) | `hint`: the likely cause, in one line |
| `safety_violation` | (a run's `cause`) | |
| `robot_disconnected` | (a run's `cause`) | |
| `app_error` | (a run's `cause`) | `exit_code` |
| `env_failed` | (a run's `cause`) | `reason`, and `package` when known |
| `start_timeout` | (a run's `cause`) | |

Clip errors (see "Clips"), and the errors of typing to a running app (see "Typing to a running app"):

| Code | Status | `info` |
|---|---|---|
| `run_not_active` | 409 | The run is not `running` (a clip, or a message for the app) |
| `input_not_read` | 409 | The app's manifest has no `"text"` in `inputs`: it doesn't read typed text |
| `input_full` | 409 | The run already has 1,000 messages |
| `no_camera` | 409 | The run has no camera of that name, or serve gets no pictures from it (also a clip job's `error`) |
| `clips_unavailable` | 503 | `reason`: the video codec's state, `off`, `missing` (also while it downloads) or `failed` (see "Video"). Also a clip job's `error`, `POST /v0/video/codec` while the codec is off, and the `codec` job's `check` |
| `disk_full` | 507 | The clips folder's disk has less room than twice the pictures' size, or a part's or summary's estimated size (also a clip job's `error`, and a part the cache can't hold) |
| `too_short` | 409 | A summary of a recording that keeps less than 60 s (see "Recordings") |

Publish errors (see "Publishing"). The publish check's codes are not errors: they are in its checks' `code`. A
`publish` job that fails ends with the same code the check would have shown.

| Code | Status | `info` |
|---|---|---|
| `bad_folder` | 400 | |
| `forbidden` | 403 | Make public or remove of an app that isn't this account's (also a publish's `error`, and a check's `code`). A publish or make public for an organization the hosted store holds, by an account that isn't an active member there (or while the store suspends it), has `info: {"reason": "org", "org": "<handle>", "store_code": "not_org_member" \| "org_suspended"}` |
| `missing_files`, `bad_name`, `bad_version`, `build_failed`, `bad_dependency`, `key_missing` | (a publish check's `code`, `fail`; a publish's `error` at `pack`) | |
| `already_published`, `weights_private`, `store_is_public`, `visibility_mismatch`, `repo_not_ready` | (a publish check's `code`, `fail`; a publish's `error` at `release`; `auth_required`, `store_unavailable` and `rate_limited` too). `store_is_public` is also `409` to a request with `list_private: true`, before any job | |
| `unknown_robot`, `unpinned_dependency`, `bad_store_image`, `no_description` | (a publish check's `code`, `warn`) | |

Remix errors (see "`POST /v0/apps/{name}/remix`"):

| Code | Status | `info` |
|---|---|---|
| `bad_name` | 400 | |
| `bad_folder` | 400 | |
| `folder_exists` | 409 | |
| `app_broken` | 409 | The installed app has no `pyproject.toml` remix can read and edit |

### Requests with a body

`POST`, `PATCH` and `DELETE` take a JSON object. The body is read after the Host, Origin and token checks and the
route match, so a refused request never has its body read.

| Request | Answer |
|---|---|
| No `Content-Length`, or `Content-Length: 0` | The body is `{}` |
| `Transfer-Encoding` (chunked) | `411 bad_request`, connection closed |
| `Content-Length` over 65536 | `413 too_large`, connection closed, the body is never read |
| `Content-Type` not `application/json` (parameters such as `; charset=utf-8` are fine) | `415 bad_request` |
| Not UTF-8, not JSON, or not an object at the top | `400 bad_request`, `detail` says why |
| A body on `GET` or `OPTIONS` | Answered without reading it, then the connection closes |

A field of the wrong type is `400 bad_request` with `detail` naming it, such as `"$.ref: expected a string"`. A JSON
`null` for an optional field counts as absent. Fields serve doesn't know are ignored. Paths in a body must be
absolute or start with `~/` (read against your home folder; `~` alone and `~name/` are refused), inside your home
folder and not inside `~/.monorobot`; links are followed before that is checked.

### Replies

Every answer is JSON, except the binary routes below. Most are `200`. Starting a job answers `202` with
`{"job": Job}`. Serve never answers `204` (a CORS preflight aside).

### Binary routes

A few routes answer bytes: camera previews (`multipart/x-mixed-replace`), clips and store images. Before the first
byte, a refusal is a JSON error as usual. A stream with a known size sends `Content-Length`; one without (a
camera preview) ends when the connection closes, and each part is sent as it is ready. At most 4 streams at once
(`503 busy`). They take the bearer token only. When serve stops, open streams end.

A clip's video and poster are not streams: they are read whole (a clip is a few MB at most) and sent with
`Content-Length`, so they never count against the 4 streams. They answer one `Range` (see "Clip files"). A store
image is read whole too (at most 2 MB).

## Endpoints

Every endpoint, in the order of the sections below. A `202` starts a job (see "Jobs").

| Endpoint | Answer | What it does |
|---|---|---|
| `GET /v0/health` | 200 | What this engine is and what it can do |
| `GET /v0/catalog` | 200 | The store catalog |
| `GET /v0/catalog/{handle}/{app}` | 200 | One store app with every version |
| `GET /v0/catalog/{handle}/{app}/preview` | 200 | The install sheet: what a version declares, before any download |
| `GET /v0/catalog/{handle}/{app}/media/{asset}` | bytes | A listed version's store image (its icon or a screenshot) |
| `POST /v0/apps/install` | 202 | Install a store app |
| `POST /v0/apps/{name}/update` | 202 | Update an installed app to the store's latest version |
| `GET /v0/apps` | 200 | The installed apps |
| `GET /v0/apps/updates` | 200 | The installed apps the store has a newer version of |
| `POST /v0/apps/{name}/rollback` | 202 | Go back to the version before the last update |
| `DELETE /v0/apps/{name}` | 202 | Uninstall an app; its data folder stays |
| `POST /v0/apps/{name}/env` | 202 | Set up an app's Python environment |
| `POST /v0/apps/{name}/remix` | 200 | Copy an installed app into a folder of your own, as a new app that credits it |
| `GET /v0/account` | 200 | Who is signed in, and the publishing key |
| `POST /v0/account/login` | 202 | Sign in with GitHub in the browser |
| `POST /v0/account/logout` | 200 | Sign out |
| `POST /v0/account/token` | 200 | The GitHub token, for the desktop shell only |
| `POST /v0/account/publishing-key` | 202 | Set up the key that signs your releases |
| `GET /v0/account/apps` | 200 | Your apps on GitHub, and your organizations' |
| `GET /v0/account/shared` | 200 | Private apps other people shared with you |
| `GET /v0/jobs` | 200 | The jobs, newest first |
| `GET /v0/jobs/{id}` | 200 | One job, with its log when asked |
| `POST /v0/jobs/{id}/confirm` | 200 | Answer the question a job waits on |
| `POST /v0/jobs/{id}/cancel` | 200 | Cancel a job |
| `GET /v0/robot-types` | 200 | Every robot type this engine knows, with the name to show |
| `GET /v0/ports` | 200 | The serial ports on this computer, one per USB board |
| `POST /v0/robots/probe` | 200 | Ask the motors on a port which robot they are; reads only |
| `GET /v0/robots` | 200 | The robots this computer knows, with their live state |
| `GET /v0/robots/{id}` | 200 | One robot, with its history |
| `POST /v0/robots/scan` | 202 | Look for robots now |
| `POST /v0/robots` | 200 | Add a robot by USB, by its address, or a simulated one |
| `PATCH /v0/robots/{id}` | 200 | Rename a robot, say whether it is a follower or a leader, or set its cameras |
| `DELETE /v0/robots/{id}` | 200 | Forget a robot |
| `POST /v0/robots/{id}/simulate` | 200 | Unplug or plug a simulated robot |
| `POST /v0/robots/{id}/calibrate` | 202 | Calibrate an arm, one step at a time |
| `GET /v0/cameras` | 200 | The cameras on this computer, as last found; opens none |
| `POST /v0/cameras/scan` | 202 | Look for cameras: opens each one briefly |
| `GET /v0/cameras/{index}.mjpeg` | stream | A camera slot's live pictures (the camera picker's preview) |
| `GET /v0/robots/{id}/cameras/{name}.mjpeg` | stream | A robot camera's live pictures, also during a run |
| `GET /v0/robots/{id}/app-cameras/{app}` | 200 | Which of a robot's cameras plays each camera role of an app |
| `PATCH /v0/robots/{id}/app-cameras/{app}` | 200 | Save which of a robot's cameras plays each camera role of an app |
| `POST /v0/runs` | 200 | Start an app on a robot |
| `GET /v0/runs` | 200 | This serve's runs, newest first |
| `GET /v0/runs/history` | 200 | Finished runs, from the run history |
| `GET /v0/runs/{id}` | 200 | One run |
| `GET /v0/runs/{id}/log` | 200 | A run's last log lines |
| `POST /v0/runs/{id}/stop` | 200 | Stop a run (desktop shell only) |
| `POST /v0/stop` | 200 | Stop every run and park, or those on one robot (desktop shell only) |
| `POST /v0/robots/{id}/keep-holding` | 200 | Leave a holding arm holding, on purpose |
| `POST /v0/robots/{id}/park` | 202 | "Lower and release": fold a holding arm slowly to rest, then turn its torque off |
| `POST /v0/robots/{id}/release` | 200 | Turn off the motors of an arm its driver holds, once the person said it is supported: it drops |
| `POST /v0/robots/{id}/released-by-hand` | 200 | Clear a hold whose motors don't answer, once the person confirmed the arm is lowered or off |
| `POST /v0/shutdown` | 200 | Stop every run, then exit (desktop shell only) |
| `GET /v0/drivers` | 200 | The robot drivers, and whether each is ready on this computer |
| `POST /v0/drivers/{family}/prepare` | 202 | Get a robot driver ready (200 when it is already) |
| `POST /v0/runs/{id}/clip` | 202 | Save the last seconds of a run's camera as a video |
| `POST /v0/runs/{id}/input` | 200 | Send a running app what the person typed |
| `GET /v0/clips` | 200 | The clips saved on this computer, newest first |
| `GET /v0/clips/{id}` | 200 | One clip |
| `PATCH /v0/clips/{id}` | 200 | Say whether a clip was posted to the store |
| `DELETE /v0/clips/{id}` | 200 | Delete a clip: its video, its poster and its entry |
| `GET /v0/clips/{id}/video.mp4` | bytes | A clip's video (answers `Range`) |
| `GET /v0/clips/{id}/poster.jpg` | bytes | A clip's poster picture |
| `GET /v0/video` | 200 | The video codec's state, and whether runs are recorded |
| `PATCH /v0/video` | 200 | Turn "Record each run's camera" or the video codec on or off |
| `POST /v0/video/codec` | 202 | Get the video codec (again) |
| `GET /v0/recordings` | 200 | The runs' recordings on this computer, newest first |
| `GET /v0/recordings/{run_id}` | 200 | One run's recording |
| `DELETE /v0/recordings/{run_id}` | 200 | Delete a recording now, during its run too |
| `POST /v0/recordings/{run_id}/clip` | 202 | Save a part or a summary of a recording as a clip |
| `GET /v0/recordings/{run_id}/still/{s}.jpg` | bytes | A recording's 160 px still at or before a second |
| `GET /v0/recordings/{run_id}/part/{from_ms}-{to_ms}.mp4` | bytes | A part of a recording, cut once into a cache (answers `Range`) |
| `POST /v0/publish/check` | 202 | Check an app folder before publishing it, without publishing anything |
| `POST /v0/publish/description` | 200 | Write an app's description into its `pyproject.toml` |
| `POST /v0/publish` | 202 | Publish an app folder to the store: a signed GitHub release, listed or shared |
| `POST /v0/publish/{handle}/{app}/make-public` | 202 | Make a private app's repo public and list it in the store |
| `POST /v0/publish/{handle}/{app}/remove` | 202 | Take an app, or one version, out of the store |
| `GET /v0/events` | 101 | The events stream (WebSocket) |

### `GET /v0/health`

```json
{"engine": "monorobot", "version": "0.5.3", "api": "v0", "home": "/Users/you/.monorobot",
 "pid": 4242, "boot": "9f1c2a7be03d4410", "python": "3.12.12",
 "engine_id": "0.5.3-3f2a9c1b7e44",
 "os": {"system": "Darwin", "machine": "arm64", "release": "25.6.0"},
 "uv": {"path": "/Users/you/.local/bin/uv", "version": "0.13.0"},
 "sim_only": false, "shell_key": true,
 "capabilities": ["catalog", "apps", "envs", "remix", "jobs", "install", "account", "robots", "park",
                  "robots_by_address", "release", "lower_kinds", "robot_sets", "cameras",
                  "camera_roles", "sim", "runs", "api_keys", "run_input", "stop", "shutdown", "drivers", "clips", "video",
                  "recordings", "publish", "publish_owner"]}
```

- `boot` is random per launch. It matches the `boot` in the events stream.
- `engine_id` names the engine the desktop app bundles, from `MONOROBOT_ENGINE_ID` (printable, at most 64
  characters), or `null`. `monorobot --version` prints the same `version` and id on one line:
  `monorobot 0.5.3 (engine 0.5.3-3f2a9c1b7e44)`, or `monorobot 0.5.3` without an id.
- `os` is the system, the processor and the system release, as Python's `platform` reports them.
- `uv` is the tool app environments are built with: `MONOROBOT_UV`, else the `uv` on the `PATH`, or `null` when
  there is none (a front end greys out installs then). `version` comes from `uv --version`, asked once per file
  with a 2 second limit, or `null` when it doesn't answer.
- `sim_only` is `true` when serve runs with `MONOROBOT_SIM_ONLY=1`, the test interlock (see "Test switches").
  Test harnesses check it before their first step.
- `shell_key` is `true` when serve was started with `--shell-key-stdin`, so the shell-only paths also need
  `X-Shell-Key`.
- `capabilities` lists what this engine can do, one word per area, in a fixed order. New words are added as
  their endpoints land. A front end hides what is not listed. A field missing from an older engine means
  "not there". `clips` is listed only while the video codec is `ready` (see "Video"), on macOS and Linux alike;
  `recordings` only while `clips` is and "Record each run's camera" is on (see "Recordings"); `video` is listed
  always, by every engine that serves `/v0/video` and `/v0/recordings`. The set changes while serve runs (the
  codec's download or check, either switch), each change with a `video` event, so a reader reads health again on
  that event. `camera_roles` says the engine maps an app's cameras by role (see "Camera roles"): it serves
  `/v0/robots/{id}/app-cameras/{app}` and takes `cameras` and `record_camera` in `POST /v0/runs`. `api_keys` says
  it takes `keys` in `POST /v0/runs` and shows the slots an app asks for (see "API keys"); the desktop shell sends a
  key only to an engine that lists it. `run_input` says it takes `POST /v0/runs/{id}/input`, what the person types
  to a running app (see "Typing to a running app").
  `robots_by_address` says a robot added by its address can run apps when its type allows (Pepper; see the
  robot's `runnable` and the run checks). `release` says it serves `POST /v0/robots/{id}/release` for a robot its
  driver holds (see "Holds that need the driver"); a front end offers Release only to an engine that lists it.
  `lower_kinds` says robot types carry `lower` and robots carry `at_rest` (see `GET /v0/robot-types` and the robot
  payload); a front end reads them only from an engine that lists it. `robot_sets` says it makes, runs, calibrates
  and puts down the two-arm SO-101 sets (see "Two-arm sets"); a front end offers a set only to an engine that lists
  it.
  Under `MONOROBOT_SIM_ONLY=1` the codec is `ready` only with `MONOROBOT_FAKE_ENCODER=1` or a
  `MONOROBOT_OPENH264` file; otherwise it stays `missing` and `clips` is not listed. The saved clips' routes and
  the recordings' routes are served either way.

### `GET /v0/catalog?q=&robot=&refresh=`

The hosted store's catalog (`GET <store>/v1/catalog`, public, read without the GitHub token), from the same cache
`monorobot store search` uses (`~/.monorobot/cache/`, fresh for 10 minutes, refreshed with a conditional request). Serve doesn't keep the UI waiting on the network when it has a
copy, unless asked to refresh:

- A copy younger than 10 minutes is answered from disk (`cache`).
- An older copy is answered from disk at once (`stale-cache`), and a refresh starts in the background. When it
  brings a different catalog, or confirms the old copy, a `catalog` event says to fetch again.
- With no copy on disk, or with `refresh`, the request waits for the store.

One network load runs at a time and every request that needs it shares it, so a hanging network costs one
5 second timeout, not one per request. After a load fails, serve doesn't try again on its own for a minute: with
no copy, requests in that minute get the same `offline` or `store_unavailable` error at once. `refresh` always
tries.

The catalog is the same signed in or out. A copy an older engine cached from the GitHub catalog with the token
(`"fetched_with_token": true` in `catalog.meta.json`) is deleted at the first load, and at sign-out. (Tests point
the store at a fake one on this computer with the test seams: see "Test switches".) Answers to that read:

| Store answer | Error |
|---|---|
| 404 (no catalog there) | `503 store_unavailable` |
| 429, or 403 with rate-limit headers | `503 store_unavailable` |
| network failure | `503 offline` |
| broken or too large | `503 store_unavailable` |
| no store (`MONOROBOT_STORE_URL=off`) | `503 store_unavailable` ("The store is off on this computer.") |

With a usable copy on disk, a failure other than a 404 answers that copy as `stale-cache` instead.

| Query | Meaning |
|---|---|
| `q` | Text to find in the app id, description or robot names, case-insensitive. At most 200 characters |
| `robot` | Only apps for this robot type, such as `hf_so101_follower`. At most 200 characters |
| `refresh` | `1` or `true` to skip the 10 minute cache. `0`, `false` or empty otherwise |

```json
{
  "source": "network",
  "fetched_at": 1791800000123,
  "count": 1,
  "access": "anonymous",
  "private": false,
  "apps": [
    {
      "id": "acme/pick",
      "handle": "acme",
      "name": "pick",
      "description": "Pick things up",
      "robots": ["hf_so101_follower"],
      "repo": "https://github.com/acme/pick",
      "pick": null,
      "latest": {
        "version": "0.2.0",
        "published_at": "2026-10-01T00:00:00+00:00",
        "size": 2048,
        "signed": true,
        "signed_by": "acme",
        "monorobot": ">=0.1.0",
        "mrbot_url": "https://github.com/acme/pick/releases/download/v0.2.0/pick-0.2.0.mrbot",
        "sha256": "...",
        "sig_url": "https://github.com/acme/pick/releases/download/v0.2.0/pick-0.2.0.mrbot.sig",
        "permissions": {"network": false, "filesystem_write": [], "gpu": "no"},
        "devices": {"required": ["camera"], "optional": []},
        "weights_download": {"files": 1, "size": 350000000},
        "also_uses": [{"name": "leader", "type": "hf_so101_leader", "required": true}],
        "cameras": [{"name": "wrist", "required": true, "description": "on the gripper"}],
        "api_keys": [],
        "notes": "First version.",
        "remix_of": "",
        "private": true,
        "media": null
      }
    }
  ]
}
```

- `source` is `network`, `cache` or `stale-cache`. `stale-cache` means this copy is older than 10 minutes:
  the store could not be reached, or a refresh is still under way. The UI can say how old it is.
- `fetched_at` is when this copy came from the network, or `null` when unknown.
- `access` is always `anonymous` and `private` always `false`: the store's catalog is public. Both stay for the
  0.5.0 desktop app, which reads them.
- `robot` also finds the apps of the robot a simulated type stands in for: `sim_so101_follower` finds the
  `hf_so101_follower` apps.
- `pick` is `"starter"` for the Convex Robotics starter pick, else `null`. It is an app-level field of the
  catalog entry, set by the store; any other value reads as `null`.
- Apps are sorted by id. `latest` is the version the catalog marks as latest: the newest release, or the newest
  pre-release when there is no release.
- `signed_by` is empty for an unsigned version.
- `permissions`, `devices` and `weights_download` are what the app's manifest declares, copied into the catalog
  when it was published, so the UI can show them before a download. Each is `null` when the catalog doesn't
  record it: versions published before monorobot recorded them, or a value this monorobot can't read.
  `weights_download` is also `null` when the app downloads no weights from Hugging Face. Its `size` is in bytes,
  on top of the package's own `size`.
- `also_uses` is the second robot the app runs with (`{name, type, required}`, at most one): `[]` when it uses
  none, `null` when the listing doesn't record it. `notes` is the version's "what's new" text, `remix_of` the
  `<handle>/<app>@<version>` it was remixed from (`""` when none). `private` is true for a version listed from a
  private repo. `media` is `{"icon", "screenshots"}`, release asset names of the store images, or `null`.
- `cameras` is the app's camera roles, robot.yaml's camera devices in its order: `{name, required, description}`
  (`description` is the maker's short line, `""` when none). `[]` when it uses no camera, `null` when the listing
  doesn't record it (published before monorobot recorded them, or a package built before then that uses a camera).

### `GET /v0/catalog/{handle}/{app}?refresh=`

One app with every version. The handle is case-insensitive, like GitHub logins.

```json
{"source": "cache", "fetched_at": 1791800000123, "app": {"id": "acme/pick", "...": "...", "versions": [ ... ]}}
```

`app` has the same fields as a catalog entry, plus `versions`: every version in the shape of `latest`, releases
newest first, then pre-releases newest first. An id that is not in the catalog, or not a valid id, is
`404 not_found`.

### `GET /v0/catalog/{handle}/{app}/preview?version=&robot_id=`

The install sheet: what an app version declares, read before anything is downloaded, and whether the window must
ask before installing it. The window shows the sheet, then starts the install with `accepted` set to `digest`.

| Query | Meaning |
|---|---|
| `version` | A version the catalog lists (for an app it doesn't list, a release tagged `v<version>`). Empty or absent: the latest |
| `robot_id` | The robot the app is installed for. Empty or absent: none |

```json
{"app": "convex-robotics/teleop", "version": "0.1.0", "source": "catalog", "listed": true, "private": false,
 "signed_by": "convex-robotics", "size": 6291456,
 "robots": ["hf_so101_follower"],
 "also_uses": [{"name": "leader", "type": "hf_so101_leader", "required": true}],
 "permissions": {"network": false, "filesystem_write": [], "gpu": "no"},
 "devices": {"required": [], "optional": ["camera"]},
 "cameras": [{"name": "wrist", "required": false, "description": "on the gripper"}],
 "api_keys": [],
 "weights_download": null,
 "target": {"robot_id": "usb-5B3D050214", "name": "Left arm", "type": "hf_so101_follower"},
 "driver": {"family": "hf_so101", "state": "missing", "size_hint": 184541749},
 "left_out": [],
 "needs_engine": false,
 "installed": null,
 "confirm": {"required": true, "reasons": ["first_install"]},
 "digest": "5d41402abc4b2a76b9719d911017c592..."}
```

| Field | Meaning |
|---|---|
| `source` | Where the declared fields come from. `catalog`: the listing recorded them when the app was published. `manifest`: an older listing; they were read from the package's `manifest.json`. `none`: neither worked; `also_uses`, `permissions`, `devices`, `weights_download` and `digest` are `null` |
| `listed` | `true`: the catalog lists the app. `false`: an app the catalog doesn't list, read from its repo's releases (below) |
| `private` | `true` when the catalog lists the app and its latest listed version says `"private": true`, whatever version the sheet is for, signed in or not; `false` for a public app and for an app the catalog doesn't list. While the engine holds no GitHub token, installing or updating that app answers `403 app_private` (below): the window shows its "Private" line in place of [Install] |
| `signed_by` | Who signed this version, or `""` when it is unsigned |
| `size` | The package's size in bytes |
| `robots` | The robot types the app runs on, sorted, as the catalog lists them (with every source). For an app the catalog doesn't list, as its package says (`[]` with source `none`) |
| `also_uses`, `permissions`, `devices`, `weights_download` | What the version declares, in the shapes of a catalog version (above). `also_uses` is `[]` for a listing that predates it |
| `cameras` | The app's camera roles, as a catalog version has them, or from its manifest. `null` when neither says (a listing or a package from before they were recorded). Not in `digest` |
| `target` | `{robot_id, name, type}` of the robot `robot_id` names, or `null` when there is none or serve doesn't know it |
| `driver` | The robot driver the app's Python environment downloads: `{family, state, size_hint}`, from the first of its robot types (then its second robot's) whose driver installs anything and that works on this OS (a type that reads `no` here is left out of the environment). For an app whose robots need different drivers, whose environment gets one robot's driver: the target's robot's; with no target, on an update, a driver the installed app's environment holds and keeps (its `robots.json`, or what an older environment holds); on a new install, the first of its robots whose driver works on this OS (main robot first). The same for a simulated target: environments follow the app's robots. `state` is the driver's on this computer, as `GET /v0/drivers` says (`missing`, `building`, `ready` or `failed`): when it is `ready`, the app's environment sets up from the download cache; `size_hint` is the download measured on this OS and machine (macOS arm64, Linux x86_64), in bytes, or `null` where nobody measured it (Linux aarch64, Windows). `null` when its robots need no driver |
| `left_out` | The app's robot types (its robots, then its other robots) whose driver doesn't work on this OS (a type that reads `no` here): its environment is set up without their drivers, never a failed install. The window can say so on the sheet. `[]` when there are none |
| `needs_engine` | The version's `monorobot` spec excludes this engine: it needs a newer one |
| `installed` | `{name, version, same_app}` when an app of that name is installed. `same_app: false` means another maker's app (or one from a file) has the name: installing replaces it only when asked |
| `confirm` | `{required, reasons}`. `reasons`, in this order: `first_install` (no `~/.monorobot/.installed-once`, which the install job writes), `network`, `gpu` (`gpu` is not `"no"`), `weights` (`weights_download.files > 0`), `not_declared` (source `none`). `required` is true when there is any |
| `digest` | SHA-256 hex of the canonical JSON (sorted keys, no spaces) of `{"also_uses", "devices", "permissions", "robots", "weights_download"}`, or `null` for source `none`. The install compares it with the downloaded package's own |

Reading the package (source `manifest`) is one `GET` with `Range: bytes=0-65535` on the listed release asset, with a
5 second limit, and only when that URL is a release asset of the app's own repo. Signed in, a private repo's asset
is read through GitHub's API with the token; the short-lived link GitHub redirects to gets no token. A package that
can't be read, or that names another app or version, gives source `none`, never an error.

**Apps the catalog doesn't list** (an unlisted private app, an app shared with you). An `<owner>/<app>` the
catalog doesn't list is read from its repo's releases, as `monorobot pull` does: the release tagged
`v<version>`, or the newest release whose tag is `v<version>` and that carries a `.mrbot` (drafts never count).
Signed in, GitHub answers for the private repos the account can read; signed out, for public repos only. The sheet
says `listed: false`; its source is `manifest` (the package's first bytes, as above, through GitHub's API for a
private repo) or `none`. Nothing checks that the catalog has the app first.

| Error | When |
|---|---|
| `404 not_found` | Neither the catalog nor the app's repo has this app or version (the catalog's versions only, for an app it lists), or it is not a valid id |
| `503 store_unavailable`, `503 offline`, ... | The catalog can't be read, as for `GET /v0/catalog` |

### `GET /v0/catalog/{handle}/{app}/media/{asset}?version=`

A listed version's store image as bytes (`image/png`, with `Content-Length`), for the desktop shell, which shows it
in the window through its own `ras-media://` scheme; a page never loads it itself. Bearer token only. `asset` is a
name from the version's `media` (`icon.png`, `screenshot-1.png`, ...); `version` defaults to the app's latest
(`media.py`).

The first request downloads the release asset of tag `v<version>`: from its public URL with no token, or, signed in
and the app's repo private, through GitHub's API asset path with the token and the short-lived link it redirects to
without it. It must be a PNG (magic bytes) of at most 2 MB. A good image from a public repo is kept in
`~/.monorobot/cache/media/<handle>/<app>/<version>/`, so every later request answers from there with no GitHub call.
One read from a private repo with the token is kept apart, in `~/.monorobot/cache/media-private/<token id>/...`, and
answered from there only to that same token (like the catalog copy): another account that sees the listing but not
the repo asks GitHub itself, and gets `404 not_found`. Sign-out deletes them all.

| Error | When |
|---|---|
| `404 not_found` | The catalog doesn't list the app or the version, the version's `media` doesn't name `asset`, or the release has no such asset |
| `502 damaged_download` | The file isn't a PNG, or is over 2 MB; nothing is kept (the window shows no image) |
| `503 store_unavailable`, `503 offline`, ... | The catalog can't be read, as for `GET /v0/catalog`; `503 offline` also when GitHub can't be reached |

### Installing and updating

Installs and updates are jobs (see "Jobs"). The window shows the install sheet first (the preview above), then
starts the install with `accepted` set to the sheet's `digest`.

#### `POST /v0/apps/install`

```json
{"ref": "convex-robotics/teleop", "version": null, "robot_id": "usb-5B3D050214", "replace": false,
 "accepted": "5d41402abc4b2a76b9719d911017c592..."}
```

| Field | Meaning |
|---|---|
| `ref` | `<handle>/<app>`, an app the catalog lists, or one it doesn't list, from its repo's releases (as the preview). Required. The version goes in `version`, never in `ref` |
| `version` | A version the store has (as the preview), or `null` for the latest |
| `robot_id` | The robot the app is installed for, recorded as its default run target (`origin.robot_id`). Anything that is not a robot id (letters, digits, `_` and `-`, at most 64) is not recorded; the app still installs |
| `replace` | `true` replaces an app of that name from another maker or from a file (the user chose Replace it). Its copy is kept as `<name>.backup` |
| `accepted` | The `digest` of the sheet the window showed, or `null` |

`202 {"job": Job}`, kind `install`, target the app's `<handle>/<app>`, steps
`resolve, download, verify, weights, install, python`. An installed copy of the same app is updated in place, as
by the update below.

| Step | What happens |
|---|---|
| `resolve` | The checks below again, then the sheet. When the sheet has any `confirm.reasons` and `accepted` is not its `digest`, the job waits in `needs_confirmation` before anything is downloaded |
| `download` | The package, with `bytes` progress. A cancel stops it within one block; the partial file is kept, so the next try resumes it |
| `verify` | The signature (the store installs signed packages only), against the signer's keys on GitHub (see "The signer's keys" below), then what the package's own manifest declares. An app whose `compat.python` excludes the Python app environments are made from fails here with `python_mismatch`, before anything is installed. When its digest is not the one accepted, or nothing was declared before the download, the job waits again with the sheet the package gives |
| `weights` | The weights the app downloads from Hugging Face, with `bytes` progress. Left out of `steps` when it downloads none |
| `install` | The app goes into `~/.monorobot/apps/<name>/`, recorded as installed by the app (`origin.via: "app"`) |
| `python` | The app's own Python environment is set up. Only one is set up at a time: the job waits in this step, with the message "Waiting for another setup to finish", while another runs |

The confirmation is `{"id", "kind": "install_sheet", "reasons", "sheet"}`: `sheet` is an install sheet (the
preview's shape), `reasons` the sheet's own `confirm.reasons` before the download, and `["permissions_changed"]`
or `["not_declared"]` after `verify`. Accept it with `POST /v0/jobs/{id}/confirm`; refusing cancels the job.

`done`: `result` is `{"name", "key", "version", "path", "left_out"}`, `key` the store key `<owner>/<name>` as
`GET /v0/apps` says it, `left_out` the robot types the environment was set up without because they don't work on
this OS (as the sheet's `left_out`, and also a type whose driver only the app's own `pyproject.toml` asks for);
the job's log says so too. The first install from the window writes `~/.monorobot/.installed-once`, so later sheets ask only for
what an app declares. An `apps` event follows.

When the `python` step fails, a new app stays installed with its environment `failed` (setting it up again needs
no download), and an update goes back to the version that was there. A cancelled install leaves no app folder and
no environment; a cancelled update leaves the version that was there.

Refused before a job:

| Error | When |
|---|---|
| `400 bad_request` | `ref` is not `<handle>/<app>`, `version` is not a version, or a field has the wrong type |
| `404 not_found` | The catalog doesn't list the app or that version |
| `503 store_unavailable`, `503 offline`, ... | The catalog can't be read, as for `GET /v0/catalog` |
| `403 app_private` | The catalog lists the app and its latest listed version says `"private": true`, and the engine holds no GitHub token: whatever `version` names, an older one included. No request reaches the release. With a token the install goes ahead. After Make public, an older version that still says private installs with no token: the latest listed version decides. A ref the catalog doesn't list keeps its answers (`404 not_found` signed out) |
| `409 name_clash` | Another maker's app, or one installed from a file, has the name and `replace` is false. `info`: `name`, `installed_owner`, `incoming_owner` |
| `409 app_running` | The installed copy is running. `info.name` |
| `409 busy` | Another job works on this app. `info.job_id` |

A job ends `failed` with any of: `not_found`, `needs_update` (the version needs a newer engine; checked before
the download), `app_private` (signed out since the route checked), `name_clash`, `app_running`, `offline`,
`damaged_download`, `disk_full`, `not_signed`, `signer_changed`, `not_trusted`, `rate_limited` (at `verify`, while
GitHub is busy), `weights_unavailable`, `env_failed`, `python_mismatch`, `no_uv`.

**The signer's keys.** `verify` asks GitHub for the signer's keys every time: `<login>.keys` on GitHub's web
host and `GET /users/<login>/ssh_signing_keys` on its API (with the token when signed in). After each answer from
both, the merged keys are kept in `~/.monorobot/cache/signer-keys/<login in lower case>.json` (0600). That copy is
used only when GitHub answers a rate limit, a 5xx or nothing, and only while it is under 24 hours old, together with
whatever GitHub did answer. While GitHub is busy, a package that can't be checked (no usable copy), or that fails
the check against the copy (newer keys may exist), fails with `rate_limited`, never `not_trusted`; with no answer
at all and no copy it is `offline`. So a key a maker adds works at once, and a key a maker removed is refused as
soon as GitHub answers. Sign-out keeps the copies: the keys are public.

#### `POST /v0/apps/{name}/update`

Body `{"accepted": "<digest>"}` or `{}`. `202 {"job": Job}`, kind `update`, target `<name>`: the install job above
with the latest version the catalog lists (for an app it doesn't list, its repo's newest release), over the same
app, for the robot it was installed for. The compat check stays (`needs_update`), and `<name>.backup` keeps the
version it replaces, the one copy kept.

| Error | When |
|---|---|
| `404 not_installed` | No app of that name is installed |
| `409 app_running` | It is running. `info.name` |
| `409 not_from_store` | It was installed from a file, or before monorobot recorded where apps come from |
| `404 not_found` | Neither the catalog nor its repo has it any more |
| `409 up_to_date` | The store has no newer version |
| `403 app_private` | There is a newer version, and the app is a private one (its latest listed version says `"private": true`) while the engine holds no GitHub token. No request reaches the release |
| `409 busy` | Another job works on this app. `info.job_id` |

### Installed apps

#### `GET /v0/apps`

Installed apps: the folders in `~/.monorobot/apps/`, the same ones `monorobot start <app>` runs. The
`<name>.backup` folders and the hidden folders an unfinished install leaves are skipped.

```json
{
  "root": "/Users/you/.monorobot/apps",
  "apps": [
    {
      "name": "pick",
      "path": "/Users/you/.monorobot/apps/pick",
      "ok": true,
      "problem": "",
      "version": "0.2.0",
      "description": "Pick things up",
      "author": "acme",
      "robots": ["hf_so101_follower"],
      "devices": {"required": [], "optional": []},
      "cameras": [{"name": "wrist", "required": true, "description": "on the gripper"}],
      "api_keys": [],
      "permissions": {"network": false, "filesystem_write": [], "gpu": "no"},
      "weights": {"files": 1, "bytes": 10, "from_hugging_face": 0},
      "compat": {"python": "", "monorobot": ">=0.1.0"},
      "license": "",
      "built_at": "2026-10-01T00:00:00Z",
      "backup_version": "0.1.0",
      "key": "acme/pick",
      "origin": {"source": "store", "owner": "acme", "signed_by": "acme", "via": "app",
                 "robot_id": "sim-follower-1", "installed_at": "2026-10-20T09:00:00+00:00"},
      "also_uses": [],
      "remix_of": "",
      "whats_new": "Picks up smaller things.",
      "env": {"state": "ready", "key": "a1b2c3d4e5f6", "built_at": 1791800000000, "error": null},
      "running": false,
      "run_ids": [],
      "ran_on": [],
      "last_run": null,
      "data_dir": null
    }
  ]
}
```

- Sorted by name.
- `ok` is false, with `problem` in plain words, when the folder has no `manifest.json`, a manifest that can't be
  read, or no `main.py` or `robot.yaml`. The other fields are then empty or `null`.
- `permissions` and `devices` are what the maker declares. They are not enforced.
- `cameras` is the app's camera roles, read from its own `robot.yaml`: each camera device's `name` (its role),
  `required` and `description` (`""` when none), in its order; `[]` for none, `null` when the robot.yaml can't be
  read. Which robot camera plays each: see "Camera roles".
- `backup_version` is the version kept in `<name>.backup` by the last update, or `null`.
- `key` is `<owner>/<name>` for an app installed from the store, else `null`.
- `origin` is where it came from: `source` is `store`, `file` or `unknown` (installed before monorobot kept a
  record). `via` is `app` when the desktop app installed it and `cli` for the command line (a record older than
  this field reads `cli`). `robot_id` is the robot it was installed for, or `""`.
- `also_uses`, `remix_of` and `whats_new` are what its manifest says: its second robot (`[]` for none), the store
  app it was copied from (`""`), and what changed in this version (`""`).
- `env` is its Python environment: `state` is `missing` (none set up), `stale` (set up for another engine, Python
  or build of the app: a run sets it up again), `building`, `ready` or `failed`. `key` is the environment's key,
  `built_at` when it was built (Unix milliseconds), and `error` an error object (as a failed job's) when `failed`.
- `running` is true while it runs, started by serve or by `monorobot start` in a terminal.
- `run_ids` are this serve's runs of it that have not ended, newest first. `ran_on` is every robot it ran on, the
  most recent first, from those runs and the run history. `last_run` is its last finished run,
  `{"at": <started_at>, "duration_ms": <ended_at - started_at>, "robot_id": "..."}`, or `null`.
- `data_dir` is the app's data folder, `~/.monorobot/data/<name>/`, once it exists (it is made just before the
  app's first run), else `null`. Uninstalling keeps it.

#### `GET /v0/apps/updates?refresh=`

The apps installed from the store that the store has a newer version of, by name:

```json
{"source": "cache", "fetched_at": 1791800000123, "checked_at": 1791800000200,
 "updates": [{"name": "wave-hello", "key": "convex-robotics/wave-hello", "installed": "0.1.0",
              "latest": {"...": "a catalog version, as in GET /v0/catalog"},
              "notes": "Waves both ways.", "needs_engine": false, "running": false}]}
```

- `source` and `fetched_at` say which catalog was read, as for `GET /v0/catalog`; `refresh=1` reads it again
  first. `checked_at` is when the check ran.
- `notes` is the newer version's `whats_new`. `needs_engine` is true when it needs a newer engine (the update
  would fail with `needs_update`). `running` is true while the installed copy runs (stop it to update).
- Apps installed from a file are never listed. An app the catalog doesn't list is checked against its repo's newest
  release (as the preview reads it), signed in only, with one GitHub call per app at most once an hour; its
  `latest` has no `sha256`, no declared fields and `notes` is `""`.
- The catalog's errors answer as for `GET /v0/catalog` (`503 store_unavailable`, `503 offline`, ...).

#### `POST /v0/apps/{name}/rollback`

Body `{}`. `202 {"job": Job}`, kind `rollback`, target `<name>`, steps `swap, python`:

| Step | What happens |
|---|---|
| `swap` | `<name>` and `<name>.backup` change places. The newer version is kept as the backup, so a second rollback goes forward again |
| `python` | The app goes back to the Python environment it had. When that one is gone, it is set up again, in turn with other setups |

`done`: `result` is `{"name", "key", "version"}`, the version it is back to. When the `python` step fails or is
cancelled, the swap is undone: the app is the version it was, and trying again goes back again. A rollback swaps
local folders and downloads nothing, so it is never `app_private`: a private app goes back a version signed out too.

| Error | When |
|---|---|
| `404 not_installed` | No app of that name is installed |
| `409 no_backup` | There is no earlier version: only an update keeps one |
| `409 app_running` | It is running. `info.name` |
| `409 busy` | Another job works on this app. `info.job_id` |

#### `DELETE /v0/apps/{name}`

Body `{}`. `202 {"job": Job}`, kind `uninstall`, target `<name>`, one step, `remove`: the app, its backup and its
Python environments (`~/.monorobot/envs/<name>/`) are deleted. Its data folder `~/.monorobot/data/<name>/` stays.
`done`: `result` is `{"name", "key", "version", "data_kept"}`, with the version that was installed; `data_kept` is
true when the data folder exists (an app that never ran has none).

| Error | When |
|---|---|
| `404 not_installed` | No app of that name is installed |
| `409 app_running` | It is running. `info.name` |
| `409 busy` | Another job works on this app. `info.job_id` |

#### `POST /v0/apps/{name}/env`

Body `{}`. `202 {"job": Job}`, kind `env`, target `<name>`, one step, `python`: the app's Python environment is set
up (the window's Set up, for an environment that is `missing`, `stale` or `failed`). Only one is set up at a time:
the job waits `queued` while another runs. Already `ready`: it ends at once. `done`: `result` is
`{"name", "key", "env_key", "left_out"}`, `left_out` as an install's. It fails with `env_failed` (`info.reason`, `info.package`), `python_mismatch` or
`disk_full`; a cancel stops `uv` and removes the half-built environment.

| Error | When |
|---|---|
| `404 not_installed` | No app of that name is installed |
| `409 busy` | Another job works on this app. `info.job_id` |
| `503 no_uv` | There is no `uv` to set environments up with (`MONOROBOT_UV`, or one on the `PATH`) |

#### `POST /v0/apps/{name}/remix`

Body `{"new_name": "teleop-mine", "folder": "/Users/you/robots"}`. Copies the installed app into
`<folder>/<new_name>/` as a new app of your own, to change and publish. Answers at once:

```json
{"path": "/Users/you/robots/teleop-mine", "remix_of": "convex-robotics/teleop@0.1.0", "license_note": null}
```

- The copy is the app as installed, without `manifest.json`, `.monorobot-install.json`, `dist/`, `__pycache__`,
  and the weights it references on Hugging Face (they stay referenced in `[tool.monorobot.weights]`). Links and
  special files are left out. Every file is yours to change.
- Its `pyproject.toml` is edited as text, so comments and layout stay: `[project] name` is `new_name`, `version` is
  `"0.1.0"`, `[tool.monorobot] remix_of` credits the original as `"<owner>/<app>@<version>"`, and
  `[tool.monorobot] author` and `publisher` are removed, so the copy publishes under its new maker. A template's
  `# [tool.monorobot]` line becomes the real table, so its commented lines can still be uncommented.
- `remix_of` is what the copy's `pyproject.toml` ends up with: `""` for an app that names no maker (a file install
  with no author), which then keeps any `remix_of` it had.
- `license_note` is plain text when the app's license is not one of MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause,
  ISC or MPL-2.0 (an SPDX expression counts when it allows one of them), or when it names none; otherwise `null`.
  It never blocks the copy.
- `folder` follows the rules for paths in a body; it is made when it is missing. Nothing appears at the path until
  the copy is whole: it is made in a hidden folder next to it, then renamed into place.

| Error | When |
|---|---|
| `404 not_installed` | No app of that name is installed |
| `400 bad_name` | `new_name` is not an app name (lowercase letters, digits, `-` and `_`, starting with a letter, at most 64) |
| `400 bad_folder` | `folder` is outside your home folder, inside `~/.monorobot` or the app itself, not a folder, or can't be written in |
| `409 folder_exists` | Something is already at `<folder>/<new_name>` |
| `409 app_broken` | The installed app has no `pyproject.toml` remix can read and edit |
| `409 busy` | A job installs, updates, rolls back or removes this app right now. `info.job_id` |
| `507 disk_full` | The disk filled up while copying. Nothing is left behind |

### Account

The GitHub account serve uses to install private apps and to publish. It is the same sign-in as
`monorobot login` (`~/.monorobot/credentials.json`, readable by you only), so a sign-in or sign-out in a terminal
shows up here within a minute, and the other way round.

#### `GET /v0/account?verify=`

```json
{"signed_in": true, "login": "tinkerbench", "name": null,
 "avatar_url": "https://avatars.githubusercontent.com/u/9123456?v=4",
 "source": "token", "expired": false,
 "publishing_key": {"state": "ready", "path": "~/.ssh/monorobot_ed25519", "managed": true}}
```

Signed out: `{"signed_in": false, "login": "", "name": null, "avatar_url": null, "source": "", "expired": false,
"publishing_key": null}`.

- `source` is `token` (a saved sign-in), `env` (`MONOROBOT_GITHUB_TOKEN`) or `gh` (the GitHub CLI's login).
- `name` and `avatar_url` come from GitHub's user record, asked at most once in 5 minutes per token. A lookup that
  fails for another reason than the token (offline) is tried again after a minute; the saved login answers
  meanwhile. The credentials file is read at most once a minute.
- `expired` is `true` when GitHub refused the saved token (401). Serve then acts signed out for 5 minutes: GitHub
  calls go out without the token, and the token path answers `401 auth_required`. Signing in again clears it.
- `publishing_key` is the key that signs releases. `state` is `ready` (on the GitHub account), `unregistered` (on
  this computer, not on the account), `needs_upload` (the token could not add it: a scope is missing) or `missing` (no
  key file). `path` starts with `~` for your home. With no key set up yet, `path` is where one will be made and
  `managed` is `false`. With `verify=1`, serve asks GitHub whether the key is on the account instead of trusting
  what was saved.

The key folder is `~/.ssh` for the default home, and `$MONOROBOT_HOME/keys` for any other home, so an engine with
a scratch home never reads, makes or deletes a key in your real `~/.ssh`.

#### `POST /v0/account/login`

Body `{}`. Serve asks GitHub for a one-time code inside the request, then starts a `login` job that waits for the
code to be approved in the browser. `202`:

```json
{"job": {"kind": "login", "target": "", "steps": ["wait", "save"], "...": "the rest of the Job"},
 "device": {"user_code": "ABCD-1234", "verification_uri": "https://github.com/login/device",
            "expires_in": 900, "expires_at": 1791800900000}}
```

Show `user_code` and open `verification_uri`. The job waits in `wait` until the code is approved, then saves the
sign-in in `save`. It ends `done` with `result` `{"login"}`; then an `account` event says who is signed in, and a
`catalog` `access` event follows once the catalog has been read again with the token. Or it ends `failed` with
`login_expired` (the code expired), `login_denied` (the sign-in was declined on GitHub) or `offline`. A cancel
wakes the wait at once and the job ends `cancelled`; nothing is saved.

Signing in from serve makes no signing key: the first publish sets one up. Signing in again as the same account
keeps the key already recorded. Signing in after a sign-out (which keeps the key unless asked) records
`monorobot_ed25519` of the key folder when the account already has it, so `publishing_key.state` reads `ready` at
once; nothing is made or uploaded. Signing in while signed in is allowed: it switches the account.

| Error | When |
|---|---|
| `409 busy` | A sign-in job is already running. `info.job_id` names it. GitHub is not asked for a code |
| `503 offline` | GitHub can't be reached for the code. No job starts |

#### `POST /v0/account/logout`

Body `{"keep_key": true}`; `keep_key` is `true` when left out. Answers `{"signed_in": false, "key_removed": false}`.

Serve forgets the saved sign-in, deletes the catalog copy read with the token (signed out never answers from it)
and the store images read from private repos with it, clears its caches, then sends an `account` event and a `catalog` `access` event (`anonymous`). With
`"keep_key": false` it also deletes the signing key, but only when all of these hold: this home's credentials
record the key as made by monorobot, the key is in this home's key folder, and its `.pub` file still holds the
public key recorded when it was set up. Any other key stays where it is (the log says why) and `key_removed` is
`false`. The key's public half stays on GitHub, so releases it signed keep verifying. `signed_in` stays `true` only
while `MONOROBOT_GITHUB_TOKEN` is set in serve's environment.

`409 busy` while a job works with the sign-in (`info.job_id`): a publish check, a publish, make public,
remove, or setting up the publishing key.

#### `POST /v0/account/token` (shell only)

Body `{}`. Answers `{"login": "tinkerbench", "token": "gho_...", "source": "token"}`: the GitHub token, for the
desktop shell's one exchange with the store server. A page never gets it: any `Origin`, even an allowed one, is
`403 bad_origin`. Under `--shell-key-stdin` it also needs `X-Shell-Key` (`401 unauthorized`). `401 auth_required`
when signed out, or while GitHub's refusal of the token is fresh. The token is never logged and never put in an
error.

#### `POST /v0/account/publishing-key`

Body `{}`. Sets up the key that signs your releases, the first time you publish. `202 {"job": Job}`: a
`publishing_key` job with the one step `key`, target `""`. It shares its slot with the sign-in (`409 busy`, with
`info.job_id`, while either runs), and sign-out waits for it (`409 busy`).

The job uses the key already recorded when it is still on this computer; otherwise a key in the key folder that is
already on your GitHub account; otherwise it makes `monorobot_ed25519` in the key folder. It adds the key to your
account as a signing key, then records it in the saved sign-in (as made by monorobot when it is
`monorobot_ed25519`, so a sign-out with `"keep_key": false` may delete it), and sends an `account` event. It ends
`done` with `result` `{"state": "ready", "path": "~/.ssh/monorobot_ed25519"}`.

When the sign-in may not add signing keys (classic tokens need `admin:ssh_signing_key`), the key is still made and
recorded, `publishing_key.state` reads `needs_upload`, and the job ends `failed` with `scope_missing`: sign in
again, then run the job again, which puts the same key up. Signed in with `MONOROBOT_GITHUB_TOKEN`, nothing is
saved: set `MONOROBOT_SIGNING_KEY` to the key's path.

`401 auth_required` when signed out, before any job starts.

#### `GET /v0/account/apps` and `GET /v0/account/shared`

`200 {"apps": [AccountApp]}`, newest push first:

```json
{"id": "tinkerbench/desk-lamp", "owner": "tinkerbench", "repo": "https://github.com/tinkerbench/desk-lamp",
 "private": true, "description": "Points a lamp where you work.", "latest_version": "0.3.0",
 "robots": ["hf_so101_follower"], "listed": false, "shared_by": null,
 "installed": {"name": "desk-lamp", "version": "0.3.0"}, "pushed_at": 1791800000000}
```

`apps` lists the repos you own or reach as an organization member, `shared` the private repos you were added to
as a collaborator (`shared_by` is the owner). Both keep only repos with the `monorobot-app` topic, which every
`monorobot push` adds.

- `listed` is `true` when the store catalog has the app. A listed app takes `id` (spelled as the catalog spells
  it), `latest_version`, `robots` and `description` from the catalog. Any other app takes `id` from its repo,
  `latest_version` from its newest `v<version>` release with a package (`null` when it has none), `robots` from
  the copy installed on this computer (its manifest's `compat.robots`; `[]` when it isn't installed) and `description`
  from the repo. When the catalog can't be read, every app reads as not listed.
- `installed` is the installed app of that store key (`{"name", "version"}`), or `null`. It is read on every
  request.
- `pushed_at` is when the repo last got a push, or `null`.

GitHub is asked at most once a minute per list; a sign-in or sign-out asks again. `401 auth_required` signed out
(a 401 from GitHub also marks the sign-in expired), `503 offline`, `503 rate_limited`.

### Jobs

Work that takes a while (an install, a sign-in, a calibration) runs as a job. The route that starts one answers
`202 {"job": Job}` at once; the job then reports on the `jobs` event topic until it ends. A job looks the same in
every answer and every event:

```json
{"id": "j_Ab3dEf9hJk2L", "kind": "install", "target": "convex-robotics/teleop",
 "state": "running", "step": "download",
 "steps": ["resolve", "download", "verify", "weights", "install", "python"],
 "progress": {"done": 1048576, "total": 6291456, "unit": "bytes", "rate": 2097152, "eta_ms": 2500},
 "message": "Downloading 6.2 MB",
 "confirmation": null, "result": null, "error": null,
 "created_at": 1791800000000, "updated_at": 1791800001200}
```

| Field | Meaning |
|---|---|
| `kind` | What the job does: `install`, `update`, `rollback`, `uninstall`, `env`, `login`, `publishing_key`, `robots_scan`, `cameras_scan`, `calibrate`, `park`, `driver`, `clip`, `codec`, `publish_check`, ... (more as features land). A `clip` job's steps follow its clip's kind: `collect, encode` for [Save last 30 s], `cut` for a part, `pick, encode` for a summary; its target is the run id, and one clip of a run is saved at a time, of any kind |
| `target` | What it works on: `<handle>/<app>`, an installed app name, a robot id, a run id, a folder, or `""` |
| `state` | `queued`, `running`, `needs_confirmation`, `done`, `failed` or `cancelled` |
| `step`, `steps` | The current step, and the plan in order. The plan may shrink once known |
| `progress` | `unit` is `bytes`, `items` or `none`. `total` is `null` when unknown; `rate` (per second) and `eta_ms` are `null` until two reports exist. Sent at most 5 times a second per job; a new step starts it over |
| `message` | The engine's own words, for logs. A front end writes its own per kind and step |
| `confirmation` | Set only in `needs_confirmation`: what to ask the user, with an `id` (below) |
| `result` | Set in `done`, per kind. Only a `publish_check` also sets it while `running`: the checks so far |
| `error` | Set in `failed`: `{code, message, detail, info?}` as for any error |
| `created_at`, `updated_at` | Unix milliseconds. `updated_at` grows strictly with every change: a change in the same millisecond as the last is stamped one millisecond later, so of two messages about one job, keep the one with the larger stamp |

States go `queued`, `running` (and back and forth with `needs_confirmation`), then `done`, `failed` or
`cancelled`. A second job on the same thing (the same app, the account) is refused before it starts:
`409 busy` with `info.job_id`. Environment builds take turns, one at a time: an `env` job waits in `queued`, any
other job waits in its step with the message "Waiting for another setup to finish". Finished jobs are kept in
memory, the newest 200, and never on disk. When serve stops, running jobs are cancelled. A job cancelled while
still `queued` goes straight to `cancelled`; its work never starts.

#### `GET /v0/jobs?active=`

`{"jobs": [Job, ...]}`, newest first. `active=1` keeps the `queued`, `running` and `needs_confirmation` ones.

#### `GET /v0/jobs/{id}?log=`

`{"job": Job}`. With `log=1`, also `"log": ["line", ...]`, its last 500 lines (tokens are blanked out).
`404 not_found` when there is no such job, or it was dropped from memory.

#### `POST /v0/jobs/{id}/confirm`

Every confirmation has an `id`, a string new for each confirmation of that job (`"1"`, `"2"`, ...). It stays the
same while that confirmation waits, even when serve republishes it with new values (a calibration's `live`
ranges), so an answer names the exact prompt the user saw:

```json
{"id": "2", "kind": "calibrate_step", "step": "range", "live": {"joints": [{"name": "shoulder_pan", "pos": 2048}]}}
```

Body `{"accept": true, "confirmation_id": "2"}`. `accept` (true or false) is required. `confirmation_id` (at most 32
characters) is required to accept and may be left out to refuse; when given, it must be the waiting confirmation's
`id`. Answers `{"job": Job}`, already `running`. `"accept": false` cancels the job.

| Error | When |
|---|---|
| `400 bad_request` | `accept` is missing or not a boolean, or `accept` is true without `confirmation_id` |
| `404 not_found` | No such job |
| `409 job_not_waiting` | The job is not in `needs_confirmation`, was cancelled while it waited (its `cancelled` state may not have reached the `jobs` topic yet), or waits on another confirmation than `confirmation_id`: read the job again and ask again |

#### `POST /v0/jobs/{id}/cancel`

Body `{}` or none. Answers `{"job": Job}` at once; the `cancelled` state follows on the `jobs` topic when the work
has stopped. A download stops within one block, a subprocess is killed. `409 job_finished` when it has ended.

### Robots

The robots this computer knows, kept in `~/.monorobot/robots.json`. SO-101 arms are found on their own: the USB
watcher looks at the serial ports once a second, waits half a second for a new board to settle, then probes it
(reads only: nothing moves and torque is never changed) and saves what it found. Other robots are added by hand.
A robot's id follows its USB board, not the arm: `usb-<serial>`, `usb-loc-<place on the bus>` for a board
without a serial number, `net-<host>` for a robot added by its address, `sim-<follower|leader>-<n>` for a
simulated arm.

The USB watcher:

- probes a board on its own only when its USB ids are the SO-101 board's (`known.auto`), it is not busy, and
  serve is not driving it. A generic chip (the CH340) is listed but never opened unless someone adds it by hand;
- probes each board once per plug. A board that does not answer like an SO-101 (`not_so101`, `no_answer`) is
  remembered by its serial number until serve restarts, and asked again only by a scan or a probe;
- saves a new board as found; when the probe can't tell a follower from a leader, as a follower that needs the
  user's answer (`setup.reason: "role"`). The same board in another USB socket keeps its id and name. A board the
  probe put on the other arm changes type, unless the user gave its role: then the user's answer wins;
- stores a saved arm it finds with a motor's torque on as `holding` (left holding while serve was not watching).
  A probe never moves the stored state back to `rest`;
- makes a robot offline when its board goes, and says `lost`;
- checks every few seconds whether another program holds a saved SO-101 board's port (`known.auto`), so the
  robot reads `busy`. A generic chip is never opened on a timer: an open can reset a controller on the board.

Under `MONOROBOT_SIM_ONLY=1` (and with `MONOROBOT_USB_WATCH=0`) the watcher does not run.

Simulated robots, a simulated SO-101 follower and leader that apps for the real pair run on, are added by hand
(`POST /v0/robots` with `via: "sim"`) and work under `MONOROBOT_SIM_ONLY=1`, where they are the only robots that
do. The watcher never finds one and `GET /v0/ports` never lists one. Each gets the smallest free number:
`sim-follower-1`, then `sim-follower-2`; forget the first and the next one added is `sim-follower-1` again. Its
name is the arm it stands in for ("SO-101 follower"); a front end adds "Simulated" wherever it shows one. The arm
lives in its state file, `~/.monorobot/sim/<id>.json`, which serve and the arm's adapter both write under the
file's lock, each its own fields: serve writes `connected` (`POST /v0/robots/{id}/simulate`) and
`calibrated_at`, the adapter the pose and the motors. A new one starts folded at rest, torque off, plugged in and
not calibrated (`calibration.state` `default`). `connected` follows the file, read again when it changes and at
least once a second.

The kinematic twins (`sim_agilex_piper`, `sim_ufactory_xarm6`, `sim_ufactory_xarm7`, `sim_ufactory_lite6`,
`sim_franka_fr3`, `sim_universal_robots_ur5e`) are added the same way. They have no role, so each is
`sim-arm-<n>`, named after its real arm ("xArm 6"), and a new one starts at its real driver's home pose. A run
passes it only `robot_id`.

#### `GET /v0/robot-types`

`{"types": [RobotType, ...]}`, every type this engine knows, in a fixed order:

```json
{"slug": "hf_so101_follower", "name": "SO-101 follower", "model": "SO-101", "maker": "Hugging Face",
 "kind": "arm", "role": "follower", "family": "hf_so101", "extra": "hf_so101",
 "macos": "auto", "linux": "auto", "works_on_this_os": true, "connect": "usb", "add_by_hand": ["usb"],
 "simulated": false, "stands_in_for": null, "stop_effect": "holds",
 "capabilities": ["arm", "gripper"],
 "joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
 "usb_ids": ["1a86:55d3", "1a86:7523"], "default_net_port": null, "machines": [],
 "runs_on": ["macOS", "Linux"], "preview": false, "device_kwargs": ["port"], "lower": "release"}
```

Show `name`, never `slug`. `macos` and `linux` are `auto` (found on its own), `by_hand` or `no` on each OS;
`works_on_this_os` is the running OS's column read as "not `no`", and false on any other OS. The YAM Pro pair and
the Go2 are `no` on both until their drivers build. `connect` is how the robot reaches the computer: `usb`, `sim`, `can` or `network`.
`add_by_hand` lists how people may add one: `usb`, `address` or `sim`. `stop_effect` is what it does after a
Stop: `holds` (torque stays on), `released`, `settles` or `stops`. A simulated type has `simulated: true` and
`stands_in_for` the real type it plays. `machines` lists the machines the type works on (`x86_64`, `arm64`) when its
driver runs on some only, the FR3 on `x86_64`; an empty list is every machine. On a machine it leaves out,
`works_on_this_os` is false, while `macos` and `linux` still give the OS columns: read `works_on_this_os` to know
whether the type can be added on this computer. `runs_on` is where the app can run the type, to show as is: each OS whose
column is not `no`, as `macOS` or `Linux` when it runs on every machine of that OS, else once per machine it runs
on there, as `Linux x86_64`. The FR3 and the Panda give `["Linux x86_64"]`, the Go2 `["macOS", "Linux x86_64"]`. It
is `[]` when no OS column allows the type: the YAM Pro, whose driver needs a source build the app cannot do, though it
runs on Linux from a terminal. It is the same on every computer, and says nothing of the Python version: read
`works_on_this_os` for this computer. `preview` is true for a type nobody has run on a real robot yet; show it as
"Preview: not yet run on a real robot".
`device_kwargs` lists the adapter's arguments that each name one device: `["port"]` for a USB type that names none of
its own, `["left_port", "right_port"]` for the two-arm SO-101 sets and XLeRobot, `["channel"]` for a CAN type that
names none of its own, `["right_channel", "left_channel"]` for the two-arm OpenArm types (the 2.0 pair and its leader
pair, and the 1.0 pair), `[]` for a type added by its address or simulated. `lower` is how the window lowers a type
that holds after a Stop: `release` (to its rest pose, then its motors off), `hold` (to its rest pose, held there by
its own controller while it has power) or `null` (no Lower).

#### `GET /v0/ports`

Every serial port, for "Add by hand", one per USB board:

```json
{"ports": [{"device": "/dev/cu.usbmodem5B3D0502141", "vid": "1a86", "pid": "55d3",
            "serial_number": "5B3D050214", "location": "20-1.2", "description": "USB Single Serial",
            "manufacturer": "", "product": "USB Single Serial", "known": {"family": "hf_so101", "auto": true},
            "busy": false, "access": "ok", "robot_id": "usb-5B3D050214"}]}
```

- One board is one entry: with WCH's own driver a CH343 shows as both `cu.usbmodem*` and `cu.wchusbserial*`, and
  the `cu.usbmodem` device is kept.
- `known` names the robot family the USB ids point to, and whether the watcher probes it on its own (`auto`);
  `null` for a port no robot type uses. `vid` and `pid` are `null` for a port that isn't on USB.
- `busy` is true while another program holds the port, or a run or job of this engine uses it. Only ports a
  robot type finds on its own (`known.auto`) are opened for a moment to find out (no reset, no data); any other
  port, a saved robot's on a generic chip included, reads `false` and is never opened by this list.
- `access` is `ok` or `denied`: whether this account may open the port, read for every port without opening it
  (`access(2)`, which honours the device's ACL). A `denied` port reads `busy: false` and is never opened. A port
  first seen less than a second ago reads `ok` whatever it says: on Linux pyserial lists a new `ttyACM` before
  udev's rule and ACL land, so a plug-in never flashes the access message.
- `robot_id` is the saved robot on that board, or `null`.

Listing opens no port to read from it. Under `MONOROBOT_SIM_ONLY=1` the answer is `{"ports": []}`.

#### `POST /v0/robots/probe`

Body `{"port": "/dev/cu.usbmodem5B3D0502141", "type": "hf_so101_follower"}` (`type` optional). Asks the motors on a
listed port which robot they are, and answers `ProbeResult`, in about 30 ms:

```json
{"port": "/dev/cu.usbmodem5B3D0502141", "family": "hf_so101", "ok": true,
 "role": "follower", "type": "hf_so101_follower", "rule": "volts",
 "motors": [{"id": 1, "model": 777, "volts": 12.1, "p_coef": 16, "torque": 0, "pos": 2048, "temp_c": 31}],
 "missing": [], "volts": 12.1}
```

- `ok` is `true` (an SO-101 answered), `false` (with `reason`: `no_answer`, `not_so101` with the other
  `models`, or `incomplete` with the `missing` motor ids) or `null` (the type has no probe; nothing was opened).
- `role` is `follower`, `leader` or `unsure` (then `type` is `null`, and the user says which). `rule` says what
  decided: `volts` (the supply), `p_coef` (the follower setup's P coefficient) or `torque` (an arm holding). An
  arm that reads 7 V or less and the factory P 32 is `unsure` when it holds: a leader left holding reads so too.
  The watcher never changes a saved robot's type on `torque` alone; it asks (`setup.reason: "role"`).
- It reads only: the port is opened exclusively with DTR and RTS low, and only Feetech PING and READ packets are
  sent. lerobot is never used.

| Error | When |
|---|---|
| `400 bad_request` | An unknown `type` |
| `404 port_gone` | The port is not listed (unplugged) |
| `409 port_busy` | Another program holds the port, or a run or job of this engine uses it |
| `409 port_denied` | This account may not open the port (`EACCES` or `EPERM`): `info` has `fix` and `command`, the one fix for this computer. Never for a port in its first second, which gets that second first |
| `409 robot_not_runnable` | `MONOROBOT_SIM_ONLY=1` (`detail` "sim only"): nothing is opened |

#### `GET /v0/robots`

`{"robots": [Robot, ...], "scanned_at": 1791800000000}`, in the order they were added. `scanned_at` is when serve
last looked for robots on request (a scan), or when it started.

```json
{"id": "usb-5B3D050214", "type": "hf_so101_follower", "name": "Left arm", "via": "usb",
 "port": "/dev/cu.usbmodem5B3D0502141", "host": null, "net_port": null,
 "usb": {"serial_number": "5B3D050214", "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
 "calibration": {"id": "usb-5B3D050214", "state": "calibrated", "at": 1791800000000},
 "cameras": [{"name": "wrist", "index": 1, "unique_id": "0x1420000046d0825", "label": "Arducam"}],
 "role_source": "probe",
 "detection": {"usb_id": "1a86:55d3", "port": "/dev/cu.usbmodem5B3D0502141", "motors_answered": [1, 2, 3, 4, 5, 6],
               "missing": [], "volts": 12.1, "role": "follower", "rule": "volts"},
 "added_at": 1791800000000, "last_seen_at": 1791800000000,
 "connected": true, "runnable": true,
 "state": "ready", "state_since": 1791800000000, "kept": false,
 "run_id": null, "job_id": null, "setup": null}
```

| Field | Meaning |
|---|---|
| `via` | `usb`, `address` or `sim` |
| `connected` | Its USB board is plugged in (a simulated arm: its state file says so). A robot added by its address counts as connected |
| `runnable` | `false` for a robot added by its address whose type can't run that way (it can when its type's adapter takes the address, `RobotType.address_kwargs`: the host and port for Pepper, the network arms and the Reachy Mini, the host alone for the Franka arms and the Unitree robots), a type that doesn't work on this OS, and under `MONOROBOT_SIM_ONLY=1` every robot that isn't simulated. A robot added by its address stays `connected: true` (not checked live); a run checks it answers |
| `calibration` | `{id, state, at}`: `state` is `calibrated` (a calibration file under its id), `default` (the packaged approximate one, also when the file under its id is a copy of it, as a first run leaves), `missing` or `none` (the type needs none) |
| `role_source` | Who settled its type: `probe`, `user` (answered the role question) or `type` (added by hand with a type) |
| `detection` | What the probe read when it was found or added, or `null` for a robot added without a probe |
| `state` | The first that applies: `offline`, `busy` (another program holds its port), `calibrating` or `lowering` (a job on it), `starting`, `running`, `guiding` (a leader in a run), `stopping`, `hold_unknown`, `holding`, `needs_setup`, `ready`. `hold_unknown`: its motors stopped answering (a power supply cut, a cable out) while it held or was to hold, so Robot App Store can't tell whether it holds or dropped; the window says "Robot App Store can't reach the motors: support the arm" and offers Lower and release (once the motors answer) and "released by hand" (`POST /v0/robots/{id}/released-by-hand`) |
| `setup` | While `needs_setup`: `{"reason": "access" or "role" or "calibration" or "driver", "job_id": null}`; on a single arm a two-arm set claims, which always reads `offline`: `{"reason": "in_set", "job_id": null, "robot_id": <the set's id>}`; else `null`. `in_set`: an older engine found the set's arm again as a single arm (see "Two-arm sets"). `access`: the USB watcher found that this account may not open the robot's port (never in the port's first second); a run, calibrate or park on it answers `409 port_denied`, and the robot reads as before once its access is `ok` again (the watcher reads it at every look and probes the port within two seconds). An `access` setup also carries `port_denied`'s `fix` (`rule`, `dialout` or `replug`) and `command` (the one line for this computer, or `null`), so the window can show them before any run is tried. `driver`: a robot plugged in by USB whose driver isn't ready on this computer (see "Drivers"); `job_id` is then the `driver` job getting it ready, or `null`. It never blocks a run: the app's environment carries the driver. A simulated arm never needs one |
| `kept` | `true` after Keep holding, until the arm is lowered or runs again |
| `hold_needs_the_process` | Only while a live driver holds it after its app ended (see "Holds that need the driver"): `true`, right after `kept`. Absent for every other robot, an SO-101 always |
| `hold_unknown` | Only while `hold_unknown`: `{"reason": "motors_unreachable", "run_id": "r_..." or null, "job_id": "j_..." or null}`, the run whose driver couldn't reach the motors at its end, or the "Lower and release" job that found them silent; `reason` is `partly_released` when a Lower's release left some motors on. Else `null` |
| `at_rest` | `true` only while `holding` after a Lower folded it at its rest pose and left it powered, held by its own controller: it still holds, so warn as for any holding arm. A run clears it just before its app is started, also when the arm stays `holding` (its stored `state_since` then does not move); so do "I've put it down", a Lower that takes the arm over again and any other change of state. Only a run whose app's process could not be made puts it back. `false` otherwise |
| `last_seen_at` | When its board was last plugged in or seen going |

#### `GET /v0/robots/{id}`

`{"robot": Robot, "history": {"first_seen_at": 1791800000000, "runs": 3, "run_ms": 240000, "clips": 0, "recent": [RunSummary]}}`.
`first_seen_at` is when it was added. `runs` counts the finished runs it took part in (as the main robot or as an
`also_uses` robot, from the run history), `run_ms` adds up how long each of them was `running`, and `recent` is
the last 5, newest first, as `GET /v0/runs/history` gives them. `clips` counts the saved clips of it (see
"Clips"). `404 robot_unknown` when serve doesn't know the id.

#### `POST /v0/robots/scan`

Body `{}`. Starts a `robots_scan` job (step `scan`) that looks at the ports now and probes every one the watcher
would, the remembered ones too. A board plugged in just before is waited for until it has settled (at most half a
second), so it is in the answer. It ends `done` with the robot ids it found, lost and changed:
`{"found": ["usb-5B3D061177"], "lost": [], "changed": ["usb-5B3D050214"]}`. Under `MONOROBOT_SIM_ONLY=1` it opens
nothing and finds nothing. `409 busy` while a scan runs.

#### `POST /v0/robots`

Adds a robot by hand. Answers `{"robot": Robot, "probe": ProbeResult or null}`, and sends `robots` `found`.

- `{"via": "usb", "port": "/dev/cu...", "type": "hf_so101_follower", "name": null, "force": false}`: the port must
  be listed. When the type has a probe it runs, even on a generic chip (the user asked); a probe that fails is
  `422 probe_failed` unless `force`. Saved with the type given (`role_source: "type"`), so the watcher never
  probes it again, and with `detection` from the probe. A type with no probe (the AL5D, the Create 2) is saved
  after checking that no other program holds the port.
- `{"via": "address", "host": "192.168.1.40", "net_port": null, "type": "softbank_pepper", "name": null}`: a 1
  second TCP connection to `net_port`, else the type's own port (Pepper's 9559), then saved as `net-<host>`. The
  answer adds `"checked": true` when the connection was tried, `false` when the type has no port to try (the
  Franka arms and the Unitree robots, whose adapters take the host alone): then nothing was checked, and a
  `net_port` for such a type is `400 bad_request`. A run of a Unitree robot also sets `interface` to `null`
  (`RobotType.address_clears`), so an interface in the app's robot.yaml can't take the run to another robot.
- `{"via": "robot_computer", "host": "..."}`: `501 coming_soon`.
- `{"via": "sim", "type": "sim_so101_follower", "name": null}` (or `sim_so101_leader`): a simulated arm, with
  id `sim-follower-<n>` or `sim-leader-<n>`, nothing probed (see simulated robots above). A kinematic twin
  (`sim_ufactory_xarm6` and the others) gets `sim-arm-<n>`. It works under `MONOROBOT_SIM_ONLY=1`.

`type` must be one whose `add_by_hand` lists that `via`. `name` (optional) is 1 to 40 characters once trimmed, with
no control characters; without one the robot gets its type's name.

| Error | When |
|---|---|
| `400 bad_request` | A missing or unknown `via` or `type`, a type not added that way, a bad `name` or `net_port`, or a port that is not a USB board |
| `400 bad_address` | `host` is empty, or not letters, digits, dots and dashes |
| `404 port_gone` | The port is not listed |
| `409 robot_exists` | That board (or that address) is a robot already. `info.robot_id` names it |
| `409 port_busy` | Another program holds the port, or a run or job of this engine uses it |
| `409 port_denied` | This account may not open the port, as for the probe |
| `409 robot_not_runnable` | `MONOROBOT_SIM_ONLY=1` and `via` isn't `sim` (`detail` "sim only"): no port or address is reached |
| `422 probe_failed` | The probe did not find that robot: `info` has `reason`, `missing` and `models` |
| `422 no_answer` | Nothing answered at the address within a second |
| `501 coming_soon` | A robot computer |

#### `PATCH /v0/robots/{id}`

Body `{"name"?, "role"?, "cameras"?}`; each field present is changed. Answers `{"robot": Robot}` and sends
`robots` `changed`.

- `name`: 1 to 40 characters once trimmed, no control characters.
- `role`: `follower` or `leader`, for an SO-101 arm only. It answers the role question and sets the type
  (`role_source: "user"`); the watcher then never changes it. A robot still named after its old type gets the
  new type's name.
- `cameras` replaces the list: each `{"name": "wrist", "index": 1, "unique_id": "0x14..." or null}`, `name` a
  lowercase word (`[a-z][a-z0-9_]{0,31}`) used once, `index` the camera's slot (0 to 99), at most 16. Each gets
  `label`, the camera's name from `GET /v0/cameras` when that list knows it, else `null`.

| Error | When |
|---|---|
| `400 bad_request` | A bad field, or a `role` for a robot that isn't an SO-101 arm |
| `404 robot_unknown` | No such robot |
| `409 robot_in_use` | `role` while a run or a calibrate or park job uses the robot, or `cameras` while a run does. `info.job_id` and `info.run_id` name them |

#### `DELETE /v0/robots/{id}`

Body `{}` or none. Forgets the robot and answers `{"removed": "<id>"}`; `robots` `removed` carries it as it was.
The camera roles saved for it (see "Camera roles") go too.
Its calibration file stays where lerobot keeps it. A board that stays plugged in is found again on its next plug,
or by a scan. A simulated arm's state file (`sim/<id>.json`) and its lock are removed with it.

| Error | When |
|---|---|
| `404 robot_unknown` | No such robot |
| `409 robot_in_use` | A run or a calibrate or park job uses it. `info.job_id` names the job and `info.run_id` the run |
| `409 robot_holding` | It is plugged in and holding its position: lower and release it first. For a robot its driver holds: "Lower or release Left arm first." For a WidowX AI or Kinova arm a Lower folded at its rest pose, still powered (`at_rest`): "Left arm is folded but still powered. Support the wrist, switch it off, then press I've put it down." |
| `409 robot_hold_unknown` | It is plugged in and reads `hold_unknown`: lower and release it once its motors answer, or say it is released by hand (`POST /v0/robots/{id}/released-by-hand`). `info.robot_id` names it |

#### `POST /v0/robots/{id}/simulate`

Body `{"event": "unplug"}`, `{"event": "plug"}`, `{"event": "power_off"}` or `{"event": "power_on"}`. Fakes
pulling a simulated arm's USB cable, or plugging it back, or cutting its motors' power supply (the cable still in),
or giving it back, and answers `{"robot": Robot}`. Serve writes `connected` or `powered` into the arm's state file.

- `unplug`: the robot reads `connected: false` and `offline`, `robots` `lost` goes out, and serve treats it like a
  real unplug. An app driving the arm finds it gone: every call but a stop fails, as with a real arm whose cable
  is out.
- `plug`: the robot is connected again and `robots` `found` goes out. An app connects to it again on its next run.
- `power_off`: the robot stays connected; an app driving the arm finds its motors silent, as a real arm whose
  12 V supply cut out: every call but a stop fails with lerobot's "Timeout error" (its read gets no answer), a stop can't freeze
  it, and its run ends `after: "hold_unknown"`. A connect (a run, Lower and release) finds no motor ("Missing motor
  IDs"). `power_on`: the motors answer again, torque off.
- Asking for what already is (an unplug of an unplugged arm) changes nothing and sends no event.

| Error | When |
|---|---|
| `400 bad_request` | `event` is missing or not `unplug`, `plug`, `power_off` or `power_on` |
| `404 robot_unknown` | No such robot |
| `409 not_simulated` | The robot is not simulated |

#### `POST /v0/robots/{id}/calibrate`

Body `{}`. Starts a `calibrate` job, steps `connect`, `middle`, `range`, `rest` and `save`, one at a time per robot,
and answers `202 {"job": Job}`. The robot reads `calibrating` until the job ends. Its motors turn off at `connect`
(tell the user to hold the arm first). Then the job waits on a `calibrate_step` confirmation for each of the three
things only a person can do:

```json
{"id": "1", "kind": "calibrate_step", "step": "middle", "live": null}
{"id": "2", "kind": "calibrate_step", "step": "range",
 "live": {"joints": [{"name": "shoulder_pan", "pos": 2048, "min": 900, "max": 3100}]}}
{"id": "3", "kind": "calibrate_step", "step": "rest", "live": null}
```

- `middle`: the arm is in the middle of its range. Confirming sets the motors' homings.
- `range`: the user moves every joint from one end to the other. `live` has each motor's raw position and the
  lowest and highest seen so far, republished at most 5 times a second under the same `id`. `wrist_roll` turns all
  the way round, so its range is 0 to 4095. When a joint never moved, confirming asks again: a new `range`
  confirmation, and the job's `message` names the joint.
- `rest`: the arm is folded as it rests. Its pose becomes `rest_pose_deg` in `robots.json`.

Then `save` writes the calibration under the robot's calibration id, and the job ends `done` with
`{"robot_id": "usb-5B3D050214", "calibrated_at": 1791800000000}`; the robot's `calibration.state` reads
`calibrated`. Cancelling, or refusing a confirmation, keeps the old calibration.

A real SO-101 is calibrated by a helper process (`monorobot robot calibrate-session`, hidden) that runs with the
first Python on this computer that can import the arm's driver: the driver's own environment (when it is ready, see
"Drivers"), else the newest ready app environment built with that driver, else serve's own when it has lerobot. It
runs in serve's
home folder with `python -P`, so a `monorobot/` or `lerobot/` folder where serve was started is never imported in
place of the driver's. It follows lerobot's
own calibration, turns torque off and never on, and never moves the arm. A simulated SO-101 calibrates in serve, with
ranges that widen over 2 seconds; `save` writes `calibrated_at` into its state file. A simulated unplug
(`POST /v0/robots/{id}/simulate`) fails its job with `robot_offline` once the step on screen is confirmed.
A twin of an arm that has no calibration (the xArm, Lite 6, UR5e, FR3 and Piper twins) reads calibration `none`,
as its real arm does, and calibrate on it answers `409 no_calibration`.

| Error | When |
|---|---|
| `404 robot_unknown` | No such robot |
| `409 robot_not_runnable` | `MONOROBOT_SIM_ONLY=1` and it isn't simulated (`detail` "sim only"), whatever its type: nothing is started. `info.robot_id` names it |
| `409 no_calibration` | Its type has no calibration (`calibration.state` is `none`) |
| `409 robot_in_use` | A run or another calibrate or park job uses it. `info.job_id` names the job and `info.run_id` the run |
| `409 robot_offline` | It is unplugged or switched off. `info.robot_id` names it |
| `409 port_denied` | This account may not open its port (it reads `needs_setup`, `setup.reason` `access`, or the role re-check below is refused). `info` is `{robot_id, fix, command}` |
| `409 port_busy` | It reads `busy`, or the role re-check below can't open its port: another program holds its USB port. `info.robot_id` names it |
| `409 robot_needs_setup` | Its board has no USB serial number (`usb-loc-...`: its identity follows the USB socket), and its motors, read before anything turns them off, answer as the other role (a leader saved as a follower, or the other way round). `info` is `{robot_id, reason: "role"}`; the robot then reads `needs_setup`, `setup.reason` `role`, until the role is answered (`PATCH` with `role`) |
| `409 robot_hold_unknown` | It reads `hold_unknown` (checked before the role re-check, so nothing is opened): it may hold, and nothing can tell. `info.robot_id` names it |
| `409 robot_holding` | It holds its position, and its motors would go limp: lower and release it first |
| `409 driver_missing` | A real arm, and no Python on this computer can import its driver yet. `info.family` names it: `POST /v0/drivers/{family}/prepare` gets it ready |

The refusals come in the order of this table: the first that applies answers, and no job is made. The job itself
fails with `robot_offline` when the arm goes away or its motors stop answering, with `port_busy` (`info.robot_id`)
when another program takes its port after the job started, with `port_denied` when the helper may not open it, and
with `robot_holding` when the helper finds a motor
with torque on (the arm then reads `holding`, whatever `robots.json` said before).

#### Two-arm sets

A two-arm SO-101 set (`hf_so101_bimanual`, the followers, and `hf_so101_bimanual_leader`) is one robot with two
boards, one per arm. Preview: not yet run on a real robot. It is made in the window from two SO-101 arms already in
My robots, or bound from a terminal; each arm keeps its own calibration. A set is never found on its own, only its
arms are, and it is never added by one port: its rows keep `add_by_hand = []`. Only these two types are sets
(`SET_TYPES` in `serve/robots.py`); nothing keys on a type having two device settings.

Stored in `robots.json` with `port` and `usb` `null` and a `devices` list, one entry per name of the type's
`device_kwargs`, in that order: `{"setting": "left_port", "port": "/dev/cu...", "usb": {serial_number, vid, pid,
location}, "calibration_id": "usb-5B3D050214"}`. Its id is `usb-set-<the left board's serial>` (or
`usb-set-loc-<place>`) and never changes. The schema stays `monorobot-robots/1`; a robot with one board writes no
`devices` key. An older engine keeps `devices` and writes it back, but sees a set as a USB robot with no port: it
won't run it, and its "I've put it down" would clear the set's hold without asking the arms (it counted a USB robot
with no port as silent). The desktop app ships its own engine, so that happens only after going back to an older
app. That engine also finds each arm again as a single SO-101; back on this engine, a single arm whose board a set
claims reads `offline` with `setup: {"reason": "in_set", "robot_id": <the set>}`, never runs, and is never forgotten
on its own.

Going back to an older engine and returning has a like gap for `at_rest` (a WidowX AI or a Kinova a Lower left
folded and still powered). An older engine keeps the mark in `robots.json` and writes it back unchanged, and its run
on an arm already stored `holding` writes nothing there. So an arm that such a run moved reads as folded at its rest
pose again back on this engine (`holding` with `at_rest: true`), wherever the run left it. It still reads `holding`,
so it is still warned about as a powered arm, but it is said to be folded at its rest pose when it may not be.

`POST /v0/robots` with `{"via": "usb", "type": "hf_so101_bimanual", "ports": {"left_port": "/dev/cu...",
"right_port": "/dev/cu..."}, "absorb": ["usb-5B3D050214", "usb-5A7A017927"], "name": null}` makes a set. `absorb`
names the single arms already in My robots on those boards. Answers `{"robot": Robot, "probes": {"left_port":
ProbeResult, "right_port": ProbeResult}}`. Every check runs before anything is saved, in this order, and a refusal
about one arm names it in `info.setting`:

| Error | When |
|---|---|
| `400 bad_request` | `port` and `ports` both, `ports` on a type that isn't a set, `port` alone on a type with more than one device setting, `ports` without exactly the type's settings, `force`, or `absorb` not a list of at most two robot ids |
| `404 port_gone` | A port is not listed |
| `422 same_board` | Both arms are one board: the same board, or one device once links and macOS's `tty.`/`cu.` are followed. "Each arm needs its own board." |
| `409 port_busy` | A port is serve's own (a run or a job uses it) |
| `409 robot_exists` | A board is already a robot that `absorb` doesn't name. `info.robot_id` names it |
| `404 robot_unknown` | `absorb` names a robot this computer doesn't know |
| `409 robot_in_use` | A robot to absorb is in a run or a job |
| `409 robot_holding` | A robot to absorb is `holding` or `hold_unknown`: lower it first. Checked again just before the save, so an arm a run left holding meanwhile is refused too |
| `409 not_this_arm` | A robot to absorb is not a single SO-101 of the set's kind (follower or leader) on one of its boards |
| `422 probe_failed` | An arm's read-only probe failed. A set has no `force` |
| `409 robot_needs_setup` | An arm answers as the other role, or can't tell (`unsure`): a leader driven as a follower would move. `info.reason` is `role` |

On success the absorbed arms are removed (`removed` events) and the set is saved, each arm with the calibration id
of the arm it came from (else its board's id), then `found` goes out. The arms' cameras, rest poses and run history
stay with their old ids; the set starts with none. A board found with a motor's torque on makes the set `holding`.

The robot payload's `devices` is `null` for a robot with one board, else each arm's `{setting, port, usb,
connected, busy, access, calibration: {id, state, at}}`. The set is `connected` when both boards are, `busy` or
denied (`setup.reason` `access`, with `setting`) when either is. Its `calibration` is its worst arm's (`missing`,
then `default`, then `calibrated`), with `id` `null`; each arm reads the single arm's file,
`robots/so_follower/<calibration_id>.json` (`teleoperators/so_leader/` for the leader set). The USB watcher
updates the port of the board that moved, makes the set offline and sends `lost` once when either board goes (a run
on it stops as for one arm), and never takes a set's board as a new single arm. `GET /v0/ports` gives each port's
`setting` (`null` for a port that isn't a set's arm).

- `POST /v0/robots/{id}/calibrate` takes `{"device": "left_port"}`: required for a set, `400` for a robot with one
  board. It calibrates that arm as the single SO-101 it is, on its port and calibration id; refusals name the arm.
  A set keeps no rest pose of its own, so the job's result is `{"robot_id", "device", "calibrated_at"}`. What the
  helper finds once the job runs (`port_busy`, `port_denied`, `robot_offline`, `robot_holding`) carries
  `info.robot_id` (the set) and `info.setting` (the arm) too: `port_denied` and `robot_offline` are worded for that
  arm ("Pair, right arm"), before the job and in it alike, and a refused port's fix (`info.fix`, `info.command`) is
  worked out for that arm's port, since the set has none of its own. An arm found holding stores the set
  `holding`, and its words name the set, which is what a Lower takes. A helper that fails by itself (it ended
  early, it did not answer in time) fails the job with `internal`, as one arm's does, with the same two `info`
  keys and the arm named in `detail` ("CalibrationFailed: the right arm: ...").
- `PATCH /v0/robots/{id}` with `{"swap_sides": true}` swaps the two arms' ports, boards and calibration ids (an
  app's "left" was the other arm). `409 robot_in_use` or `robot_holding` while it runs or holds; `400` on a robot
  with one board, and `400` when the body asks for any other change too, so a refused body changes nothing. A set's `role` can't be changed.
- `POST /v0/robots/{id}/released-by-hand` asks each arm, read only, under that arm's port lock. An arm out is
  `409 robot_offline`, an arm whose motors answer `409 motors_answer` ("{robot}'s right arm still has power.
  Switch it off first, then press I've put it down."), each with `info.setting`. Only both silent clears the hold,
  and the log line names both answers. For every USB robot, one with no port saved is `409 robot_offline`, never
  silent.
- `POST /v0/robots/{id}/park` lowers a follower set one arm after the other, and answers `409 no_park` for a leader
  set, which holds nothing after a Stop and has no Lower (even when it is stored `holding`): see "Lowering a set".
- A run sends the set driver `left_port`, `right_port`, `left_robot_id` and `right_robot_id` (each arm's
  calibration id), `use_default_calibration: true`, and `on_exit: "rest"` for the follower set; never `port`,
  `robot_id`, `connect_mode` or a rest pose. An arm with no calibration file of its own, when exactly one set of its
  type is known, gets `<side>_calibration_path`: the file its terminal default id left
  (`hf_so101_bimanual_left.json`). Each arm's port is checked free, a set with an arm out is `robot_offline`, and an
  arm known by its USB socket has its role checked; refusals name the arm in `info.setting`. `monorobot start`
  then checks the two ports are two devices.

### Cameras

The cameras on this computer, for a robot's camera picker. Listing them opens nothing; only a scan opens each camera
slot, briefly, so its light may turn on and macOS may ask to let Robot App Store use the camera.

#### `GET /v0/cameras`

```json
{"cameras": [{"index": 1, "name": "Intel RealSense D435i · color",
              "model_id": "UVC Camera VendorID_32902 ProductID_2874",
              "unique_id": "0x1420000080860b3a", "vid": "8086", "pid": "0b3a", "kind": "realsense", "view": "color",
              "width": 640, "height": 480, "fps": 30, "picture": "color", "present": true, "usb_only": false,
              "in_use_by": null, "attached_to": [{"robot_id": "usb-5B3D050214", "name": "wrist"}]}],
 "scanned_at": 1791800000000, "names_only": false, "none_listed": false, "restart_needed": false}
```

- The answer is what serve knows, and never opens a camera. It follows the system's list (AVFoundation's on macOS,
  or `system_profiler`'s when that fails; sysfs's on Linux), read again when the last read is over 2 s old, and every
  2 s while an events client listens for `cameras` (see "Camera events"): nothing is opened to read it. Before the
  first scan it holds the names only, with `names_only: true`: then `index`, `width`, `height`, `fps` and `picture`
  are `null`. `scanned_at` is when the last scan ran, or, before one, when the names last changed.
- `present` is true while the camera is plugged in: the system lists it now. A camera the system stops listing
  stays in the list with `present: false`, `index: null` and `in_use_by: null` (the window says "Not plugged in")
  until it comes back or the next scan; one it starts listing joins at the end, known by name only (`index`
  `null` until a scan opens it). A system list that can't be read changes nothing.
- macOS only (never on Linux, never under the test switches): macOS's camera service can stop listing every camera,
  the Mac's own too, while they stay plugged in, and a program that keeps running can keep that empty view after the
  service recovers. `none_listed` is true while macOS lists no camera at all. When the list is empty or misses a
  camera serve knew (and at every scan), serve reads the USB devices (`ioreg`, about 30 ms; nothing opens): a
  camera macOS doesn't list that is still on USB has `present: false` and `usb_only: true` (plugged in, but macOS
  isn't offering its picture; it never gets a slot), and one on USB that serve never knew joins the list that way,
  named by USB (`unique_id` is the id AVFoundation gives it, `0x<location><vid><pid>`, so it is the same camera
  when macOS lists it again). The Mac's own camera is not on USB: while macOS lists none it is just `present:
  false`. While the list is empty, serve also asks a new process (`system_profiler`, about half a second; once
  when the list empties, then at most every minute, and at every scan): `restart_needed` is true when that process
  sees cameras, so this engine's view of the camera service is the stale one and Robot App Store needs a restart.
- `name` is the system's name without trademark marks; Intel's depth cameras read as they are sold, with the view
  their macOS name says after it, as Linux names each view ("Intel(R) RealSense(TM) Depth Camera 435i RGB" is "Intel
  RealSense D435i · color"; see `view`). A camera the system doesn't name is "Camera
  <n>". `model_id` and `unique_id` are the system's, or `null`. `vid` and `pid` are the USB ids as 4 hex digits,
  or `null` for a camera that isn't on USB.
- `kind` is `realsense` (Intel's vendor id `8086`), `builtin` (the Mac's own camera, "MacBook Pro Camera" or a
  FaceTime camera: AVFoundation's built-in type, or with `system_profiler` a camera with no USB vendor id) or `usb`.
- `view` is what a depth camera shows: `color`, `depth` or `infrared`. On Linux, its node's (see below). On macOS,
  what its own name says after the model: RGB, Color or Colour last is `color` (a Mac lists the D435i
  as "... 435i RGB", its color view), Infrared or IR is `infrared`, Depth is `depth` (its depth module, whose
  picture a Mac has seen as the infrared one, in gray); `null` when the name says none, and for any other camera.
  With no view, `picture` (a scan's measure) is what says a gray, infrared picture.
- `index` is the slot apps open the camera with (`device_index`). The names come in the order OpenCV numbers its
  slots on macOS (AVFoundation's video then muxed cameras, sorted by `unique_id`), and a scan gives each slot that
  opened the name at its own index. A slot that doesn't open moves no other camera's name. A scanned camera's
  `index` follows it: on macOS its place in OpenCV's order now (another camera plugged in or out moves it), on
  Linux its `/dev/videoN` now.
- On Linux the names come from `/sys/class/video4linux` (metadata nodes left out) and slot `N` is `/dev/videoN`,
  opened with V4L2; a scan probes every node sysfs lists, whatever its number. `unique_id` is built from the USB
  serial (cleaned, at most 64 characters) and interface, in the manner of `/dev/v4l/by-id`:
  `usb-8086_0b3a_<serial>-if03`, which stays the same in another port. A "serial" firmware sends on every unit
  (a version such as `01.00.00`, zeros, a counter, a build date, no letter or digit, under four characters) counts
  as none: such a camera, and one with no
  serial, is known by its port, `usb-04f2_b76b-3-1-if00`. Two cameras that send one real-looking serial at once each
  add their port, `usb-0c45_6366_A1B2C3D4-3-2-if00`, and that serial is remembered (`~/.monorobot/camera-serials.json`)
  and never trusted alone again. Port ids follow no replug (another socket is another camera), but never name another
  camera; an id that would still repeat is `null`, and the camera is attached by its slot. A robot's camera opens wherever the system says that camera is now, read again at each open, scan
  or no scan; should two listed cameras ever share an id, it opens the one at its stored slot, or none. A plain
  camera is its interface's first node. A depth camera (one whose USB descriptors carry a depth format, such as the
  D435i's Z16) gives each view a node, and each is listed by what it shows: "Intel RealSense D435i · color", "...
  · depth", "... · infrared", with `view` saying which. The view comes from the formats the USB descriptors give
  that node's stream (sysfs's `descriptors`, nothing opened; uvcvideo numbers an interface's nodes stream by
  stream), never from the node's number or the format OpenCV opens it with. A second view on one interface adds
  `-index2` (its node's place) to its id: `usb-8086_0b3a_<serial>-if00-index2`. Where the descriptors can't be read
  or don't pair with the nodes, an Intel depth camera is one camera, as before: its function labelled "RGB", else
  the highest interface. A name is never cut off: V4L2 keeps a node's name in 32 bytes ("Intel(R) RealSense(TM)
  Depth Ca"), so the USB product's name comes first, and a node's own name that long loses its last word. A camera
  that isn't on USB (a board's own) is named by its node, with no ids. A camera on a port the system marks fixed is
  `builtin`. A scanned slot no camera is listed at is plugged in while its `/dev/videoN` is there.
- `picture` is `gray` when the camera's frames have no colour (an infrared view), `color` when they have some, and
  `null` when the scan couldn't tell: no frame came, or it was too dark or blank to judge. A camera that starts dark
  (a D435i's infrared view often does) is judged on its first frame bright enough to tell, up to 30 frames: a dark
  or blank frame never counts as `color`.
- `in_use_by` is the id of the run using the camera at its slot now, or `null` (always for one not plugged in).
- `attached_to` lists the robots whose `cameras` name this camera, by `unique_id` when both have one, else by
  `index`, each with the name the robot gives it.

With `MONOROBOT_FAKE_CAMERAS=<n>`, or under `MONOROBOT_SIM_ONLY=1`, only synthetic cameras exist ("Test camera 1",
..., `kind` `usb`, 640x480 at 30 fps, a moving test pattern with the frame number); none unless
`MONOROBOT_FAKE_CAMERAS` says more. No real camera is listed or opened.

#### `POST /v0/cameras/scan`

Body `{}`. Starts a `cameras_scan` job (step `scan`) that opens each camera slot, reads a few frames to tell a
colour picture from a gray one, and releases it. It ends `done` with `result` `{"count": 2}` (the slots that
opened), and the new list goes out as a `cameras` event; read `GET /v0/cameras` again then. The list is then the
cameras plugged in: each slot that opened, and each camera the system lists that didn't open, by name only
(`index` `null`). The ones not plugged in are dropped. A cancel keeps the list as it was.

A camera that is slow to send its first frame (the D435i's infrared view can take more than the second OpenCV
waits per read) gets up to 4 reads within 4 s. A camera the system lists that doesn't open is tried once more after
half a second. Past 20 s the scan waits and retries no more. Serve's log gets one INFO line per slot, `camera
scan: slot <n>: ...`: found or not and why (OpenCV's own message when it gave one, an error, or a time out), the
backend OpenCV used, the pixel format it opened the slot with on Linux (`format UYVY`), the first frame's size, how
long it took and how many opens, and the name at that slot. No picture goes to the log.

#### Camera events

While an events client listens for `cameras` (the window does, for as long as it runs), serve reads the system's
list every 2 s, opening nothing: on Linux the video nodes sysfs lists, on macOS AVFoundation's list. When the answer
of `GET /v0/cameras` changes (a camera plugged in or out, a scan, a run that starts or ends with a camera, a robot's
cameras), the whole answer goes out on `cameras`:

```json
{"topic": "cameras", "seq": 12, "ts": 1791800000456,
 "data": {"event": "changed", "cameras": [Camera, ...], "scanned_at": 1791800000000, "names_only": false,
          "none_listed": false, "restart_needed": false}}
```

The window shows it as it comes, with no request of its own. Nothing is sent while nothing changes. Watching never
opens a camera, never waits for a run, and holds no lock a run or a Stop takes for longer than a copy of a short
list. With no client listening, nothing is read until `GET /v0/cameras` asks.

| Error | When |
|---|---|
| `409 camera_in_use` | A running app is using a camera: a scan would open it too |
| `409 busy` | A scan is already running. `info.job_id` names it |

#### Camera previews: `GET /v0/robots/{id}/cameras/{name}.mjpeg` and `GET /v0/cameras/{index}.mjpeg`

A camera's live pictures, for the robot page and the Run screen (a robot's camera by the name the robot gives it)
and for the camera picker (a camera slot by its `index`). The desktop shell reads them with the engine token and
hands each picture to the window; a page never loads them itself. They are binary routes: bearer token only, at
most 4 streams at once (`503 busy`), and a refusal before the first byte is JSON.

A robot's camera with a `unique_id` opens where that camera is now: at the slot the last scan found it at, or
before any scan at its place in the names (OpenCV's slot order). When this computer doesn't list it now, the answer is
`404 no_camera`, never the camera now at its old slot. A robot's camera with no `unique_id` opens at its `index`.

```
HTTP/1.1 200 OK
Content-Type: multipart/x-mixed-replace; boundary=mrframe
Cache-Control: no-store
Connection: close

--mrframe
Content-Type: image/jpeg
Content-Length: 28311

<JPEG bytes>
--mrframe
...
```

- About 10 pictures a second, each a JPEG (quality 70) at most 640 px wide. A wider camera is scaled down, the
  same shape.
- One camera, one source (`frames.py`): every preview of a camera, and the clip buffer of a run (see "Clips"),
  share the same pictures, made once. Idle, serve opens the camera while a preview is open and closes it when the last one goes.
  During a run that uses the camera, serve lets go of it right before the app starts, then reads the app camera's
  shared-memory ring, which never slows the app. Between the two (the app starting) a preview sends nothing and
  stays open. When the run ends, serve opens the camera again for the previews still open.
- A stream ends when the client goes, when serve stops, or when the camera stops giving pictures (unplugged:
  serve tries again for 3 s first).
- Under the test switches only the synthetic cameras open: their pictures carry their frame number.

| Error | When |
|---|---|
| `404 robot_unknown` | No robot with that id |
| `404 no_camera` | The robot has no camera of that name, no camera has that index (0 to 99), or the camera doesn't open |
| `503 busy` | 4 streams are open already |
| `500 internal` | This Python has no OpenCV to make pictures with (the desktop app's engine always has it) |

### API keys

An app that calls an online service with the person's own key declares a slot per key in `[tool.monorobot]
api_keys` (`monorobot/api_keys.py` has the provider table):

```toml
[tool.monorobot]
network = true                               # required with api_keys
api_keys = ["openrouter"]                    # short form: one required slot named like its provider

[[tool.monorobot.api_keys]]                  # long form
name = "model"                               # what the app passes to api_key()
providers = ["anthropic", "openrouter"]      # any one of these fills it; first is the maker's preference
required = true                              # default
description = "Plans each move from what you type."
env = "MY_SERVICE_API_KEY"                   # only with exactly one provider
```

| Provider | Variable the app gets |
|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `gemini` | `GEMINI_API_KEY` |
| `huggingface` | `HF_TOKEN` |
| any other slug | `<SLUG>_API_KEY`, or the slot's `env` |

Slugs and slot names are `[a-z][a-z0-9_]{0,31}`; at most 8 slots of 1 to 8 providers. A variable is
`[A-Z][A-Z0-9_]{2,63}` ending in `_API_KEY`, `_TOKEN` or `_KEY`, never one the engine passes, refuses or reads
(the child allowlist, `MONOROBOT_*`, `PYTHON*`, `LD_*`, `DYLD_*`, `UV_*`, `GH_*`, `GITHUB_*`, `RAS_*`, `TAURI_*`,
`SSH_*`, `XDG_*`, `LC_*`). Build writes the long form into `manifest.json` as `api_keys` (only when set); the reader
refuses a manifest that breaks a rule, so such a package never installs. Push copies the slots into each listed
version (`[]` when none); `GET /v0/apps`, the catalog and the install sheet show them, `null` for a listing from
before the field. The sheet's digest covers each slot's `name`, sorted `providers` and `required`, only when there
are slots, so an update that asks for a new key pauses with `permissions_changed`.

The keys live only in the desktop shell, in the computer's secret store; serve never keeps one. At a run the shell
puts each picked key into `keys` of `POST /v0/runs`. Serve registers every value for redaction first, checks the
shape (`400`), and refuses a run that misses a required slot (`409 needs_api_key`, the last check). The app's
process, and only it, gets each key under its variable, merged into its environment at its start and dropped from
serve's run right after; the plan, the settings file, the report, the history and the log never hold one. The log
says which: `uses the openrouter key "Work" for model`. `MONOROBOT_API_KEYS` names the slots the run fills
(`{"model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}}`), and driver and device processes start
without those variables (`api_keys.strip_keys`; when it can't be read, without any provider's variable).

The app reads a key with `monorobot.sdk.api_key("model")` (`MissingApiKey` when there is none, or `None` with
`required=False`) and `api_key_provider("model")`. `monorobot start` from a terminal fills each slot from the
first of its providers' variables that is set, and warns about a required one that is missing.

### Camera roles

An app names its cameras by role. Each `robot.yaml` device of a camera type is a camera role: its `name` (`wrist`,
`env`), `required` (default true) and an optional `description`, one short line the window shows next to the role
(at most 120 characters). `monorobot build` refuses another description on a camera device, and two camera devices
of one name, and writes the roles into the package's manifest as `cameras`, which the listing then carries. A run
never fails over a description: serve and the app read one they can't use as none.

```yaml
devices:
  - {name: wrist, type: camera, description: "on the gripper"}
  - {name: env, type: camera, required: false, description: "looks at the table"}
```

A robot's cameras keep the names the user gave them (`PATCH /v0/robots/{id}` `cameras`). For each robot and app,
serve keeps the user's answers, which robot camera plays which role, in `~/.monorobot/app_cameras.json` (0600,
replaced whole in one step, every change under one lock):

```json
{"schema": "monorobot-app-cameras/1", "maps": {"sim-follower-1": {"pick": {"wrist": "cam_a", "env": null}}}}
```

`null` is an answer too: no camera for that role. A missing or unreadable file (another schema's, a newer engine's)
reads as no answers; before the next write such a file is set aside as `app_cameras.json.unreadable`, never
overwritten. Forgetting a robot drops its answers. Each role gets its camera, in robot.yaml order:

1. `saved`: the user's answer, when it names a camera the robot still has (an answer naming a camera that is gone
   reads as no answer), or `null`;
2. automatic, never taking a camera an answer took: `same_name`, the robot has a camera named like the role; else
   `only_one`, the app has one camera role and the robot one camera;
3. else none: the window asks.

One robot camera plays at most one role. A run that sends `cameras` (see "`POST /v0/runs`") uses this map.

#### `GET /v0/robots/{id}/app-cameras/{app}`

```json
{"robot_id": "sim-follower-1", "app": "pick",
 "roles": [{"name": "wrist", "required": true, "description": "on the gripper",
            "camera": "cam_a", "source": "saved", "present": true},
           {"name": "env", "required": false, "description": "looks at the table",
            "camera": null, "source": null, "present": false}],
 "cameras": [{"name": "cam_a", "index": 0, "label": "Arducam", "present": true},
             {"name": "top", "index": 1, "label": null, "present": false}],
 "saved": {"wrist": "cam_a"},
 "complete": true, "missing": [], "ask": ["env"]}
```

| Field | Meaning |
|---|---|
| `roles` | The app's camera roles, in robot.yaml order. `camera` is the robot camera it gets now, or `null`; `source` says why: `saved`, `same_name`, `only_one`, or `null` (no answer and no automatic match). `present`: it has a camera, and that camera is plugged in now |
| `cameras` | The robot's cameras, as `PATCH` saved them, each with `present`: plugged in now (found by `unique_id`, as for its preview) |
| `saved` | The user's answers for this robot and app (only the app's current roles), `{}` when none |
| `complete` | Every required role is `present`: as far as cameras go, a run can start |
| `missing` | The required roles that aren't `present`: a run that sends `cameras` would be `409 no_camera` for the first |
| `ask` | The roles with `source` `null` while the robot has a camera: the window asks about them. A required one blocks the run; an optional one would be left out |

An app with no camera roles answers `roles: []`, `complete: true`, `missing: []` and `ask: []`.

| Error | When |
|---|---|
| `404 robot_unknown` | No robot with that id |
| `404 not_installed` | No installed app of that name |
| `409 app_broken` | Its `robot.yaml` is missing or can't be read |

#### `PATCH /v0/robots/{id}/app-cameras/{app}`

Body `{"map": {"wrist": "cam_a", "env": null}}`: replaces the user's answers for this robot and app, the whole
map, as `PATCH /v0/robots/{id}` replaces `cameras` (a role left out has no answer again; `{"map": {}}` clears them
all). Answers as `GET`, and sends `robots`
`{"event": "app_cameras", "robot_id", "app", "app_cameras": AppCameras}`. A run already started keeps the cameras it
started with. Two `PATCH`es at once are applied one after the other: the last one for a robot and app wins, and the
file is never half written.

| Error | When |
|---|---|
| `400 bad_request` | `map` missing or not an object, a key that isn't one of the app's camera roles, a value that isn't a camera's name or `null`, or one camera given to two roles |
| `404 robot_unknown` | No robot with that id |
| `404 not_installed` | No installed app of that name |
| `409 app_broken` | Its `robot.yaml` is missing or can't be read |
| `404 no_camera` | A value names no camera of this robot. `info`: `role`, `camera`, `reason` (`unknown`) |

### Runs

A run is an installed app started on a robot by serve (`runs.py`): the checks before it (`run_plan.py`,
`role_check.py`), the settings file it runs with, its process, its states and its history.

```json
{"id": "r_3f9a1c7be2d4", "app": "teleop", "key": "convex-robotics/teleop", "version": "0.1.0",
 "robot_id": "sim-follower-1", "robot_type": "sim_so101_follower",
 "peers": {"leader": {"robot_id": "sim-leader-1", "type": "sim_so101_leader"}},
 "cameras": [{"name": "wrist", "index": 0, "role": "wrist"}], "camera_rule": "roles",
 "cameras_left_out": [{"role": "env", "camera": null, "reason": "none"}], "record_camera": "wrist",
 "api_keys": [],
 "state": "running", "starting_step": null, "connect_mode": "configure",
 "pid": 5123, "pgid": 5123, "driver_pids": [5130, 5131],
 "started_at": 1791800000000, "running_at": 1791800002100, "ended_at": null,
 "exit_code": null, "cause": null, "stopped_by": null, "stopped_at": null, "after": null}
```

| Field | Meaning |
|---|---|
| `id` | `r_` and 12 lowercase hex characters, so `run/<id>/...` topics fit the topic patterns |
| `key` | `<owner>/<name>` for an app from the store, else `null` |
| `robot_type`, `peers` | The type each robot runs as: its own (a simulated arm stands in for the type it simulates) |
| `cameras` | The robot's cameras the app's camera devices use: the robot's name for each, its slot, and the app's camera role it plays (`role`, the device's name) |
| `camera_rule` | `roles` when the run request sent `cameras` (the camera roles' map), `position` when it sent none (the legacy rule) |
| `cameras_left_out` | The optional camera roles the run leaves out, in robot.yaml order: `reason` `none` (no camera for it) or `unplugged` (its camera, `camera`, isn't plugged in). The run's log says so too, one line each |
| `record_camera` | The robot camera the run records while recordings are on (see "Recordings"), or `null` |
| `api_keys` | The API keys the run gives the app, one per filled slot: `slot`, `provider`, and the `id` and `label` the shell sent (or `null`). Never a value (see "API keys") |
| `state` | `starting`, `running`, `stopping`, then `stopped` (by a Stop), `exited` (the app ended with code 0) or `failed` |
| `starting_step` | `environment` (a stale environment is set up again), `connecting` (the app started, its robots are coming up), or `null` |
| `connect_mode` | `attach` when the main robot was stored `holding` or `hold_unknown` (it takes over the held pose), else `configure` |
| `pid`, `pgid` | The app's process and its process group, once it started. The desktop shell kills the group if a Stop gets no answer |
| `driver_pids` | The processes that drive the main robot and each peer, from the run report |
| `running_at` | When the run report came: every robot was up. `null` for a run that never got there |
| `exit_code` | The app's exit code (a negative one is the signal that ended it) |
| `cause` | Why a `failed` run failed: an error object (the run causes under "Conventions"), else `null` |
| `stopped_by`, `stopped_at` | What stopped it (`esc`, `stop_button`, `menu`, ..., `shutdown`) and when |
| `after` | What the main robot does now the run ended: `holding`, `resting`, `released`, `settled`, or `hold_unknown` (its driver couldn't reach its motors at the end: it was to hold, but a stop's freeze or the fold failed on the bus and one more read got no answer, so nobody can tell whether it holds); `null` while it runs |

A run's life:

1. `starting`. When the app's environment is `stale` it is set up again first (`starting_step: "environment"`),
   in the one environment build slot (a waiting build waits for it). A failure ends the run `failed` with
   `env_failed`.
2. Serve writes the run settings file and makes the app's data folder (`~/.monorobot/data/<app>/`), then starts
   `<env>/bin/python -m monorobot start <app> --binding ~/.monorobot/runs/<id>.binding.yaml --watch-stdin` in its
   own process group, in the app's folder, with its stdin a pipe serve keeps open and its output in one pipe
   (`starting_step: "connecting"`). A Stop asked before that means the app never starts; a Stop asked while it
   starts closes its stdin at once.
3. `running`, once the app wrote its run report (`~/.monorobot/runs/<id>.report.json`, looked for every 50 ms):
   every robot and device is up. While the app runs the report is looked at again every 100 ms: an app that brings a
   robot back (its driver died, `on_component_died`) writes it again, and serve's Stop socket, telemetry, health and
   `driver_pids` follow the new driver. No report in time (each robot's driver gets 30 s or its own start time, whichever
   is longer, each camera 30 s, plus 10 s): the app is stopped as a Stop stops it (its stdin closes, so it latches
   any robot already up and never runs `setup()`; SIGTERM to its group 1 s later, SIGKILL 5 s later), and the run
   fails with `start_timeout`. An app that can't write its report (a full disk) never runs either: it latches
   every robot already up and ends with exit code 1 before `setup()`.
4. The end: `stopped` when a Stop was asked; `exited` on exit code 0; else `failed`, with `cause`
   `safety_violation` (a `SafetyViolation` in the app's last 200 lines), `robot_failed` (a robot or device process
   didn't start or died; `info.hint` is the likely cause `monorobot start` printed), or `app_error`
   (`info.exit_code`).

`after`, and the robot's stored state in `robots.json`, say what the robot really did. The app's SDK writes the
run's end file (`runs/<id>.end.json`, `{"schema": "monorobot-run-end/1", "robots": {"main": "rest"}}`) as its
robots come up (`starting`, then `up`) and as it closes them (what each driver reported: `rest`, `hold`,
`release`, or `unreachable`: it was to hold, but its motors stopped answering). A robot whose start failed stays `starting` (it may hold: a driver killed by its ready timeout, or an
app's own `build_robot()` that raised after its driver connected) unless its driver is known never to have
connected it (its process exited 2, 3 or 5, or an in-process `connect()` returned False); then it is left out. A run that `exited` does what that says (`rest` gives `resting`; serve runs every follower with
`on_exit: rest`, but a follower whose last command was a stop, or whose path to rest would hit the table, holds:
`holding`). What a driver reported wins after a Stop too (a follower that had folded before the Stop came reads
`resting`). Otherwise, after a Stop the robot does what its type's `stop_effect` says: an SO-101 follower holds
(`holding`), a leader lets go (`released`); so does a robot after a failure once the run was `running` (an app
that fails under serve latches its robots first, so the follower holds), or a robot that came up, or may have,
before the app ended (a start timeout, an app killed while it started). A run whose robots never came up (a Stop
while the app still imports its packages: the end file doesn't name them) leaves them as they were, a Stop
included. The SDK writes the end file, every robot `starting`, before it starts any robot, and starts none when that
write fails (a full disk, a `runs/` folder it can't write: the app exits 1), so a missing end file always means that
no robot of the run began its start. An end file that is there but can't be read, or isn't in its shape, reads as
every robot of the run `starting`: each may have come up, so a follower is stored `holding`. The shell's fallback
Stop reads the end file the same way.

The stored state is pessimistic: a robot that holds after a Stop is stored `holding` from the moment its app is
started (so should serve die while the app starts, its robot reads `holding` at the next launch; the run's end puts
back what was stored before when the robot never came up), after a Stop, and whenever it may hold, and `rest` only
after a confirmed rest (a run that ended any way but a Stop, `exited` or `failed`, whose end file says it folded or
was let go: `after` and the stored state always agree); a later run of it attaches (`connect_mode: "attach"`). A
robot of any type whose
driver said `hold` is stored `holding` too (an SO-101 leader its app left in HOLD or TRACK with `on_exit: hold`, or
whose fold failed, says so, as the followers do), and one whose driver said it let go is stored `rest`.

An arm a Lower left folded at its rest pose and still powered (stored `holding` with `at_rest`) loses `at_rest` at
that same moment, just before its app is started, and nothing at the run's end puts it back, not even for a robot
that never came up: only a Lower says an arm is folded. Its state is still `holding`, so its stored `state_since`
does not move. While serve runs, the `state_since` a client reads is when the robot last began to read its state,
so after the run it is the run's end; a robot found holding when serve starts reads the stored one until its state
changes. A run that is refused, or whose app is never started (a Stop that came while it was checked, an
environment that could not be built), stores nothing, so `at_rest` stays. One whose app's process could not be made
(`env_failed` at the start) reached no robot either: the mark it cleared just before is put back on an arm still
stored `holding`.

**Motors that stop answering** (the follower's power supply cut out mid-run, a cable came out). An SO-101 follower
whose stop's freeze, or whose fold to rest, failed on the bus reads its motors once more as it closes; when they
don't answer, its driver says `unreachable` instead of `hold`, the run ends `after: "hold_unknown"` (serve's last
line: "Its motors don't answer, so whether it holds can't be told: support the arm."), and the robot is stored
`hold_unknown` with `hold_unknown: {"reason": "motors_unreachable", "run_id": "<this run>", "job_id": null}`. It
never reads `holding`, torque on, then. A later run attaches; if its driver can't connect either ("Missing motor
IDs") the robot never came up and stays `hold_unknown`, its first `run_id` kept. A run whose driver reached the
motors again (its report came) stores `holding` as usual. The way out: Lower and release once the motors answer,
or `POST /v0/robots/{id}/released-by-hand` while they don't.

While a run lives (from before its checks to its end), serve holds the app's run lock, as `monorobot start` does:
an install, update, rollback or uninstall of the app, from the window or a terminal, refuses to replace or remove its
folder meanwhile (`409 app_running`), so the app's process reads the robot.yaml serve checked. A run is refused with
`409 busy` while a job works on the app (`info.job_id`), or while another program installs or removes it
(`info.job_id: null`, `info.reason: "another_program"`).

While a run lives, its robots read `starting`, `running` (a leader: `guiding`) or `stopping`, with `run_id`. Every
change of a run is a `runs` event, `{"event": "state", "run": Run}`, and its robots get `robots` `changed` events.

A Stop (see "Stopping a run"): the run reads `stopping` at once, serve's own `stop_and_latch` reaches each of its
robots' drivers, and its environment build is cancelled or the app's stdin is closed, so the app latches every
robot too (`--watch-stdin`, below); SIGTERM goes to its group 1 s later and SIGKILL 5 s later if it still runs.
When serve stops, it stops every run that way first (`stopped_by: "shutdown"`) and refuses new ones.

Files, all readable by this user only: `runs/<id>.binding.yaml` (the run settings), `runs/<id>.report.json` (the
run report), `runs/<id>.end.json` (what each robot did at the end), `runs/<id>.log` (the app's output, tokens
blanked out, and serve's own lines as `<time> OK serve: ...`, with levels `OK`, `STOP` or a Python level), and
`runs/index.jsonl`, the run history: one line per finished run, `{"id", "app", "version", "robot_id", "peers":
{"leader": "<id>"}, "started_at", "running_at", "ended_at", "exit_code", "cause_code", "stopped_by"}`. When serve
starts, the logs, reports, end files and settings files older than 7 days are deleted and the history is trimmed
to its last 5,000 lines.

#### `POST /v0/runs`

Body `{"app": "teleop", "robot_id": "sim-follower-1", "also": {"leader": "sim-leader-1"}}`: `also` maps each
`also_uses` name of the app to a robot id, and is optional. Answers `{"run": Run}`, `starting`, as soon as the run
exists. `400 bad_request` for a missing or bad field. Two more optional fields (health lists `camera_roles`):

- `cameras`, an object of camera role to robot camera name or `null`. Sent (even `{}`), the run maps the app's
  cameras by role (see "Camera roles"): each role it names gets that camera for this run (nothing is saved; `PATCH
  /v0/robots/{id}/app-cameras/{app}` saves), every other role the saved answer, then the automatic match. Absent
  or `null`, the legacy positional rule, kept only for a caller that sends nothing (an older window, a script): the
  app's camera devices, in robot.yaml order, take the robot's cameras in order, names ignored.
- `record_camera`, a robot camera's name: the camera to record (see "Recordings"). A run that uses cameras may name
  only one of them; without it, it records its first. A run that uses no camera records nothing unless it names
  one.
- `keys` (health lists `api_keys`), an object of the app's API key slots to `{"provider", "value", "id", "label"}`
  or `null`: the key each slot gets for this run (see "API keys"). The desktop shell fills it; the window sends key
  ids only. Every `value` is registered for redaction before anything else of the body is read.

The checks, in this order; the first that fails is the answer:

| Error | When |
|---|---|
| `409 busy` | A job works on the app (an install, update, rollback, uninstall or Set up: `info.job_id`), or another program installs or removes it right now (`info.job_id: null`, `info.reason: "another_program"`). Its folder can't change from here to the run's end |
| `404 not_installed` | No app of that name |
| `409 app_broken` | Its `manifest.json` can't be read, `main.py` or `robot.yaml` is missing, or its `robot.yaml` can't be read |
| `409 needs_update` | It needs a newer engine |
| `409 env_missing` | Its Python environment is not `ready` or `stale` (a stale one is rebuilt when the run starts). `info`: `name`, `state` |
| `400 bad_request` | `also` names a robot the app doesn't use; `cameras` names a camera role the app doesn't have, gives a value that isn't a camera's name or `null`, or gives one camera to two roles; `keys` isn't an object of at most 8 slots, names a slot the app doesn't ask for (any slot, for an app that asks for none), gives a slot a provider it doesn't list, a `value` that isn't 16 to 512 characters from `!` to `~`, an `id` that isn't 1 to 64 letters, digits, `-` and `_`, or a `label` over 40 characters or two lines, or gives two slots that go in one variable different keys. `detail` names the slot (`$.keys.model: ...`), never a value |
| `404 robot_unknown` | The robot, or a robot `also` names, isn't on this computer. An `also_uses` robot `also` leaves out is filled when exactly one connected robot of the main robot's kind can be it: a real main robot takes a real one of its type, a simulated main robot a simulated one standing in for it. So a real follower with a real leader and a simulated leader plugged in takes the real leader. `also` may still name a robot of either kind |
| `409 robot_not_runnable` | `MONOROBOT_SIM_ONLY=1` and a robot of the run isn't simulated (saved `via: sim` *and* of a simulated type; `robots.is_simulated`), with `detail` "sim only", before anything else is judged about it. `info.robot_id` names it |
| `409 robot_offline` | A robot of the run is unplugged or switched off. Also when serve has no serial port to run a USB robot on (none stored for it; no port is ever guessed, and the app's robot.yaml port is never used instead): the message then says "{robot} has no USB port saved. Remove it from My robots, then add it again." `info.robot_id` names it |
| `409 robot_not_runnable` | A robot of the run can't run apps on this computer (added by its address and of a type whose adapter doesn't take one, or a type that doesn't work here). `info.robot_id` names it |
| `409 robot_needs_setup` | A robot of the run must be set up first: `info.reason` `role` (the follower or leader question) or `calibration`, whatever state hides `setup`. `driver` never blocks: the app's environment carries the driver |
| `409 wrong_robot` | The main robot's type, or the type it stands in for, isn't one of the app's robots. `info.robots` |
| `409 needs_robot` | A required `also_uses` robot is missing (none, or two that could be it), or the robot `also` names can't be it. `info`: `role`, `type`, `candidates` (the connected robots of the main robot's kind that could be it), `reason`: `none` when there are none ("Plug in the {type} to run {App}."), `choose` when there are some ("Choose which {type} guides {App}.": `also` names one) |
| `409 wrong_robot` | Two robots of the run have the same type (the run settings file keys robots by type) |
| `409 robot_busy` | Another run uses one of the robots. `info`: `robot_id`, `run_id`, `app` |
| `409 robot_in_use` | A calibrate or park job uses one of the robots. `info`: `job_id`, `run_id` (`null`) |
| `409 port_busy` | Another program holds a USB robot's port, or it fails to open. Every USB port of the run is opened for a moment (DTR and RTS low, an exclusive lock), whatever its chip. On Linux and macOS it is first looked up (Linux's `/proc/<pid>/fd`, macOS's libproc, as `lsof` reads it): another process of this account with the port open (plain lerobot, a serial terminal, `cat`, which take no lock; on macOS also through the port's `tty.` twin of its `cu.` node) refuses the run before the port is opened, with `info.program` and `info.pid`. On macOS a lookup still running after 0.5 s (a file on a dead network share holds libproc up) finds nothing, and the lock check decides, as before it; serve's log says so once. `info.robot_id` names the robot, and so does the message: "Another program is using {robot}'s USB port. Quit it, then try again." |
| `409 port_denied` | This account may not open a USB robot's port (`EACCES` or `EPERM` at that open, or at the role re-check). `info` is `{robot_id, fix, command}`, and the message names the robot: "Your account isn't allowed to use {robot}'s USB port." |
| `409 robot_needs_setup` | The role re-check: a board with no USB serial number (`usb-loc-...`) of an SO-101 type is probed read only; motors that answer as the other role refuse the run with `info.reason` `role`, and the robot reads `needs_setup` until the role is answered. An unsure answer, or none, goes on |
| `503 shutting_down` | Serve is stopping |
| `409 no_camera` | A required camera role has no camera (`info.reason` `none`), or its camera isn't plugged in (`unplugged`), or `cameras` names a camera the robot doesn't have (`unknown`); `info.role` names the role and `info.camera` the camera (`null` for none). Then `record_camera`: a camera the robot doesn't have (`unknown`), one the run doesn't use while it uses cameras (`not_in_run`), or one not plugged in (`unplugged`), with `info.role` `null` |
| `409 robot_offline` | Last but one: a robot added by its address (Pepper) did not take one TCP connection to its host and port (its `net_port`, else its type's) within 1 s. A type whose adapter takes the host alone (the Franka arms, the Unitree robots) is not tried: its driver checks the robot as it connects. Message "Nothing answered at {host}. Check that {name} is on and on this network.", `info`: `robot_id`, `host`, `net_port`, `reason` (`no_answer`) |
| `409 needs_api_key` | Last: a required API key slot has no key (absent from `keys`, or `null`). Message "This app needs an API key.", `detail` "tell-it needs a key for model (anthropic or openrouter)", `info`: `slots` (every missing required slot, `name` and `providers`, in the manifest's order) and `reason` `missing`. The window alone knows whether the person has no key of that kind or several |

The interlock, offline, runnable, set-up, port and role checks look at every robot of the run, the main robot
first, then its `also_uses` robots. Two runs asked at once on one robot: one starts, the other is `409 robot_busy`.

The run settings file, `~/.monorobot/runs/<run_id>.binding.yaml` (0600, written in one step), is what
`monorobot start <app> --binding <file> --watch-stdin` runs the app with:

```yaml
run:
  isolate: true
  robot_type: sim_so101_follower   # only when it differs from robot.yaml's robot.type
  peers:
    leader:
      type: sim_so101_leader       # only when it differs from robot.yaml's also_uses type
robots:
  sim_so101_follower:
    kwargs:
      robot_id: sim-follower-1
      connect_mode: configure
      on_exit: rest
  sim_so101_leader:
    kwargs:
      robot_id: sim-leader-1
devices: {}
```

- Robots are keyed by the type the run drives them as. A USB robot gets its `port`. A simulated arm gets its
  `robot_id` (its state file) and no port. A real SO-101 arm gets its calibration id as `robot_id`, and
  `calibration_path` of the file under the default id (`hf_so101_follower.json`, `hf_so101_leader.json`) when it
  is the only arm of its role this computer knows and that file exists, else `use_default_calibration: true`; a file
  already under its id always wins.
- An SO-101 follower, real or simulated, gets `connect_mode` (`attach` when it is stored `holding`, so it takes
  over the held pose, else `configure`), `on_exit: rest`, and `rest_pose_deg` once a calibration recorded one. A
  leader gets `connect_mode: attach` only when it is stored `holding`.
- `devices:` is always there: it gives each app camera device its robot camera's slot (`device_index`), by role
  when the request sent `cameras` (see "Camera roles"), else by position (the app's camera devices, in
  `robot.yaml` order, take the main robot's cameras in order). Each robot camera's slot is found as for its
  preview: by `unique_id` when it has one. An optional camera with no camera, or whose camera isn't plugged in, is
  not named, so it is left out of the run and never opened with the app's own index (the run's `cameras_left_out`
  and its log say so); a required one is `409 no_camera`.
- An optional `also_uses` robot the run leaves out (no robot of the main robot's kind, or two, could be it) is written
  `run.peers.<name>: null`, so the app never starts it with `robot.yaml`'s own settings (a port there would be
  opened outside every run check, the Stop and the sim-only interlock). An older engine refuses the `null`.

The app runs with the allowlisted part of serve's environment (never a token: no `GH_TOKEN`, `GITHUB_TOKEN`,
`HF_TOKEN`, `MONOROBOT_GITHUB_TOKEN`, `RAS_*` or `TAURI_*`), plus `MONOROBOT_SERVE_REPORT` (the run's report
file), `MONOROBOT_HEARTBEAT_INTERVAL_S=0.5`, `MONOROBOT_FORWARD_CHILD_LOGS=1`, `MONOROBOT_APP_DATA` (its data
folder, `~/.monorobot/data/<app>/`), `MONOROBOT_DRIVER_READY_TIMEOUT_S=30`, `MONOROBOT_RUN_INPUT` (the run's input file, see "Typing to a running app"),
`PYTHONUNBUFFERED=1` and `MONOROBOT_API_KEYS` (the slots this run fills, by
name, with their provider and variable; `{}` with none, so one in serve's own environment never reaches an app), and
each picked key under its variable (see "API keys"). On Linux the
allowlist adds `XDG_RUNTIME_DIR`, `PULSE_SERVER`, `PIPEWIRE_RUNTIME_DIR` (the sound server) and `XDG_CACHE_HOME`
(lerobot's calibration folder), and the HAL's `ipc://` sockets go under `XDG_RUNTIME_DIR`. `DISPLAY`,
`WAYLAND_DISPLAY`, `XAUTHORITY` and `DBUS_SESSION_BUS_ADDRESS` never reach an app. On Linux the bus and
Wayland are given addresses that can't connect (`proc.BLOCKED_ON_LINUX`, under `/dev/null`), since GLib, libdbus,
sd-bus and libwayland otherwise fall back to `$XDG_RUNTIME_DIR/bus` and `wayland-0`. That is not isolation: the app
runs as you and can reach your session if it tries.

What `start` does with them, in the app's process:

- `--binding` lays the file over `robot.yaml`. `run.robot_type` applies only when it is one of the app's robots
  (`compat.robots`) or a simulated type standing in for one, and `run.peers.<name>.type` only when it stands in for
  that robot's own type; a changed type takes the file's kwargs for it, not the app's. Any other type exits 2 with
  one line saying why. A peer `run.peers` leaves out (`null`) is never started; a required one exits 2. With
  `devices:`, an optional camera it doesn't name is left out (never opened); a required one exits 2. Under
  `MONOROBOT_SIM_ONLY=1`, `load_adapter` refuses every robot type that is not simulated (USB, CAN or network), in
  the app's process too, before its adapter's module is imported.
- `--watch-stdin` reads stdin until it ends. At its end (a Stop closes it, and so does serve dying) the app sends
  `stop_and_latch` to each robot's driver at once, in parallel, then ends its loop at once (not at its next
  tick): `on_shutdown()` still runs, but the latch refuses its motion calls, and each arm holds where it stopped.
  Then the app closes its robots: the peers one after the other, in their order, as always; a main robot whose
  driver confirmed the latch and whose close moves nothing (an SO-101 follower holds where it stopped) beside
  them, and any other main robot after them. Each driver ends as its SIGTERM arrives. A robot that connects after that
  is latched as it connects, and `setup()` and `loop()` never run. A robot in the app's own process
  (`isolate: false`) gets `emergency_stop()`, then the process ends at once with code 70. A process still
  running 5 s after stdin ended ends then, with code 70.
- `MONOROBOT_HEARTBEAT_INTERVAL_S` is each driver proxy's heartbeat (a driver stops its robot after 3 silent
  intervals); `MONOROBOT_DRIVER_READY_TIMEOUT_S` is the least time a driver or device process gets to start.
- `MONOROBOT_FORWARD_CHILD_LOGS=1` copies each driver and device output line to the app's stderr, so it reaches
  the run's log. The copy goes through one queue of 2,000 lines: when nobody reads the app's output, lines are
  dropped (logged as "dropped N driver log lines" at most once a minute), and a driver never waits on its pipes.

#### `GET /v0/runs?active=`

`{"runs": [Run, ...]}`: this serve's runs, newest first (the last 200 that ended, and every one that hasn't).
`?active=1` keeps the runs that have not ended.

#### `GET /v0/runs/history?robot_id=&app=&limit=`

`{"runs": [RunSummary, ...]}`, newest first, from the run history, so runs from before serve started are there too:

```json
{"id": "r_3f9a1c7be2d4", "app": "teleop", "version": "0.1.0", "robot_id": "sim-follower-1",
 "started_at": 1791800000000, "running_at": 1791800002100, "ended_at": 1791800240000,
 "exit_code": 0, "cause_code": null, "stopped_by": null}
```

`robot_id` keeps the runs that robot took part in (as the main robot or an `also_uses` robot), `app` the runs of
that app. `limit` is 1 to 200 (more reads as 200), 50 by default; anything else is `400 bad_request`.
`running_at` is `null` for a run that never got its robots up.

#### `GET /v0/runs/{id}`

`{"run": Run}`. `404 not_found` for a run this serve doesn't know (the history has the ones before it started).

#### `GET /v0/runs/{id}/log?tail=`

The run's last lines, oldest first:

```json
{"lines": [{"ts": 1791800000000, "level": "INFO", "logger": "teleop", "text": "reading the leader"}],
 "total": 1234, "truncated": true}
```

- Each line of the app's output is read in the App's log format, `<date> <time> <LEVEL> <logger>: <text>`:
  `level` is the Python level name (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) and `logger` the logger's
  name; a driver's lines name `driver.<type>`. Serve's own lines have logger `serve` and level `OK`, `STOP` or a
  Python level ("starting teleop 0.1.0 on SO-101 follower", "stopped with Esc. Holding its position, torque on.").
  Only serve writes those: a line of the app's output that reads as one (logger `serve`) is kept with a space in
  front, so it shows as the app's plain text. Any other line (a `print`, a traceback) is `INFO` with logger `""`,
  the whole line as `text`. Tokens are blanked
  out of every line before serve keeps, writes or sends it.
- `tail` is 1 to 2000 (more reads as 2000), 500 by default; anything else is `400 bad_request`. `total` counts
  every line the run had; `truncated` is true when that is more than the lines sent.
- Serve keeps a run's last 2,000 lines in memory while it runs and for a few runs after. Any other run, one from
  before serve started included, is read back from `runs/<id>.log` (kept 7 days): then `ts` is each line's own
  time, and a line without one takes the time of the line before it. `404 not_found` when there is neither.

While a run lives, the events stream also carries its log, its robots' telemetry and its processes' health, on the
volatile topics `run/<id>/log`, `run/<id>/telemetry` and `run/<id>/health` (`run_streams.py`; ask for them with
`?topics=run/<id>/*`, see "Choosing topics"):

- **Log.** New lines, in the shape above, at most every 100 ms: `{"lines": [...]}` (a burst goes out in messages
  of 500 lines). The thread reading the app's output only hands lines over; another thread sends them, so a slow
  client never slows the app. A run's last lines go out as soon as it ends. A line serve adds after the end (the
  shell's fallback Stop, a driver's late Stop reply) goes out too, and joins the run's log.
- **Telemetry.** Once the run report names each driver's telemetry socket, serve subscribes to it (it never sends
  anything there: the driver's command socket and watchdog are untouched) and sends at most 15 messages a second
  per robot:

  ```json
  {"run_id": "r_3f9a1c7be2d4", "robot_id": "sim-follower-1", "role": "main", "ts": 1791800000123,
   "joints": [{"name": "shoulder_pan", "deg": 12.4}, {"name": "shoulder_lift", "deg": -30.0}],
   "gripper_open_pct": 63.0, "is_moving": true, "pose": [0.21, 0.0, 0.18, 0.0, 0.0, 0.0, 1.0],
   "base_velocity": null, "imu": null, "battery_pct": null,
   "extra": {"supply_v": 12.1, "max_temp_c": 38.0}}
  ```

  `role` is `main` or the `also_uses` name. `joints` are in degrees, named in the robot type's order
  (`GET /v0/robot-types`); values past those names are dropped, and the first of them is the gripper when the
  frame has none. A type serve doesn't know names them `joint_1`, `joint_2`... `gripper_open_pct` is
  `(1 - gripper) * 100`, `null` for a robot without a gripper (a leader's trigger counts as one). `extra` (supply
  volts, hottest motor) is the last one the driver sent, about once a second; `null` until then. The Create 2's
  driver sends one in every frame: its bump, cliff and wheel-drop flags (1 or 0), light bumper mask, OI mode and
  `sensors_age_s` (seconds since that reading). `ts`
  is when the driver read the robot. A value that is not a number is `null`.
- **Health.** On a change and every 2 s while the app runs:

  ```json
  {"run_id": "r_3f9a1c7be2d4",
   "processes": [{"role": "app", "pid": 5123, "alive": true},
                 {"role": "main", "pid": 5130, "alive": true, "telemetry_age_ms": 16},
                 {"role": "leader", "pid": 5131, "alive": true, "telemetry_age_ms": 18},
                 {"role": "device:wrist", "pid": 5132, "alive": true}]}
  ```

  `alive` comes from `os.kill(pid, 0)`. `telemetry_age_ms` is how long ago serve got the robot's last telemetry
  frame, `null` before the first. A change is a process that appears, dies, or sends its first frame.

When the run ends, its telemetry readers stop and no more health is sent.

### Typing to a running app

An app whose `pyproject.toml` says `[tool.monorobot] inputs = ["text"]` reads what the person types in the Run view.
Its manifest carries `"inputs": ["text"]` and `GET /v0/apps` lists it (`inputs`, `[]` when none); the catalog does
not. The app reads the messages with `App.inbox` (`monorobot/sdk/inbox.py`). Typed words never go through the app's
stdin, which is its Stop.

#### `POST /v0/runs/{id}/input`

Body `{"text": "put the red block in the bowl", "kind": "text"}`. Answer `200 {"seq": 3, "at": 1762862400123}`: the
message's number in this run (from 1, no gaps) and when it was written, in ms since the epoch.

- `text` is trimmed; `\n` and `\t` become spaces; it must then be 1 to 2,000 characters. Any other control
  character is `400 bad_request`.
- `kind` is `"text"` (the default). `"speech"` is kept for the window's voice and is `400 bad_request` for now,
  like any other value.
- Refusals: `404 not_found` (no such run), `409 run_not_active` (the run is not `running`), `409 input_not_read`
  ("This app doesn't read typed text."), `409 input_full` (1,000 messages already: "This run has had all the
  messages it can take. Start it again.").
- It is not shell-only and starts no motion of its own: the app decides what to do with the words.

Where the words go: at the spawn serve makes `~/.monorobot/runs/<run id>.input.jsonl`, empty and 0600, and gives
its path to the app as `MONOROBOT_RUN_INPUT`. Each message is one whole line, written under the run manager's lock:
`{"seq": 3, "at": 1762862400123, "kind": "text", "text": "put the red block in the bowl"}`. Serve's log says
`run <id>: input 3 (29 characters)`, never the words. When the run ends, however it ends, serve deletes the file;
one a crashed serve left goes with the run's other old files.

### Stopping a run

Stop must always work. `POST /v0/runs/{id}/stop`, `POST /v0/stop` and `POST /v0/shutdown` are for the desktop
shell only (with `X-Shell-Key` on a serve started with `--shell-key-stdin`): the window stops robots through the
shell, which kills a run's process group itself when serve doesn't answer a Stop within 300 ms. Each answers as soon
as step 1 below is sent, in a few milliseconds.

The Stop sequence, for each run, every run at once:

0. A run with no app process yet (its environment being set up, or not started): the environment build is
   cancelled, the run ends `stopped`, and its app never starts.
1. At once: serve sends `stop_and_latch` to every robot of the run on its own socket to the robot's driver (opened
   as soon as the run report names the driver), and closes the app's stdin. The driver stops the robot where it
   is, holding, and from then on refuses every motion call ("not run: stopped by the user"), so not even the app's
   `on_shutdown()` moves it. A hung or frozen app can't hold this up. Serve's socket sends nothing else, ever: no
   ping, so the driver of an app that froze still notices the silence, stops its robot and exits. At stdin's end
   the app latches its robots through its own connection too, then ends. A command the app sent between the two
   is refused (`StoppedByUser`): that is the Stop at work, so the app ends as a stop, with one line in the run's
   log ("App: a robot's driver was stopped, so loop() ended: SO101FollowerAdapter.send_teleop_action was not
   run"), never an error line or a traceback, and latches every robot itself before `on_shutdown()`. The app can't
   tell this Stop from an unplug or serve shutting down, so it never says who stopped it: serve's own `STOP` line
   above it does ("stop asked with Esc"). An app that failed first keeps its error. The answer goes out here;
   each driver's reply is waited for 250 ms after that and logged, a missing one as a warning in the run's log.
2. SIGTERM to the app's process group 1 s later if it still runs; SIGKILL 5 s later.
3. The run ends `stopped` once the app has ended (Teleop on the simulated pair: about 0.1 s after the Stop on
   the Mac), and the robot does what its type's `stop_effect` says: an SO-101 follower holds
   (`after: "holding"`, stored `holding`). Unless the run's end file says otherwise: a robot that had folded to
   rest before the Stop came reads `resting` (stored `rest`), and one that never came up stays as it was.

A Stop again while the run is stopping sends the latch again and changes nothing else; a finished run answers as
it is. A Stop is never refused for its `source`: a missing one, or one serve doesn't know, is recorded as
`stop_button` (with a warning in serve's log).

Every Stop also calls the stop hooks for the robots it targets, so a "Lower and release" on one of them stops where
it is and holds; its job is then listed in `parks_cancelled` (see `POST /v0/robots/{id}/park` below).

**Unplug.** A robot that goes away during a run (its USB board unplugged, or a simulated `unplug`) stops every run
that uses it, as the leader of a teleop run, the same way with `stopped_by: "unplug"`. The run ends `failed` with
`cause.code` `robot_disconnected`, and the arm holds where it was (the driver's own watchdog holds a follower).

#### `POST /v0/runs/{id}/stop`

Body `{"source": "esc"}`. `source` says what stopped it: `esc`, `cmd_period`, `space`, `stop_button`, `titlebar`,
`menu`, `tray`, `shortcut`, `quit`, `sleep`, `session`, `other_run`, `unplug`, `shutdown` or `shell_fallback`.
Answers `{"run": Run}`, `stopping`, as soon as step 1 is sent. `404 not_found` for a run serve doesn't know.

`shell_fallback` is what the desktop shell sends once its own fallback has killed the app's group: when it comes
within 10 s of the app's end by SIGKILL and nothing else stopped the run, the run reads `stopped` by
`shell_fallback` instead of `failed` with `app_error`, its robots holding (as after any Stop, its end file read
first), and its history line says so.

#### `POST /v0/stop`

Body `{"robot_id": null, "source": "menu"}`. Without `robot_id`, every run and every park; with one, the runs that
use that robot and its park. All at once. A run or a park asked for before the Stop whose checks were still running
(so the Stop found nothing of it) is stopped as it starts: the run reads `stopping`, `stopped_by` the Stop's
source, in its first answer and never starts its app; the park job is cancelled and the arm holds. Answers:

```json
{"runs": ["r_3f9a1c7be2d4"], "robots": ["sim-follower-1", "sim-leader-1"], "parks_cancelled": [],
 "sent_at": 1791800000000}
```

`robots` lists the robots of the stopped runs and of the cancelled parks. Every list is empty when there was
nothing to stop. `400 bad_request` for a `robot_id` that isn't an id.

#### `POST /v0/robots/{id}/keep-holding`

Body `{}`. The user chose to leave a holding arm holding: the robot gets `kept: true` (stored) until its next run
or park. Answers `{"robot": Robot}`. `404 robot_unknown`; `409 not_holding` unless the robot reads `holding`
(plugged in, torque on, nothing driving it).

#### `POST /v0/robots/{id}/park`

Body `{}`. "Lower and release": starts a `park` job, steps `connect`, `lower` and `release`, one job at a time per
robot (calibrate shares the key), and answers `202 {"job": Job}`. It is for a robot that reads `holding`,
`hold_unknown` or `ready` and whose type holds after a Stop and has a Lower (`stop_effect` `holds` and `lower` set
in `GET /v0/robot-types`; serve reads the table, not the driver).

Two paths, by the type. An SO-101 family arm (`lower` `release`) is taken over as it holds, with no torque change,
so it does not drop; it folds to its rest pose at 30 degrees a second or slower (a calibrated rest pose is kept 2
degrees inside the joint limits), then its torque goes off. The robot reads `lowering` until the job ends, then
`ready`; the job's result is `{"robot_id": "usb-5B3D050214"}`. Any other type with a Lower is lowered by its own
driver, which plans its path to its rest pose (a blocked path moves nothing), moves slowly there, then:

- `lower` `release`: turns its motors off and reads them back. Stored `rest`, as above; the last step adds "It may
  settle a little."
- `lower` `hold`: leaves the arm's own controller holding it there, powered. The connect step reads "Reaching the
  arm's controller" and the last "Lowered. Its controller holds it while it has power." The robot stays stored
  `holding` with `at_rest: true` (and `kept: false`), so the window still warns about a powered arm at quit,
  Forget and the reminder, until "released by hand"; the job's result is `{"robot_id": ..., "held_by":
  "controller"}`. Any later change of its state, a park that takes it over again, and a run, just before its app
  is started (see "Runs"), clear `at_rest`.

The stored state follows what the arm really does: `holding` (and `kept: false`) from the moment the arm is taken
over, `rest` only once it is folded and its torque is off. A park that ends any other way leaves the arm holding,
but for one whose driver says the arm's motors were never on (`engaged: false`, below): its driver read every motor
off and turned none on, and the arm lies so. Stored `holding` or `hold_unknown` before the take-over (an app left it
holding and its power was cycled since, for example), it is stored what the driver measured: `rest` with a new
`state_since`, `kept: false`, no `hold_unknown` and `at_rest: false`, as "I've put it down" stores it. Stored anything
else before, it gets back what it had (its state, `state_since`, `kept`, `hold_unknown` and `at_rest`).

A simulated arm is lowered in serve itself, in a few seconds. A real arm is lowered by a helper process (`monorobot
robot park <type> --port P --robot-id ID --json`) that runs with the Python of the app that last ran on the robot
when that app's environment is ready, else with the first Python on this computer that can import the arm's driver (as
for calibrate), in serve's home folder with `python -P`. An SO-101 family arm also gets its rest pose and calibration
seed, as a run does. Another USB arm gets `--port` and `--robot-id` only, and its port is never opened by the helper
(only checked for another program that holds it). An arm added by its address gets `--robot-id`, `--json` and
`--kwarg=host="<its host>"` (and its TCP port for a type that takes one), no `--port`: it needs its stored host, not
a port, to count as plugged in.

The helper prints one JSON event a line: `connected`, then `lowering`, then `released` or `lowered`, or `stopped`
or `error`. A driver that lowers the arm itself sends `most_s` in `lowering`, the longest its lower may take; a
number from 1 to 300 sets the job's wait for the end to that plus 10 s (never under 30 s), and any other value is
ignored. An `error` for an arm that was not lowered and stays as it was, for a reason its driver gave (`holding`
after its lower returned False; `connect_failed` after its connect did, or `motors_unreachable` when that connect
found motors silent, or some on and some off), has that sentence as its `message` and again in `lower_words`. No
other event carries that key, not even a `motors_unreachable` from a lower. A `holding` error also carries `engaged:
false` when its driver's lower never had the arm's motors on: it found every motor off and refused before turning
any on (an Interbotix arm or an OMX-F whose way down is blocked, for example), so nothing was moved and nothing holds
the arm. A `stopped` after `connected` carries it too when the stop came before that driver turned any motor on. No
other event carries `engaged`.

Any Stop on the robot cancels it: `POST /v0/stop` with or without its `robot_id`, a Stop of a run on it, shutdown,
and serve's own stop. The arm stops where it is and holds, the job ends `cancelled` and the robot reads `holding`
(an arm whose helper then says `stopped` with `engaged: false` lies with its motors off, and is stored as above);
the Stop's answer lists the robot in `robots` and the job in `parks_cancelled`. An SO-101 family arm and a simulated
arm stop within 200 ms. Any other arm is stopped by its own driver, which sends its stop at once: a Dynamixel arm's
(the Interbotix arms, the OMX-F) waits only for the bus packets under way; the WidowX AI's waits up to 0.5 s for the
call to its controller under way, then sends its hold; a Kinova's waits for any message to the arm under way, then
goes over the network and waits up to 1 s for the arm's answer. The checks every such driver is held to require its
hold to be sent within 3 s. Cancelling the job (`POST /v0/jobs/{id}/cancel`) does the same. A Stop or a cancel that
comes once such a driver's lower has finished (the arm released at its rest pose, or held there by its controller)
moves nothing, and the helper still says `released` or `lowered`; the job takes that event when it has it before
it sees the cancel. A Stop that comes while
the helper's driver still connects, when that connect then does not succeed, is a Stop too, not a failed connect: the
helper says `stopped` with no `connected` before it and ends with code 70 (only motors its driver found silent are
still its `motors_unreachable` error), the job ends `cancelled`, and the robot stays stored as it was, since it was
never taken over.

| Error | When |
|---|---|
| `404 robot_unknown` | No such robot |
| `409 robot_not_runnable` | `MONOROBOT_SIM_ONLY=1` and it isn't simulated (`detail` "sim only"): nothing is started. `info.robot_id` names it |
| `409 robot_in_use` | A run, or a calibrate or park job, uses it. `info.job_id` names the job and `info.run_id` the run |
| `409 robot_offline` | It is unplugged or switched off. `info.robot_id` names it |
| `409 no_park` | Its type does not hold after a Stop, or it is neither holding nor ready (it needs setting up first; an arm that needs only its driver counts as ready, and the next row answers): "{robot} has nothing to lower." Or its type holds but its row has no `lower`, and no driver of its own holds it (the myCobot and mechArm arms, the Koch v1.1 follower, the OpenMANIPULATOR-X, the LeKiwi, the YAM Pro follower): "{type} has no lower-and-release yet: stop the app, support the arm, then switch it off." |
| `409 driver_missing` | A real arm, and no Python on this computer can import its driver yet. `info.family` names it: `POST /v0/drivers/{family}/prepare` gets it ready |
| `503 shutting_down` | Serve is stopping |

The refusals come in the order of this table: the first that applies answers, and no job is made. The job itself
fails with `port_busy` (`info.robot_id`) when the helper can't open the arm's port (another program holds it), with
`port_denied` (`info: {robot_id, fix, command}`) when this account may not open it, with
`robot_offline` when the port is gone or a simulated arm is unplugged, with `motors_unreachable` (`info.robot_id`;
"Robot App Store can't reach Left arm's motors. Check its power supply and its cable.") when the port opens but the
motors don't answer (also when they stop answering during a driver's own lower), with `partly_released`
(`info.robot_id`; "Some of Left arm's servos may still hold. Support the arm, then switch its power off.") when a
release left some motors on, and with `internal` when the arm can't be lowered: it then holds where it is, and the
error carries the driver's reason (for a blocked path, "it rests outside its limits", for example). A
`partly_released` arm is stored `hold_unknown` with `hold_unknown.reason` `partly_released`.

When a driver said why it did not lower the arm, the job's error carries that sentence alone in
`info.lower_words`, beside `info.robot_id` (and `info.setting` for one arm of a set):

```json
{"code": "internal", "message": "Something went wrong in the engine.",
 "detail": "ParkFailed: The way to its sleep pose passes too close to the table, so it holds where it is.",
 "info": {"robot_id": "usb-FT94W6WF",
          "lower_words": "The way to its sleep pose passes too close to the table, so it holds where it is."}}
```

When the helper said `engaged: false`, the `internal` error also carries `info.engaged: false`: the arm lies as it
was found with its motors off, this Lower never powered it, and the robot is stored as it lies (see above), so
there is nothing to switch off. After a `holding` error its `info.lower_words` then says so ("It lies with its
motors off; its way down to its sleep pose passes too close to the table, so nothing was moved."). After a `stopped`
that serve did not ask for, the error has no `info.lower_words`; after one serve asked for, the job ends `cancelled`.
No other error carries `info.engaged`.

Three errors can carry it: `internal`, when the driver's lower ended with a reason and the arm holds where it is;
`robot_offline`, when the driver could not take the arm over and said why (the WidowX AI's, the Kinova's, the
Interbotix arms' and the OMX-F's drivers do; the arm stays stored as it was); and `motors_unreachable`, when the
driver would not take the arm over for its motors and said why (an Interbotix arm or an OMX-F with torque on some
servos only, or a servo that does not answer; the arm is stored `hold_unknown`, as without it). Each keeps the
status, code and message it has without it. Its `detail` is the helper's message (after `ParkFailed: ` for
`internal`), and when the driver said why, that message is the driver's sentence. Show `info.lower_words` as the
reason in place of the code's own words.

What is put there is what the helper passed on as the driver's sentence (its `lower_words`), with secrets blanked as
in `detail`, and only when it is one line of printable text of at most 300 characters: anything else gives no such
field. The helper adds nothing of its own: its own words ("the arm could not fold to rest, ...; the log says why"),
an exception's text, a log's tail and a timeout never go there, so those errors have no `info.lower_words`; neither
have `partly_released`, nor a `motors_unreachable` that came during a lower, whose arm may no longer hold as it
did. The sentence is one its driver wrote for a person. On a refused connect it never holds what an exception, the
system or the maker's library said, which goes to the log (a Dynamixel arm's may name a servo and a value read from
it). After a Lower, the Kinova's quotes what the arm answered: for a move it refused, the error it answered with, as
the copy of the maker's API names it (`INVALID_PARAM (KServerException)`); for a move it stopped, its reason
(`CONTROL_JOINT_POSITION_LIMIT`). A move that never reached the arm (its connection broke) is no answer: its
sentence is the driver's own ("The move could not be sent, so it holds where it is."), and what the system said goes
to the log.

`motors_unreachable` comes fast and is never retried: the helper asks the motors with the read-only probe (PING and
READ, a few hundred milliseconds when none answers) before it loads the driver, and a simulated arm whose power is
off fails its connect at once; a helper from an older environment (its `connect_failed`, lerobot's "Missing motor
IDs" in its log) is read the same way. An arm stored `holding` or `hold_unknown` is then stored `hold_unknown`
(`hold_unknown.job_id` this job); one stored `rest` stays so.

#### Lowering a set

`POST /v0/robots/{id}/park` on a two-arm follower set (`hf_so101_bimanual`, `lower` `release`) lowers one arm,
then the other: never both at once. Its job's steps are `left`, `right` and `release`, with the words "Lowering
the left arm to its rest pose", "Lowering the right arm to its rest pose" and "Both at rest, torque off". Each arm is
lowered as the single SO-101 follower it is, by the same helper and the same fold (30 degrees a second or slower,
torque off only at rest): `monorobot robot park hf_so101_follower --port <that arm's port> --robot-id <that arm's
calibration id> --json`, no rest pose (a set keeps none), and the calibration seed the set's run gives that arm
(`--kwarg=calibration_path=...` for its `<side>_calibration_path`, else `use_default_calibration`). The right arm's
helper starts only once the left arm's has said `released` and ended, and only while the right arm's board is still
plugged in. The job's result is `{"robot_id": <the set>}`.

Every refusal and every failure of a set's Lower carries `info.robot_id` (the set) and `info.setting` (the arm),
and `info.lower_words` as one arm's does when that arm's driver said why.
An arm's helper errors are worded for that arm ("Pair, right arm"), and a refused port's fix (`info.fix`,
`info.command`) is worked out for that arm's port.

- Both released: the set is stored `rest`.
- A Stop or a cancel while the left arm lowers: the left arm holds where it stopped, the right is never started,
  and the set stays `holding`.
- An arm's motors don't answer: `motors_unreachable`; the set is stored `hold_unknown` and the arms after it are not
  tried. The right arm's, after the left is released, stores the set `hold_unknown` too: whether the right arm holds
  can't be told. A release that left some motors on is `partly_released`, the same way.
- An arm that was not lowered (its helper could not fold it, ended early, or failed after it said `released`): the
  set stays `holding` and the job fails with `internal`, as one arm's does, naming that arm in `info.setting` and
  in `detail`. With the left arm at rest and the right one failing, a second Lower folds the resting left arm again
  (it lies limp a few degrees past its rest pose, so it lifts a little), releases it, then lowers the right.
- An arm whose board is out or has no port: `409 robot_offline`, before anything starts. A right arm unplugged while
  the left one lowers fails the job `robot_offline` before its helper starts, and the set stays `holding`: its port
  stays stored and may name another board by then (Linux gives a freed device name to the next board).
- An arm whose port another program holds, or that this account may not open, as serve last saw it: `409 port_busy`
  or `409 port_denied`, before anything starts. One arm's helper finds that out before anything moves, but a set's
  left arm would be lowered and released first. Once the job runs serve can't tell: its own job on the set reads the
  boards as not busy.

A leader set holds nothing after a Stop (`stop_effect` `released`) and has no Lower: `409 no_park`, with nothing
started. A set saves no port of its own (`port` is `null`), and that alone never reads as offline: each arm's own
port is what counts, so only a set with a board out, or with no port saved for an arm, answers `409 robot_offline`
first, as any robot does.

#### `POST /v0/robots/{id}/release`

Body `{"confirmed": true}`. For a robot its driver holds (`hold_needs_the_process: true`, see "Holds that need the
driver"): the driver turns the motors off now, so the arm drops. The window sends it only after the person
confirmed "The arm will drop. Support it first." in a dialog. Serve stores the robot `rest` (`kept` cleared), sends
`robots` `changed` and answers `{"robot": Robot}`; the driver then exits.

| Error | When |
|---|---|
| `400 confirm_release` | `confirmed` is missing or not `true`: nothing is sent |
| `404 robot_unknown` | No such robot |
| `409 no_release` | No live driver holds it |
| `409 robot_in_use` | A park job lowers it, or another release is under way |
| `409 release_failed` | Its driver didn't answer in 5 s: the hold stays until the next check says the driver ended. Support the arm. Or it refused, "it is lowering the arm: stop the lower first", while a lower from the terminal runs: a release never waits for a lower to end |

#### Holds that need the driver

An SO-101's servos keep their torque on with no program running, so its hold after a Stop needs nothing more. Some
motors turn themselves off when commands stop. For a robot type whose driver says so
(`HoldsAtStop.HOLD_NEEDS_THE_PROCESS`, `monorobot/hal/hold.py`), the hold is the driver's process: when the app
ends after a Stop, the driver stays alive, detached from the app, and keeps the motors on. It writes a hold record,
`holds/<pid>.json` in the monorobot home (0600, in a 0700 folder; schema `monorobot-hold/1`: `pid`, `robot` (the
type), `cmd` and `tel` (its endpoints), `run_id`, `since_ms`), and moves its output to `holds/<pid>.log`. From
then on it answers only reads, stops and the two hold calls; anything else is refused with "holding after a
Stop: lower it or release it first". It answers a ping at once even while it lowers, and refuses a second lower
or a release while one runs. Once it has lowered or released the arm itself, it adds `ended` (`lowered` or
`released`) to its record before it exits; that record is no live hold, and it is removed a minute after the
process is gone. A driver killed, or a computer that sleeps or shuts down, drops the arm.

- Serve reads the records every second and at each run's end. A record whose run names one of its robots of that
  type is adopted: the robot reads `holding` with `hold_needs_the_process: true`, and the run's end line says
  "Holding where it stopped while this computer and its driver keep running." An app that is killed leaves its
  driver to hand over on its own, which can come after serve sees the app end. When the run report marks the robot
  `hold_needs_the_process: true` (only such a robot's entry has the field) and its driver still runs with no record,
  the run ends at once with "Its driver hasn't said yet whether it holds the arm: support the arm until it does.",
  and a second line follows when the record lands (the words above), when the driver exits ("Its driver ended
  without holding the arm."; a zombie counts as exited), or after 30 s ("Its driver still hasn't said whether it
  holds the arm: support the arm."). Nothing else about the run's end waits for it, and every other robot's end
  line is read once, as before. A driver that exits with no record has let the arm go: its run's `after` becomes
  `released` and the robot is stored `rest`, unless a later run has the robot by then (one still active, or one
  that started its app): the robot is that run's, and its own end stores what it leaves. A record serve can't map
  to one of its runs is left to the terminal: `monorobot robot lower <type>` and `monorobot robot release <type>`.
- A run on such a robot is refused with `409 robot_holding` ("Lower or release Left arm first."), once serve has
  adopted its driver's record: the driver still owns its bus. Forget is refused the same way.
- `POST /v0/robots/{id}/park` lowers it through the driver: steps `connect` ("Reaching the driver that holds the
  arm"), `lower` (the driver moves it to its rest pose, at most 90 s) and `release`; the robot reads `lowering`,
  then `rest`. None of the port, helper or simulated checks apply. A Stop, or cancelling the job, ends the lower
  and the arm holds where it stopped; a lower that fails leaves it holding. A driver that ends mid-lower fails
  the job with "the driver that held the arm has ended: its motors are off". A park asked while serve releases
  the arm is refused with `409 robot_in_use`.
- `POST /v0/robots/{id}/release` turns the motors off now (above).
- A driver that misses three pings in a row (one a second), or whose process is gone with no `ended` in its
  record, has dropped the arm: the robot reads `rest`, `robots` `{"event": "hold_lost", "robot": Robot}` goes out,
  and serve's log says "Left arm's driver ended, so its motors turned off and the arm dropped." One that lowered or
  released the arm on the terminal's word marked its record so: the robot reads `rest`, with no `hold_lost`.
- Serve closing never signals a holding driver: its log says, for each, "Left arm keeps holding after Robot App
  Store closes, only while this computer stays awake and on. If it sleeps or shuts down, the arm drops.", and the
  `system` `stopping` event lists them in `held_by_process`. The next serve adopts them from their records.

#### `POST /v0/robots/{id}/released-by-hand`

Body `{"confirm": true, "how": "lowered_by_hand"}` (`how`: `lowered_by_hand`, the default, or `power_off`). The way
out of a hold when the motors don't answer: the window sends it only after the person confirmed, in a sheet of its
own, that they have lowered the arm by hand or switched its power off. Nothing is sent to the arm. Serve checks
that the motors really don't answer (a simulated arm: its state file's `powered: false`; a real SO-101: the
read-only probe on its port, PING and READ only, once), then stores the robot `rest` (`kept` and `hold_unknown`
cleared), sends `robots` `changed`, logs one line in serve's log naming the robot, what the person confirmed and
when, and answers `{"robot": Robot}` (`ready`). Forget then works.

| Error | When |
|---|---|
| `400 bad_request` | `confirm` is missing or not `true`, or `how` isn't one of the two |
| `404 robot_unknown` | No such robot |
| `409 robot_not_runnable` | `MONOROBOT_SIM_ONLY=1` and it isn't simulated (`detail` "sim only"): nothing is opened |
| `409 robot_in_use` | A run or a calibrate or park job uses it. `info.job_id` and `info.run_id` name them |
| `409 not_holding` | It is stored neither `holding` nor `hold_unknown`: there is no hold to clear |
| `409 robot_offline` | It is unplugged: its motors can't be asked. (Forget works on an offline robot anyway.) `info.robot_id` |
| `409 motors_answer` | Every motor answers: Lower and release can fold it and turn its torque off, so that is the way. `info.robot_id` |
| `409 port_busy`, `409 port_denied` | Its port can't be opened to ask the motors, as for the probe |

The refusals come in the order of this table. A robot stored `holding` whose motors don't answer (its power was
switched off while it held, serve not watching) can be released by hand too (`how: "power_off"`).

#### `POST /v0/shutdown`

Body `{}`. Refuses new runs (`503 shutting_down`), stops every run (`stopped_by: "shutdown"`) and every park,
answers `{"stopping": true, "runs_stopped": ["r_..."]}`, then exits as when stdin closes: it waits for the apps to
end (SIGKILL 5 s after the Stop), and the process ends with code 0.

### Drivers

A robot family's driver (lerobot, for the SO-101) is a big download, and serve's own environment doesn't carry
it. It is ready on this computer when the family's own driver environment is ready, or when an installed app's
environment was built with it. Either way the download cache then holds the driver's wheels: the next app of
that family sets up from the cache, and calibrate and park have a Python that can drive the arm.

A driver environment is `~/.monorobot/envs/.drivers/<family>/<key>/`, with an `active.json` beside the keys, built
by the same builder as an app's (wheels only, the engine's constraint files, the same child environment, and the
same last check that imports the driver), with only `monorobot[<extra>]` in it. Its stamp has the app fields empty
(`"app": ""`). At most two are kept. A driver environment built for another engine counts as missing: preparing
it builds it again.

#### `GET /v0/drivers`

```json
{"drivers": [{"family": "hf_so101", "state": "ready", "size_hint": 184541749, "built_at": 1791800000000,
              "job_id": null}]}
```

Every family whose driver installs something (the `extra` of its robot types is not empty), in the order of
`GET /v0/robot-types`. The simulated pair, the AL5D and the Create 2 have none.

| Field | Meaning |
|---|---|
| `state` | `ready` (its driver environment, or an app environment built with it, is ready), else `building` while a `driver` job works on it, else `failed` when the last build of its driver environment failed, else `missing` |
| `size_hint` | The download measured on this OS and machine (macOS arm64 and Linux x86_64 differ), in bytes, or `null` where nobody measured it (Linux aarch64, Windows) |
| `built_at` | When the environment that makes it ready was built (Unix milliseconds), or `null` |
| `job_id` | The `driver` job working on it, or `null` |

#### `POST /v0/drivers/{family}/prepare`

Body `{}`. `200 {"driver": Driver}` when it is ready already. Otherwise `202 {"job": Job}`, kind `driver`, target
`<family>`, one step, `python`: the driver environment is set up. Only one environment is set up at a time: while
another is, the job waits in its step with the message "Waiting for another setup to finish". `done`: `result` is
`{"family", "env_key"}`. A download that fails ends the job with `offline` (the window says the driver downloads
when the Mac is back online); any other failure is `env_failed` (`info.reason`, `info.package`), or `disk_full`. A
cancel stops `uv` and removes the half-built environment.

| Error | When |
|---|---|
| `404 not_found` | No such family, or its driver installs nothing |
| `409 busy` | A `driver` job works on it already. `info.job_id` |
| `503 no_uv` | There is no `uv` to set environments up with |
| `503 shutting_down` | Serve is stopping |

Each change goes out on the `drivers` topic as `{"event": "changed", "driver": Driver}`: when a `driver` job starts
or ends, and when an environment set up here (a driver's or an app's) makes a driver ready or stops doing so. The
robots it concerns follow at once: a USB arm reads `needs_setup` with `setup.reason` `driver` (and the job's id)
while its driver isn't ready, and `ready` once it is.

### Clips

"Save last 30 s": while a run uses a camera, serve keeps that camera's last 30 seconds of pictures (`clips.py`), the
same JPEGs the previews show (about 10 a second, at most 640 px wide, read from the app's frame ring). The buffer is
made right before the app starts, so a clip can be asked for as soon as the run is `running`; it keeps pictures
once the run's robots are up and drops them when the run ends. A clip job has the last seconds encoded as H.264 by
the OpenH264 library (see "Video") in a child process, and writes a plain MP4 of its own (`ftyp`, `moov` first,
`mdat`; `../video/mp4.py`) into the clips folder (`--clips-dir`); it keeps a poster and an index entry in
`~/.monorobot/clips/`. OpenCV writes no video anywhere. A clip lives on this computer only; the desktop shell posts it
to the store when the user asks. A clip is also saved from a run's recording, as a part or a summary (see
"Recordings"): the same folder, the same index, the same kind of file.

```json
{"id": "c_Lm3nB8vC2xZq", "app": "teleop", "key": "convex-robotics/teleop", "version": "0.1.0",
 "robot_id": "sim-follower-1", "robot_type": "sim_so101_follower", "camera": "wrist",
 "run_id": "r_8c2f3a1b9d0e", "kind": "last", "speed": 1,
 "duration_ms": 30000, "width": 640, "height": 480, "size_bytes": 4183920,
 "sha256": "9f2c...", "created_at": 1791800000000, "posted": null}
```

- `camera` is the robot's name for the camera. `duration_ms` is the video's own length: 100 ms a frame for a
  [Save last 30 s] clip.
- `run_id` is the run the clip came from (`null` for a clip saved before these fields). `kind` is `last` for
  [Save last 30 s] (a part or a summary of a run's recording is `part` or `summary`), and `speed` is `1`, or a
  summary's factor.
- `width` and `height` are the video's size (even numbers, as H.264 needs).
- `size_bytes` and `sha256` are the video file's.
- `posted` is `null` until the desktop shell has posted the clip to the store.
- The video's path is never in an answer, nor is the clips folder's or the index's: an error's `detail` and a
  failed clip job's `error` leave them out, and serve's log keeps them.

Where the files go:

| File | What |
|---|---|
| `<clips-dir>/<App> <YYYY-MM-DD HH.MM.SS>.mp4` | The video (a summary's ends ` summary.mp4`). `<App>` is the app's name with dashes as spaces and its first letter capital (`Wave hello`); the time is this computer's. A second clip in the same second gets ` 2`, ` 3`... A file there is never replaced |
| `~/.monorobot/clips/posters/<id>.jpg` | The poster: the clip's middle picture (0600) |
| `~/.monorobot/clips/index.json` | Every clip, oldest first, each with its video's path (0600, replaced whole): `{"schema": "monorobot-clips/2", "clips": [{...Clip, "path": "/Users/you/Movies/Robot App Store/Teleop 2026-10-17 09.30.12.mp4"}]}`. An index of schema `monorobot-clips/1` reads the same, each entry as `kind: "last"`, `speed: 1`, `run_id: null`. The desktop shell reads a clip's video from here by its id |

#### `POST /v0/runs/{id}/clip`

Body `{"seconds": 30, "camera": null}`. Starts a `clip` job that saves the last `seconds` (5 to 30, 30 when left out)
of the run camera `camera` (the robot's name for it; `null` or left out: the run's first camera), and answers
`202 {"job": Job}`. One clip at a time per run (`409 busy` with `info.job_id`). Its steps:

- `collect`: takes the pictures of the last `seconds`. A clip asked for before the first picture waits up to 2 s
  for one, then fails with `no_camera`.
- `encode`: lays them on a 10 frames a second timeline, so the clip plays in real time (a missed picture shows the
  one before it a little longer), and has them encoded in a child of serve's Python (`python -P -m
  monorobot.video.encode`, started as the calibrate and park helpers are, at `nice 10`, one encoder thread),
  which writes the video; then the poster and the index entry. The child's Python is serve's own
  (`sys.executable`, a link kept as it is): in the desktop app the payload's signed interpreter, which may load
  the codec's signed library. Progress counts frames (`unit` `items`). A cancel
  kills the child. Nothing on the Stop path waits for it.

It ends `done` with `{"clip": Clip}`, and a `clips` event says `added`. A run that ends meanwhile still gets its
clip. A failed or cancelled job leaves no file behind. [Save last 30 s] reads the run's memory, so it works whether
or not the run is recorded; it needs the video codec `ready`, like every clip.

| Error | When |
|---|---|
| `400 bad_request` | `seconds` is not a whole number from 5 to 30, or `camera` is not a string |
| `404 not_found` | This serve has no such run |
| `409 run_not_active` | The run isn't `running` (still starting, stopping, or ended) |
| `409 no_camera` | The run has no camera, none of that name, or serve gets no pictures from it |
| `503 clips_unavailable` | The video codec isn't `ready`: `info.reason` is `off`, `missing` (also while it downloads) or `failed` |
| `507 disk_full` | The clips folder's disk has less free room than twice the pictures' size |
| `409 busy` | A clip of this run is being saved. `info.job_id` names its job |
| `503 shutting_down` | Serve is stopping |

The job fails with `clips_unavailable` (`reason` `failed`) when the codec library doesn't load in the child (the
codec then reads `failed`), `disk_full` when the disk fills while it writes, and `no_camera` as above. A child that
ends without a video for another reason, and any other file error, is `internal`, with only the system's reason
(`PermissionError: [Errno 13] Permission denied`) in its `detail`.

#### `GET /v0/clips`

`{"clips": [Clip]}`: every clip saved on this computer, newest first. A clip stays listed until it is deleted, even
when its video was moved or deleted in Finder (its video then answers `404 not_found`).

#### `GET /v0/clips/{id}`

`{"clip": Clip}`. `404 not_found` when there is no such clip.

#### `PATCH /v0/clips/{id}`

Body `{"posted": {"server_clip_id": "clp_01J...", "at": 1791800000000}}` after the desktop shell posted the clip to
the store, or `{"posted": null}` when that post is gone. Answers `{"clip": Clip}` and a `clips` event says
`changed`. `posted` must be there: `400 bad_request` when it is missing, not an object or `null`, or when
`server_clip_id` is not an id (letters, digits, `_` and `-`, at most 64) or `at` is not a whole number of
milliseconds. Other fields of `posted` are left out. `404 not_found` when there is no such clip.

#### `DELETE /v0/clips/{id}`

Body `{}`. Deletes the clip's video (when it is still where serve saved it), its poster and its index entry, and
answers `{"removed": "<id>"}`; a `clips` event says `removed`, with the clip as it was. `404 not_found` when there
is no such clip.

#### Clip files: `GET /v0/clips/{id}/video.mp4` and `GET /v0/clips/{id}/poster.jpg`

The video (`video/mp4`) and the poster (`image/jpeg`) as bytes, for the desktop shell, which shows them in the window
through its own `ras-media://` scheme; a page never loads them itself. Bearer token only. Read whole and sent with
`Content-Length` (never a stream), with `Accept-Ranges: bytes`. A `Range` header asks for one slice
(`ranges.py`):

| `Range` | Answer |
|---|---|
| none, or a unit other than `bytes` | `200`, the whole file |
| `bytes=a-b` | `206` with `Content-Range: bytes a-b/<size>`: bytes `a` to `b` (a `b` past the end means the end) |
| `bytes=a-` | `206`, from `a` to the end |
| `bytes=-n` | `206`, the last `n` bytes (the whole file when it is shorter) |
| `a` at or past the end, `bytes=-0`, `b` before `a`, more than one range, or anything else after `bytes=` | `416 bad_request` (a JSON error) with `Content-Range: bytes */<size>` |

`404 not_found` when there is no such clip, or its file is gone, is not a plain file (a link, a folder), or
can't be read.

### Video

Every clip is H.264 (Constrained Baseline) in MP4, encoded by the OpenH264 project's prebuilt 2.7.0 library through
`ctypes` (`../video/openh264.py`), on macOS and Linux alike. Nothing of the codec ships with the engine: serve
downloads the library once, at its first start, as a `.bz2` from the host the project's 2.7.0 release names for its
prebuilt binaries, checks the `.bz2` against a pinned SHA-256 before it decompresses anything, then the library
against a second pinned SHA-256 before anything loads it (`../video/codec.py`), and keeps it in
`~/.monorobot/codecs/openh264-2.7.0/` (0700). A new codec version is a new engine release with new pins. A platform
with no pin (Linux arm64, an x86_64 Mac) gets no download. The library is loaded by absolute path, only in a child.

The encoder settings, the same for every clip (`../video/openh264.py`): timestamp rate control at 1 Mbit/s target
and maximum with frame skipping on, a QP floor of 26, an IDR forced at the first picture of every whole second, one
SPS and PPS for the whole video (`CONSTANT_ID`), one slice, CAVLC, one encoder thread. Pictures are decoded with
`cv2.imdecode` and converted with `cv2.cvtColor(..., COLOR_BGR2YUV_I420)`.

The codec's line, word for word, wherever its switch is shown and in About: "OpenH264 Video Codec provided by Cisco
Systems, Inc."

| File | What |
|---|---|
| `~/.monorobot/codecs/openh264-2.7.0/` | The library, `libopenh264-2.7.0-mac-arm64.dylib` or `libopenh264-2.7.0-linux64.8.so`, decompressed from its checked `.bz2`, which is then deleted. Turning the codec off deletes the folder |
| `~/.monorobot/codecs/openh264.json` | `{"schema": "monorobot-codecs/1", "enabled": true, "version": "2.7.0", "sha256": "<the library's>"}` (0600, replaced whole). A missing file reads on |
| `~/.monorobot/video.json` | `{"schema": "monorobot-video/1", "record_runs": true}` (0600, replaced whole). A missing file reads on |

#### `GET /v0/video`

```json
{"record_runs": true,
 "codec": {"name": "OpenH264", "version": "2.7.0", "state": "ready",
           "notice": "OpenH264 Video Codec provided by Cisco Systems, Inc."}}
```

- `record_runs` is "Record each run's camera", on by default.
- `codec.state`:
  - `ready`: on, and the library is on disk and matches its pin (hashed again when serve starts). Health lists
    `clips` only then. An encode that then can't load it sets `failed`;
  - `downloading`: a `codec` job runs;
  - `missing`: on, with no library on disk (never downloaded yet, or the last download couldn't reach the host or
    filled the disk);
  - `failed`: on, and the last download or check failed for another reason: a file that isn't the pinned one, a
    library that doesn't load or encode here, or a platform with no pin;
  - `off`: the switch is off. Serve never downloads, loads or keeps the library then.
- `codec.version` is `"fake"` under `MONOROBOT_FAKE_ENCODER=1`. No path is ever in an answer.

Serve starts the `codec` job itself when it starts with the codec on and `missing`, and, while it reads `missing`
or `failed`, before a run with a camera, at most once in 10 minutes and never delaying the run. Under
`MONOROBOT_SIM_ONLY=1` it reaches no host but a `MONOROBOT_OPENH264_URL` test server: without one serve never starts
the job, and the codec stays `missing`. With `MONOROBOT_OPENH264` set, nothing is downloaded: the file it names must
hash to this platform's pinned library, else the codec reads `failed`.

#### `PATCH /v0/video`

Body `{"record_runs": bool}`, `{"codec_enabled": bool}`, or both. Answers as `GET`, and a `video` event says
`changed` when anything changed. `codec_enabled: false` turns the codec `off`: a running `codec` job is cancelled,
the library's folder is deleted and `openh264.json` keeps `"enabled": false`. `codec_enabled: true` reads the files
again, and starts the `codec` job when the library is missing. `400 bad_request` when neither field is there, or
one isn't `true` or `false`.

#### `POST /v0/video/codec`

Body `{}`. Starts a `codec` job (target `""`, exclusive key `codec`) and answers `202 {"job": Job}`: the window's
[Try again]. Its steps:

- `download`: the `.bz2` (progress in bytes), never more bytes than its pinned size;
- `verify`: the `.bz2` against its pin, decompressed, the library against its pin, the `.bz2` deleted;
- `check`: the library loaded in a child, and one picture encoded.

It ends `done` with `{"codec": {...}}` (as in `GET`, `state` `ready`), and the codec reads `ready`. A failure:
`offline` (the host can't be reached; the codec reads `missing`), `disk_full` (`missing`), `damaged_download` (a
file isn't the pinned one; `failed`), `clips_unavailable` with `reason` `failed` (it doesn't load or encode here, or
this platform has no pin; `failed`). A cancelled or failed job leaves no library and no `.bz2`.

| Error | When |
|---|---|
| `409 busy` | A `codec` job runs. `info.job_id` names it |
| `503 clips_unavailable` | The codec is `off` (`info.reason` `off`) |
| `503 shutting_down` | Serve is stopping |

### Recordings

While "Record each run's camera" is on (see "Video") and the video codec is `ready`, serve records one camera of each
run (`recordings.py`, the run's `record_camera`), from the pictures its camera hub already makes for the previews
(about 10 a second, at most 640 px wide):

- a run that uses cameras records its first role's camera, or the one its request names (`record_camera`, one of
  its cameras), from the app's own frame ring only, never serve's idle preview;
- a run that uses no camera records nothing, unless its request names a robot camera (`record_camera`): the app
  never opens that one, so serve's camera hub does, as for a preview, and the recording keeps the hub's pictures.
  The hook subscribes on the run's thread without waiting for the camera to open (the hub's own thread opens it);
  a camera that gives no picture ends the recording `problem: "no_pictures"`, never the run. While it records (not
  while recordings are off, nor once the recording ended), `GET /v0/cameras` names the run in that camera's
  `in_use_by` and a camera scan is refused (`409 camera_in_use`).
  [Save last 30 s] (`POST /v0/runs/{id}/clip`) covers only the cameras the app uses: save a part of the recording
  instead.

The recording runs in a
child of serve's Python, `python -P -m monorobot.video.recorder` (`../video/recorder.py`), started as the encode child
is, at `nice 10` with one encoder thread; it opens no device. Nothing on the run's path or its Stop path waits for it:

- serve hands the child each picture through a queue of 30 (3 s) that never blocks; when it is full, the newest
  picture is dropped and its time added to `dropped_ms`, and the video still plays in real time;
- a run's end only asks the recorder to end: the child gets what is queued and the end of its pictures from a
  thread of serve's own, writes its last second and exits;
- a child that crashes, that hasn't ended 15 s after its run did, or that took no picture for 15 s while pictures
  waited, ends the recording with `encoder_failed`, never serve or the run. What it kept stays.

The child writes a fragmented H.264 MP4: one fragment per second of recording time, starting at that second's
keyframe, 10 s to a chunk file, each fragment listed in `fragments.jsonl` once its bytes are on disk. It also keeps
one 160 px still a second (the timeline's filmstrip) and the summary pictures. Past the rolling 30-minute cap the
oldest chunk goes, with its stills and summary pictures. A recording is about 8 MB a minute at most (pure noise:
one keyframe a second), about 270 MB for 30 minutes with its pictures, and usually much less.

```json
{"run_id": "r_8c2f3a1b9d0e", "app": "teleop", "key": "convex-robotics/teleop", "version": "0.1.0",
 "robot_id": "sim-follower-1", "robot_type": "sim_so101_follower", "camera": "wrist",
 "state": "recording", "started_at": 1791800000000, "ended_at": null,
 "from_ms": 0, "to_ms": 252000, "dropped_ms": 0, "width": 640, "height": 480,
 "size_bytes": 31457280, "saved": 0, "expires_at": null, "problem": null}
```

- `started_at` is the time of its first picture, its time 0. Every `_ms` field, and every second and millisecond in a
  URL below, is recording time: since time 0.
- `from_ms` and `to_ms` are the kept span: `from_ms` grows once the cap drops the start; `to_ms` is the end of the
  last second on disk.
- `dropped_ms` is the time of the pictures the recorder dropped, summed. `width` and `height` are the video's
  size. `size_bytes` is its folder on disk.
- `saved` counts the parts and summaries saved from it (a [Save last 30 s] clip reads the run's memory instead and
  doesn't count).
- `state` is `recording` or `ended`; `ended_at` is `null` while recording; `expires_at` is `ended_at` plus 24 hours.
- `problem` is `null`; `disk_full` (no recording started with less than 1 GiB free, or it stopped below 500 MiB
  free or on a full disk, keeping what it has); `encoder_failed`; or `no_pictures` (the app's camera has no frame
  ring, or a camera serve opens for the recording gives no picture). No path is ever in an answer.

A run gets a recording when it starts with a camera to record (its `record_camera`) while both switches are on;
otherwise none, and `GET /v0/video` says why. It appears with its first picture, or at once as an `ended` recording with no video when serve knows it
can't record (`disk_full` at its start, `no_pictures`). A recording that holds no whole second when its run ends is
deleted then. Turning either switch off ends every recording that runs (`problem` unchanged).

A recording with a problem reads `ended` while its run goes on: one that never recorded (`disk_full` at its start,
`no_pictures`) from the moment it appears, with `to_ms` 0; one that stopped during its run (`disk_full`,
`encoder_failed`) once its child has ended, which is a moment after the problem: a `changed` that names it may
come first, its `state` still `recording`. Events never come before the `runs` event that caused them: a
recording's `started` after its run's `running`, its `ended` after its run's end, and a `removed` at the robot's
next run after that run's `starting`.

When recordings go (none is ever uploaded, and none is in a clip folder, diagnostics or an export):

- when the next run on the same robot starts, its recordings with `saved` 0 (one with a part or summary being
  saved stays; one still writing its last second after the last Stop goes once it has);
- 24 hours after their run ended (`expires_at`), saved from or not;
- past 2 GiB for all of them together: ended recordings, oldest first, those with `saved` 0 before the others;
- [Delete it now] (`DELETE`), at once, during the run too.

A sweeper looks at serve's start and every 10 minutes, so a deletion due while the app is closed happens at its next
start. Saved clips are never deleted automatically.

| File | What |
|---|---|
| `~/.monorobot/recordings/` | 0700. On macOS a sticky Time Machine exclusion (`tmutil addexclusion`) and `.metadata_never_index`; on Linux `CACHEDIR.TAG` |
| `~/.monorobot/recordings/<run_id>/recording.json` | The Recording and serve's own fields (the camera's index, the problem's detail), 0600, replaced whole |
| `init.mp4`, `chunk-000001.m4s` ..., `fragments.jsonl` | The video: `ftyp` and `moov` once, then the fragments; one line per fragment on disk |
| `stills.bin`, `summary.bin` | The stills and the summary pictures: each record a 12-byte header (its time in ms, its length) and a JPEG |
| `parts/` | The part route's cache, emptied at serve's start |

Every folder is 0700 and every file 0600. After a power cut (serve and the child gone), serve's next start marks the
recording `ended` at its last listed fragment and cuts the bytes after it; it is then offered as any other until it
expires.

#### `GET /v0/recordings`

`{"recordings": [Recording]}`, newest first (by `started_at`).

#### `GET /v0/recordings/{run_id}`

`{"recording": Recording}`. `404 not_found` when there is no such recording (also once it was deleted).

#### `DELETE /v0/recordings/{run_id}`

Body `{}`. Its folder goes, cached parts included, and answers `{"removed": "<run_id>"}`; a `recordings` event says
`removed`. A recording that runs stops first, and its run goes on, not recorded any further. A part or summary of it
being saved is cancelled. `404 not_found` when there is no such recording.

#### `POST /v0/recordings/{run_id}/clip`

Body `{"kind": "part", "from_ms": 42000, "to_ms": 72000}` or `{"kind": "summary"}`. Starts a `clip` job (target the
run id; one clip of a run at a time, [Save last 30 s] included) and answers `202 {"job": Job}`. It ends `done` with
`{"clip": Clip}` in the clips folder and index (see "Clips"), adds 1 to the recording's `saved`, and a `recordings`
event says `changed`.

- A part (`kind` `part`, `speed` 1), step `cut` (progress in bytes): a byte copy of the recording's samples into a
  plain MP4, with no decode and no re-encode, cut by the rule of the part route below. Its length is the video's own,
  so it may differ a little from the span asked for. Its poster is the summary picture nearest its middle. A part of
  any length is saved; only one of at most 30 s can be posted.
- A summary (`kind` `summary`, file `<App> <YYYY-MM-DD HH.MM.SS> summary.mp4`): always 30 s, 300 frames at 10 fps,
  at `speed = kept / 30 s` (2x from 60 s kept, at most 60x), so a summary of a real robot can always be posted.
  Step `pick` takes frame `i`'s picture, the summary picture nearest before `from_ms + i * speed * 100` ms; step
  `encode` has them encoded in an encode child (progress counts frames). The poster is its middle frame. A recording
  that runs gives a summary so far: its span when the job starts. `speed` is kept to two decimals.

| Error | When |
|---|---|
| `400 bad_request` | `kind` isn't `part` or `summary`; for a part, `from_ms` or `to_ms` isn't a whole number, `to_ms` isn't after `from_ms`, or the part route below refuses the span |
| `404 not_found` | There is no such recording |
| `409 too_short` | A summary of a recording that keeps less than 60 s |
| `409 busy` | A clip of this run is being saved. `info.job_id` names its job |
| `503 clips_unavailable` | The video codec isn't `ready` (`info.reason`): a part needs no encoder, but every save follows the one switch |
| `507 disk_full` | The clips folder's disk has less room than twice the clip's estimated size |
| `503 shutting_down` | Serve is stopping |

#### `GET /v0/recordings/{run_id}/still/{s}.jpg`

The recording's 160 px wide still (`image/jpeg`) at or before second `s` (a whole number of seconds), read whole.
`400 bad_request` when `s` isn't a whole number; `404 not_found` when there is no such recording or it keeps no still
at or before `s`.

#### `GET /v0/recordings/{run_id}/part/{from_ms}-{to_ms}.mp4`

A part of the recording as a plain MP4 (`ftyp`, `moov` first, `mdat`), for the desktop shell's `ras-media://` scheme.
The first request for a URL cuts the part into the cache; every later request for that URL, each `Range` included, is
answered from that cached file, so a growing recording never changes a part while it plays. The cache keeps the last
3 parts cut, of any recording. The cut rule: the part starts at the keyframe of the requested second (the first
fragment that starts in `[from_ms, from_ms + 1000)`; a dropped first picture makes a second's keyframe up to 200 ms
late), else at the nearest fragment that starts before `from_ms`, and ends with the last picture before `to_ms`. A
`to_ms` past the kept span is cut at its end, so a request during a run that names "now" gets everything on disk.
`from_ms` and `to_ms` are 1 to 10 digits.

`Range` is answered as the clip files answer it (`206` with an exact `Content-Range`, `416`, `Accept-Ranges: bytes`;
see "Clip files"), each answer at most 50 MiB: a range that asks for more gets its first 50 MiB, its `Content-Range`
saying which. WebKit asks parts in small bounded ranges.

| Error | When |
|---|---|
| `400 bad_request` | `from_ms` or `to_ms` isn't a whole number, `from_ms` is in a second before the kept span's first, or less than 1 s lies from `from_ms` to the cut's end |
| `404 not_found` | There is no such recording |
| `413 too_large` | No `Range`, and the part is over 50 MiB |
| `507 disk_full` | The disk is too full to cut the part into the cache |

### Publishing

Publishing an app from a folder on this computer (`publish.py`). `folder` is an absolute path in your home, or one
starting with `~/`, never inside `~/.monorobot`; anything else is `400 bad_folder`.

#### `POST /v0/publish/check`

Body `{"folder": "/Users/you/robots/desk-lamp", "visibility": null, "online": true, "list_private": false,
"owner": null}`.
`visibility` (`private`, `public` or `null`) and `owner` (a GitHub login or organization, as for the publish;
engines that list `publish_owner` take it) are what the publish will send. `list_private` is accepted for the 0.5.0
desktop app, which always sends `false`; `true` is `409 store_is_public` before any job (the store is public).
`online` (default `true`) says whether to run the store checks. Starts a `publish_check` job and answers
`202 {"job": Job}`. Its `target` is the folder; one check or publish of a folder at a time (`409 busy` with
`info.job_id`), and sign-out waits for it (`409 busy`).

The job packs the app into a temporary folder (the folder's own `dist/` is untouched), then runs these checks, in
this order, in its steps:

| Step | Checks |
|---|---|
| `build` | `files`, `name_version`, `built` |
| `manifest` | `declared`, `dependencies`, `remix` (only with `remix_of`), `store` (only with `[tool.monorobot.store]`), `description` |
| `key` | `signed`: the package is signed with the publishing key |
| `robots` | `robots`, `also_uses` (only with a second robot) |
| `online` | `org` (only for an organization the hosted store holds, and not for a private app): whether the store takes a version of this account for it. Then `online`: signed in and online, `push` runs as a dry run on the package, with the same `visibility` and `owner`, so it checks what the publish will do. Nothing is created on GitHub |

It ends `done` with a `PublishCheck`, whatever the checks found; a failed check never fails the job. While it runs,
`result` holds the `PublishCheck` so far (the checks done, in the order above, and `ready: false`), sent with each
check as it resolves.

```json
{"folder": "/Users/you/robots/desk-lamp", "name": "desk-lamp", "version": "0.3.1", "owner": "tinkerbench",
 "description": "", "robots": ["hf_so101_follower", "lynxmotion_al5d"],
 "also_uses": [], "devices": {"required": [], "optional": ["camera"]},
 "permissions": {"network": false, "filesystem_write": [], "gpu": "no"}, "remix_of": "",
 "list_private": false,
 "package": {"file": "desk-lamp-0.3.1.mrbot", "size": 1887436, "files": 6},
 "store": {"icon": "store/icon.png", "screenshots": ["store/screenshot-1.png"]},
 "signing": {"state": "ready", "login": "tinkerbench"},
 "existing": {"published": true, "private": true, "listed": true, "latest_version": "0.3.0"},
 "checks": [{"id": "files", "state": "ok", "code": null, "message": "Found pyproject.toml, robot.yaml and main.py", "fix": null}],
 "ready": true}
```

- `owner` is who it publishes as: the body's `owner`, else `[tool.monorobot] publisher`, else the signed-in login.
- `list_private` is always `false`, kept for the 0.5.0 desktop app.
- `package` is `null` when it didn't pack. `store` lists the `[tool.monorobot.store]` images that pass (paths in
  the folder); the others are named by the `store` check.
- `signing.state` is the publishing key's, as `GET /v0/account` says it (`missing` signed out).
- `existing` is what GitHub and the store's catalog say about `owner/name`: `null` when the online checks didn't run.
  `latest_version` is the catalog's, else the repo's newest `v<version>` release.
- Each check is `{id, state, code, message, fix}`. `state` is `ok`, `warn`, `fail` or `skipped`. `message` is the
  engine's words, for the log; `fix` (or `null`) says how to get past it. Both are one plain line.
- `ready` is `true` when no check failed and `online` ran. A `warn` never blocks.

| Check | Codes |
|---|---|
| `files` | `missing_files`: `pyproject.toml`, `robot.yaml` or `main.py` isn't in the folder |
| `name_version` | `bad_name`, `bad_version` (a version push can't use as a git tag, such as `1..0`) |
| `robots`, `also_uses` | `unknown_robot` (warn): a robot type this engine doesn't know |
| `declared` | none: what the package asks for |
| `dependencies` | `unpinned_dependency` (warn): a package not pinned with `==`; `bad_dependency`: a link or an option line, which the app's environment can't set up |
| `remix` | `build_failed`: `remix_of` isn't `<owner>/<app>@<version>` |
| `store` | `bad_store_image` (warn): an image that isn't a PNG, is over 2 MB, isn't in the folder, or is a sixth screenshot. Publishing leaves it out |
| `built` | `build_failed`, with the build's own words in `fix`. A file under `modules/` or `weights/` that looks like a secret (an `.env` file, `.netrc`, `.pypirc`, `.npmrc`, `.git-credentials`, an SSH key, a `.pem`, `.key` or PuTTY `.ppk` file, any file that starts with a private key or holds a whole one, or one that holds a GitHub, store or Hugging Face token or an OpenRouter key) is left out of the package, and the job's log names it; the publish leaves it out too. A root file (`main.py`, `pyproject.toml`, `robot.yaml` and the others build always packs) that holds a private key or such a token fails `built` with `build_failed`, its `fix` naming the file and the line |
| `signed` | `key_missing`: no publishing key ready (fix: set up publishing); `skipped` with `auth_required` signed out |
| `description` | `no_description` (warn) |
| `org` | `ok`: an active member (or admin) of an active organization, or one that waits for the store team's check; `not_org_member` (`fail`: the store holds the organization, and this account isn't an active member; fix: ask to join it); `org_suspended` (`fail`); `store_unavailable` (`warn`: the store couldn't be asked, the store may not list it). No line when the store doesn't hold the organization, or the owner is the login |
| `online` | `auth_required`; `offline` (`skipped`: `online` was false, or GitHub can't be reached); `already_published` (this version is released); `weights_private` (`fail` for a public app whose model is private on Hugging Face, `warn` for a private app's); `store_unavailable` (the store is off, `MONOROBOT_STORE_URL=off`, and a public app would be listed); `key_missing` (the key isn't on the GitHub account); `forbidden` (no push access to the repo, or another user's account); `visibility_mismatch` (the app's repo is public and the check asks for private, or the other way round); `repo_not_ready` (the repo has no commit to attach a release to, or GitHub is still setting it up); `rate_limited`; any other refusal of the dry run with its own words in `fix` |

`400 bad_folder`, `400 bad_request` (a field of the wrong type) and `409 store_is_public` (`list_private: true`)
before the job starts.

#### `POST /v0/publish/description`

Body `{"folder", "description"}`. Writes `description` (at most 300 characters, spaces around it trimmed) under
`[tool.monorobot]` in the folder's `pyproject.toml` and answers `{"saved": true, "path": "/.../pyproject.toml"}`.
It is a text edit (`../packaging/pyproject_edit.py`): the value's own line changes, or one line is added after the
`[tool.monorobot]` header, or the table is added at the end; comments and the rest of the file stay. The edited
file must read back as the old one with just that value changed, else it is put back.

| Error | When |
|---|---|
| `400 bad_request` | `description` is missing, not a string or over 300 characters; or the file is laid out in a way that can't be edited safely (the detail says how to do it by hand) |
| `400 bad_folder` | The folder isn't in your home, or has no `pyproject.toml` |

#### `POST /v0/publish`

Body `{"folder": "/Users/you/robots/desk-lamp", "visibility": "private", "owner": null, "list_private": false}`.
Publishes the folder's app (`store/push.py`): builds it into the folder's `dist/`, signs it with the publishing key,
creates the repo when it is new (`visibility`: `private` or `public`; a new app without it is `bad_request`), adds
the `monorobot-app` topic, makes the release and uploads the package, its signature and the store images that pass
the `store` check (as `icon.png` and `screenshot-<n>.png`; the version's catalog entry names them in `media`; an
image that fails is left out with a warning in the job's log). `owner` (a GitHub login or
organization) wins over `[tool.monorobot] publisher`, which wins over the signed-in login; an organization the login
belongs to is allowed. `list_private` is accepted for the 0.5.0 desktop app, which always sends `false`; `true` is
`409 store_is_public` before any job. Starts a `publish` job (`target` the folder; one check or publish of a folder at a time, `409 busy`; sign-out waits
for it) and answers `202 {"job": Job}`. Push's log lines are the job's `message` as they come, and its log (the
same for make public and remove). `401 auth_required` signed out; `400 bad_folder`, `400 bad_request`,
`409 store_is_public`.

| Step | What |
|---|---|
| `pack` | The publish check's local checks (`files`, `name_version`, `dependencies`, `remix`), the publishing key, the build, the signature |
| `release` | Who is publishing, the repo (made when new), the release (a draft until its files are up) |
| `upload` | The package, its signature and the store images, then the release goes live |
| `list` | Public: the hosted store lists the version (one call to its listing API) |
| `share` | Private, not listed: nothing more; the owner and the repo's collaborators can install it |

The last step follows the repo: `steps` ends with `share` for a private request, else with `list`, and changes once
the repo's visibility is known (a request with `visibility: null` follows the repo).

Result: `{"ref": "tinkerbench/desk-lamp", "version": "0.3.1", "release_url": "https://github.com/...",
"catalog_pr_url": null, "private": false, "listed": true, "listed_now": true, "held": false}`. `listed` is `true`
when the store lists (or holds) this version; `listed_now`: the store listed it with this publish (or had it listed
already); `held`: the store holds it for a quick review before showing it. `catalog_pr_url` is always `null`: no pull
request lists an app any more. It stays for the 0.5.0 desktop app, as in the make public and remove results.

**The hosted store.** Listings go through the hosted store (`MONOROBOT_STORE_URL`, by default
`https://store-api.convexrobotics.ai`; `store/storeapi.py`): serve trades the GitHub token for a short store session
(`POST /v1/auth/github`), makes the one listing call (`POST /v1/listings`, or `DELETE` for a removal), and logs the
session out. The step words say "Listing it in the store", "Listing <ref> in the store" and "Taking <ref> out of the
store". After a store change serve reads the catalog again at once, so the `catalog` event shows it in Discover.

- A refusal (the store answered `400`, `403`, `409`, `413`, `415`, `422` or `429`) lists nothing: the log's
  `catalog:` line has the store's words.
- When the store can't take it (no answer, a 5xx, an older store without the listing routes, or a GitHub sign-in
  it won't take, `wrong_app`), nothing is listed and the job still ends `done`, with `listed: false` and the log's
  `catalog:` line saying to run `monorobot push` again in a few minutes. The release stays.
- With the store off (`MONOROBOT_STORE_URL=off`) a public publish fails `store_unavailable` at `release`, before
  anything is made on GitHub. A private one goes on: it lists nothing anyway. A check that has no visibility yet
  warns instead.
- Publishing again a version that is released with the same bytes and signed, but that the store doesn't list yet
  (its listing failed), lists it without uploading anything; the check says it is ready. Once listed, the same
  version is `already_published`.
- For an organization the store holds (`active`), only its active members list: before anything is made on GitHub,
  serve asks the store (`GET /v1/orgs/{owner}`), and a publish by anyone else fails `forbidden` (`info.reason`
  `org`) with nothing released; when the store can't be asked, the publish goes on with a warning in its log.

A failure ends the job with the publish check's code: `missing_files`, `bad_name`, `bad_version`, `bad_dependency`,
`build_failed`, `key_missing` (no publishing key ready, or GitHub doesn't have it) at `pack`; `already_published`
(the version is released: raise it), `forbidden`, `store_unavailable`, `weights_private`, `visibility_mismatch`,
`repo_not_ready` (also when GitHub made a new repo but didn't finish setting it up), `auth_required`, `offline`,
`rate_limited` from GitHub. A cancel stops it before the upload (a draft release is deleted); once the release is
live, it goes on to the end. A sign-in or sign-out made in a terminal reaches serve within a minute
(`CREDENTIALS_TTL_S`), as for every other serve call.

#### `POST /v0/publish/{handle}/{app}/make-public`

Body `{}`. Makes a private app public (`store/publish.py`): checks its newest release (signed, the package names
this app), makes the repo public, then lists that release in the store. A `make_public` job, steps
`repo, catalog`, `target` and result `ref` `<handle>/<app>` as the catalog spells it (as the request spells it for an
app the catalog doesn't list), exclusive key `app:<handle>/<app>` compared without case (a remove of the same app
waits for it); result `{"ref", "catalog_pr_url": null, "listed", "listed_now", "held"}`, as for a publish. When the
store can't take the listing, the repo is public and `listed` is `false`; the log says to run
`monorobot store publish <ref>` again.

Before the job starts: `401 auth_required` signed out; `404 not_found` when GitHub shows this account no such repo;
`403 forbidden` when the account is not the owner and has no admin, maintain or push right on an organization's
repo (another user's app is never yours). The job fails with `forbidden` too when making an organization's repo
public needs admin rights, `not_signed` for an unsigned release, and `store_unavailable` (before the repo changes)
with the store off. Once the repo is public, the job fails when the store doesn't list it: `store_unavailable` when
it couldn't take the listing (the message says the app is public now and making it public again lists it),
`forbidden` with the store's reason when it refused.

#### `POST /v0/publish/{handle}/{app}/remove`

Body `{"version": null, "delete_release": false}`. Takes one version (`version`), or the whole app (`null`), out of
the store (`store/remove.py`): the store's catalog says what is listed and one call takes it out (`removed_now`);
the GitHub release stays unless `delete_release`. A `store_remove` job, steps `catalog, release`; result
`{"ref", "catalog_pr_url": null, "release_deleted", "removed_now"}`. A release is deleted only once the store took
the listing out (or listed it no more: `removed_now` false, done). When the store can't take it the job fails
`store_unavailable`, and when it refuses `forbidden` with its reason; either way nothing is removed and no release
is deleted.

Before the job starts: `401 auth_required` signed out; `503 store_unavailable` with the store off or when its
catalog can't be read; `404 not_found` when the store doesn't list the app or that version; `403 forbidden`
when the account is not the owner of a personal app (another user's app is never yours). An organization's app goes
on to the store, which decides (its admins take any version out, its members the versions they signed); its refusal
fails the job `forbidden`. `400 bad_request` for a `version` that isn't one.

### `GET /v0/events` (WebSocket)

One WebSocket (RFC 6455, version 13, no compression) that pushes events. Messages from the client are ignored.

**Connecting.** The same Host, Origin and token checks apply. Browsers can't set `Authorization` on a WebSocket,
so the token may also come as a subprotocol:

```js
new WebSocket(`ws://127.0.0.1:${port}/v0/events`, ["monorobot.v0", `bearer.${token}`])
```

Serve answers with `Sec-WebSocket-Protocol: monorobot.v0` and never echoes the token. When subprotocols are
offered, `monorobot.v0` must be one of them. This token form works only on `/v0/events`.

**Messages.** Every message is a JSON text frame:

```json
{"topic": "apps", "seq": 7, "ts": 1791800000456, "data": {"event": "changed", "added": ["pick"], "removed": [], "changed": []}}
```

`seq` counts up from 1 for each launch of serve. `ts` is Unix milliseconds. On one connection, every numbered
message after `hello` has a larger `seq` than the one before it.

**Volatile topics.** `run/<id>/log`, `run/<id>/telemetry` and `run/<id>/health` carry `"seq": null`. They are not
numbered, not kept for reconnects and never replayed. A client whose queue is over half full (500 messages) misses them instead of
being disconnected; serve logs how many, at most once a minute. Track `seq` from non-null values only. Every other
topic is numbered and never dropped.

**Choosing topics.** `?topics=<comma list>` picks what a connection gets. Each item is an `fnmatch` pattern of
`a-z 0-9 _ / * -`, 1 to 64 characters, at most 32 items; anything else is `400 bad_request` before the upgrade.
`system` always arrives. Without `topics` (or with it blank), a connection gets everything except `run/*`; `*`
alone means everything. Example: `?topics=apps,jobs,runs,run/*/log`.

| Topic | `data` | When |
|---|---|---|
| `system` | `{"event": "hello", "api": "v0", "boot": "...", "resync": false}` | First message on every connection. Its `seq` is where this stream starts: every later numbered message has a larger one. On a reconnect that replays, it equals `since`. `hello` is not an event and is never replayed |
| `system` | `{"event": "stopping"}` | Serve is about to exit. The stream then closes with code 1001. When drivers still hold arms after their apps ended, it also carries `"held_by_process": ["robot ids"]`: they keep holding |
| `apps` | `{"event": "changed", "added": [...], "removed": [...], "changed": [...]}` | Apps were installed, removed or replaced, here or from a terminal. Checked every second. An update (two folder renames) is reported once, as `changed` |
| `apps` | `{"event": "env", "name": "pick", "env": {"state": "building", "key": "a1b2c3d4e5f6", "built_at": null, "error": null}}` | An app's Python environment started building, became `ready` or `failed`, or was removed (`missing`). `env` is as in `GET /v0/apps` |
| `catalog` | `{"event": "updated", "source": "network", "fetched_at": ..., "count": 3}` | Fetch `/v0/catalog` again: a load brought a catalog different from the last one this serve saw, or a background refresh confirmed a `stale-cache` copy that was answered (then `source` is `cache` and `fetched_at` is new) |
| `catalog` | `{"event": "access", "access": "signed_in"}` or `"anonymous"` | After a sign-in (once the catalog has been read again) or a sign-out: fetch `/v0/catalog` again. `access` here says whether serve is signed in; the catalog itself is the same either way |
| `account` | `{"event": "changed", "signed_in": true, "login": "tinkerbench"}` | Serve signed in or out. Fetch `/v0/account` again |
| `jobs` | A whole `Job` | A job started, changed step, state or message, or reported progress (at most 5 times a second) |
| `robots` | `{"event": "found", "robot": Robot}`, or `"lost"`, `"changed"`, `"removed"` | A robot was found (the USB watcher, added by hand, or a simulated arm plugged back in), went away (unplugged, or a simulated unplug), changed (its port, type, name, cameras or live state), or was forgotten. `removed` carries the robot as it was |
| `robots` | `{"event": "hold_lost", "robot": Robot}` | A driver that held a robot after its app ended has ended (see "Holds that need the driver"): its motors are off and the arm dropped. The robot reads `rest` |
| `robots` | `{"event": "app_cameras", "robot_id", "app", "app_cameras": AppCameras}` | The camera roles of an app on a robot were saved (`PATCH /v0/robots/{id}/app-cameras/{app}`), from any window |
| `cameras` | `{"event": "changed", "cameras": [...], "scanned_at": ..., "names_only": false, "none_listed": false, "restart_needed": false}` | The cameras changed: one plugged in or out, a scan's new list, a run that started or ended with one, a robot's cameras. The data is the whole answer of `GET /v0/cameras` (see "Camera events"). Sent only while a client listens for it |
| `runs` | `{"event": "state", "run": Run}` | A run started, changed state or step (`starting`, `connecting`, `running`, `stopping`), or ended. Never dropped |
| `run/<id>/log` | `{"lines": [{"ts", "level", "logger", "text"}]}` | The run's new log lines, at most every 100 ms. Volatile |
| `run/<id>/telemetry` | One robot's telemetry, converted (see "Runs") | At most 15 a second for each robot of the run. Volatile |
| `run/<id>/health` | `{"run_id", "processes": [...]}` | On a change and every 2 s while the app runs. Volatile |
| `drivers` | `{"event": "changed", "driver": Driver}` | A robot driver changed (see "Drivers"): a `driver` job started or ended, or an environment built here made it ready or stopped doing so |
| `clips` | `{"event": "added", "clip": Clip}`, or `"changed"`, `"removed"` | A clip was saved, marked posted or not (`PATCH`), or deleted (see "Clips"). `removed` carries the clip as it was |
| `video` | `{"event": "changed", "video": Video}` | "Record each run's camera" or the codec's state changed (see "Video"). Health's `clips` and `recordings` follow it: read health again |
| `recordings` | `{"event": "started", "recording": Recording}`, or `"changed"`, `"ended"`, `"removed"` | A recording got its first picture (or serve knows it can't record), changed (`problem`, `from_ms`, `saved` or `dropped_ms`, and at most every 5 s while recording; count its live time from `started_at`), ended, or was deleted (with the recording as it was). See "Recordings" |

`monorobot/serve/topics.py` names every topic of the API; the ones not listed here come with their routes.

**Reconnecting.** Keep the largest `seq` you have seen, `hello`'s included, and reconnect with
`?boot=<boot>&since=<that seq>` (and the same `topics`) to get the events you missed, right after `hello`. Serve
keeps the last 1000 numbered events. A replay sends only the topics the connection asked for. If they are gone, or
`boot` is from another launch, `hello` says `"resync": true`: fetch the state again with the HTTP endpoints.

**Keepalive and close codes.** Serve pings every 20 seconds. A connection that sends nothing (not even a pong) for
60 seconds is closed. Browsers answer pings on their own.

| Code | Meaning |
|---|---|
| 1001 | Serve is stopping |
| 1002 | The client broke the protocol (unmasked frame, bad opcode) |
| 1009 | A client frame over 64 KB |
| 4000 | The client read too slowly and fell 1000 numbered events behind. Reconnect with `since` |

## Choices the design left open

Where the design leaves a choice, serve picks:

- **Standard library only.** The design proposed an optional `monorobot[serve]` extra with an ASGI server. Serve
  only needs a few GET routes and one push-only WebSocket, so it uses `http.server` and a small WebSocket module
  (`websocket.py`) instead: nothing new to install, nothing more to audit.
- **Ready line** `MONOROBOT_SERVE_READY <port> <token>`, like `HALSERVER_READY` in the HAL.
- **Stdin.** Only a pipe or a socket counts as the parent's lifeline, so `monorobot serve < /dev/null` keeps
  running.
- **The token on WebSockets** as a `bearer.<token>` subprotocol.
- **Requests without `Origin`** are allowed. Only browsers send it, and every request still needs the token.
- **`--allow-origin`** takes only origins on this computer, so a typo can't open the engine to a website.
- **Event topics** `system`, `apps`, `catalog` and `jobs` first, then `account`, and later the `robots`, `runs`
  and `run/{id}/...` topics.
- **The catalog answers from disk first** and refreshes in the background, with a 5 second network timeout
  (the CLI allows 20). This is what the design's "browsing works offline from cache, cold start under 2 s"
  needs. The CLI treats a catalog that is gone upstream (404) as an error even with a cache; serve does too
  when nothing is cached or on `refresh`, but otherwise keeps showing the old copy as `stale-cache`, with its age.
- **JSON as ASCII**, so text no encoder can write (a lone surrogate) never breaks a response.

Not in serve's first version, though listed in the design: `POST /v0/shutdown`, the manifest preview,
`/v0/stats`, `/v0/apps/updates` and everything about robots and runs. They came later, in this order: the account
routes, the install sheet, the install, update, rollback, uninstall and env jobs, and the updates list; then the
robots, the ports, the USB watcher, the simulated robots, calibration and the cameras; then runs, Stop, keep
holding, Lower and release, the camera previews and shutdown; then the robot drivers, clips and the starter pick;
then the publishing key, your apps and the ones shared with you, the publish check, the description, publishing,
make public, remove, store images and remix. The store's numbers are the store server's (`GET /v1/stats`), not the engine's.

## Test switches

These variables put the engine in a test mode. The desktop app never sets them in an external build, and the
mock engine ignores them. `monorobot/switches.py` is the only code that reads them, once per process.

| Variable | Effect |
|---|---|
| `MONOROBOT_SIM_ONLY=1` | The interlock. Serve starts no USB watcher and opens no serial port: `GET /v0/ports` answers `[]`; probe, add by USB or address, calibrate, park and runs on any robot that isn't simulated (saved `via: sim` and of a simulated type) answer `409 robot_not_runnable` (`detail` "sim only"); robots saved earlier by USB or address read offline and not runnable; cameras are synthetic only (none unless `MONOROBOT_FAKE_CAMERAS` says more). Health says `"sim_only": true`. In an app's own process, `load_adapter` refuses every built-in robot type that is not simulated (the SO-101 pair, the AL5D and the Create 2 by USB, the YAM Pro pair by CAN, the Go2 and Pepper by network) with `SimOnlyError`, before its adapter's module is imported; so does an app's registration of one of their adapters, or of a class made from one (registered by its dotted path, the app's module is imported to see its bases, then refused before anything is built or a driver process starts). An adapter of the app's own still loads |
| `MONOROBOT_USB_WATCH=0` | No USB watcher. `MONOROBOT_SIM_ONLY=1` implies it |
| `MONOROBOT_FAKE_CAMERAS=<n>` | `n` synthetic cameras (0 to 8), slots 0 to `n - 1`, take the place of real ones in scans, names and apps' camera devices; no real camera is listed or opened |
| `MONOROBOT_ENV_NO_ROBOT_EXTRAS=1` | App and driver environments are built without robot extras such as lerobot (a driver environment then holds the engine alone) |
| `MONOROBOT_TEST_SEAMS=1` | Lets the three GitHub overrides and `MONOROBOT_OPENH264_URL` below count, and makes the store off unless `MONOROBOT_STORE_URL` names a loopback one |
| `MONOROBOT_GITHUB_API_URL`, `MONOROBOT_GITHUB_WEB_URL`, `MONOROBOT_GITHUB_UPLOAD_URL` | Point GitHub's API, website (the device login) and uploads at a fake GitHub on this computer. They count only with `MONOROBOT_TEST_SEAMS=1`, and only for plain `http` on `127.0.0.1` or `localhost` with a port (`http://127.0.0.1:5001/api`); any other value is ignored with one warning, so they can never send a token to another machine |
| `MONOROBOT_STORE_URL` | The hosted store: an `https` URL (default `https://store-api.convexrobotics.ai`), or `off` (no catalog, nothing listed: `503 store_unavailable`, "The store is off on this computer."). With `MONOROBOT_TEST_SEAMS=1` only a loopback `http` URL with a port counts (a fake store on this computer), and unset means off |
| `MONOROBOT_FAKE_ENCODER=1` | No video codec at all: every encode writes a gray H.264 stream (Constrained Baseline, a keyframe each second, valid video) of the asked length and size (`../video/fake.py`). The codec reads `ready` with `"version": "fake"` (its switch still works), and nothing is downloaded. Harnesses that need `clips` in health under the interlock set it |
| `MONOROBOT_OPENH264=<file>` | The OpenH264 library to use in place of the download: nothing is downloaded, and the file must still hash to this platform's pinned library, else the codec reads `failed`. The engine's real-encoder tests point it at the pinned file |
| `MONOROBOT_RECORDING_CAP_S=<s>`, `MONOROBOT_RECORDING_KEEP_S=<s>` | A recording's rolling cap (1800 s by default) and how long it is kept after its run (86400 s), whole seconds from 1 to 864000; with either set, the recordings' sweeper looks every 5 s instead of every 10 minutes |
| `MONOROBOT_OPENH264_URL=http://127.0.0.1:<port>/` | Where the codec's `.bz2` is downloaded from, in place of its host: only with `MONOROBOT_TEST_SEAMS=1` and only on loopback with a port, else ignored with one warning. The pins still apply, so a server that serves another file fails `verify`. Never passed to a child |

`1`, `true`, `yes` and `on` mean on; `0`, `false`, `no` and `off` mean off. Any other word is read as the safe
side, with a warning: sim only on, the USB watcher off, the test seams off.

At start, serve says on stderr which of them change what it does:

```
... WARNING monorobot.serve: test seams on: GitHub calls go to http://127.0.0.1:5001/api
... WARNING monorobot.serve: sim only: no serial port is opened
```

Every test harness (the engine's tests, `tests/e2e/`, the desktop app's stacks and scripts) starts serve with
`MONOROBOT_SIM_ONLY=1`, and with `MONOROBOT_TEST_SEAMS=1` when it points the engine at a fake GitHub, and checks
that `GET /v0/health` says `"sim_only": true` before its first step. The engine's own tests turn the interlock on
for every test but the hardware ones (`tests/conftest.py`); a test changes a switch with the `switch_env` fixture.

## Code

| File | What |
|---|---|
| `server.py` | The HTTP server, the security checks, the connection cap, route matching, JSON and binary replies |
| `request.py` | `Request`, `Reply`, `BinaryReply`, `Route`, and reading a JSON body |
| `body.py` | Reading body fields and query values, with one kind of refusal |
| `routes/` | The endpoints, one module per area. Each lists its `ROUTES` and its `CAPABILITIES`; `routes/__init__.py` mounts them in order |
| `deps.py` | `ServeDeps`: the clock, the GitHub client and everything else outside serve, swappable in tests |
| `api.py` | Health, the catalog service and the installed-apps watcher |
| `apps.py` | Installed apps: what `GET /v0/apps` says about each, the updates, the rollback, uninstall and env jobs, and the `apps` env events |
| `install.py` | Installing store apps: the install sheet (what a version declares, its digest, why to ask), and the install and update jobs |
| `publish.py` | Publishing from a folder: the publish check job, the description, the publish job, make public and remove |
| `../packaging/pyproject_edit.py` | One value written into `pyproject.toml` as a text edit, checked with `tomllib` |
| `../packaging/store_media.py` | The `[tool.monorobot.store]` images: which pass (PNG, 2 MB, 5 screenshots), their release asset names, and a version's `media` |
| `media.py` | The catalog's store images: the media route's download (public URL, or a private repo's API path), its checks and its cache |
| `../packaging/remix.py` | Remix: the copy of an installed app, its `pyproject.toml` edited as text, and the license note |
| `../store/peek.py` | A package's manifest from one ranged read of its first 64 KB |
| `jobs.py` | The job manager: states, exclusive keys, progress, logs, confirmations, cancel, the env build slot |
| `errors.py` | `api_error_for`: engine exceptions as API errors, with `info`; puts the redacting filter on serve's log |
| `../redact.py` | The secret shapes and exact values blanked out of logs, details and job text |
| `robots.py` | The robots serve knows: the `Robot` object, its live state (connected, runnable, calibration, state and its precedence, setup), the `robots` events, and what the robot routes do (ports, probe, add, rename, role, cameras, forget, released by hand) |
| `../detect/store.py` | `robots.json`: the robots this computer knows, their ids and default names |
| `../detect/ports.py` | The serial ports, one per USB board, with the robot family their USB ids point to, and the busy check |
| `../detect/watcher.py` | The USB watcher: probes SO-101 boards as they are plugged in, and notices when they go |
| `sim.py` | Simulated robots: adding one, its state file (read through a cache), the simulated unplug and plug and the motors' power cut, removing the file when the robot is forgotten |
| `calibrate.py` | The calibration job: its refusals, the simulated arm's steps, and the helper that calibrates a real one |
| `park.py` | "Lower and release": the park job's refusals, the simulated arm lowered in serve, the helper that lowers a real one, and the stop hook every Stop calls |
| `../hal/park.py` | `monorobot robot park`, the helper: takes a holding arm over, folds it to rest, turns its torque off |
| `hold.py` | The hold keeper: finds the drivers that hold an arm after their app ended, keeps the robot `holding`, releases it, notices a driver that ended |
| `../hal/hold.py` | The hold marker, the hold records, the words, and the client of a holding driver |
| `run_plan.py` | The checks before a run, in order, and what the run starts with: its robots and their settings, its cameras, its environment, and the run settings file |
| `role_check.py` | The run checks that open a port: is it free, and the role re-check of a board with no serial number (calibrate's too) |
| `runs.py` | The run manager: starting a run, its process and output, its states, its end and cause, the robots' stored state, the run history, and the Stop sequence: the mark, each app's stdin, SIGTERM and SIGKILL, unplugs, the shell's fallback |
| `stop.py` | Serve's own socket to each robot's driver, which sends `stop_and_latch` and nothing else; the Stop routes' work, the stop hooks (a park), shutdown |
| `run_streams.py` | Each run's log, telemetry and health on the events stream, and the log for `GET /v0/runs/{id}/log` |
| `driver_python.py` | The first Python on this computer that can import a robot family's driver, for the calibrate and park helpers, and the environment that makes a driver ready |
| `drivers.py` | Robot drivers: the `Driver` object, the `driver` job, the `drivers` events, and the `driver` reason a plugged-in arm needs setting up for |
| `../packaging/envs.py` | App and driver environments: what each holds, its stamp and key, its state, and the one builder (uv, verify) |
| `../hal/adapters/hf_so101/calibrate.py` | The SO-101 calibration session the helper runs: lerobot's steps, driven over JSON lines |
| `cameras.py` | The cameras' list (names first, then what a scan found), `attached_to`, `in_use_by`, and the scan job |
| `app_cameras.py` | Camera roles: an app's camera roles, the saved answers per robot and app (`app_cameras.json`), the effective map (saved, then automatic), and the `app-cameras` routes' work |
| `frames.py` | One picture source per camera, shared: serve's own capture, or a run's frame ring; about 10 JPEGs a second, at most 640 px wide |
| `mjpeg.py` | The camera preview answer: the pictures as `multipart/x-mixed-replace` parts |
| `clips.py` | Clips: each running camera's last 30 s, the clip job (the 10 fps timeline, the encode child, the poster), the clips index, and the saved clips' list, posted mark and delete |
| `video.py` | Video: the codec's state and switch, "Record each run's camera", the `codec` job and the `video` events |
| `recordings.py` | Run recordings: the recorder of each run (its queue, child and threads), the retention and the sweeper, crash recovery, the part cache, and the part and summary jobs |
| `../video/recorder.py` | The recorder child (`python -P -m monorobot.video.recorder`): the video, the stills, the summary pictures and the cap |
| `../video/recording.py` | A recording's folder: the picture logs, the summary rule, the folder lock, sizes and crash recovery |
| `../video/openh264.py` | The OpenH264 2.7.0 encoder through `ctypes`, with the recording settings |
| `../video/fake.py` | The gray H.264 stream of `MONOROBOT_FAKE_ENCODER`, made with no codec |
| `../video/mp4.py` | The MP4 writers (fragmented for a recording, plain for a clip) and the part cutter |
| `../video/codec.py` | The codec's pins, its files under `~/.monorobot/codecs`, its download and its verify step |
| `../video/encode.py` | The encode child (`python -P -m monorobot.video.encode`) and serve's side of it |
| `../video/pipe.py` | How serve hands pictures to a video child, and how the child answers |
| `ranges.py` | One `Range` of bytes, and the clip files' and parts' answer (`200`, `206`, `413` or `416`) |
| `../devices/camera_names.py` | The cameras' names in OpenCV's order, from AVFoundation (`system_profiler` when that fails), or sysfs on Linux, with nothing opened |
| `../devices/avfoundation.py` | AVFoundation's camera list through the Objective-C runtime (`ctypes`), and OpenCV's sort |
| `../devices/camera/synthetic.py` | The synthetic camera of the test switches |
| `session.py` | The GitHub sign-in as serve sees it: the token, cached a minute, and whether GitHub refused it |
| `account.py` | The account routes' logic: who is signed in, the sign-in job, sign-out, the token for the shell |
| `../store/session.py` | Signing in with a token and signing out, shared with `monorobot login` and `logout`; deletes only a key it can show monorobot made |
| `events.py` | The event bus: numbering, history for reconnects, one queue per client |
| `topics.py` | Topic names, which topics are volatile, and the `?topics=` filter |
| `websocket.py` | The server half of the WebSocket protocol |
| `runtime.py` | The process: `serve.json`, the ready line, stdin and the shell key, signals and the open-file limit |
| `../cli/serve.py` | The `monorobot serve` command |
| `../switches.py` | The test switches: the sim-only interlock, the GitHub test seam and the video codec's |

Tests: `tests/integration/test_serve.py` runs a real server on 127.0.0.1 and real clients;
`tests/integration/test_serve_preview.py` does the same for the install sheet with a fake GitHub,
`tests/integration/test_serve_install.py` for the install and update jobs with signed packages and a fake `uv`,
`tests/integration/test_serve_apps.py` for the installed apps, updates and the rollback, uninstall and env jobs,
`tests/integration/test_serve_remix.py` for remix (with `tests/unit/test_packaging_remix.py` for the copy, the
`pyproject.toml` edit and the license note), and
`tests/integration/test_serve_account.py` for the account routes and the shell key, with a fake GitHub and an
injected browser sign-in, and `tests/integration/test_serve_m2_flow.py` runs the whole account and install flow of a
private app (browse, sign in, preview, install, update, rollback, uninstall, sign out) over HTTP and the WebSocket;
`tests/unit/test_serve_readme.py` checks that this README lists every endpoint, every error code and the health
words; `tests/unit/test_store_peek.py` covers reading a manifest from a package's first bytes;
`tests/unit/test_store_session.py` covers sign-in and sign-out;
`tests/unit/test_detect_store.py` and `test_serve_robots_state.py` cover `robots.json`, robot ids and the
robots' live state, and `tests/unit/test_detect_watcher.py` the ports list and the USB watcher with fake ports;
`tests/integration/test_serve_robots.py` covers the robot routes over HTTP, with fake ports, fake motors and a
local TCP listener; `tests/integration/test_serve_sim_robots.py` covers simulated robots, with a simulated arm's
adapter running in the test;
`tests/integration/test_serve_calibrate.py` covers the calibration job, on simulated arms and on a real arm's path
through a fake helper, `tests/unit/test_so101_calibrate_session.py` the SO-101 session with lerobot faked, and
`tests/unit/test_driver_python.py` which Python a helper runs with; `tests/integration/test_serve_drivers.py` covers
the drivers over HTTP with a fake `uv`: the list, the `driver` job and its failures, the install sheet's driver and
a plugged-in arm's `driver` setup;
`tests/unit/test_serve_run_plan.py` covers the run checks in order and the run settings file, against golden
files in `tests/unit/fixtures/run_settings/`; `tests/integration/test_serve_runs.py` runs the fixture apps of
`tests/fixtures/apps/` on simulated followers over HTTP (a clean end, each cause, the start timeout, one run per
robot, a stale environment, a Stop before and while the app starts, and no token in a run's environment);
`tests/integration/test_serve_stop.py` covers Stop, stop all (timed, with a busy CPU), keep holding, an app that
won't end, unplugs, the shell's fallback and shutdown, and `test_serve_stop_safety.py` the safety cases: nothing
moves the arm after a Stop (while connecting, while running, with serve gone), no app after a Stop during the
environment step, a frozen app's driver that still stops, and a Stop that reaches a frozen app's arm;
`tests/unit/test_serve_stop_controller.py` covers serve's own socket to a driver against fake drivers;
`tests/integration/test_serve_park.py` covers "Lower and release": a simulated arm lowered, each refusal in order,
a Stop or a cancel during the fold, and a real arm's path through a fake helper;
`tests/integration/test_serve_cameras.py` covers the camera routes, and
`tests/unit/test_camera_names.py`, `test_avfoundation.py` and `test_synthetic_camera.py` the names, the
AVFoundation list and the synthetic camera;
`tests/unit/test_serve_clip_buffer.py` covers the clip buffer, the timeline, the clips index and the clip job with
fake runs, and `tests/integration/test_serve_clip_job.py` saves a clip of a simulated run's synthetic camera over
HTTP and reads the video back; `tests/unit/test_video_*.py` cover the encoder, the fake stream, the MP4 writers and
cutter, the codec's download against a local server and the encode child, and `tests/unit/test_serve_video.py` and
`tests/integration/test_serve_video.py` the codec's states, both switches and the `codec` job; `tests/unit/test_serve_ranges.py` covers the `Range` rules
and the file answer, and `tests/integration/test_serve_clips.py` the clip routes over HTTP (the list, posted,
delete, the video's ranges, the events and a robot's `history.clips`);
`tests/unit/test_serve_events.py`, `test_serve_websocket.py`, `test_serve_catalog.py`, `test_serve_errors.py`,
`test_serve_runtime.py`, `test_serve_body.py` and `test_serve_jobs.py` cover the event bus, the framing, the catalog
service, the error table, the process helpers, the body helpers and the job manager. `tests/e2e/` runs `monorobot
serve` as a process against a fake GitHub and a fixture store (`uv run pytest tests/e2e -q`; see its README).

To call a running serve by hand during development, point `HOME` and `MONOROBOT_HOME` at a scratch folder (each
`export` on its own line, with a literal path: never build `MONOROBOT_HOME` from a `HOME` set on the same line),
turn on sim-only mode, start serve with the checkout's own `.venv` (so nothing needs uv's cache in the moved home),
then use `scripts/serve_call.py`:

```bash
mkdir -p /private/tmp/eng-check/home
export HOME=/private/tmp/eng-check/home
export MONOROBOT_HOME=/private/tmp/eng-check/home/.monorobot
export MONOROBOT_SIM_ONLY=1
.venv/bin/python -m monorobot serve < /dev/null > /private/tmp/eng-check/serve.out 2> /private/tmp/eng-check/serve.err &
.venv/bin/python scripts/serve_call.py GET /v0/health
.venv/bin/python scripts/serve_call.py GET '/v0/jobs?active=1'
```

It reads the URL and token from `$MONOROBOT_HOME/serve.json` and refuses the real `~/.monorobot`. Before each call
it reads `GET /v0/health` and stops with exit code 2 when serve is not in sim-only mode (`sim_only` true, or absent
on an engine with no `robots` capability); `--hardware` skips that check, for hardware runs only. `--wait-job`
follows the job an answer started until it ends.

The whole Run and Stop flow on the simulated pair, with locally built apps, is one command. It makes its own
scratch folder for serve's `HOME` and `MONOROBOT_HOME` (and refuses one inside the real home), so nothing needs
moving first:

```bash
uv run python scripts/e2e_sim.py --apps <folder of built apps>
```

`--apps` holds `teleop/`, `replay/`, `wave-hello/` and `wave-when-seen/`, each built in its `dist/`. The script
starts serve with `MONOROBOT_SIM_ONLY=1` and one synthetic camera, stops it at once unless health says
`"sim_only": true`, adds a simulated follower and leader, installs each app with `monorobot install` and sets up
its environment (with the fake `uv` of `tests/e2e/`; `--real-uv` for the real one), then runs Teleop, stops it,
keeps it holding, lowers it (a Stop during one too), runs Wave hello to its end, Replay with the leader unplugged
and Wave when seen with the camera's preview, tries a second run on the busy arm, unplugs the arm mid-run and
shuts serve down. It prints one `PASS` or `FAIL` line per check; a step whose time runs out names the macOS
prompt to look for.

`--full` checks the rest of the engine the same way, still with nothing leaving this computer:

```bash
uv run python scripts/e2e_sim.py --full --apps <folder of built apps>
```

It first makes a local catalog: fakegh (`tests/e2e/fakegh.py`) on 127.0.0.1 serves, as its fake store, a catalog of the four
packages, copied into the scratch folder and signed there with a key made for the run (the `--apps` folders are
only read), and serve reads it signed out. Wave hello is installed from it with its install sheet, the way the
desktop app installs. After the Run and Stop checks it saves a clip of a run's synthetic camera into the scratch
folder's `clips/` (serve's `--clips-dir`) and reads its video back with a `Range` request, gets the SO-101 driver
ready in its own environment (the engine alone, under `MONOROBOT_ENV_NO_ROBOT_EXTRAS=1`), releases Wave hello's
next version in the local catalog (built from `wave-hello/` with the version raised), updates to it, rolls back,
uninstalls it keeping its data folder, remixes Teleop, and runs the publish check, offline, on the fixture folder
`tests/e2e/apps/publish-me`. `tests/integration/test_e2e_sim.py` runs both on the fixture apps of `tests/e2e/apps/`.

`--signed-in` checks what needs a real GitHub sign-in, and nothing else: no robot moves and no app runs. It is
run by hand by a maintainer, with a read-only token in `CONVEX_READ_TOKEN` for that one command (the script never runs `gh auth token` and refuses to start without the
variable):

```bash
uv run python scripts/e2e_sim.py --signed-in
```

Serve starts in the same kind of scratch folder, in sim-only mode, and gets the token as `MONOROBOT_GITHUB_TOKEN`
in its own environment alone; no other process the script starts sees it, and no line it prints shows it. The
checks: `GET /v0/account` says signed in by that token (`source: env`), with no publishing key in the scratch home;
the store's catalog is read, without the token (`access: anonymous`); `GET /v0/account/apps` and `GET /v0/account/shared` answer every field this README
lists for them, newest push first; the publish check, online, of `publish-me` copied into the scratch home passes every
line but `signed`, which fails `key_missing` because no key is made there (push's dry run makes nothing on GitHub);
serve shuts down; and no file left in the scratch folder holds the token. Signed in against a local fake, set the
three `MONOROBOT_GITHUB_*_URL` and `MONOROBOT_STORE_URL` together. `tests/integration/test_e2e_sim.py` runs it against
fakegh and its fake store, with a read-only token of its own.
