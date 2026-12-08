# monorobot 0.4.0

monorobot 0.4.0 adds what apps that listen, look and talk need: what the person
types reaches a running app, a model client with a stand-in for tests, arm
planning and paced motion for the SO-101 and the AL5D, a microphone that
streams, Pepper's voice, gestures and senses, and Pepper run from Robot App
Store by its address. What changed since 0.3.0 is below; everything else is as
in [release-notes-0.3.0.md](release-notes-0.3.0.md).

Apps built with 0.4.0 need an engine of 0.4.0 or newer, so an older Robot App
Store refuses them before a download. Python 3.12 or newer.

## Typing to a running app: the inbox

An app that reads what the person types says so:

```toml
[tool.monorobot]
inputs = ["text"]
```

Robot App Store then shows a text box in the Run view. Words typed there pass
through a file only the person's account reads, and serve deletes it when the
run ends. In the app:

```python
for message in self.inbox.poll():        # never blocks; or self.inbox.wait(timeout_s) from a thread
    print(message.seq, message.text)
```

From a terminal, the inbox watches `request.txt` in the app's data folder: each
save is one message, and a file already there at start is not read. The inbox
never deletes `request.txt`: the last request stays where you saved it.

## `App.stopping`

`self.stopping` turns True once a run is ending, for any reason (Stop, Ctrl+C,
the end of stdin, `finish()`, a robot's process dying, a failure), and never
goes back. `self.wait_stopping(timeout_s)` waits for it. Threads an app starts
(model calls, listening, motion) check it and end; the inbox's `wait()` wakes on
it.

## Arm planning and paced motion

- `monorobot.sdk.kinematics.so101`: the SO-101 follower's kinematics and
  `SO101Planner`, which solves a pose for a target in millimetres and refuses
  (`PlanError`) any pose or path outside the envelope, under the floor, off
  target or leaning past the limit of its kind.
- `monorobot.sdk.kinematics.al5d`: the AL5D's forward and inverse kinematics in
  degrees and millimetres, with a gripper pitch and a tool length (a pen). A
  target out of reach, below the table or needing a joint past its limit is
  refused (`Unreachable`), never clipped. `move_to_pose` on the adapter
  behaves as before.
- `monorobot.sdk.motion`: `Segment`, `MotionRunner` and `send_tick`, one small
  joint target per loop tick at speeds the SDK names, under one rule: at most
  `min(45, 3 x rate_hz)` degrees a second, so at most 30 on the AL5D's 10 Hz.

## One model client

`monorobot.sdk.models.ModelClient` makes the model calls an app needs through
OpenRouter, with the key of its `model` slot: `chat` (with a JSON schema),
`point` and `detect` (where something is in a picture), `decide` (yes-or-no and
pick-one questions about a picture) and `transcribe` (up to 30 s of speech).
Each role has a first model and a fallback for a busy, slow or unreadable
answer. Every call has a deadline, and a `Budget` caps what a run spends:
each call reserves its worst cost before it is sent. `check_key()` says the
key's usage and credit limit, and warns when it has none. Errors are one line a
person can read and never hold the key.

`monorobot.sdk.testing.openrouter.StandIn` answers the same calls on this
computer, so an app tests its model calls with no network:
`ModelClient(key, base_url=standin.url)`.

## A microphone that streams

`start_stream()`, `read_stream()` and `stop_stream()` on a microphone keep
recording while the app does other things; each read returns the samples since
the last one and how many were dropped because the buffer was full.

## Pepper

- `say()` returns at once (`is_speaking()` says when it is done, and
  `stop_speech()` cuts it); `animated=True` or a `gesture` moves the arms as
  Pepper speaks.
- New: `run_animation`, `track_face` (the head only), `move_head`,
  `set_breathing`, `watch_people` and `get_people` (nearest first, and who is
  within 1.2 m), `get_touch` and `set_eyes`.
- Every stop also silences Pepper and ends its gesture and its face tracking.
- Pepper added in Robot App Store by its address can now run apps over the
  network. A run first checks that something answers at its address.

## Packages

A `.mrbot` now carries the app's `LICENSE` and `NOTICE` files when it has them.

## For the engine service

| Change | What it is |
|---|---|
| `POST /v0/runs/{id}/input` | Sends a running app what the person typed; `409 run_not_active`, `input_not_read`, `input_full` |
| `MONOROBOT_RUN_INPUT` | The run's input file, given to the app at its spawn |
| `inputs` | In `GET /v0/apps` |
| `409 robot_offline` with `reason: "no_answer"` | A robot added by its address that did not answer a run's check |
| `GET /v0/health` | Lists the words `run_input` and `robots_by_address` |

The full rules are in [monorobot/serve/README.md](../monorobot/serve/README.md),
sections "Typing to a running app" and "Runs".
