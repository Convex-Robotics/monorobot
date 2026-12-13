# monorobot 0.5.3

What changed since 0.5.2 is below; everything else is as in
[release-notes-0.5.2.md](release-notes-0.5.2.md).

Python 3.12 or newer.

## Repeatable builds

- `monorobot build` now gives the same bytes for the same sources. The
  package's `created` time is the time its newest file last changed, or
  `SOURCE_DATE_EPOCH` when that is set (the build says so in one line; a value
  that isn't a whole number of seconds is refused). The archive no longer holds
  the build's time or its temporary file name, and file modes are written as
  0755 for executables and 0644 for everything else.
- So publishing a version again lists a release the store couldn't list the
  first time, as it was meant to. Before, every build differed and the retry
  was refused with "already published".
- A file that was saved or checked out again without changes no longer stops
  that retry: when the bytes differ, the publish builds again with the
  released package's time and compares once more. A real change is still
  refused: raise the version to publish it.

## Robots

- Franka FR3: franky-control 2.1.0 (bundles libfranka 0.21.3). It was checked
  on Linux x86_64 importing together with panda-python 1.1.1 in one process.
  The driver passes its own speed factor, so 2.1.0's new default for it
  changes nothing. Still Preview: not yet run on a real arm.
- Kinova Gen3: protobuf 6.33.6 and deprecated 3.0.1. The Kortex gate passes
  with both.
- UFACTORY xArm: xarm-python-sdk 1.18.12. Its joint limits and licence are
  unchanged.

## Dependencies

- Updated: pyzmq 27.3.0, PyYAML 6.0.4, Cython 3.3.2 (the compiled engine
  build), and for development pytest 9.2.0, mypy 2.4.1 and types-PyYAML.
