# Security policy

## Supported versions

Fixes go into the latest release of monorobot only. If you use an older version, update
first and check that the problem is still there.

## Report a vulnerability

Please report a vulnerability in private, by email to
[contact@convexrobotics.ai](mailto:contact@convexrobotics.ai), or use GitHub's private vulnerability reporting on
this repository (Security tab, Report a vulnerability). Do not open a public issue, pull request or discussion
about it.

By email, put "Security" in the subject. Either way, include:

- what the problem is, and what someone could do with it
- the steps to reproduce it, or a small proof of concept
- the version (`monorobot --version`), your operating system, and the robot if one is involved
- whether you have told anyone else

What counts here: the monorobot engine and command line, app packages (`.mrbot` files), their signing and the
checks made before an app installs, the store commands, and the local service that Robot App Store talks to
(`monorobot serve`). A problem that can make a robot move when it should not is always in scope.

## What to expect

- We reply within a few working days to say we have your report.
- We look into it, tell you what we found, and keep you posted while we work on a fix.
- When a fix is released, we say what was fixed. We name you if you want to be named.

Please give us a reasonable time to fix the problem before you talk about it in public. We do not offer a bug
bounty.
