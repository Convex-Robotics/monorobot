#!/usr/bin/env bash
# Run the engine's tests against the compiled wheel (scripts/build_compiled_wheel.py), never against this checkout.
#
#   scripts/test_compiled_wheel.sh <monorobot-X-cp312-cp312-<platform>.whl> [-- <pytest arguments>]
#   scripts/test_compiled_wheel.sh --build [-- <pytest arguments>]        # build the wheel from this checkout first
#
# Options (before the wheel):
#   --build          build the compiled wheel first, into the scratch folder
#   --python PATH    the Python 3.12 the venv is made from (default: the one uv finds)
#   --uv PATH        the uv to use (default: the one on the PATH)
#   --root DIR       the scratch folder (kept); default: a new temporary one, removed when the tests passed
#   --keep           keep the scratch folder
#
# In order:
#   1. A venv of its own gets the dependencies of the usual test run (uv.lock with the dev, camera and audio extras,
#      each checked against its hash), then the compiled wheel, without its dependencies.
#   2. A copy of this repository's files without the monorobot/ folder (git's tracked and untracked, not ignored,
#      files), so no engine source can be imported from the copy's root.
#   3. `python -m monorobot --version`, then build_compiled_wheel.py --check-installed: every module imports from the
#      venv's site-packages as an extension.
#   4. pytest tests/unit tests/integration in the copy, with MONOROBOT_TEST_COMPILED=1: tests/conftest.py checks
#      before any test that monorobot comes from the venv's site-packages as extension modules, and skips the tests
#      marked source_tree (they read the engine's source files, so they run against a checkout only).
#
# Exit status: pytest's when it ran, 2 when the script could not get that far.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
say() { printf 'test_compiled_wheel: %s\n' "$*" >&2; }
die() { say "$*"; exit 2; }

BUILD=0
PY=""
UV=""
ROOT=""
KEEP=0
WHEEL=""
while (($# > 0)); do
	case $1 in
	--build) BUILD=1 ;;
	--python) PY=${2:?--python needs a path}; shift ;;
	--uv) UV=${2:?--uv needs a path}; shift ;;
	--root) ROOT=${2:?--root needs a folder}; KEEP=1; shift ;;
	--keep) KEEP=1 ;;
	--) shift; break ;;
	-*) die "unknown option $1" ;;
	*) [[ -z $WHEEL ]] || die "one wheel at a time"; WHEEL=$1 ;;
	esac
	shift
done
((BUILD)) || [[ -n $WHEEL ]] || die "name the compiled wheel, or pass --build"
UV=${UV:-$(command -v uv)} || die "no uv on the PATH (pass --uv)"
[[ -x $UV ]] || die "no uv at $UV"

if [[ -z $ROOT ]]; then
	ROOT="$(mktemp -d "${TMPDIR:-/tmp}/monorobot-compiled-tests.XXXXXX")" || die "no temporary folder"
fi
mkdir -p "$ROOT" || die "can't make $ROOT"
ROOT="$(cd "$ROOT" && pwd -P)"
say "scratch folder: $ROOT"

# Every uv step: no user or project uv.toml, no outside virtualenv.
uvx() { env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT UV_NO_CONFIG=1 "$UV" "$@"; }

if [[ -z $PY ]]; then
	PY="$(uvx python find 3.12 2>/dev/null)" || die "no Python 3.12 (pass --python)"
fi
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || die "$PY is not Python 3.12"

if ((BUILD)); then
	say "building the compiled wheel"
	out="$("$PY" "$REPO/scripts/build_compiled_wheel.py" --python "$PY" --uv "$UV" --out "$ROOT/wheel" --work "$ROOT/build")" ||
		die "the build failed"
	WHEEL="$(sed -n 's/^WHEEL=//p' <<<"$out")"
fi
[[ -f $WHEEL ]] || die "no wheel at $WHEEL"
WHEEL="$(cd "$(dirname "$WHEEL")" && pwd -P)/$(basename "$WHEEL")"
case $(basename "$WHEEL") in
monorobot-*-cp312-cp312-*.whl) ;;
*) die "$(basename "$WHEEL") is not a compiled monorobot wheel" ;;
esac

# 1. The venv.
VENV="$ROOT/venv"
rm -rf "$VENV"
uvx venv "$VENV" --python "$PY" --no-project --quiet || die "uv venv failed"
uvx export --project "$REPO" --python "$PY" --locked --no-emit-project --no-header --no-annotate \
	--extra dev --extra camera --extra audio --format requirements-txt >"$ROOT/test-requirements.txt" ||
	die "uv export failed (is uv.lock up to date?)"
uvx pip install --python "$VENV/bin/python" --require-hashes --no-deps --quiet -r "$ROOT/test-requirements.txt" ||
	die "installing the test dependencies failed"
uvx pip install --python "$VENV/bin/python" --no-deps --quiet "$WHEEL" || die "installing $WHEEL failed"
say "venv: $VENV, with $(basename "$WHEEL")"

# 2. The copy, without monorobot/.
COPY="$ROOT/repo"
rm -rf "$COPY"
mkdir -p "$COPY"
(cd "$REPO" && git ls-files -z --cached --others --exclude-standard | grep -zv '^monorobot/' | tar --null -T - -cf -) |
	tar -C "$COPY" -xf - || die "copying the repository failed"
[[ ! -e $COPY/monorobot ]] || die "the copy holds a monorobot folder"
say "copy: $COPY ($(cd "$COPY" && find . -type f | wc -l | tr -d ' ') files, no monorobot/)"

# 3. The engine itself, from the venv.
export PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV"
(cd "$ROOT" && "$VENV/bin/python" -P -m monorobot --version) || die "python -m monorobot --version failed"
"$VENV/bin/python" "$REPO/scripts/build_compiled_wheel.py" --check-installed "$WHEEL" --python "$VENV/bin/python" ||
	die "the installed compiled engine failed its check"

# 4. The tests.
cd "$COPY" || die "no $COPY"
say "pytest tests/unit tests/integration $*"
MONOROBOT_TEST_COMPILED=1 "$VENV/bin/python" -m pytest tests/unit tests/integration "$@"
status=$?
if ((status == 0 && !KEEP)); then
	cd / && rm -rf "$ROOT"
else
	say "kept: $ROOT"
fi
exit "$status"
