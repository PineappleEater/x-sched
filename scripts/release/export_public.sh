#!/usr/bin/env bash
# Export a clean single-commit public tree from `git archive HEAD` into a target directory,
# run check_release.py on the exported repository, and print manual review/push next steps.
# Never adds a git remote and never pushes.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  export_public.sh <target-dir> [options]

Options:
  --author-name NAME     Git author/committer name for the exported single commit
  --author-email EMAIL   Git author/committer email for the exported single commit
  --author "Name <mail>" Shorthand for --author-name and --author-email
  --message MSG          Commit message (default: "Initial public release of x-sched")
  --ref REF              Git ref to archive (default: HEAD)
  --denylist PATH        Optional private regex denylist JSON passed to check_release.py
  --python BIN           Python interpreter for check_release.py (default: python3)
  --force                Replace <target-dir> if it already exists
  -h, --help             Show this help message
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

TARGET_DIR=""
AUTHOR_NAME=""
AUTHOR_EMAIL=""
COMMIT_MSG="Initial public release of x-sched"
GIT_REF="HEAD"
DENYLIST=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --author-name)
      AUTHOR_NAME="${2:?--author-name requires a value}"
      shift 2
      ;;
    --author-email)
      AUTHOR_EMAIL="${2:?--author-email requires a value}"
      shift 2
      ;;
    --author)
      raw="${2:?--author requires 'Name <email>'}"
      if [[ "$raw" =~ ^(.+)[[:space:]]*\<([^>]+)\>$ ]]; then
        AUTHOR_NAME="${BASH_REMATCH[1]}"
        AUTHOR_EMAIL="${BASH_REMATCH[2]}"
        AUTHOR_NAME="${AUTHOR_NAME%"${AUTHOR_NAME##*[![:space:]]}"}"
      else
        echo "error: --author must match 'Name <email>'" >&2
        exit 2
      fi
      shift 2
      ;;
    --message)
      COMMIT_MSG="${2:?--message requires a value}"
      shift 2
      ;;
    --ref)
      GIT_REF="${2:?--ref requires a value}"
      shift 2
      ;;
    --denylist)
      DENYLIST="${2:?--denylist requires a path}"
      shift 2
      ;;
    --python)
      PYTHON_BIN="${2:?--python requires a binary path}"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "$TARGET_DIR" ]]; then
        TARGET_DIR="$1"
        shift
      else
        echo "error: unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
done

if [[ -z "$TARGET_DIR" ]]; then
  echo "error: <target-dir> is required" >&2
  usage >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR/../.." rev-parse --show-toplevel)"

# Resolve target path safely without requiring it to exist yet.
TARGET_PARENT="$(mkdir -p "$(dirname "$TARGET_DIR")" && cd "$(dirname "$TARGET_DIR")" && pwd)"
TARGET_ABS="${TARGET_PARENT}/$(basename "$TARGET_DIR")"

if [[ "$TARGET_ABS" == "/" || "$TARGET_ABS" == "$HOME" || "$TARGET_ABS" == "$REPO_ROOT" || "$TARGET_ABS" == "$REPO_ROOT/"* ]]; then
  echo "error: refusing unsafe target directory: $TARGET_ABS" >&2
  exit 2
fi

if [[ -e "$TARGET_ABS" ]]; then
  if [[ "$FORCE" -ne 1 ]]; then
    echo "error: target directory already exists: $TARGET_ABS (pass --force to replace)" >&2
    exit 1
  fi
  rm -rf "$TARGET_ABS"
fi

mkdir -p "$TARGET_ABS"

echo "==> Archiving ${GIT_REF} from ${REPO_ROOT} into ${TARGET_ABS}"
git -C "$REPO_ROOT" archive "$GIT_REF" | tar -x -C "$TARGET_ABS"

echo "==> Initializing single-commit git repository"
if git -C "$TARGET_ABS" init -b main >/dev/null 2>&1; then
  :
else
  git -C "$TARGET_ABS" init >/dev/null
  git -C "$TARGET_ABS" checkout -b main >/dev/null
fi

git -C "$TARGET_ABS" add -A

if [[ -n "$AUTHOR_NAME" || -n "$AUTHOR_EMAIL" ]]; then
  if [[ -z "$AUTHOR_NAME" ]]; then
    AUTHOR_NAME="$(git config user.name || true)"
  fi
  if [[ -z "$AUTHOR_EMAIL" ]]; then
    AUTHOR_EMAIL="$(git config user.email || true)"
  fi
  if [[ -z "$AUTHOR_NAME" || -z "$AUTHOR_EMAIL" ]]; then
    echo "error: both author name and email are required (pass --author-name and --author-email)" >&2
    exit 2
  fi
  (
    export GIT_AUTHOR_NAME="$AUTHOR_NAME"
    export GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL"
    export GIT_COMMITTER_NAME="$AUTHOR_NAME"
    export GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL"
    git -C "$TARGET_ABS" commit -q -m "$COMMIT_MSG"
  )
else
  git -C "$TARGET_ABS" commit -q -m "$COMMIT_MSG"
fi

COMMIT_COUNT="$(git -C "$TARGET_ABS" rev-list --count HEAD)"
REMOTES="$(git -C "$TARGET_ABS" remote)"
if [[ "$COMMIT_COUNT" != "1" ]]; then
  echo "error: expected 1 commit in exported repo, got ${COMMIT_COUNT}" >&2
  exit 1
fi
if [[ -n "$REMOTES" ]]; then
  echo "error: exported repo unexpectedly has git remote(s): ${REMOTES}" >&2
  exit 1
fi

echo "==> Created single-commit repository (${COMMIT_COUNT} commit, 0 remotes)"
git -C "$TARGET_ABS" log -1 --format="    %h %an <%ae> %s"

CHECK_SCRIPT="$TARGET_ABS/scripts/release/check_release.py"
if [[ ! -f "$CHECK_SCRIPT" ]]; then
  CHECK_SCRIPT="$SCRIPT_DIR/check_release.py"
fi

CHECK_CMD=("$PYTHON_BIN" "$CHECK_SCRIPT" "$TARGET_ABS")
if [[ -n "$DENYLIST" ]]; then
  CHECK_CMD+=(--denylist "$DENYLIST")
fi

echo "==> Running release verification: ${CHECK_CMD[*]}"
CHECK_RC=0
"${CHECK_CMD[@]}" || CHECK_RC=$?

echo ""
echo "==> Next steps (export_public.sh never adds a remote or pushes):"
echo "    1. Inspect the exported repository:"
echo "       cd ${TARGET_ABS}"
echo "       git log --stat"
echo "       git status"
echo "       git remote -v   # should be empty"
if [[ "$CHECK_RC" -ne 0 ]]; then
  echo "    2. Resolve the check_release.py failure(s) above before publishing."
  exit "$CHECK_RC"
fi
echo "    2. When satisfied, attach your target remote and push manually:"
echo "       git remote add origin <NEW_PUBLIC_REPO_URL>"
echo "       git push -u origin main"
