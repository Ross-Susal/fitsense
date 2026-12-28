#!/usr/bin/env bash
# Pre-push guard for the public GitHub repo. Run from anywhere:
#   bash tools/prepush_check.sh        (Windows: use Git Bash)
# Exits 1 if any check fails. Checks:
#   1. no tracked files under the raw dataset, the per-person cleaned CSVs,
#      test photos, or measurement outputs
#   2. no tracked file over 50 MB
#   3. no absolute local user path or the author's name in tracked files
#      (outside LICENSE / NOTICE / README.md, where the name belongs)
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

fail=0
err() { printf 'FAIL: %s\n' "$*" >&2; fail=1; }

command -v git >/dev/null 2>&1 || { echo "git not found" >&2; exit 1; }

# --- 1+2. forbidden tracked paths and oversize files -------------------------
LIMIT_BYTES=$((50 * 1024 * 1024))
while IFS= read -r f; do
    [ -n "$f" ] || continue
    case "$f" in
        data/body_measurements_dataset|data/body_measurements_dataset/*)
            err "tracked forbidden path (raw dataset): $f" ;;
    esac
    case "$f" in
        data/cleaned/*.csv)
            err "tracked per-person CSV (local-only, see .gitignore): $f" ;;
        tests/photos|tests/photos/*)
            err "tracked test photo (people's photos): $f" ;;
        measurement_outputs|measurement_outputs/*)
            err "tracked runtime output: $f" ;;
    esac
    if [ -f "$f" ]; then
        size=$(wc -c < "$f" | tr -d ' ')
        case "$size" in
            ''|*[!0-9]*) : ;;
            *) [ "$size" -gt "$LIMIT_BYTES" ] && err "tracked file over 50 MB: $f ($size bytes)" ;;
        esac
    fi
done < <(git ls-files)

# --- 3. leaks of local path / author name -------------------------------------
# Patterns are split so this script does not match itself; the script is also
# excluded by pathspec below.
PATH_PAT='C:\\Users'
NAME_PAT='susal''[ _]rahul[ _]ross|susal''ross'

for pat in "$PATH_PAT" "$NAME_PAT"; do
    out=$(git grep -n -I -i -E "$pat" -- \
        ':!LICENSE' ':!NOTICE' ':!README.md' ':!tools/prepush_check.sh' 2>/dev/null || true)
    if [ -n "$out" ]; then
        err "personal leak pattern found (pattern: $pat):"
        printf '%s\n' "$out" >&2
    fi
done

if [ "$fail" -ne 0 ]; then
    echo "prepush_check: FAILED" >&2
    exit 1
fi
echo "prepush_check: OK"
