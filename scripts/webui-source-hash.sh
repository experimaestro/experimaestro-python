#!/usr/bin/env sh
# Print the hash of the web UI sources (the files under app/, outside
# node_modules and dist), written in the build stamp
# (src/experimaestro/webui/data/build-stamp).
#
#   webui-source-hash.sh           hash the files on disk (npm run build)
#   webui-source-hash.sh --index   hash the staged files (pre-commit hook)
#
# Both give the same hash when the staged files are those that were built: each
# file is hashed by git (git hash-object, as when it is staged), and the result
# is the hash of the sorted "<file hash> <path>" lines.
set -eu

cd "$(git rev-parse --show-toplevel)"

ls_files() {
    git -c core.quotePath=false ls-files "$@" -- app \
        ':!app/node_modules' ':!app/dist'
}

if [ "${1:-}" = "--index" ]; then
    # Staged files: "<mode> <hash> <stage>\t<path>"
    ls_files -s | awk -F '\t' '{ split($1, a, " "); print a[2] " " $2 }'
else
    # Files on disk: tracked (unless deleted) and untracked (unless ignored)
    list=$(mktemp)
    trap 'rm -f "$list"' EXIT
    ls_files --cached --others --exclude-standard | LC_ALL=C sort -u \
        | while IFS= read -r path; do
            if [ -f "$path" ]; then printf '%s\n' "$path"; fi
        done > "$list"
    git hash-object --stdin-paths < "$list" | paste -d ' ' - "$list"
fi | LC_ALL=C sort -k2 | git hash-object --stdin
