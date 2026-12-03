#!/usr/bin/env sh
# Fail the commit when the packaged web UI (src/experimaestro/webui/data/) was
# not built from the staged frontend sources (app/).
#
# The built web UI is committed so the Python package builds without Node.
# `npm run build` writes in src/experimaestro/webui/data/build-stamp the hash
# of the sources it was built from (scripts/webui-source-hash.sh); this hook
# checks that it is the hash of the staged sources. A change under app/ that
# does not change the bundle (e.g. package-lock.json, tests) then only changes
# the stamp: rebuild and stage it all the same.
set -eu

stamp=src/experimaestro/webui/data/build-stamp

# Nothing to check when neither the sources nor the build are staged
if ! git diff --cached --name-only --diff-filter=ACMRD \
    | grep -E '^(app/|src/experimaestro/webui/data/)' \
    | grep -qvE '^app/(node_modules|dist)/'; then
    exit 0
fi

expected=$(sh "$(dirname "$0")/webui-source-hash.sh" --index)
actual=$(git show ":$stamp" 2>/dev/null || true)

if [ "$expected" != "$actual" ]; then
    echo "error: the built web UI does not match the staged sources under app/." >&2
    echo >&2
    echo "Rebuild (this updates $stamp) and stage the packaged assets:" >&2
    echo "  (cd app && npm run build) && git add src/experimaestro/webui/data" >&2
    exit 1
fi
