#!/usr/bin/env bash
# Pushes approved commits of this repository to GitHub.
#
# The token is read from the GITHUB_TOKEN environment variable and handed to
# git through a credential helper that exists only while the command runs.
# It is never written to a file, never put in a remote URL and never passed
# as a process argument.
#
#   GITHUB_TOKEN=... bash scripts/publish.sh check           # read-only: remote, refs, access
#   GITHUB_TOKEN=... bash scripts/publish.sh push [COMMIT]  # push COMMIT (default: main) to origin main
#
# Never force-push and never amend a commit that was already pushed.
set -euo pipefail

: "${GITHUB_TOKEN:?set GITHUB_TOKEN in the environment of this command}"
export GITHUB_TOKEN

OWNER=ABetancourtRendon
REPO=Hindsight
export OWNER  # the credential helper runs in a child shell and reads the owner from the environment
CANONICAL_URL="https://github.com/${OWNER}/${REPO}.git"
REMOTE=origin
export GIT_TERMINAL_PROMPT=0

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# git runs this snippet as a shell command with the argument "get". The
# password goes to git on stdout and is not printed anywhere else; the
# "store" and "erase" actions do nothing, so nothing is persisted.
helper='!f() { if [ "$1" = get ]; then echo "username=${OWNER}"; echo "password=${GITHUB_TOKEN}"; fi; }; f'

git_with_token() {
  # The empty first value clears any helper configured elsewhere on the machine.
  git -c credential.helper= -c credential.helper="${helper}" "$@"
}

# api GET <path>: GitHub API body on stdout. The Authorization header travels
# through a pipe, so the token is not an argument of curl.
api() {
  printf 'header = "Authorization: Bearer %s"\nheader = "Accept: application/vnd.github+json"\n' "${GITHUB_TOKEN}" \
    | curl -sS -m 30 --config - "https://api.github.com$1"
}

check() {
  local url refs
  url="$(git remote get-url "${REMOTE}")"
  if [ "${url}" = "${CANONICAL_URL}" ]; then
    echo "remote ${REMOTE}: canonical URL, no credentials in it"
  else
    echo "remote ${REMOTE}: unexpected URL, expected ${CANONICAL_URL}" >&2
    exit 1
  fi
  # The helper runs in a child shell: it must hand git both fields. Nothing is printed.
  local fields
  fields="$(printf 'protocol=https\nhost=github.com\n\n' | git_with_token credential fill 2>/dev/null | grep -c -E '^(username|password)=.+' || true)"
  if [ "${fields}" -ne 2 ]; then
    echo "credential helper: supplies ${fields} of 2 fields to git" >&2
    exit 1
  fi
  echo "credential helper: supplies a user name and a token to git"
  api /user | python3 -I -c 'import json, sys; d = json.load(sys.stdin); print("authenticated as:", d.get("login", d.get("message")))'
  api "/repos/${OWNER}/${REPO}" | python3 -I -c '
import json, sys
d = json.load(sys.stdin)
if "full_name" not in d:
    print("repository:", d.get("message")); sys.exit(0)
p = d.get("permissions", {})
print("repository:", d["full_name"], "| private:", d["private"], "| default branch:", d.get("default_branch"))
print("permissions reported for this credential: push =", p.get("push"), "| pull =", p.get("pull"), "| admin =", p.get("admin"))
'
  refs="$(git_with_token ls-remote "${REMOTE}")"
  if [ -z "${refs}" ]; then
    echo "remote refs: none (the repository is empty)"
  else
    echo "remote refs:"
    echo "${refs}"
  fi
}

push() {
  local commit="${1:-main}" sha remote_sha
  sha="$(git rev-parse --verify "${commit}^{commit}")"
  if [ -n "$(git status --porcelain)" ]; then
    echo "note: the working tree has uncommitted changes; they are not part of the push" >&2
  fi
  # A plain push: git refuses it unless it is a fast-forward of the remote branch.
  git_with_token push "${REMOTE}" "${sha}:refs/heads/main"
  remote_sha="$(git_with_token ls-remote "${REMOTE}" refs/heads/main | cut -f1)"
  echo "pushed ${sha}"
  if [ "${remote_sha}" = "${sha}" ]; then
    echo "verified: origin main points at ${sha}"
  else
    echo "verification failed: origin main points at ${remote_sha}" >&2
    exit 1
  fi
}

case "${1:-}" in
  check) check ;;
  push) push "${2:-}" ;;
  *)
    echo "usage: GITHUB_TOKEN=... bash scripts/publish.sh check | push [COMMIT]" >&2
    exit 2
    ;;
esac
