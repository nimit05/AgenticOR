#!/bin/sh
# Use a dedicated Colima profile without switching the user's Docker context.
set -eu
cd "$(dirname "$0")"
umask 077
export DOCKER_CONFIG="$PWD/runs/docker-client"
export DOCKER_HOST="unix://$HOME/.colima/frontieror/docker.sock"
unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH
mkdir -p "$DOCKER_CONFIG"
if ! docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
    colima start --profile frontieror --runtime docker --vm-type vz --vz-rosetta \
        --cpu 2 --memory 5 --disk 10 --mount "$PWD/runs:w" \
        --activate=false --ssh-config=false
fi
docker version --format 'Docker Engine {{.Server.Version}}'
if [ "${1:-}" = "--scan-checks" ]; then
    shift
    exec starter/.venv/bin/python -Bu scan_checks.py "$@"
fi
if [ "${1:-}" = "--benchmark" ]; then
    shift
    exec starter/.venv/bin/python -Bu benchmark.py "$@"
fi
if [ "${1:-}" = "--smoke" ]; then
    exec starter/.venv/bin/python -Bu adaptive_checks.py
fi
if [ "${1:-}" = "--release" ]; then
    shift
    exec starter/.venv/bin/python -u release.py "$@"
fi
exec starter/.venv/bin/python -u docker_replay.py "$@"
