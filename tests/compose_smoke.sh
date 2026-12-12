#!/bin/sh
# Requires only Docker Compose and a POSIX shell; never reads the pilot .env.
set -eu
cd "$(dirname "$0")/.."
project="gym-smoke-$(date +%s)-$$"
COMPOSE_PROFILES=
export COMPOSE_PROFILES
export STT_BACKEND=api
compose() {
    docker compose --env-file /dev/null -p "$project" -f compose.yaml -f tests/compose_smoke.yaml "$@"
}
cleanup() {
    result=$?
    if [ "$result" -ne 0 ]; then
        compose logs --no-color --tail=80
    fi
    compose down --volumes --remove-orphans
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
compose build bot
compose up --no-build -d
compose exec -T smoke-wire python tests/compose_smoke.py check initial
compose restart bot
compose exec -T smoke-wire python tests/compose_smoke.py check restarted
compose down
compose up --no-build -d
compose exec -T smoke-wire python tests/compose_smoke.py check recreated
compose run --rm migrate
compose exec -T smoke-wire python tests/compose_smoke.py check migrated
compose ps -a
echo 'PASS: clean startup, bot restart, ordinary down/up, and migration rerun preserved the card and the open question.'
