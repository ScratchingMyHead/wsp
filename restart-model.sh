#!/bin/bash
# restart-model.sh — terminate the PolyStrata model server and relaunch it.
#
# Part of the WSP project (~/su/wsp). Designed to be run by the model itself:
# it re-executes itself fully detached (setsid + nohup) so it survives even if
# the session that launched it is interrupted when the model process dies.
#
# Usage:
#   ./restart-model.sh                 # kill + relaunch (in tmux if available)
#   ./restart-model.sh --dry-run       # show what would be killed, kill nothing
#   ./restart-model.sh --kill-only     # kill the model, do not relaunch
#
# Relaunch target: if tmux session $WSP_TMUX_SESSION (default "wsp-model") with
# window "model" exists, the model is launched IN that tmux window so the user
# can watch the startup. Otherwise it falls back to a detached background launch.
# The relaunch defaults to run-taps.sh (WSP hidden-state taps ON) — this is the WSP
# restart path.  Override with WSP_RESTART_LAUNCH=.../run-image.sh for a taps-off restart.
#
# Logs:   ~/su/wsp/state/restart.log        (this script)
#         ~/su/wsp/state/restart-status.txt (phase timeline, machine-readable)
# Rollback: the user keeps an HDD copy of the weights. There is no automatic
#           weight restore here — this script only restarts the server.

set -u

WSP_STATE=/home/rj/su/wsp/state
LOG=$WSP_STATE/restart.log
STATUS=$WSP_STATE/restart-status.txt
# Relaunch target.  Default: run-taps.sh — this is the WSP restart path, so hidden-state taps are
# ON (see run-taps.sh).  For a taps-off restart override it:
#   WSP_RESTART_LAUNCH=/home/rj/polystrata/run-image.sh ./restart-model.sh
LAUNCH="${WSP_RESTART_LAUNCH:-/home/rj/polystrata/run-taps.sh}"
LAUNCH_NAME="$(basename "$LAUNCH")"
TMUX_SESSION="${WSP_TMUX_SESSION:-wsp-model}"
TMUX_WINDOW="model"
# Pattern that uniquely identifies the model server (matches its cmdline):
SERVER_PATTERN="serve/server.py --engine strata"
# Engine binaries (children of the server; killed explicitly as a backstop):
ENGINE_PATTERN="polystrata/terminal/engine-poly"
PORT=8080
MAX_STARTUP_WAIT=900   # seconds to wait for the model to come back up

ts() { date '+%Y-%m-%d %H:%M:%S'; }

log() { echo "[$(ts)] $*" >> "$LOG"; }

status() { # status <phase> <detail>
    echo "$(ts) | $1 | $2" >> "$STATUS"
    log "PHASE $1: $2"
}

mkdir -p "$WSP_STATE"

# --- self-detach -----------------------------------------------------------
if [ "${WSP_RESTART_DETACHED:-}" != "1" ]; then
    log "detaching and re-executing"
    WSP_RESTART_DETACHED=1 setsid nohup "$0" "$@" >> "$LOG" 2>&1 &
    exit 0
fi

DRY_RUN=0
KILL_ONLY=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
[ "${1:-}" = "--kill-only" ] && KILL_ONLY=1

status START "restart requested (dry_run=$DRY_RUN)"

# --- find the server -------------------------------------------------------
find_server_pids() {
    pgrep -f "$SERVER_PATTERN" 2>/dev/null
}

SERVER_PIDS=$(find_server_pids)
if [ -z "$SERVER_PIDS" ]; then
    status FIND "no running server found (pattern: $SERVER_PATTERN)"
else
    status FIND "server pids: $(echo $SERVER_PIDS | tr '\n' ' ')"
fi

if [ "$DRY_RUN" = "1" ]; then
    for pid in $SERVER_PIDS; do
        echo "--- pid $pid ---"
        ps -o pid,ppid,pgid,etime,cmd -p "$pid" 2>/dev/null
        pgrep -P "$pid" | while read -r c; do
            ps -o pid,ppid,pgid,etime,cmd -p "$c" 2>/dev/null
        done
    done
    status DRYRUN "done, nothing killed"
    exit 0
fi

# --- terminate -------------------------------------------------------------
kill_tree() {
    # TERM the server's process group, then any stragglers, then KILL.
    local pids="$1"
    local pgids=""
    local pid pgid
    for pid in $pids; do
        pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
        [ -n "$pgid" ] && pgids="$pgids $pgid"
    done
    log "sending TERM to pgids:$pgids and pids:$pids"
    for pgid in $pgids; do kill -TERM "-$pgid" 2>/dev/null; done

    # wait up to 20s for everything to exit and the port to close
    local waited=0
    while [ $waited -lt 20 ]; do
        local alive=0
        for pid in $(find_server_pids); do alive=1; break; done
        if [ $alive -eq 0 ] && ! ss -ltn 2>/dev/null | grep -q ":$PORT "; then
            break
        fi
        sleep 0.5
        waited=$((waited + 1))
    done
    log "port closed / processes gone after ~$((waited / 2))s"

    # backstop: anything still matching the engine pattern
    local engines
    engines=$(pgrep -f "$ENGINE_PATTERN" 2>/dev/null)
    if [ -n "$engines" ]; then
        log "engine stragglers: $engines — TERM, then KILL after 5s"
        kill -TERM $engines 2>/dev/null
        sleep 5
        engines=$(pgrep -f "$ENGINE_PATTERN" 2>/dev/null)
        [ -n "$engines" ] && { log "KILLing $engines"; kill -KILL $engines 2>/dev/null; }
    fi
    # final wait for the port
    waited=0
    while ss -ltn 2>/dev/null | grep -q ":$PORT " && [ $waited -lt 60 ]; do
        sleep 0.5
        waited=$((waited + 1))
    done
    status KILLED "server terminated, port $PORT free (extra ~$((waited / 2))s)"
}

if [ -n "$SERVER_PIDS" ]; then
    kill_tree "$SERVER_PIDS"
else
    # still make sure no orphan engines / port holders remain
    local_engines=$(pgrep -f "$ENGINE_PATTERN" 2>/dev/null)
    if [ -n "$local_engines" ]; then
        log "orphan engines found: $local_engines — killing"
        kill -TERM $local_engines 2>/dev/null; sleep 3
        kill -KILL $local_engines 2>/dev/null
    fi
    status KILLED "no server was running; engines cleared"
fi

if [ "$KILL_ONLY" = "1" ]; then
    status DONE "--kill-only: model terminated, not relaunched"
    exit 0
fi

# --- wait for GPU to free ---------------------------------------------------
# The engines hold ~23 GB of VRAM. If they die slowly, the new engine could OOM.
# Wait until VRAM usage drops (or 60s pass), then launch.
if command -v nvidia-smi >/dev/null 2>&1; then
    waited=0
    while [ $waited -lt 60 ]; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        [ -z "$used" ] && break
        [ "$used" -lt 2048 ] && break
        sleep 1
        waited=$((waited + 1))
    done
    status GPU "vram used=${used:-?}MiB after ~${waited}s"
fi

# --- relaunch --------------------------------------------------------------
if [ ! -x "$LAUNCH" ]; then
    status FAIL "launch script missing or not executable: $LAUNCH"
    exit 1
fi

START_EPOCH=$(date +%s)
LAUNCH_CMD="cd /home/rj/polystrata && ./$LAUNCH_NAME"
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$TMUX_SESSION" 2>/dev/null \
   && tmux list-windows -t "$TMUX_SESSION" -F '#{window_name}' 2>/dev/null | grep -qx "$TMUX_WINDOW"; then
    TARGET="$TMUX_SESSION:$TMUX_WINDOW"
    log "relaunching inside tmux $TARGET"
    # interrupt anything still running in the pane, then start the model
    tmux send-keys -t "$TARGET" C-c 2>/dev/null
    sleep 1
    tmux send-keys -t "$TARGET" "$LAUNCH_CMD" Enter
    status LAUNCHED "$LAUNCH_NAME started in tmux $TARGET"
else
    log "tmux session '$TMUX_SESSION' (window '$TMUX_WINDOW') not found — detached fallback"
    ( cd /home/rj/polystrata && setsid nohup "$LAUNCH" >> "$LOG" 2>&1 & )
    status LAUNCHED "$LAUNCH_NAME started (detached fallback)"
fi

# --- health check ----------------------------------------------------------
# The port may take a while: the server loads a ~52 GB GGUF. Poll /v1/models.
UP=0
while [ $(( $(date +%s) - START_EPOCH )) -lt $MAX_STARTUP_WAIT ]; do
    if curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then
        UP=1
        break
    fi
    sleep 5
done

if [ "$UP" = "1" ]; then
    ELAPSED=$(( $(date +%s) - START_EPOCH ))
    status UP "model serving on port $PORT after ${ELAPSED}s"
    log "server log tail:"
    tail -5 /home/rj/polystrata/terminal/strata-qwen4-ud-q6_k_xl.log >> "$LOG" 2>/dev/null
    exit 0
else
    status FAIL "model did not come up within ${MAX_STARTUP_WAIT}s — check $LAUNCH log and $LOG"
    exit 1
fi