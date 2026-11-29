#!/bin/bash
# Runs Rustory VI and saves a log for the run.
# Usage: tools/macos/run-native.sh [--headless] [--low-memory] [--seconds N] [--console series-x|series-s] <game folder or .exe>
#   --headless            no window; frames go to an offscreen layer
#   --low-memory          defer texture uploads until needed (defaults VICTORY_METAL_TEXTURE_BUDGET_MB=3072 on <=18 GB, else 6144)
#   --seconds N, --seconds=N stop the run after N decimal seconds (default: run until you close it)
#   --console MODEL       console model reported to the game (default: series-s on <=24 GB Macs, else series-x)
# Extra VICTORY_* variables in your environment are passed through
# (see docs/native-host.md, "Bring-up diagnostics").
# VICTORY_SWAP_LIMIT_MB=N stops the run (and says so in the log) when system
# swap passes N MiB: a safety guard, not a successful test result.
# VICTORY_SWAP_GROWTH_MB=N (default 4096, 0 off) stops it when system swap has
# grown by more than N MiB since the run started.
# VICTORY_MSC_DYLIB=path names Apple's Metal Shader Converter (3.0 or newer, with an
# x86_64 slice); without it a copy is looked for on this Mac.
# --self-test checks the guard arithmetic without starting the game.
set -uo pipefail

# True when system swap grew from START to CURRENT by more than LIMIT MiB.
swap_growth_exceeded() {
  local start=$1 current=$2 limit=$3
  (( limit > 0 && current > start + limit ))
}

self_test() {
  swap_growth_exceeded 100 4196 4096 && return 1
  swap_growth_exceeded 100 4197 4096 || return 1
  swap_growth_exceeded 100 99999 0 && return 1
  swap_growth_exceeded 100 100 4096 && return 1
  swap_growth_exceeded 5000 100 4096 && return 1
  echo "swap guard arithmetic: ok"
}

headless=()
seconds=0
console=""
low_memory=0
self_test_only=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) headless=(--headless); shift ;;
    --low-memory) low_memory=1; shift ;;
    --self-test) self_test_only=1; shift ;;
    --seconds)
      [[ $# -ge 2 ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
      seconds="$2"; shift 2 ;;
    --seconds=*) seconds="${1#--seconds=}"; shift ;;
    --console)
      [[ -n "${2:-}" && "$2" != -* ]] || { echo "--console requires a model" >&2; exit 2; }
      console="$2"; shift 2 ;;
    --console=) echo "--console requires a model" >&2; exit 2 ;;
    --console=*) console="${1#--console=}"; shift ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) break ;;
  esac
done
if (( self_test_only )); then
  self_test
  exit $?
fi
[[ "$seconds" =~ ^[0-9]+$ ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
decimal_seconds=$((10#$seconds))
# Bash silently wraps overflowing integers, which could disable or shorten the timer.
[[ "$seconds" =~ ^0*$decimal_seconds$ ]] || { echo "--seconds exceeds the timer range" >&2; exit 2; }
[[ $# -eq 1 ]] || { sed -n 2,16p "$0"; exit 2; }

ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))

target="$1"
if [[ -d "$target" ]]; then
  exe=$(find "$target" -maxdepth 1 -iname 'game_*master.exe' | head -1)
  [[ -n "$exe" ]] || { echo "No game_*master.exe found in $target"; exit 2; }
else
  exe="$target"
fi
[[ -f "$exe" ]] || { echo "Not a file: $exe"; exit 2; }
# Absolute before moving to the repo root, so a relative game path still works.
exe="$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")"
cd "$(dirname "$0")/../.."

source tools/macos/native-binary.sh
if (( low_memory )); then
  export VICTORY_LAZY_TEXTURES=1
  if [[ -z "${VICTORY_METAL_TEXTURE_BUDGET_MB:-}" ]]; then
    if (( ram_gb <= 18 )); then
      export VICTORY_METAL_TEXTURE_BUDGET_MB=3072
    else
      export VICTORY_METAL_TEXTURE_BUDGET_MB=6144
    fi
  fi
fi
[[ -n "$console" ]] || console=$(default_console "$ram_gb")
bin=$(native_binary) || exit 2
[[ -x "$bin" ]] || { echo "victory is not executable at $bin: run tools/macos/native-setup.sh first"; exit 2; }

# A run that is still alive, or hung, keeps its wired GPU memory, and a second run on top of it
# pushes the Mac into swap (a hung game froze an M1 Max with 32 GB in VIctory-macOS PR 500).
# VICTORY_ALLOW_PARALLEL=1 starts one anyway.
if [[ -z "${VICTORY_ALLOW_PARALLEL:-}" ]]; then
  alive=$(pgrep -f "$bin run --execute" | tr '\n' ' ')
  if [[ -n "${alive// /}" ]]; then
    echo "Another victory run is alive (pid ${alive% }). It still holds its GPU memory: stop it first, or set VICTORY_ALLOW_PARALLEL=1." >&2
    exit 4
  fi
fi

# The title's shaders are converted with Apple's Metal Shader Converter, loaded when the first one is
# needed. The host needs version 3.0 or newer (it exports IRCompilerSetFunctionConstantResourceSpace;
# older ones leave every texture shader reading nothing, upstream #295) and loads it as x86_64, like
# the game. Copies of the toolkit's D3DMetal.framework qualify (they are x86_64 only); the Parallels
# one is older. Without a usable one a run starts and then drops every shader, so look first.
msc_usable() {
  [[ -f "$1" ]] \
    && nm -gU "$1" 2>/dev/null | grep -q IRCompilerSetFunctionConstantResourceSpace \
    && lipo -archs "$1" 2>/dev/null | grep -qw x86_64
}
msc="${VICTORY_MSC_DYLIB:-/usr/local/lib/libmetalirconverter.dylib}"
if ! msc_usable "$msc"; then
  if [[ -z "${VICTORY_MSC_DYLIB:-}" ]]; then
    # Not named: take the first copy on this Mac that qualifies.
    while IFS= read -r candidate; do
      if msc_usable "$candidate"; then msc="$candidate"; break; fi
    done < <(find /Applications "$HOME/Library/Application Support" "$HOME/leonida-local" -maxdepth 9 -name libmetalirconverter.dylib 2>/dev/null)
  fi
  if msc_usable "$msc"; then
    export VICTORY_MSC_DYLIB="$msc"
    echo "Shader converter: $msc"
  else
    echo "No usable Metal Shader Converter (3.0 or newer, with an x86_64 slice) was found${VICTORY_MSC_DYLIB:+ at $VICTORY_MSC_DYLIB}." >&2
    echo "Install Apple's from https://developer.apple.com/metal/shader-converter/, or set VICTORY_MSC_DYLIB to a copy that has it (the one in a recent D3DMetal.framework, for example)." >&2
    exit 5
  fi
fi

# Advice only, nothing is stopped: how much memory the Mac can make free right now, and which apps
# hold the most. The game locks about 7 GB of memory for the GPU on top of its own 3 GB; when little
# is free the Mac has to squeeze other apps and the game's own pages to make room, which shows as
# freezes in the first minute (27 November: 0.12 GB free, a 1.6 s stall).
memory_advice() {
  local need_gb=12 have_gb
  [[ "$console" == "series-x" ]] && need_gb=20
  have_gb=$(vm_stat | awk '/page size of/ {p=$8} /^Pages free/ {f=$3} /^Pages inactive/ {i=$3} /^Pages speculative/ {s=$3} END {printf "%.1f", (f+i+s)*p/1073741824}')
  if awk -v have="$have_gb" -v need="$need_gb" 'BEGIN {exit !(have < need)}'; then
    echo "Memory: about ${have_gb} GB can be made free right now; the game likes ${need_gb} GB. Close some apps first if it stutters. The biggest:"
    ps -axo rss=,command= | awk '
      { if (match($0, /[^\/]+\.app/)) sum[substr($0, RSTART, RLENGTH - 4)] += $1 }
      END { for (n in sum) printf "%d\t%s\n", sum[n], n }' | sort -rn | head -6 |
      awk -F'\t' '{ printf "  %5.1f GB  %s\n", $1 / 1048576, $2 }'
  fi
}
memory_advice

mkdir -p runs || exit 1
run_dir=$(mktemp -d "runs/$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
log="$run_dir/victory.log"
{
  echo "# $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), ${ram_gb} GB, console=${console}"
  echo "# commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$log"

export VICTORY_GUESS_GRAPHICS="${VICTORY_GUESS_GRAPHICS:-1}"
# Press Enter (the pad's A) every 2 s from 4 s to 80 s unless VICTORY_KEYS is set.
export VICTORY_KEYS="${VICTORY_KEYS:-$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)}"

swap_used_mb() {
  local used
  used=$(sysctl -n vm.swapusage 2>/dev/null | awk '{print $6}')
  used=${used%M}
  used=${used%.*}
  if [[ "$used" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "$used"
  else
    printf '0\n'
  fi
}

growth_limit="${VICTORY_SWAP_GROWTH_MB:-4096}"
if [[ ! "$growth_limit" =~ ^[0-9]+$ ]]; then
  echo "VICTORY_SWAP_GROWTH_MB must be a whole number of MiB (0 turns it off)" >&2
  exit 2
fi
swap_start=$(swap_used_mb)
echo "# system swap at start: ${swap_start} MiB, growth limit ${growth_limit} MiB" >> "$log"

if [[ -n "${VICTORY_SWAP_LIMIT_MB:-}" ]]; then
  used=$(swap_used_mb)
  if (( used + 512 >= VICTORY_SWAP_LIMIT_MB )); then
    echo "swap guard: refusing to start: system swap ${used} MiB leaves less than 512 MiB below ${VICTORY_SWAP_LIMIT_MB} MiB" | tee -a "$log"
    exit 3
  fi
fi

echo "Rustory VI is running $exe (console=$console)"
echo "Log: $log"

"$bin" run --execute --console "$console" ${headless[@]+"${headless[@]}"} --unimplemented zero "$exe" >> "$log" 2>&1 &
pid=$!
timer=""
if (( decimal_seconds > 0 )); then
  # The marker tells run-summary.sh that the limit, not a crash, ended the run.
  ( sleep "$decimal_seconds" && { echo "# stopped by --seconds" >> "$log"; kill "$pid" 2>/dev/null; } ) &
  timer=$!
fi
guard=""
if [[ -n "${VICTORY_SWAP_LIMIT_MB:-}" ]] || (( growth_limit > 0 )); then
  # Safety: stop this run (never report it as a success) before system swap makes the whole Mac
  # unresponsive: past an absolute limit if one is set, and past a growth since the start
  # (4096 MiB unless VICTORY_SWAP_GROWTH_MB says otherwise). The pre-flight check above refuses to
  # start without headroom; the poll bounds overshoot after it trips.
  (
    while kill -0 "$pid" 2>/dev/null; do
      used=$(swap_used_mb)
      if [[ -n "${VICTORY_SWAP_LIMIT_MB:-}" ]] && (( used > VICTORY_SWAP_LIMIT_MB )); then
        echo "swap guard: system swap ${used} MiB > ${VICTORY_SWAP_LIMIT_MB} MiB; stopping the run" >> "$log"
        kill -TERM "$pid" 2>/dev/null
        sleep 0.5
        kill -KILL "$pid" 2>/dev/null
        break
      fi
      if swap_growth_exceeded "$swap_start" "$used" "$growth_limit"; then
        grown=$(( used - swap_start ))
        echo "swap growth guard: system swap grew ${grown} MiB (${swap_start} -> ${used}) > ${growth_limit} MiB; stopping the run" >> "$log"
        kill -TERM "$pid" 2>/dev/null
        sleep 0.5
        kill -KILL "$pid" 2>/dev/null
        break
      fi
      sleep 0.25
    done
  ) &
  guard=$!
fi
# A background job ignores Ctrl-C in a script, so pass it on: stop the game, its
# children (a restarted game), the timer and the swap guard, or they outlive the script.
stop_timer() {
  [[ -z "$timer" ]] || { pkill -P "$timer" 2>/dev/null; kill "$timer" 2>/dev/null; }
}
stop_guard() {
  [[ -z "$guard" ]] || { pkill -P "$guard" 2>/dev/null; kill "$guard" 2>/dev/null; wait "$guard" 2>/dev/null; }
}
trap 'pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null; stop_timer; stop_guard; wait "$pid"; echo; echo "Stopped. Log: $log"; exit 130' INT TERM
wait "$pid"
rc=$?
# For run-summary.sh: a host crash (139) writes no log line of its own.
echo "# exit code $rc" >> "$log"
stop_timer
stop_guard

echo
echo "Exit code $rc. Last lines of the log:"
sed 's/\x1b\[[0-9;]*m//g' "$log" | tail -15 | cut -c1-200
echo
echo "To report: open a Tester report issue and attach $log"
exit "$rc"
