#!/bin/bash
# Runs Rustory VI and saves a log you can attach to a tester report.
# Usage: tools/macos/run-native.sh [--headless] [--low-memory] [--max-fps] [--mute] [--seconds N] [--console series-x|series-s] [--lifted DIR] [game folder or .exe]
#        tools/macos/run-native.sh --settings
#   --headless            no window; frames go to an offscreen layer
#   --low-memory          cap host texture copies (BAREMETAL_METAL_TEXTURE_BUDGET_MB=3072 on <=24 GB, else 6144) and evict cold heap textures
#   --max-fps             turn on MetalFX upscaling and CPU/GPU speedups (sets unset BAREMETAL_* switches)
#   --mute                drop game audio on the silent clock (BAREMETAL_MUTE=1)
#   --seconds N, --seconds=N stop the run after N decimal seconds (default: run until you close it)
#   --console MODEL       override the saved console (Automatic: series-s on <=24 GB Macs, else series-x)
#   --lifted DIR          run the arm64 build (no Rosetta) on the recompiled title in DIR (docs/recompiler.md)
#   --self-test           check the swap guard arithmetic without starting the game
# Extra BAREMETAL_* variables in your environment are passed through
# (see docs/native-host.md, "Bring-up diagnostics").
# BAREMETAL_SWAP_LIMIT_MB=N / BAREMETAL_SWAP_GROWTH_MB=N (default 4096, 0 off) stop the run if system swap rises past limit.
# BAREMETAL_MSC_DYLIB=path (or VICTORY_MSC_DYLIB) names Apple's Metal Shader Converter; auto-discovered if unset.
set -uo pipefail

if [[ "${1:-}" == --settings ]]; then
  [[ $# -eq 1 ]] || { echo "--settings takes no game path or launch options" >&2; exit 2; }
  exec /bin/bash "$(dirname "$0")/launcher-settings.sh"
fi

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

initial_directory="$PWD"
launch_args=("$@")
headless=()
seconds=0
console=""
lifted=""
low_memory=0
max_fps=0
mute=0
self_test_only=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) headless=(--headless); shift ;;
    --low-memory) low_memory=1; shift ;;
    --max-fps) max_fps=1; shift ;;
    --mute) mute=1; shift ;;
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
    --lifted)
      [[ -d "${2:-}" ]] || { echo "--lifted requires the folder of the recompiled title" >&2; exit 2; }
      lifted="$(cd "$2" && pwd)"; shift 2 ;;
    -h|--help) sed -n 2,18p "$0"; exit 0 ;;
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
[[ $# -le 1 ]] || { sed -n 2,18p "$0"; exit 2; }
script_dir=$(cd "$(dirname "$0")" && pwd) || exit 2
source "$script_dir/native-binary.sh"
settings_dir=$(launcher_settings_dir)

target="${1:-}"
if [[ $# -eq 0 ]]; then
  [[ ! -f "$settings_dir/GamePath" ]] || target=$(cat "$settings_dir/GamePath")
  [[ -n "$target" ]] || { echo "Choose a game folder with --settings or pass a game path." >&2; exit 2; }
fi
if [[ -d "$target" ]]; then
  exe=$(find "$target" -maxdepth 1 -iname 'game_*master.exe' | head -1)
  [[ -n "$exe" ]] || { echo "No game_*master.exe found in $target"; exit 2; }
else
  exe="$target"
fi
[[ -f "$exe" ]] || { echo "Not a file: $exe"; exit 2; }
# Absolute before moving to the repo root, so a relative game path still works.
exe="$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")"
if [[ -d "$target" ]]; then
  target=$(cd "$target" && pwd) || exit 2
else
  target="$exe"
fi
cd "$script_dir/../.." || exit 2

ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [[ -z "$console" && -f "$settings_dir/Console" ]]; then
  saved_console=$(cat "$settings_dir/Console")
  case "$saved_console" in series-s|series-x) console="$saved_console" ;; esac
fi
[[ -n "$console" ]] || console=$(default_console "$ram_gb")
bin=$(native_binary) || exit 2
msc_arch="x86_64"
if [[ -n "$lifted" ]]; then
  # The native arm64 build: cargo build --release -p baremetal
  bin="${bin%/x86_64-apple-darwin/release/baremetal}/release/baremetal"
  export BAREMETAL_LIFT_DIR="$lifted"
  msc_arch="$(uname -m)"
fi
[[ -x "$bin" ]] || { echo "baremetal is not executable at $bin: run tools/macos/native-setup.sh first"; exit 2; }
if (( low_memory )); then
  export BAREMETAL_COLD_HEAP_EVICT="${BAREMETAL_COLD_HEAP_EVICT:-1}"
  if [[ -z "${BAREMETAL_METAL_TEXTURE_BUDGET_MB:-}" ]]; then
    export BAREMETAL_METAL_TEXTURE_BUDGET_MB=$(default_texture_budget "$ram_gb")
  fi
fi
if (( max_fps )); then
  export BAREMETAL_UPSCALER="${BAREMETAL_UPSCALER:-8}"
  export BAREMETAL_PROBE_ONCE_A_FRAME="${BAREMETAL_PROBE_ONCE_A_FRAME:-1}"
  export BAREMETAL_PLAIN_READS="${BAREMETAL_PLAIN_READS:-1}"
  export BAREMETAL_TEXTURE_HELPERS="${BAREMETAL_TEXTURE_HELPERS:-1}"
  export BAREMETAL_TEXTURE_WRITE_WATCH="${BAREMETAL_TEXTURE_WRITE_WATCH:-1}"
  export BAREMETAL_TEXTURE_KEEP_PLACED_SRV="${BAREMETAL_TEXTURE_KEEP_PLACED_SRV:-1}"
  export BAREMETAL_TEXTURE_ALIAS_OWNER_INDEX="${BAREMETAL_TEXTURE_ALIAS_OWNER_INDEX:-1}"
  export BAREMETAL_MIRROR_CACHE_KEEP="${BAREMETAL_MIRROR_CACHE_KEEP:-1}"
  export BAREMETAL_TEXBUF_WINDOW="${BAREMETAL_TEXBUF_WINDOW:-1}"
  export BAREMETAL_F16_DENORMAL_ADD="${BAREMETAL_F16_DENORMAL_ADD:-1}"
  export BAREMETAL_SHADER_OPT="${BAREMETAL_SHADER_OPT:-192}"
  export BAREMETAL_GRAPHICS_BUDGET_MS="${BAREMETAL_GRAPHICS_BUDGET_MS:-25}"
  export BAREMETAL_BARRIER_LEGACY_READ_ONLY="${BAREMETAL_BARRIER_LEGACY_READ_ONLY:-1}"
  export BAREMETAL_TIMER_COMPLETION_WAKE="${BAREMETAL_TIMER_COMPLETION_WAKE:-1}"
  export BAREMETAL_SUBMIT_THREAD="${BAREMETAL_SUBMIT_THREAD:-1}"
  export BAREMETAL_DSTORAGE_REUSE_FILE_INPUT="${BAREMETAL_DSTORAGE_REUSE_FILE_INPUT:-1}"
  export BAREMETAL_NATIVE_NO_APPNAP="${BAREMETAL_NATIVE_NO_APPNAP:-1}"
fi
if (( mute )); then
  export BAREMETAL_MUTE="${BAREMETAL_MUTE:-1}"
fi

# Verify Apple's Metal Shader Converter (>= 3.0) for macOS with a matching slice; auto-discover if unset.
msc_usable() {
  [[ -f "$1" ]] \
    && nm -gU "$1" 2>/dev/null | grep -q IRCompilerSetFunctionConstantResourceSpace \
    && lipo -archs "$1" 2>/dev/null | grep -qw "$msc_arch" \
    && vtool -arch "$msc_arch" -show-build "$1" 2>/dev/null | grep -q "platform MACOS"
}
msc="${BAREMETAL_MSC_DYLIB:-${VICTORY_MSC_DYLIB:-/usr/local/lib/libmetalirconverter.dylib}}"
if ! msc_usable "$msc"; then
  if [[ -z "${BAREMETAL_MSC_DYLIB:-${VICTORY_MSC_DYLIB:-}}" ]]; then
    while IFS= read -r candidate; do
      if msc_usable "$candidate"; then msc="$candidate"; break; fi
    done < <(find "$HOME/leonida-local" "/Library/Application Support" "$HOME/Library/Application Support" /Applications -maxdepth 9 -name libmetalirconverter.dylib 2>/dev/null)
  fi
  if msc_usable "$msc"; then
    export BAREMETAL_MSC_DYLIB="$msc"
    echo "Shader converter: $msc"
  else
    echo "No usable Metal Shader Converter (3.0 or newer, with a $msc_arch slice) was found${BAREMETAL_MSC_DYLIB:+ at $BAREMETAL_MSC_DYLIB}." >&2
    echo "Install Apple's from https://developer.apple.com/metal/shader-converter/, or set BAREMETAL_MSC_DYLIB / VICTORY_MSC_DYLIB." >&2
    exit 5
  fi
elif [[ -n "${VICTORY_MSC_DYLIB:-}" && -z "${BAREMETAL_MSC_DYLIB:-}" ]]; then
  export BAREMETAL_MSC_DYLIB="$msc"
fi

app_bin=$(stage_native_bundle "$bin") || { echo "Failed to stage Game Mode bundle for $bin" >&2; exit 1; }

mkdir -p runs || exit 1
run_dir=$(mktemp -d "runs/$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
log="$run_dir/baremetal.log"
# Persist an explicit valid launch path. Reading the saved path never rewrites it.
if [[ $# -eq 1 ]]; then
  remember_game_path "$target" || echo "Could not remember the game path." >&2
fi
{
  echo "# $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), ${ram_gb} GB, console=${console}"
  echo "# commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  [[ -z "$lifted" ]] || echo "# arm64, recompiled title in $lifted"
} > "$log"

# Native loads can outlast the console watchdog; an explicit 0 keeps it enabled.
export BAREMETAL_NO_HANG_WATCHDOG="${BAREMETAL_NO_HANG_WATCHDOG:-1}"
export BAREMETAL_GUESS_GRAPHICS="${BAREMETAL_GUESS_GRAPHICS:-1}"
# Press Enter (the pad's A) every 2 s from 4 s to 80 s unless BAREMETAL_KEYS is set.
if [[ -z "${BAREMETAL_KEYS+x}" ]]; then
  export BAREMETAL_KEYS="$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)"
fi
export BAREMETAL_SETTINGS_SCRIPT="$PWD/tools/macos/launcher-settings.sh"
export BAREMETAL_SETTINGS_BINARY="$bin"
export BAREMETAL_SETTINGS_ICON_PATH="$settings_dir/AppIcon.icns"
export BAREMETAL_SETTINGS_HUD_PATH="$settings_dir/StatsHUD"
export BAREMETAL_SETTINGS_WINDOW_FRAME_PATH="$settings_dir/RememberWindowFrame"
export BAREMETAL_SETTINGS_RESTART_PATH="$PWD/$run_dir/restart-requested"
export BAREMETAL_SETTINGS_WINDOW_MODE=windowed
if [[ -z "${headless[0]:-}" && -f "$settings_dir/WindowMode" &&
      $(cat "$settings_dir/WindowMode") == fullscreen ]]; then
  export BAREMETAL_SETTINGS_WINDOW_MODE=fullscreen
fi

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

growth_limit="${BAREMETAL_SWAP_GROWTH_MB:-4096}"
if [[ ! "$growth_limit" =~ ^[0-9]+$ ]]; then
  echo "BAREMETAL_SWAP_GROWTH_MB must be a whole number of MiB (0 turns it off)" >&2
  exit 2
fi
swap_start=$(swap_used_mb)
echo "# system swap at start: ${swap_start} MiB, growth limit ${growth_limit} MiB" >> "$log"

if [[ -n "${BAREMETAL_SWAP_LIMIT_MB:-}" ]]; then
  used=$(swap_used_mb)
  if (( used + 512 >= BAREMETAL_SWAP_LIMIT_MB )); then
    echo "swap guard: refusing to start: system swap ${used} MiB leaves less than 512 MiB below ${BAREMETAL_SWAP_LIMIT_MB} MiB" | tee -a "$log"
    exit 3
  fi
fi

echo "Rustory VI is running $exe (console=$console)"
echo "Log: $log"

"$app_bin" run --execute --console "$console" ${headless[@]+"${headless[@]}"} --unimplemented zero "$exe" >> "$log" 2>&1 &
pid=$!
timer=""
if (( decimal_seconds > 0 )); then
  # The marker tells run-summary.sh that the limit, not a crash, ended the run.
  ( sleep "$decimal_seconds" && { echo "# stopped by --seconds" >> "$log"; kill "$pid" 2>/dev/null; } ) &
  timer=$!
fi
guard=""
if [[ -n "${BAREMETAL_SWAP_LIMIT_MB:-}" ]] || (( growth_limit > 0 )); then
  (
    while kill -0 "$pid" 2>/dev/null; do
      used=$(swap_used_mb)
      if [[ -n "${BAREMETAL_SWAP_LIMIT_MB:-}" ]] && (( used > BAREMETAL_SWAP_LIMIT_MB )); then
        echo "swap guard: system swap ${used} MiB > ${BAREMETAL_SWAP_LIMIT_MB} MiB; stopping the run" >> "$log"
        kill -TERM "$pid" 2>/dev/null
        /bin/sleep 0.5
        kill -KILL "$pid" 2>/dev/null
        break
      fi
      if swap_growth_exceeded "$swap_start" "$used" "$growth_limit"; then
        grown=$(( used - swap_start ))
        echo "swap growth guard: system swap grew ${grown} MiB (${swap_start} -> ${used}) > ${growth_limit} MiB; stopping the run" >> "$log"
        kill -TERM "$pid" 2>/dev/null
        /bin/sleep 0.5
        kill -KILL "$pid" 2>/dev/null
        break
      fi
      /bin/sleep 0.25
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
if [[ "$rc" == 0 && -f "$BAREMETAL_SETTINGS_RESTART_PATH" ]]; then
  cd "$initial_directory" || exit 1
  exec /bin/bash "$script_dir/run-native.sh" ${launch_args[@]+"${launch_args[@]}"}
fi

echo
echo "Exit code $rc. Last lines of the log:"
sed 's/\x1b\[[0-9;]*m//g' "$log" | tail -15 | cut -c1-200
echo
echo "To report: open a Tester report issue and attach $log"
exit "$rc"
