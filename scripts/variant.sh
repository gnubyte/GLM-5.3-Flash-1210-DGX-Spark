#!/usr/bin/env bash
# Serve your own GLM-5.3-Flash (your LoRA merged into the weights and requantized to EXL3) instead of the published
# checkpoint, and go back to it. README "Your own variant (private LoRA)".
# Usage: scripts/variant.sh check DIR | use DIR [NAME] | stock | status | recipe [STOCK_DIR] | convert MERGED_BF16_DIR OUT_DIR
#   check DIR       can the engine load DIR on one Spark? config.json, codebook, widths, size, tokenizer (read-only)
#   use DIR [NAME]  serve DIR: MODEL_SOURCE=local, MODEL_DIR and SERVED_NAME=GLM-5.3-Flash-NAME in scripts/local.sh
#   stock           serve the published checkpoint again (takes that block out of scripts/local.sh)
#   status          what ./start.sh would serve, and where each of those settings comes from
#   recipe [DIR]    the exllamav3 recipe that copies a stock EXL3 checkpoint's widths (YAML on stdout)
#   convert IN OUT  exllamav3's convert.py from a merged bf16 checkpoint to EXL3, after the stock 2.5bpw recipe
# DRY_RUN=1 prints what would change or run and changes nothing (0 or 1 only). Nothing here downloads or uploads anything.
set -euo pipefail
# Your environment as it came, for the checks that rerun config.sh the way ./start.sh will: config.sh exports what it
# reads from .env, which would afterwards pass for settings you exported yourself.
ORIG_ENV=()
while IFS= read -r -d '' _kv; do ORIG_ENV+=("$_kv"); done < <(env -0)
ORIG_KEYS=" $(compgen -e | tr '\n' ' ') "
unset _kv
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=scripts/prepare.sh
source "$HERE/prepare.sh"

LOCAL_SH="$REPO_ROOT/scripts/local.sh"
VARIANT_STATE="$STATE_DIR/variant"              # backups of scripts/local.sh (mode 600) and convert's recipe files
BLOCK_BEGIN='# >>> scripts/variant.sh: your own variant (./scripts/variant.sh stock takes this block out) >>>'
BLOCK_END='# <<< scripts/variant.sh <<<'
VARIANT_FORCE="${VARIANT_FORCE:-0}"              # 1: use a checkpoint check refuses; convert into a non-empty OUT_DIR
VARIANT_STOCK_DIR="${VARIANT_STOCK_DIR:-$DATA_DIR/model}"   # the published QUANT=2.5bpw checkpoint, once downloaded
# exllamav3, the converter whose format the engine reads. The flags convert passes were read from doc/convert.md and
# exllamav3/conversion/convert_model.py at EXL3_REF (exllamav3 1.7.5, master on 2026-12-20).
EXL3_REPO="${EXL3_REPO:-https://github.com/turboderp-org/exllamav3.git}"
EXL3_REF="${EXL3_REF:-4a6d9e2255f475bad2dee41a3e07c7e6783f3733}"
EXL3_RUNNER="${EXL3_RUNNER:-venv}"               # venv: EXL3_PYTHON runs EXL3_DIR/convert.py | docker: the same in EXL3_IMAGE
EXL3_DIR="${EXL3_DIR:-$DATA_DIR/exllamav3}"      # a checkout of EXL3_REPO at EXL3_REF
EXL3_PYTHON="${EXL3_PYTHON:-$DATA_DIR/exllamav3-venv/bin/python}"   # a Python with torch (a CUDA build) and its requirements
EXL3_IMAGE="${EXL3_IMAGE:-}"                     # docker: an image with torch and exllamav3's requirements (none checked here)
EXL3_DEVICES="${EXL3_DEVICES:-}"                 # -d, e.g. 0,1,2,3,4,5,6,7 on a rented 8-GPU box (empty: convert.py's GPU 0)
EXL3_WORK_DIR="${EXL3_WORK_DIR:-}"               # -w (empty: OUT_DIR-work beside OUT_DIR): room for a copy of the output
EXL3_RECIPE="${EXL3_RECIPE:-}"                   # a recipe file of your own instead of the one written here
EXL3_HEAD_BITS="${EXL3_HEAD_BITS:-}"             # -hb, -mb, -vb (empty: the recipe's, i.e. the stock's or 6, 4 and 16)
EXL3_MTP_BITS="${EXL3_MTP_BITS:-}"
EXL3_VISION_BITS="${EXL3_VISION_BITS:-}"
EXL3_RESUME="${EXL3_RESUME:-0}"                  # 1: resume the interrupted job in the work dir (convert.py -w WORK -r)
EXL3_EXTRA_ARGS="${EXL3_EXTRA_ARGS:-}"           # more convert.py flags, word-split
# Refused up front, as start.sh's validate_config refuses them: a DRY_RUN of true or yes is not 1, so every subcommand
# below would otherwise act for real (write scripts/local.sh, start convert.py).
[[ "$DRY_RUN" =~ ^[01]$ ]] || fail E_CONFIG 'DRY_RUN must be 0 or 1.'
[[ "$VARIANT_FORCE" =~ ^[01]$ ]] || fail E_CONFIG 'VARIANT_FORCE must be 0 or 1.'

usage() {
  fail E_CONFIG 'Usage: ./scripts/variant.sh check DIR | use DIR [NAME] | stock | status | recipe [STOCK_DIR] | convert MERGED_BF16_DIR OUT_DIR (README "Your own variant (private LoRA)").'
}
in_env() { [[ "$ORIG_KEYS" == *" $1 "* ]]; }
indent() { sed 's/^/    /'; }

# The stock defaults, from config.sh alone (no local.sh, no .env): the published checkpoint's pinned revision and the
# served name it answers to.
# shellcheck disable=SC2016  # expanded by the inner bash
IFS=$'\t' read -r STOCK_REVISION STOCK_NAME < <(env -i PATH="$PATH" HOME="$HOME" GLM_NO_LOCAL=1 bash -c \
  'source "$1/scripts/config.sh"; printf "%s\t%s\n" "$MODEL_REVISION" "$SERVED_NAME"' _ "$REPO_ROOT") || true
[[ -n "${STOCK_NAME:-}" && -n "${STOCK_REVISION:-}" ]] || fail E_CONFIG 'Cannot read the stock defaults from scripts/config.sh.'

# The stock checkpoint to compare with or copy widths from: VARIANT_STOCK_DIR when you set it, else the recipe's own
# download (DATA_DIR/model) once complete at the pinned revision. Nothing when neither is on disk.
stock_dir() {
  if [[ "$VARIANT_STOCK_DIR" != "$DATA_DIR/model" ]]; then
    [[ ! -f "$VARIANT_STOCK_DIR/config.json" ]] || printf '%s\n' "$VARIANT_STOCK_DIR"
  elif weights_ready "$VARIANT_STOCK_DIR" "$STOCK_REVISION"; then
    printf '%s\n' "$VARIANT_STOCK_DIR"
  fi
  return 0
}

# A fresh shell with your environment and the files as they are now: `effective NAME...` prints the values ./start.sh
# would take, '|'-separated, once validate_config accepts them (else exit 1, its refusal on stderr).
effective() {
  # shellcheck disable=SC2016  # expanded by the inner bash
  env -i "${ORIG_ENV[@]}" bash -c 'source "$1/scripts/prepare.sh" && shift && validate_config >/dev/null || exit 1
    out=""; for n in "$@"; do out+="${!n}|"; done; printf "%s\n" "${out%|}"' _ "$REPO_ROOT" "$@"
}

# --- scripts/local.sh and its variant block --------------------------------------------------------------------------
render_block() { # render_block DIR SERVED_NAME
  printf '%s\n' "$BLOCK_BEGIN"
  printf 'MODEL_SOURCE=local\n'
  printf 'MODEL_DIR=%q\n' "$1"
  printf 'SERVED_NAME=%q\n' "$2"
  printf '%s\n' "$BLOCK_END"
}
# none | ok | broken (a begin line without its end, an end without a begin, or one block inside another)
block_state() {
  [[ -f "$LOCAL_SH" ]] || { echo none; return 0; }
  awk -v b="$BLOCK_BEGIN" -v e="$BLOCK_END" '
    $0 == b { if (inb) bad = 1; inb = 1; n++ }
    $0 == e { if (!inb) bad = 1; inb = 0 }
    END { print (bad || inb) ? "broken" : (n ? "ok" : "none") }' "$LOCAL_SH"
}
# read_local VAR: scripts/local.sh byte for byte into VAR, its final newlines included (a bare $(cat) drops them).
read_local() {
  local s=''
  [[ ! -f "$LOCAL_SH" ]] || s=$(cat -- "$LOCAL_SH"; printf x)
  printf -v "$1" '%s' "${s%x}"
}
# strip_text TEXT VAR: TEXT (a scripts/local.sh) without the variant block into VAR, and the rest byte for byte as it
# was before `use` wrote the block. `use` writes "\n" + block + "\n" after the file's last byte: a blank line before the
# block when the file ended in a newline, none when it did not. So the one blank line before a block comes out with it,
# and a block that ends the file with no blank line before it takes the newline `use` added to the line before.
strip_text() {
  local text=$1 eol=1 line inb=0 seen=0 bare=0 after=0 out='' i
  local -a lines=() keep=()
  if [[ -n "$text" ]]; then
    [[ "$text" == *$'\n' ]] || eol=0
    mapfile -t lines <<< "${text%$'\n'}"
  fi
  for line in "${lines[@]}"; do
    if (( inb )); then [[ "$line" != "$BLOCK_END" ]] || inb=0; continue; fi
    if [[ "$line" == "$BLOCK_BEGIN" ]]; then
      inb=1; seen=1; after=0; bare=0
      if (( ${#keep[@]} )); then
        if [[ -z "${keep[-1]}" ]]; then unset 'keep[-1]'; else bare=1; fi
      fi
      continue
    fi
    keep+=("$line"); after=1
  done
  # The last block ended the file: the newline after the line before it is the one `use` put there, or its own.
  if (( seen && ! after )); then if (( bare )); then eol=0; else eol=1; fi; fi
  for i in "${!keep[@]}"; do out+="${keep[i]}"; (( i == ${#keep[@]} - 1 )) || out+=$'\n'; done
  (( ${#keep[@]} == 0 || ! eol )) || out+=$'\n'
  printf -v "$2" '%s' "$out"
}
# strip_block: scripts/local.sh without the block, as strip_text gives it, on stdout.
strip_block() {
  local text stripped
  read_local text
  strip_text "$text" stripped
  printf '%s' "$stripped"
}
# Line numbers (outside the block) of scripts/local.sh that assign NAME.
other_lines() {
  [[ -f "$LOCAL_SH" ]] || return 0
  awk -v b="$BLOCK_BEGIN" -v e="$BLOCK_END" -v n="$1" '
    $0 == b { inb = 1; next }
    $0 == e { inb = 0; next }
    !inb && $0 ~ ("^[[:space:]]*(export[[:space:]]+)?" n "=") { printf "%s%d", sep, NR; sep = ", " }' "$LOCAL_SH"
}
# Copies scripts/local.sh (it may hold TENSORFOLD_API_KEY or HF_TOKEN) to VARIANT_STATE, mode 600, and prints the copy's
# path; nothing when there is no scripts/local.sh yet. Every change keeps its own copy.
backup_local() {
  [[ -f "$LOCAL_SH" ]] || return 0
  local stamp dest i=0
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  (umask 077 && mkdir -p -- "$VARIANT_STATE")
  dest="$VARIANT_STATE/local.sh.$stamp"
  while [[ -e "$dest" ]]; do i=$(( i + 1 )); dest="$VARIANT_STATE/local.sh.$stamp.$i"; done
  (umask 077 && cp -- "$LOCAL_SH" "$dest")
  chmod 600 -- "$dest"
  printf '%s\n' "$dest"
}
# Writes CONTENT byte for byte as scripts/local.sh, keeping its mode (600 when new); empty CONTENT removes the file.
write_local() {
  local content=$1 tmp mode=600
  [[ ! -f "$LOCAL_SH" ]] || mode=$(stat -c %a -- "$LOCAL_SH")
  if [[ -z "$content" ]]; then rm -f -- "$LOCAL_SH"; return 0; fi
  tmp=$(mktemp "$LOCAL_SH.XXXXXX")
  printf '%s' "$content" > "$tmp"
  chmod "$mode" -- "$tmp"
  mv -f -- "$tmp" "$LOCAL_SH"
}
restore_local() { # restore_local BACKUP (empty: there was no scripts/local.sh)
  if [[ -n "$1" ]]; then cp -- "$1" "$LOCAL_SH"; else rm -f -- "$LOCAL_SH"; fi
}
# "set<TAB>value" when sourcing FILE the way config.sh sources scripts/local.sh sets NAME; nothing otherwise.
file_sets() { # file_sets NAME FILE
  # shellcheck disable=SC2016  # expanded by the inner bash
  env -i "${ORIG_ENV[@]}" bash -c 'source "$2" >/dev/null 2>&1 || true; [[ -z "${!1+set}" ]] || printf "set\t%s" "${!1}"' \
    _ "$1" "$2" 2>/dev/null || true
}
# Where the value ./start.sh takes for NAME comes from (config.sh: defaults < .env < scripts/local.sh < environment).
origin() {
  local key=$1 full rest tmp
  if in_env "$key"; then echo 'your environment (outranks scripts/local.sh)'; return 0; fi
  if [[ "${GLM_NO_LOCAL:-0}" != 1 && -f "$LOCAL_SH" ]]; then
    full=$(file_sets "$key" "$LOCAL_SH")
    if [[ -n "$full" ]]; then
      if [[ "$(block_state)" == ok ]]; then
        tmp=$(mktemp); strip_block > "$tmp"; rest=$(file_sets "$key" "$tmp"); rm -f -- "$tmp"
        if [[ "$rest" != "$full" ]]; then echo 'scripts/local.sh, the variant block'; return 0; fi
      fi
      echo 'scripts/local.sh (your own line)'; return 0
    fi
  fi
  if [[ "${GLM_NO_LOCAL:-0}" != 1 && -f "$REPO_ROOT/.env" ]] && grep -qE "^[[:space:]]*(export[[:space:]]+)?$key=" "$REPO_ROOT/.env"; then
    echo .env; return 0
  fi
  echo 'default (scripts/config.sh)'
}

# What ./start.sh will take after use or stock, and anything that outranks the block. report_layering use DIR NAME |
# report_layering stock.
report_layering() {
  local mode=$1 key lines vals i
  local -a keys=(MODEL_SOURCE MODEL_DIR SERVED_NAME) want=() got=()
  [[ "$mode" != use ]] || want=(local "$2" "$3")
  for key in "${keys[@]}"; do
    if in_env "$key"; then
      warn W_LAYER "$key=${!key} is exported in your environment, which outranks scripts/local.sh: ./start.sh takes it, not the block (unset $key)."
    fi
    lines=$(other_lines "$key")
    if [[ -n "$lines" && "$mode" == use ]]; then
      log "[I_LAYER] scripts/local.sh also sets $key outside the block (line $lines); the block comes after, so it wins."
    elif [[ -n "$lines" ]]; then
      warn W_LAYER "scripts/local.sh still sets $key on line $lines (your own line, left as it is)."
    fi
  done
  [[ "$DRY_RUN" != 1 ]] || return 0
  if ! vals=$(effective "${keys[@]}" TP 2>&1); then
    warn W_CONFIG "validate_config refuses the settings as they stand: $(tail -1 <<< "$vals")"
    return 0
  fi
  IFS='|' read -r -a got <<< "$vals"
  log "[I_VARIANT] ./start.sh will serve MODEL_SOURCE=${got[0]} MODEL_DIR=${got[1]} SERVED_NAME=${got[2]} (TP=${got[3]})."
  if [[ "$mode" == use ]]; then
    for i in 0 1 2; do
      [[ "${got[i]}" == "${want[i]}" ]] || warn W_LAYER "${keys[i]} comes out as ${got[i]}, not ${want[i]}: something outranks the block (above)."
    done
    [[ "${got[3]}" == 1 ]] || warn W_VARIANT "TP=${got[3]}: this path is written for one Spark. The worker reads WORKER_MODEL_DIR (default: the same path), so the variant has to be there too; untested."
  elif [[ "${got[0]}" == local ]]; then
    warn W_LAYER "MODEL_SOURCE is still local, from $(origin MODEL_SOURCE): ./start.sh serves ${got[1]}, not the published checkpoint."
  fi
}

# --- check ---------------------------------------------------------------------------------------------------------------
cmd_check() {
  local dir=$1 errs=0 warns=0 out errf desc overlay mtp0 report kind code text stock
  [[ -d "$dir" ]] || fail E_VARIANT "No such directory: $dir"
  dir=$(cd -- "$dir" && pwd -P)
  log "[I_VARIANT] Checking $dir for one Spark, read-only: config.json, the tokenizer files, the safetensors headers."
  # start.sh's own reading first (prepare.sh's inspect_model), as ./start.sh will run it on this directory.
  errf=$(mktemp)
  # shellcheck disable=SC2030,SC2031  # the subshell's own MODEL_DIR and MODEL_SOURCE, on purpose
  if out=$(MODEL_DIR=$dir; MODEL_SOURCE=local; DRY_RUN=0; inspect_model 2>"$errf" \
      && printf '%s\t%s\t%s' "$MODEL_DESC" "$NEEDS_OVERLAY" "$NEEDS_MTP_ZERO"); then
    IFS=$'\t' read -r desc overlay mtp0 <<< "$out"
    log "[I_MODEL] start.sh reads it as $desc$([[ "$overlay" != 1 ]] || echo ', with its config.json overlay')$([[ "$mtp0" != 1 ]] || echo ' (no MTP layer)')."
    if grep '^\[W_' "$errf" >&2; then warns=$(( warns + $(grep -c '^\[W_' "$errf") )); fi
  else
    warn E_MODEL "start.sh refuses it: $(sed 's/^\[[A-Z_]*\] //' "$errf" | tail -1)"
    errs=$(( errs + 1 ))
  fi
  rm -f -- "$errf"
  stock=$(stock_dir)
  [[ "$stock" != "$dir" ]] || log "[I_VARIANT] This is the stock checkpoint itself."
  report=$(python3 "$REPO_ROOT/scripts/variant.py" check "$dir" --stock "$stock" --repo "$REPO_ROOT" \
    --template "$REPO_ROOT/templates/glm-5.3-flash-vision.jinja" --start-sh "$REPO_ROOT/start.sh" \
    --reserve "$MEMORY_RESERVE_GIB" --tp "$TP" --vision "$VISION" --effort-line "$EFFORT_LINE" \
    --chat-template "$CHAT_TEMPLATE") || fail E_VARIANT "Cannot read $dir (scripts/variant.py failed)."
  while IFS=$'\t' read -r kind code text; do
    case "$kind" in
      I) log "[$code] $text" ;;
      W) warn "$code" "$text"; warns=$(( warns + 1 )) ;;
      E) warn "$code" "$text"; errs=$(( errs + 1 )) ;;
    esac
  done <<< "$report"
  (( errs == 0 )) || fail E_VARIANT "$dir: $errs problem(s) the engine or one Spark would refuse, $warns warning(s) (above)."
  log "[I_VARIANT] $dir passes, $warns warning(s). These are file checks: the first ./start.sh is what loads it on the GPU."
}

# --- use, stock, status --------------------------------------------------------------------------------------------------
cmd_use() {
  local dir=$1 name=${2:-} served block cur new backup vals
  [[ -d "$dir" ]] || fail E_VARIANT "No such directory: $dir"
  dir=$(cd -- "$dir" && pwd -P)
  [[ "$dir" != *:* && "$dir" != *,* && "$dir" != *$'\n'* ]] \
    || fail E_VARIANT "MODEL_DIR cannot hold colons, commas or newlines (docker -v and validate_config): $dir"
  [[ "${GLM_NO_LOCAL:-0}" != 1 ]] \
    || fail E_VARIANT 'GLM_NO_LOCAL=1 is set: config.sh then ignores scripts/local.sh and the block would do nothing. Unset it.'
  # The engine takes a served name (start.sh passes SERVED_NAME as --name; prepare.sh wants one word).
  name=${name:-$(basename -- "$dir")}
  name=$(printf '%s' "$name" | tr -c 'A-Za-z0-9._-' '-')
  if [[ "$name" == "$STOCK_NAME" || "$name" == "$STOCK_NAME"-* ]]; then served=$name; else served="$STOCK_NAME-$name"; fi
  log "[I_VARIANT] Serve $dir as model $served (SERVED_NAME, the engine's --name)."
  if ! (cmd_check "$dir"); then
    [[ "$VARIANT_FORCE" == 1 ]] || fail E_VARIANT "Not switching: check refuses $dir (VARIANT_FORCE=1 switches anyway)."
    warn W_VARIANT "VARIANT_FORCE=1: switching to a checkpoint check refuses."
  fi
  [[ "$(block_state)" != broken ]] \
    || fail E_VARIANT "$LOCAL_SH has a variant.sh block without its end line (or one inside another): fix it by hand."
  block=$(render_block "$dir" "$served")
  read_local cur
  strip_text "$cur" new
  # After the file's last byte: a newline, the block and its own final newline (strip_text undoes exactly this).
  new="${new:+$new$'\n'}$block"$'\n'
  if [[ "$new" == "$cur" ]]; then
    log "[I_VARIANT] scripts/local.sh already serves this variant: nothing to change."
  elif [[ "$DRY_RUN" == 1 ]]; then
    if [[ -f "$LOCAL_SH" ]]; then
      log "Would copy scripts/local.sh to $VARIANT_STATE/local.sh.<UTC time> and end it with (DRY_RUN=1: nothing written):"
    else
      log "Would create scripts/local.sh (mode 600) holding (DRY_RUN=1: nothing written):"
    fi
    indent <<< "$block"
  else
    backup=$(backup_local)
    write_local "$new"
    if ! vals=$(effective MODEL_SOURCE 2>&1); then
      restore_local "$backup"
      fail E_VARIANT "With the block, validate_config refuses the settings ($(tail -1 <<< "$vals")); scripts/local.sh is back as it was."
    fi
    log "[I_VARIANT] Wrote the block at the end of scripts/local.sh${backup:+ (the file before: $backup)}."
  fi
  report_layering use "$dir" "$served"
  log "Next: ./start.sh restart (./start.sh when nothing serves), then ask for model $served at http://<this Spark>:$PORT/v1."
}

cmd_stock() {
  local cur new backup vals
  [[ "${GLM_NO_LOCAL:-0}" != 1 ]] \
    || fail E_VARIANT 'GLM_NO_LOCAL=1 is set: config.sh then ignores scripts/local.sh. Unset it.'
  case "$(block_state)" in
    broken) fail E_VARIANT "$LOCAL_SH has a variant.sh block without its end line (or one inside another): fix it by hand." ;;
    none) log "[I_VARIANT] scripts/local.sh holds no variant block: nothing to take out." ;;
    ok)
      read_local cur
      strip_text "$cur" new
      if [[ "$DRY_RUN" == 1 ]]; then
        log "Would copy scripts/local.sh to $VARIANT_STATE/local.sh.<UTC time> and take out (DRY_RUN=1: nothing written):"
        awk -v b="$BLOCK_BEGIN" -v e="$BLOCK_END" '$0 == b { on = 1 } on { print } $0 == e { on = 0 }' "$LOCAL_SH" | indent
      else
        backup=$(backup_local)
        write_local "$new"
        if ! vals=$(effective MODEL_SOURCE 2>&1); then
          restore_local "$backup"
          fail E_VARIANT "Without the block, validate_config refuses the settings ($(tail -1 <<< "$vals")); scripts/local.sh is back as it was."
        fi
        log "[I_VARIANT] Took the block out of scripts/local.sh (the file before: $backup)$([[ -n "$new" ]] || echo '; nothing else was in it, so it is gone')."
      fi ;;
  esac
  report_layering stock
  if weights_ready "$DATA_DIR/model" "$STOCK_REVISION"; then
    log "[I_VARIANT] The published checkpoint is on disk ($DATA_DIR/model). Next: ./start.sh restart."
  else
    log "[I_VARIANT] The published checkpoint is not on disk yet: ./start.sh restart downloads it first (~95 GiB; start.sh wants MODEL_FREE_GIB=$MODEL_FREE_GIB GiB free)."
  fi
}

cmd_status() {
  local vals key i n newest
  local -a keys=(MODEL_SOURCE MODEL_DIR SERVED_NAME) got=()
  log "Variant status: scripts/local.sh $([[ -f "$LOCAL_SH" ]] && echo present || echo absent), variant block $(block_state)."
  if ! vals=$(effective "${keys[@]}" 2>&1); then
    warn W_CONFIG "validate_config refuses the settings as they stand: $(tail -1 <<< "$vals")"
    return 0
  fi
  IFS='|' read -r -a got <<< "$vals"
  for i in 0 1 2; do printf '  %-13s %s\n      from %s\n' "${keys[i]}" "${got[i]}" "$(origin "${keys[i]}")"; done
  if [[ "${got[0]}" == download ]]; then
    if weights_ready "${got[1]}" "$STOCK_REVISION"; then log "  The published checkpoint, on disk."
    else log "  The published checkpoint, not on disk yet (./start.sh downloads it)."; fi
  elif [[ -f "${got[1]}/.revision" && "$(cat -- "${got[1]}/.revision")" == "$STOCK_REVISION" ]]; then
    log "  The published checkpoint (its .revision), served as a local one."
  elif [[ -f "${got[1]}/config.json" ]]; then
    log "  Your own checkpoint: ./scripts/variant.sh check ${got[1]} tells whether the engine can load it."
  else
    warn W_VARIANT "MODEL_DIR=${got[1]} holds no config.json: ./start.sh would stop (E_MODEL)."
  fi
  key=$(stock_dir)
  log "  Stock checkpoint to compare with: ${key:-none on disk (VARIANT_STOCK_DIR=$VARIANT_STOCK_DIR)}."
  n=0; newest=''
  if [[ -d "$VARIANT_STATE" ]]; then
    n=$(find "$VARIANT_STATE" -maxdepth 1 -name 'local.sh.*' | wc -l)
    newest=$(find "$VARIANT_STATE" -maxdepth 1 -name 'local.sh.*' | LC_ALL=C sort | tail -1)
  fi
  log "  Backups of scripts/local.sh: $n${newest:+ (newest $newest)}."
}

# --- recipe and convert -------------------------------------------------------------------------------------------------
cmd_recipe() {
  local src=${1:-}
  [[ -n "$src" ]] || src=$(stock_dir)
  if [[ -n "$src" ]]; then
    [[ -d "$src" ]] || fail E_VARIANT "No such directory: $src"
    src=$(cd -- "$src" && pwd -P)
    python3 "$REPO_ROOT/scripts/variant.py" recipe "$src" || fail E_VARIANT "Cannot read the widths of $src."
  else
    warn W_RECIPE "No stock checkpoint at $VARIANT_STOCK_DIR: this recipe follows the README's description (non-expert widths unconfirmed)."
    python3 "$REPO_ROOT/scripts/variant.py" recipe-readme
  fi
}

# Set-up commands for exllamav3, printed and never run here (its README, "Option 4 - With pip"; cu130 for the Spark's
# CUDA 13 is a choice made here, and aarch64 torch wheels with sm_121 kernels are to check on the Spark).
exl3_setup() {
  local venv=${EXL3_PYTHON%/bin/python*}
  [[ "$venv" != "$EXL3_PYTHON" ]] || venv='<a venv for EXL3_PYTHON>'
  log "  git clone $EXL3_REPO $EXL3_DIR && git -C $EXL3_DIR checkout $EXL3_REF"
  log "  python3 -m venv $venv"
  log "  $EXL3_PYTHON -m pip install torch --index-url https://download.pytorch.org/whl/cu130"
  log "  $EXL3_PYTHON -m pip install -r $EXL3_DIR/requirements.txt"
  log "  (convert.py builds exllamav3's CUDA extension at first import: it needs nvcc; MAX_JOBS=4 keeps the build's memory down.)"
}

convert_notes() {
  log 'What each flag rests on (exllamav3 at EXL3_REF unless said otherwise; none of it was run on a Spark here):'
  log '  -rcp  per-tensor widths (doc/convert.md): the stock checkpoint'"'"'s own when it is on disk; else routed experts'
  log '        2.5 and the rest 6, since which tensors the stock keeps at 5 bits and which at 6 is not published (UNCONFIRMED).'
  log '  -cb   mul1, convert.py'"'"'s default: the stock checkpoint is mul1 (README) and the engine reads mcg or mul1 (patch 0055).'
  log '  -hb   lm_head bits: the stock'"'"'s, or EXL3_RECIPE'"'"'s own head_bits, else convert.py'"'"'s default 6 (the README:'
  log '        5/6-bit lm_head).'
  log '  -vb   16 keeps the vision tower bf16. convert.py would make GLM'"'"'s tower 6-bit by default (architecture/glm4v.py);'
  log '        whether the engine serves an EXL3 tower was not checked (UNCONFIRMED), so 16 unless the stock'"'"'s is EXL3.'
  log '  -mb   MTP layers: convert.py'"'"'s default 4, or the stock'"'"'s (they serve only with DRAFTER=mtp).'
  log '  --out_scales  exllamav3 folds output scales into svh and writes no .out_scales tensor (which the engine refuses);'
  log '        the stock'"'"'s setting when its config records one, else convert.py'"'"'s default (auto).'
  log '  --no_swap is left to convert.py, which turns it on by itself on integrated GPUs such as the GB10.'
  log '  If convert.py stops with "Recipe is missing bitrates for ...", exllamav3 quantizes tensors the stock keeps'
  log '  unquantized: add those key groups to a copy of the recipe (16 keeps a tensor unquantized), pass it as EXL3_RECIPE.'
  log '  Time: not measured here, on one GB10 or with -d 0,1,... on a rented multi-GPU box. Disk: the output, and as much'
  log '  again in the work dir. An interrupted run resumes: EXL3_RESUME=1 ./scripts/variant.sh convert IN OUT. convert.py'
  log '  takes --out_scales, -cb and -d from the command line even then, so the job'"'"'s own (its args.json) are passed again.'
}

# The free space convert needs: BYTES for the output and as much for the work dir (doc/convert.md), each on its
# filesystem (twice on one they share).
check_convert_disk() { # check_convert_disk BYTES OUT WORK
  local bytes=$1 path ancestor device free need
  local -A need_by=() free_by=()
  for path in "$2" "$3"; do
    ancestor=$path
    while [[ ! -e "$ancestor" ]]; do ancestor=$(dirname -- "$ancestor"); done
    read -r device free < <(df -Pk -- "$ancestor" | awk 'END { print $1, $4 }')
    [[ "$free" =~ ^[0-9]+$ ]] || fail E_DISK "Cannot read the free space for $path."
    need_by[$device]=$(( ${need_by[$device]:-0} + bytes / 1024 ))
    free_by[$device]=$free
  done
  for device in "${!need_by[@]}"; do
    need=${need_by[$device]}; free=${free_by[$device]}
    if (( free < need )); then
      [[ "$VARIANT_FORCE" == 1 ]] || fail E_DISK "The output and the work dir need about $(( need / 1048576 + 1 )) GiB on $device; it has $(( free / 1048576 )) GiB free (VARIANT_FORCE=1 tries anyway)."
      warn W_DISK "VARIANT_FORCE=1: $device has $(( free / 1048576 )) GiB free of the ~$(( need / 1048576 + 1 )) GiB needed."
    fi
  done
}

cmd_convert() {
  local in=$1 out=$2 work report kind code text est=0 errs=0 recipe_text recipe_src recipe_file meta stock
  local book head rhead mtp vision scales devices protected key head_ref
  local -a args=() runner=() extra=()
  [[ "$EXL3_RUNNER" =~ ^(venv|docker)$ ]] || fail E_CONFIG 'EXL3_RUNNER must be venv or docker.'
  [[ "$EXL3_RESUME" =~ ^[01]$ ]] || fail E_CONFIG 'EXL3_RESUME must be 0 or 1.'
  [[ -z "$EXL3_DEVICES" || "$EXL3_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail E_CONFIG 'EXL3_DEVICES must be GPU ids, comma-separated (e.g. 0,1,2,3).'
  for key in EXL3_HEAD_BITS EXL3_MTP_BITS; do
    [[ -z "${!key}" || "${!key}" =~ ^([1-8]|[123]\.5|16)$ ]] || fail E_CONFIG "$key must be 1-8, 1.5, 2.5, 3.5 (mul1) or 16 (convert.py)."
  done
  [[ -z "$EXL3_VISION_BITS" || "$EXL3_VISION_BITS" =~ ^([1-8]|16)$ ]] || fail E_CONFIG 'EXL3_VISION_BITS must be 1-8 or 16 (convert.py -vb).'
  [[ -d "$in" ]] || fail E_VARIANT "No such directory: $in"
  in=$(cd -- "$in" && pwd -P)
  out=$(realpath -m -- "$out")
  work=$(realpath -m -- "${EXL3_WORK_DIR:-${out%/}-work}")
  [[ "$out" != "$in" && "$out" != "$in"/* && "$in" != "$out"/* ]] \
    || fail E_VARIANT "OUT_DIR must lie outside MERGED_BF16_DIR and not hold it: convert.py overwrites OUT_DIR."
  [[ "$work" != "$in" && "$work" != "$in"/* && "$in" != "$work"/* && "$work" != "$out" && "$work" != "$out"/* && "$out" != "$work"/* ]] \
    || fail E_VARIANT "The work dir ($work) must lie apart from the input and the output (EXL3_WORK_DIR)."
  for protected in "$VARIANT_STOCK_DIR" "$MODEL_DIR" "$DATA_DIR/model"; do
    [[ "$out" != "$(realpath -m -- "$protected")" ]] || fail E_VARIANT "OUT_DIR is $protected, a checkpoint this recipe serves or downloads: pick a new directory."
  done
  if [[ "$EXL3_RESUME" == 0 ]]; then
    if [[ -d "$out" && -n "$(ls -A -- "$out")" ]]; then
      [[ "$VARIANT_FORCE" == 1 ]] || fail E_VARIANT "$out is not empty and convert.py overwrites OUT_DIR (doc/convert.md): pick a new directory (VARIANT_FORCE=1 overwrites)."
      warn W_VARIANT "VARIANT_FORCE=1: convert.py will overwrite $out."
    fi
    [[ ! -f "$work/args.json" ]] || fail E_VARIANT "$work holds an exllamav3 job already (args.json): EXL3_RESUME=1 resumes it, or set EXL3_WORK_DIR to a new directory."
  else
    [[ -f "$work/args.json" ]] || fail E_VARIANT "EXL3_RESUME=1, but $work holds no exllamav3 job (args.json) to resume."
  fi

  log "Convert $in (merged, unquantized) to EXL3 in $out with exllamav3's convert.py; work dir $work."
  report=$(python3 "$REPO_ROOT/scripts/variant.py" merged "$in") || fail E_VARIANT "Cannot read $in (scripts/variant.py failed)."
  while IFS=$'\t' read -r kind code text; do
    [[ "$code" != N_EST_BYTES ]] || { est=$text; continue; }
    case "$kind" in
      I) log "[$code] $text" ;;
      W) warn "$code" "$text" ;;
      E) warn "$code" "$text"; errs=$(( errs + 1 )) ;;
    esac
  done <<< "$report"
  (( errs == 0 )) || fail E_VARIANT "$in is not a merged GLM-5.3-Flash checkpoint convert.py can take ($errs problem(s) above)."

  if [[ -n "$EXL3_RECIPE" ]]; then
    EXL3_RECIPE=$(realpath -m -- "$EXL3_RECIPE")
    [[ -f "$EXL3_RECIPE" ]] || fail E_VARIANT "EXL3_RECIPE: no such file: $EXL3_RECIPE"
    recipe_text=$(cat -- "$EXL3_RECIPE"); recipe_src="your own (EXL3_RECIPE)"; recipe_file=$EXL3_RECIPE
  else
    stock=$(stock_dir)
    if [[ -n "$stock" ]]; then
      recipe_text=$(python3 "$REPO_ROOT/scripts/variant.py" recipe "$stock") || fail E_VARIANT "Cannot read the stock checkpoint's widths from $stock."
      recipe_src="the stock checkpoint's own widths, from $stock"
    else
      recipe_text=$(python3 "$REPO_ROOT/scripts/variant.py" recipe-readme)
      recipe_src="the README's description of the stock checkpoint, which is not on disk at $VARIANT_STOCK_DIR (non-expert widths UNCONFIRMED)"
    fi
    recipe_file="$VARIANT_STATE/recipe-$(basename -- "$out").yaml"
  fi
  meta=" $(sed -n 's/^# variant\.sh: //p' <<< "$recipe_text" | head -1) "
  field() { sed -n "s/.* $1=\([^ ]*\) .*/\1/p" <<< "$meta"; }
  book=$(field codebook); book=${book:-mul1}
  # The head: EXL3_HEAD_BITS, else the recipe's own top-level head_bits (convert.py's -hb outranks it, so the same
  # value is passed), else the stock's from the recipe's variant.sh line; with none of them -hb is left out and
  # convert.py takes its default, 6.
  rhead=$(sed -n 's/^head_bits:[[:space:]]*\([^[:space:]#]*\).*/\1/p' <<< "$recipe_text" | head -1)
  rhead=${rhead//[\"\']/}
  if [[ -n "$rhead" && -z "$EXL3_HEAD_BITS" ]] && ! [[ "$rhead" =~ ^(([1-8]|16)(\.0+)?|[123]\.50*)$ ]]; then
    fail E_VARIANT "The recipe's head_bits is $rhead: convert.py takes 1-8, 1.5, 2.5, 3.5 (mul1) or 16 (set EXL3_HEAD_BITS)."
  fi
  head=${EXL3_HEAD_BITS:-${rhead:-$(field head_bits)}}
  mtp=${EXL3_MTP_BITS:-$(field mtp_bits)}; [[ "$mtp" != none ]] || mtp=''
  vision=${EXL3_VISION_BITS:-$(field vision_bits)}; vision=${vision:-16}
  scales=$(field out_scales); [[ "$scales" =~ ^(auto|always|never)$ ]] || scales=''
  devices=$EXL3_DEVICES

  if [[ "$EXL3_RESUME" == 1 ]]; then
    # convert.py restores the job's widths, recipe and directories from WORK/args.json, but takes --out_scales,
    # -cb and -d from this command line (their defaults: auto, mul1, GPU 0) even on a resume (exllamav3 prepare()).
    # So the job's own values are passed again, read from its args.json; the rest of it would otherwise be
    # quantized in another mode than its first modules, with no warning.
    local rbook='' rscales='' rdevices=''
    errs=0
    report=$(python3 "$REPO_ROOT/scripts/variant.py" job "$work" --input "$in" --output "$out") \
      || fail E_VARIANT "Cannot read $work/args.json (scripts/variant.py failed)."
    while IFS=$'\t' read -r kind code text; do
      case "$code" in
        N_CODEBOOK) rbook=$text; continue ;;
        N_OUT_SCALES) rscales=$text; continue ;;
        N_DEVICES) rdevices=$text; continue ;;
      esac
      case "$kind" in
        I) log "[$code] $text" ;;
        W) warn "$code" "$text" ;;
        E) warn "$code" "$text"; errs=$(( errs + 1 )) ;;
      esac
    done <<< "$report"
    (( errs == 0 )) || fail E_VARIANT "Not resuming the job in $work ($errs problem(s) above)."
    args=(-w "$work" -r)
    [[ -z "$rbook" ]] || args+=(-cb "$rbook")
    [[ -z "$rscales" ]] || args+=(--out_scales "$rscales")
    devices=${devices:-$rdevices}
  else
    args=(-i "$in" -o "$out" -w "$work" -rcp "$recipe_file")
    [[ -z "$head" ]] || args+=(-hb "$head")
    [[ -z "$mtp" ]] || args+=(-mb "$mtp")
    args+=(-vb "$vision" -cb "$book")
    [[ -z "$scales" ]] || args+=(--out_scales "$scales")
  fi
  [[ -z "$devices" ]] || args+=(-d "$devices")
  read -r -a extra <<< "$EXL3_EXTRA_ARGS"
  args+=("${extra[@]}")
  if [[ "$EXL3_RUNNER" == venv ]]; then
    runner=("$EXL3_PYTHON" "$EXL3_DIR/convert.py")
  else
    [[ -n "$EXL3_IMAGE" ]] || fail E_CONFIG "EXL3_RUNNER=docker needs EXL3_IMAGE: an image with torch (a CUDA build for this machine) and exllamav3's requirements. None is named here because none was checked on a Spark."
    runner=(docker run --rm --gpus all --ipc=host --shm-size 16g --user "$(id -u):$(id -g)" -e "HOME=$work/home"
      -v "$in:$in:ro" -v "$out:$out" -v "$work:$work" -v "$EXL3_DIR:$EXL3_DIR:ro")
    [[ "$recipe_file" == "$work"/* ]] || runner+=(-v "$(dirname -- "$recipe_file"):$(dirname -- "$recipe_file"):ro")
    runner+=("$EXL3_IMAGE" python3 "$EXL3_DIR/convert.py")
  fi

  if [[ "$EXL3_RESUME" == 0 ]]; then
    log "[I_DISK] The output comes to about $(( est / 1073741824 + 1 )) GiB (the input's tensors at the recipe's widths: an estimate); the work dir needs as much again."
    if [[ -n "$EXL3_RECIPE" ]]; then
      log "Recipe: $recipe_src, $recipe_file:"
      if [[ "$meta" != "  " ]]; then
        log "  It carries a '# variant.sh:' line (from ./scripts/variant.sh recipe$([[ "$meta" != *' source=stock '* ]] || echo ', made from a stock checkpoint')): -cb, -mb, -vb and --out_scales follow it, as for the stock."
      else
        log "  It has no '# variant.sh:' line: -hb is its own head_bits (convert.py's 6 when it names none), -mb and --out_scales are left to convert.py (4, auto), -vb 16 keeps the vision tower bf16, -cb mul1."
      fi
    else
      log "Recipe: $recipe_src. $([[ "$DRY_RUN" == 1 ]] && echo 'It would be' || echo 'Written to') $recipe_file:"
    fi
    indent <<< "$recipe_text"
  fi
  log "exllamav3 at $EXL3_REF ($EXL3_RUNNER: $([[ "$EXL3_RUNNER" == venv ]] && echo "$EXL3_PYTHON, $EXL3_DIR" || echo "$EXL3_IMAGE")):"
  convert_notes
  if [[ "$DRY_RUN" == 1 ]]; then
    log 'Then:'
    plan "${runner[@]}" "${args[@]}"
    log "Then: ./scripts/variant.sh check $out, and ./scripts/variant.sh use $out NAME."
    return 0
  fi

  if [[ ! -f "$EXL3_DIR/convert.py" || ( "$EXL3_RUNNER" == venv && ! -x "$EXL3_PYTHON" ) ]]; then
    warn E_DEPENDENCY "exllamav3 is not set up (EXL3_DIR=$EXL3_DIR$([[ "$EXL3_RUNNER" != venv ]] || echo ", EXL3_PYTHON=$EXL3_PYTHON")). Once, by hand:"
    exl3_setup >&2
    exit 1
  fi
  if [[ -d "$EXL3_DIR/.git" ]] && command -v git >/dev/null; then
    head_ref=$(git -C "$EXL3_DIR" rev-parse HEAD 2>/dev/null || true)
    [[ -z "$head_ref" || "$head_ref" == "$EXL3_REF" ]] \
      || warn W_EXL3 "$EXL3_DIR is at ${head_ref:0:12}, not EXL3_REF ${EXL3_REF:0:12} where these flags were read: compare with python convert.py -h."
  fi
  [[ "$EXL3_RESUME" == 1 ]] || check_convert_disk "$est" "$out" "$work"
  if [[ -z "$EXL3_RECIPE" && "$EXL3_RESUME" == 0 ]]; then
    (umask 077 && mkdir -p -- "$VARIANT_STATE")
    printf '%s\n' "$recipe_text" > "$recipe_file"
  fi
  [[ "$EXL3_RUNNER" != docker ]] || mkdir -p -- "$out" "$work/home"
  log 'Running:'
  plan "${runner[@]}" "${args[@]}"
  "${runner[@]}" "${args[@]}" \
    || fail E_CONVERT "convert.py failed (its output above). It checkpoints every 120 s: EXL3_RESUME=1 ./scripts/variant.sh convert $in $out resumes."
  log "[I_VARIANT] convert.py finished: $out. Checking it:"
  (cmd_check "$out") || fail E_VARIANT "The converted checkpoint does not pass check (above)."
  log "Next: ./scripts/variant.sh use $out NAME, then ./start.sh restart."
}

case "${1:-}" in
  check) (( $# == 2 )) || usage; cmd_check "$2" ;;
  use) (( $# == 2 || $# == 3 )) || usage; cmd_use "$2" "${3:-}" ;;
  stock) (( $# == 1 )) || usage; cmd_stock ;;
  status) (( $# == 1 )) || usage; cmd_status ;;
  recipe) (( $# <= 2 )) || usage; cmd_recipe "${2:-}" ;;
  convert) (( $# == 3 )) || usage; cmd_convert "$2" "$3" ;;
  help|-h|--help) sed -n '2,11s/^# \{0,1\}//p' "$HERE/variant.sh" ;;
  *) usage ;;
esac
