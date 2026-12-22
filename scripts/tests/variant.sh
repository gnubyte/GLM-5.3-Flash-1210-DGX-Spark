#!/usr/bin/env bash
# scripts/variant.sh, serving your own EXL3 variant on one Spark. check on planted good and bad checkpoints (safetensors
# headers over zero bytes, a few KB each; sparse shards stand in for the large ones); use, stock and status on a copy of
# the recipe, with its own scripts/local.sh, .env and environment (the layering, the backups, idempotency, the restore
# after a refused config); recipe from a planted stock checkpoint; convert's plan (DRY_RUN=1) and a run against a
# stand-in convert.py. No network: curl, wget, git, hf, pip, ssh and docker are stubs that fail and leave a mark.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
fails=0
ok() { echo "variant: $1: pass"; }
no() { echo "variant: $1: FAIL ($2)" >&2; fails=1; }
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

# A copy of the recipe (never this checkout's own scripts/local.sh or .env), and the network stubs.
repo="$tmp/repo"
mkdir -p "$repo" "$tmp/bin" "$tmp/home"
cp -R start.sh scripts templates "$repo/"
rm -f -- "$repo/scripts/local.sh"
for cmd in curl wget git hf huggingface-cli pip pip3 ssh docker; do
  printf '#!/bin/sh\necho "%s $*" >> "%s/net.log"\nexit 1\n' "$cmd" "$tmp" > "$tmp/bin/$cmd"
  chmod +x "$tmp/bin/$cmd"
done
STUB_PATH="$tmp/bin:$PATH"

# --- planted checkpoints -----------------------------------------------------------------------------------------------
cat > "$tmp/plant.py" <<'PY'
"""plant.py KIND DIR [key=value ...]: a tiny GLM-5.3-Flash-shaped checkpoint. Tensors are header entries over zero
bytes (the file is truncated to length, so large ones are sparse). Kinds: exl3 (converted, the stock's layout) and
merged (unquantized bf16; fp8=merged: Periscope's lora merge on the block-FP8 release, fp8=base: that release itself;
not_convert=listed: modules_to_not_convert names the vision tower, as some FP8 releases do, with no merge report;
not_convert=empty: the merge report beside an empty modules_to_not_convert).
Options change one thing each, for the bad cases."""
import json, os, struct, sys

kind, d = sys.argv[1], sys.argv[2]
opt = dict(a.split("=", 1) for a in sys.argv[3:])
template = os.environ["TEMPLATE"]
os.makedirs(d, exist_ok=True)
SIZE = {"I16": 2, "I32": 4, "F16": 2, "BF16": 2, "F32": 4, "F8_E4M3": 1}


def write(path, tensors):
    header, off = {}, 0
    for name, dt, shape in tensors:
        n = SIZE[dt]
        for s in shape:
            n *= s
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        f.truncate(8 + len(h) + off - int(opt.get("short", 0)))


def exl3(key, k, n, k2, cb=opt.get("cb", "mul1")):
    if opt.get("mixcb") == "1" and key.endswith("layers.1.mlp.experts.1.down_proj"):
        cb = "mcg"  # one routed expert of layer 1 on another codebook than its layer's others
    t = [(key + ".trellis", "I16", [k // 16, n // 16, 8 * k2]), (key + ".suh", "F16", [k]), (key + ".svh", "F16", [n])]
    if opt.get("marker") != "none":
        t.append((f"{key}.{cb}", "I32", [1]))
    if opt.get("out_scales") == "1" and key.endswith("o_proj"):
        t.append((key + ".out_scales", "F16", [n]))
    return t


L = "model.language_model"
other_k2 = int(opt.get("other_k2", 12))
expert_k2 = int(opt.get("expert_k2", 5))
linears = [  # (key, K, N, width class)
    (f"{L}.layers.0.self_attn.q_a_proj", 128, 128, "five"), (f"{L}.layers.0.self_attn.o_proj", 128, 128, "other"),
    (f"{L}.layers.0.mlp.gate_proj", 128, 256, "other"), (f"{L}.layers.0.mlp.up_proj", 128, 256, "other"),
    (f"{L}.layers.0.mlp.down_proj", 256, 128, "other"), (f"{L}.layers.1.self_attn.o_proj", 128, 128, "other"),
    (f"{L}.layers.1.mlp.shared_experts.gate_proj", 128, 128, "other"),
    (f"{L}.layers.1.mlp.shared_experts.up_proj", 128, 128, "other"),
    (f"{L}.layers.1.mlp.shared_experts.down_proj", 128, 128, "other"),
    (f"{L}.layers.2.eh_proj", 256, 128, "mtp"), ("lm_head", 128, 256, "head"),
] + [(f"{L}.layers.1.mlp.experts.{e}.{p}", 128, 128, "expert") for e in range(2) for p in ("gate_proj", "up_proj", "down_proj")]
plain = [(f"{L}.embed_tokens.weight", "BF16", [256, 128]), (f"{L}.norm.weight", "BF16", [128]),
         (f"{L}.layers.1.mlp.gate.weight", "BF16", [2, 128]), ("model.visual.blocks.0.attn.qkv.weight", "BF16", [384, 128])]
width = {"five": 10, "other": other_k2, "mtp": 8, "head": 12, "expert": expert_k2}
tensors = list(plain)
for key, k, n, cls in linears:
    if kind == "exl3":  # odd=1: one tensor at a width of its own (layer 1's o_proj at 5 bits, layer 0's at 6)
        tensors += exl3(key, k, n, 10 if opt.get("odd") == "1" and key.endswith("layers.1.self_attn.o_proj") else width[cls])
    elif opt.get("fp8") and not (opt["fp8"] == "merged" and key.endswith("self_attn.o_proj")):
        # block FP8 as Z.AI ships it: the weight and a 128 x 128 grid of float32 scales (lora merge copies these as
        # they are; the o_proj ones are the tensors the adapter touched, written in bf16 without a scale)
        tensors += [(key + ".weight", "F8_E4M3", [n, k]), (key + ".weight_scale_inv", "F32", [-(-n // 128), -(-k // 128)])]
    else:
        tensors.append((key + ".weight", "BF16", [n, k]))
        if opt.get("lora") == "1" and cls == "other":
            tensors.append((key + ".lora_A.weight", "BF16", [8, k]))
write(os.path.join(d, "model-00001-of-00002.safetensors"), tensors)
big = float(opt.get("big_gib", 0))
if big:  # one sparse routed expert of that many GiB: [16384, N, 40] int16, 80 bytes a [16384 x N] cell
    n = int(big * 2**30 / 80 / 16384)
    assert n * 16384 * 80 == big * 2**30, "big_gib must make a whole N"
    write(os.path.join(d, "model-00002-of-00002.safetensors"),
          [(f"{L}.layers.1.mlp.experts.9.down_proj.trellis", "I16", [16384, n, 40]),
           (f"{L}.layers.1.mlp.experts.9.down_proj.mul1", "I32", [1])])
cfg = {"architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
       "text_config": {"num_hidden_layers": 2, "num_nextn_predict_layers": 1, "hidden_size": 128},
       "vision_config": {"depth": 1}}
if kind == "exl3":
    cfg["quantization_config"] = {"quant_method": "exl3", "version": "1.7.5", "bits": float(opt.get("bits", 2.56)),
                                  "head_bits": 6, "codebook": opt.get("cb", "mul1"), "out_scales": "auto", "mtp_bits": 4}
if opt.get("fp8"):
    cfg["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                  "weight_block_size": [128, 128]}
if opt.get("fp8") == "merged":  # what lora merge writes: the merged modules listed, and its report beside them
    cfg["quantization_config"]["modules_to_not_convert"] = [f"{L}.layers.{i}.self_attn.o_proj" for i in (0, 1)]
    json.dump({"format": "periscope-lora-merge/1"}, open(os.path.join(d, "periscope-merge.json"), "w"))
if opt.get("not_convert") == "listed":  # a release that keeps its vision tower unquantized and says so
    cfg["quantization_config"]["modules_to_not_convert"] = ["model.visual"]
elif opt.get("not_convert") == "empty":
    cfg["quantization_config"]["modules_to_not_convert"] = []
if opt.get("config") != "none":
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=2)
specials = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>",
            "<|begin_of_image|>", "<|image|>", "<|end_of_image|>", "<|begin_of_video|>", "<|video|>", "<|end_of_video|>",
            "<|endoftext|>"]
specials = [s for s in specials if s != opt.get("drop_token")]
if opt.get("tokenizer") != "none":
    json.dump({"added_tokens": [{"id": 1000 + i, "content": s, "special": True} for i, s in enumerate(specials)],
               "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}, open(os.path.join(d, "tokenizer.json"), "w"))
json.dump({"tokenizer_class": "PreTrainedTokenizerFast"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
if opt.get("generation") != "none":
    json.dump({"eos_token_id": [1014, 1004, 1005]}, open(os.path.join(d, "generation_config.json"), "w"))
text = open(template, encoding="utf-8").read()
if opt.get("template") == "changed":
    text = text.rstrip("\n") + "\n{#- trained with a template of my own -#}\n"
elif opt.get("template") == "noeffort":
    text = "\n".join(line for line in text.splitlines() if "set effective_reasoning_effort" not in line) + "\n"
open(os.path.join(d, "chat_template.jinja"), "w", encoding="utf-8").write(text)
PY
export TEMPLATE="$repo/templates/glm-5.3-flash-vision.jinja"
plant() { python3 "$tmp/plant.py" "$@"; }
M="$tmp/models"
plant exl3 "$M/stock"
plant exl3 "$M/stock-odd" odd=1
plant exl3 "$M/good"
plant exl3 "$M/good2"
plant merged "$M/merged"
plant exl3 "$M/noconfig" config=none
plant exl3 "$M/inst3" cb=3inst
plant exl3 "$M/outscales" out_scales=1
plant exl3 "$M/nomarker" marker=none
plant exl3 "$M/mcghalf" cb=mcg
plant exl3 "$M/dequant" other_k2=8
plant exl3 "$M/notok" tokenizer=none
plant exl3 "$M/noobs" drop_token='<|observation|>'
plant exl3 "$M/mytemplate" template=changed
plant exl3 "$M/noeffort" template=noeffort
plant exl3 "$M/bits9" bits=9
plant exl3 "$M/short" short=100
plant exl3 "$M/huge" big_gib=150
plant exl3 "$M/tight" big_gib=96.25
plant merged "$M/lora" lora=1
plant exl3 "$M/mixcb" expert_k2=4 mixcb=1
plant merged "$M/nogen" generation=none
plant merged "$M/merged-fp8" fp8=merged
plant merged "$M/fp8-base" fp8=base
plant merged "$M/fp8-base-listed" fp8=base not_convert=listed
plant merged "$M/fp8-merged-empty" fp8=merged not_convert=empty

# v [VAR=value]... -- ARGS: scripts/variant.sh in the copy, with only these in its environment. Output in $out, status
# in $rc.
v() {
  local -a env=()
  while [[ "$1" != -- ]]; do env+=("$1"); shift; done
  shift
  rc=0
  out=$(env -i PATH="$STUB_PATH" HOME="$tmp/home" DATA_DIR="$tmp/data" VARIANT_STOCK_DIR="$M/stock" "${env[@]}" \
    bash "$repo/scripts/variant.sh" "$@" 2>&1) || rc=$?
}
# cfg NAME...: the values ./start.sh in the copy would take (config.sh with its local.sh and .env), '|'-separated.
cfg() {
  # shellcheck disable=SC2016  # expanded by the inner bash
  env -i PATH="$STUB_PATH" HOME="$tmp/home" DATA_DIR="$tmp/data" bash -c '
    source "$1/scripts/config.sh"; shift; o=""; for n in "$@"; do o+="${!n}|"; done; printf "%s\n" "${o%|}"' _ "$repo" "$@"
}
has() { grep -qF -- "$1" <<< "$out"; }
expect_check() { # expect_check <name> <pass|refuse> <text that must appear> [VAR=value]... -- DIR
  local name=$1 want=$2 text=$3
  shift 3
  v "$@"
  if [[ "$want" == pass ]] && (( rc == 0 )) && has "$text"; then ok "check: $name"
  elif [[ "$want" == refuse ]] && (( rc != 0 )) && has "$text" && has '[E_VARIANT]'; then ok "check: $name"
  else no "check: $name" "rc=$rc, want $want with [$text]; $(tail -3 <<< "$out" | tr '\n' ' ')"; fi
}

# --- check -----------------------------------------------------------------------------------------------------------------
v -- check "$M/good"
if (( rc == 0 )) && has 'passes, 0 warning(s)' && has '[I_MODEL] start.sh reads it as good: EXL3 2.56-bit experts, mul1 codebook, vision' \
  && has 'routed experts: 2.5 bpw x 6' && has '10 load natively' && has "chat_template.jinja is the stock checkpoint's" \
  && has "tokenizer.json is the stock checkpoint's" && has '[I_MEMORY]' && has 'special tokens the served template writes'; then
  ok 'check: a converted checkpoint in the stock layout passes with no warning'
else no 'check: good' "rc=$rc; $out"; fi
expect_check 'no config.json' refuse 'MODEL_DIR has no config.json' -- check "$M/noconfig"
expect_check 'an unquantized (merged bf16) checkpoint' refuse 'no quantization_config' -- check "$M/merged"
v -- check "$M/merged"
if (( rc != 0 )) && has 'no quantization_config: not converted yet (a merged bf16 GLM-5.3-Flash is ~640 GB)' \
  && ! has 'FP8'; then ok 'check: an unquantized checkpoint is called bf16, with no FP8 size'
else no 'check: merged bf16 wording' "rc=$rc; $out"; fi
for case in merged-fp8 fp8-base; do
  v -- check "$M/$case"
  if (( rc != 0 )) && has "quant_method 'fp8': block FP8 (a merge on the FP8 release, or the release itself), not converted yet" \
    && has '[E_VARIANT]' && ! has 'codebook None' && ! has 'no quantization_config'; then
    ok "check: block FP8 ($case) is refused as not converted yet, with no codebook error"
  else no "check: $case" "rc=$rc; $out"; fi
done
expect_check 'codebook 3inst' refuse "codebook '3inst'" -- check "$M/inst3"
expect_check 'an .out_scales tensor' refuse '*.out_scales tensor(s)' -- check "$M/outscales"
expect_check 'a trellis without its codebook marker' refuse 'no .mcg or .mul1 marker tensor' -- check "$M/nomarker"
expect_check 'half-bit experts on mcg' refuse 'a half-bit width on the mcg codebook' -- check "$M/mcghalf"
expect_check 'bits 9' refuse 'quantization_config.bits 9' -- check "$M/bits9"
expect_check 'a truncated shard' refuse 'truncated: its tensors end at byte' -- check "$M/short"
expect_check 'no tokenizer.json' refuse 'no tokenizer.json' -- check "$M/notok"
expect_check 'non-expert linears at 4 bits are dequantized (a warning)' pass 'dequantizes them to bf16 at load' -- check "$M/dequant"
expect_check 'a missing special token (a warning)' pass 'tokenizer.json lacks <|observation|>' -- check "$M/noobs"
expect_check 'a template of its own (a warning)' pass "differs from the stock checkpoint's in 1 line(s)" -- check "$M/mytemplate"
expect_check 'VISION=0 without the effort line' refuse 'lacks the effort line start.sh rewrites' VISION=0 -- check "$M/noeffort"
expect_check 'VISION=1 serves the vision template (no effort line needed)' pass 'passes' -- check "$M/noeffort"
expect_check '150 GiB does not fit one Spark' refuse 'it does not fit one Spark' -- check "$M/huge"
expect_check '96.25 GiB leaves a small KV pool (a warning)' pass '[W_MEMORY]' -- check "$M/tight"
expect_check "one layer's routed experts on two codebooks" refuse "routed experts of 1 layer(s) mix codebooks (layer 1: {'mul1': 5, 'mcg': 1})" -- check "$M/mixcb"
v MEMORY_RESERVE_GIB=4.5 -- check "$M/tight"
if (( rc == 0 )) && has '[I_MEMORY]' && has 'MEMORY_RESERVE_GIB=4.5' && ! has '[W_MEMORY]'; then
  ok 'check: MEMORY_RESERVE_GIB=4.5 leaves 96.25 GiB its room'
else no 'check: reserve 4.5' "rc=$rc; $(grep MEMORY <<< "$out")"; fi
v VARIANT_STOCK_DIR="$tmp/nowhere" -- check "$M/good"
if (( rc == 0 )) && has 'could not be compared with the stock checkpoint'; then ok 'check: no stock on disk: the template is not compared, and it says so'
else no 'check: no stock' "rc=$rc; $out"; fi

# --- use, stock, status -------------------------------------------------------------------------------------------------
LOCAL="$repo/scripts/local.sh"
STATE="$repo/.state/variant"
backups() { find "$STATE" -maxdepth 1 -name 'local.sh.*' 2>/dev/null | wc -l; }
sum() { if [[ -f "$1" ]]; then sha256sum < "$1"; else echo absent; fi; }
good=$(cd "$M/good" && pwd -P)

v DRY_RUN=1 -- use "$M/good" mine
if (( rc == 0 )) && has 'DRY_RUN=1: nothing written' && has "MODEL_DIR=$good" && [[ ! -e "$LOCAL" && ! -e "$STATE" ]]; then
  ok 'use: DRY_RUN=1 prints the block and writes nothing'
else no 'use: DRY_RUN=1' "rc=$rc; $out"; fi
v -- use "$M/good" mine
if (( rc == 0 )) && [[ "$(cfg MODEL_SOURCE MODEL_DIR SERVED_NAME)" == "local|$good|GLM-5.3-Flash-mine" ]] \
  && [[ "$(stat -c %a "$LOCAL")" == 600 && "$(backups)" == 0 ]] && has "./start.sh will serve MODEL_SOURCE=local MODEL_DIR=$good SERVED_NAME=GLM-5.3-Flash-mine"; then
  ok 'use: a new scripts/local.sh (mode 600) serves the variant as GLM-5.3-Flash-mine'
else no 'use: new local.sh' "rc=$rc; cfg $(cfg MODEL_SOURCE MODEL_DIR SERVED_NAME); $out"; fi
before=$(sum "$LOCAL")
v -- use "$M/good" mine
if (( rc == 0 )) && has 'nothing to change' && [[ "$(sum "$LOCAL")" == "$before" && "$(backups)" == 0 ]]; then
  ok 'use: the same variant twice changes nothing and keeps no backup'
else no 'use: idempotent' "rc=$rc; $out"; fi
v -- stock
if (( rc == 0 )) && [[ ! -e "$LOCAL" && "$(backups)" == 1 ]] && [[ "$(cfg MODEL_SOURCE SERVED_NAME)" == 'download|GLM-5.3-Flash' ]] \
  && has 'nothing else was in it, so it is gone' && has 'downloads it first'; then
  ok 'stock: a local.sh holding only the block goes; the stock checkpoint and name come back'
else no 'stock: only block' "rc=$rc; $out"; fi
rm -rf -- "$STATE"

# A local.sh of your own: kept line for line, backed up before each change.
printf '%s\n' '# my Spark' 'PARALLEL=2' 'MODEL_DIR=/old/place' 'TENSORFOLD_API_KEY=not-a-real-key' > "$LOCAL"
chmod 640 "$LOCAL"
cp "$LOCAL" "$tmp/mine.orig"
v -- use "$M/good" mine
first=$(find "$STATE" -maxdepth 1 -name 'local.sh.*' 2>/dev/null | head -1)
if (( rc == 0 )) && [[ "$(backups)" == 1 ]] && cmp -s "$first" "$tmp/mine.orig" && [[ "$(stat -c %a "$first")" == 600 ]] \
  && [[ "$(head -4 "$LOCAL")" == "$(cat "$tmp/mine.orig")" && "$(stat -c %a "$LOCAL")" == 640 ]] \
  && [[ "$(cfg PARALLEL MODEL_DIR SERVED_NAME)" == "2|$good|GLM-5.3-Flash-mine" ]] \
  && has 'also sets MODEL_DIR outside the block (line 3); the block comes after, so it wins'; then
  ok 'use: your own lines stay as they were, the old file is backed up (600), the block after them wins'
else no 'use: own lines' "rc=$rc; backups $(backups); cfg $(cfg PARALLEL MODEL_DIR SERVED_NAME); $out"; fi
v -- use "$M/good2" other
good2=$(cd "$M/good2" && pwd -P)
if (( rc == 0 )) && [[ "$(grep -c 'variant.sh: your own variant' "$LOCAL")" == 1 && "$(backups)" == 2 ]] \
  && [[ "$(cfg MODEL_DIR SERVED_NAME)" == "$good2|GLM-5.3-Flash-other" ]]; then
  ok 'use: another variant replaces the block (one block, one more backup)'
else no 'use: switch' "rc=$rc; $(cat "$LOCAL")"; fi
v -- status
if (( rc == 0 )) && has 'variant block ok' && has 'from scripts/local.sh, the variant block' && has 'Backups of scripts/local.sh: 2' \
  && has "Your own checkpoint: ./scripts/variant.sh check $good2"; then
  ok 'status: the values, where each comes from, the backups'
else no 'status' "rc=$rc; $out"; fi
v -- stock
if (( rc == 0 )) && cmp -s "$LOCAL" "$tmp/mine.orig" && [[ "$(backups)" == 3 ]] \
  && [[ "$(cfg MODEL_SOURCE MODEL_DIR SERVED_NAME)" == 'download|/old/place|GLM-5.3-Flash' ]] && has 'still sets MODEL_DIR on line 3'; then
  ok 'stock: the file is byte for byte yours again, and your own MODEL_DIR line is pointed out'
else no 'stock: own lines' "rc=$rc; $(diff "$LOCAL" "$tmp/mine.orig" || true); $out"; fi
v -- stock
if (( rc == 0 )) && has 'nothing to take out' && [[ "$(backups)" == 3 ]]; then ok 'stock: twice changes nothing'
else no 'stock: idempotent' "rc=$rc; $out"; fi

# DRY_RUN is 0 or 1, as start.sh's validate_config has it: anything else is refused before anything is written.
before=$(sum "$LOCAL")
for dr in true yes 2; do
  v DRY_RUN="$dr" -- use "$M/good" mine
  if (( rc != 0 )) && has '[E_CONFIG] DRY_RUN must be 0 or 1.' && ! has 'Checking' && [[ "$(sum "$LOCAL")" == "$before" && "$(backups)" == 3 ]]; then
    ok "use: DRY_RUN=$dr is refused before anything is read or written"
  else no "use: DRY_RUN=$dr" "rc=$rc; backups $(backups); $out"; fi
done
v DRY_RUN=true -- stock
if (( rc != 0 )) && has 'DRY_RUN must be 0 or 1.' && [[ "$(sum "$LOCAL")" == "$before" ]]; then ok 'stock: DRY_RUN=true is refused'
else no 'stock: DRY_RUN=true' "rc=$rc; $out"; fi
v VARIANT_FORCE=yes -- use "$M/noconfig" x
if (( rc != 0 )) && has 'VARIANT_FORCE must be 0 or 1.' && [[ "$(sum "$LOCAL")" == "$before" ]]; then ok 'use: VARIANT_FORCE=yes is refused, not read as 0'
else no 'use: VARIANT_FORCE=yes' "rc=$rc; $out"; fi

# Byte for byte: a file without a final newline, and one ending in blank lines, come back exactly after use + stock;
# use keeps them as they were before the block.
for shape in nonl blanks onlyblanks; do
  case "$shape" in
    nonl) printf 'A=1' > "$LOCAL" ;;
    blanks) printf 'A=1\n\n\n' > "$LOCAL" ;;
    onlyblanks) printf '\n\n' > "$LOCAL" ;;
  esac
  cp "$LOCAL" "$tmp/shape.orig"
  v -- use "$M/good" mine
  rc_use=$rc
  head -c "$(stat -c %s "$tmp/shape.orig")" "$LOCAL" > "$tmp/shape.head"
  before_twice=$(sum "$LOCAL")
  v -- use "$M/good" mine
  twice=$( (( rc == 0 )) && has 'nothing to change' && [[ "$(sum "$LOCAL")" == "$before_twice" ]] && echo yes || echo no)
  v -- stock
  if (( rc_use == 0 && rc == 0 )) && [[ "$twice" == yes ]] && cmp -s "$tmp/shape.head" "$tmp/shape.orig" && cmp -s "$LOCAL" "$tmp/shape.orig" \
    && [[ "$(cfg MODEL_SOURCE)" == download ]]; then
    ok "use + stock: a local.sh with $shape comes back byte for byte"
  else no "use + stock: $shape" "rc=$rc_use/$rc twice=$twice; $(od -c "$LOCAL" | head -3 | tr '\n' ' ')"; fi
done
rm -rf -- "$STATE"
printf '%s\n' '# my Spark' 'PARALLEL=2' 'MODEL_DIR=/old/place' 'TENSORFOLD_API_KEY=not-a-real-key' > "$LOCAL"

# Layering: the environment outranks local.sh, local.sh outranks .env (config.sh).
v MODEL_DIR="$tmp/elsewhere" -- use "$M/good" mine
if (( rc == 0 )) && has "[W_LAYER] MODEL_DIR=$tmp/elsewhere is exported in your environment" \
  && has "MODEL_DIR comes out as $tmp/elsewhere, not $good"; then
  ok 'use: an exported MODEL_DIR outranks the block, and use says so'
else no 'use: env outranks' "rc=$rc; $out"; fi
printf '%s\n' 'MODEL_SOURCE=download' 'SERVED_NAME=FromDotEnv' > "$repo/.env"
if [[ "$(cfg MODEL_SOURCE SERVED_NAME)" == 'local|GLM-5.3-Flash-mine' ]]; then ok 'layering: the block in local.sh outranks .env'
else no 'layering: local.sh over .env' "$(cfg MODEL_SOURCE SERVED_NAME)"; fi
v -- stock
v -- status
if [[ "$(cfg MODEL_SOURCE SERVED_NAME)" == 'download|FromDotEnv' ]] && has 'from .env'; then
  ok 'layering: without the block, .env speaks again (status: from .env)'
else no 'layering: .env after stock' "$(cfg MODEL_SOURCE SERVED_NAME); $out"; fi
rm -f -- "$repo/.env"

# Refusals leave local.sh as it was.
before=$(sum "$LOCAL")
v -- use "$M/noconfig" x
if (( rc != 0 )) && has 'Not switching: check refuses' && [[ "$(sum "$LOCAL")" == "$before" ]]; then ok 'use: a checkpoint check refuses is not switched to'
else no 'use: refused' "rc=$rc; $out"; fi
printf 'ABLIT=1\n' >> "$LOCAL"
before=$(sum "$LOCAL")
v -- use "$M/good" mine
if (( rc != 0 )) && has 'validate_config refuses the settings' && has 'is back as it was' && [[ "$(sum "$LOCAL")" == "$before" ]]; then
  ok 'use: settings validate_config refuses (ABLIT=1 with a local checkpoint) are rolled back'
else no 'use: rollback' "rc=$rc; $out"; fi
printf '%s\n' '# >>> scripts/variant.sh: your own variant (./scripts/variant.sh stock takes this block out) >>>' 'MODEL_SOURCE=local' > "$LOCAL"
before=$(sum "$LOCAL")
v -- use "$M/good" mine
if (( rc != 0 )) && has 'without its end line' && [[ "$(sum "$LOCAL")" == "$before" ]]; then ok 'use: a block without its end line is left for you to fix'
else no 'use: broken block' "rc=$rc; $out"; fi
rm -f -- "$LOCAL"
v -- use "$M/good" GLM-5.3-Flash
if (( rc == 0 )) && [[ "$(cfg SERVED_NAME)" == GLM-5.3-Flash ]]; then ok 'use: NAME GLM-5.3-Flash keeps the stock name for clients that expect it'
else no 'use: stock name' "rc=$rc; $(cfg SERVED_NAME)"; fi
v -- stock

# --- recipe ------------------------------------------------------------------------------------------------------------------
cat > "$tmp/verify_recipe.py" <<'PY'
import fnmatch, glob, json, re, struct, sys
lines = open(sys.argv[1]).read().splitlines()
meta = next(l for l in lines if l.startswith("# variant.sh: "))
assert "source=stock codebook=mul1 head_bits=6 mtp_bits=4 vision_bits=16 out_scales=auto" in meta, meta
assert "head_bits: 6" in lines
entries = []
for l in lines[lines.index("tensors:") + 1:]:
    k, v = l.strip().rsplit(": ", 1)
    entries.append((json.loads(k), float(v)))
want = {}
for shard in glob.glob(sys.argv[2] + "/*.safetensors"):
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for name, e in json.loads(f.read(n)).items():
            if name.endswith(".trellis") and name != "lm_head.trellis" and ".layers.2." not in name:
                want[name[:-8]] = e["shape"][2] / 16
for key, bits in want.items():  # exllamav3's resolution: the last entry that matches (an exact key or a pattern) wins
    got = [v for k, v in entries if (fnmatch.fnmatchcase(key, k) if any(c in k for c in "*?[") else k == key)]
    assert got and got[-1] == bits, (key, got, bits)
for k, _ in entries:
    assert any(fnmatch.fnmatchcase(key, k) for key in want), k
assert any("*" in k for k, _ in entries), entries
PY
v -- recipe "$M/stock"
printf '%s\n' "$out" > "$tmp/recipe.yaml"
if (( rc == 0 )) && python3 "$tmp/verify_recipe.py" "$tmp/recipe.yaml" "$M/stock"; then
  ok 'recipe: copies every stock tensor width (exllamav3 resolution), head 6, MTP 4, vision bf16'
else no 'recipe: from stock' "rc=$rc; $out"; fi
v -- recipe "$M/stock-odd"
printf '%s\n' "$out" > "$tmp/recipe-odd.yaml"
if (( rc == 0 )) && python3 "$tmp/verify_recipe.py" "$tmp/recipe-odd.yaml" "$M/stock-odd" \
  && has '"model.language_model.layers.1.self_attn.o_proj": 5'; then
  ok 'recipe: a tensor at a width of its own comes after the patterns, as an exact key that overrides them'
else no 'recipe: odd width' "rc=$rc; $out"; fi
v VARIANT_STOCK_DIR="$tmp/nowhere" -- recipe
if (( rc == 0 )) && has '[W_RECIPE]' && has '"*.mlp.experts.*": 2.5' && has '"*": 6' && has 'UNCONFIRMED'; then
  ok "recipe: without the stock on disk, the README's description, marked unconfirmed"
else no 'recipe: readme' "rc=$rc; $out"; fi

# --- convert -----------------------------------------------------------------------------------------------------------------
merged=$(cd "$M/merged" && pwd -P)
v DRY_RUN=1 -- convert "$M/merged" "$tmp/out/mine-exl3"
if (( rc == 0 )) && has "convert.py -i $merged -o $tmp/out/mine-exl3 -w $tmp/out/mine-exl3-work -rcp $repo/.state/variant/recipe-mine-exl3.yaml -hb 6 -mb 4 -vb 16 -cb mul1 --out_scales auto" \
  && has "Recipe: the stock checkpoint's own widths" && has 'It would be' && [[ ! -e "$tmp/out" && ! -e "$STATE/recipe-mine-exl3.yaml" ]]; then
  ok 'convert: DRY_RUN=1 plans convert.py with the stock widths and writes nothing'
else no 'convert: plan from stock' "rc=$rc; $out"; fi
v DRY_RUN=1 VARIANT_STOCK_DIR="$tmp/nowhere" EXL3_DEVICES=0,1,2,3 -- convert "$M/merged" "$tmp/out/mine-exl3"
if (( rc == 0 )) && has "-rcp $repo/.state/variant/recipe-mine-exl3.yaml -hb 6 -mb 4 -vb 16 -cb mul1 -d 0,1,2,3" \
  && [[ "$(grep -F 'convert.py -i' <<< "$out")" != *--out_scales* ]] && has '"*.mlp.experts.*": 2.5' && has 'UNCONFIRMED'; then
  ok "convert: without the stock, the README recipe and convert.py's own output-scale default; -d for a multi-GPU box"
else no 'convert: plan from README' "rc=$rc; $out"; fi
v DRY_RUN=1 EXL3_RUNNER=docker -- convert "$M/merged" "$tmp/out/a"
if (( rc != 0 )) && has 'EXL3_RUNNER=docker needs EXL3_IMAGE'; then ok 'convert: docker without an image is refused, not guessed'
else no 'convert: docker no image' "rc=$rc; $out"; fi
v DRY_RUN=1 EXL3_RUNNER=docker EXL3_IMAGE=example/exl3:test -- convert "$M/merged" "$tmp/out/a"
if (( rc == 0 )) && has 'docker run --rm --gpus all' && has "example/exl3:test python3 $tmp/data/exllamav3/convert.py -i $merged"; then
  ok 'convert: docker runs the same convert.py inside EXL3_IMAGE'
else no 'convert: docker' "rc=$rc; $out"; fi
v DRY_RUN=1 -- convert "$M/good" "$tmp/out/b"
if (( rc != 0 )) && has 'already EXL3'; then ok 'convert: an EXL3 input is refused'; else no 'convert: EXL3 input' "rc=$rc; $out"; fi
v DRY_RUN=1 -- convert "$M/lora" "$tmp/out/b"
if (( rc != 0 )) && has 'LoRA tensor(s)'; then ok 'convert: an unmerged checkpoint (LoRA tensors) is refused'; else no 'convert: lora' "rc=$rc; $out"; fi
mkdir -p "$tmp/full" && touch "$tmp/full/keep"
v DRY_RUN=1 -- convert "$M/merged" "$tmp/full"
if (( rc != 0 )) && has 'is not empty and convert.py overwrites OUT_DIR'; then ok 'convert: a non-empty OUT_DIR is refused'
else no 'convert: non-empty out' "rc=$rc; $out"; fi
v DRY_RUN=1 -- convert "$M/merged" "$M/stock"
if (( rc != 0 )) && has 'a checkpoint this recipe serves or downloads'; then ok 'convert: never into the stock checkpoint'
else no 'convert: into stock' "rc=$rc; $out"; fi
# A job as exllamav3's prepare() saves it in WORK/args.json (the keys read here), started with --out_scales never.
mkdir -p "$tmp/job-work"
job() { # job OUT_SCALES CODEBOOK DEVICES [OUT_DIR]
  printf '{"work_dir": "%s", "in_dir": "%s", "out_dir": "%s", "head_bits": 6, "mtp_bits": 4, "codebook": "%s", "devices": "%s", "recipe": "%s", "apply_out_scales": %s, "out_scales_hessian": false}\n' \
    "$tmp/job-work" "$merged" "${4:-$tmp/out/c}" "$2" "$3" "$repo/.state/variant/recipe-c.yaml" "$1" > "$tmp/job-work/args.json"
}
job false mul1 0,1
v DRY_RUN=1 EXL3_WORK_DIR="$tmp/job-work" -- convert "$M/merged" "$tmp/out/c"
if (( rc != 0 )) && has 'holds an exllamav3 job already'; then ok 'convert: an existing job is not started over'; else no 'convert: job exists' "rc=$rc; $out"; fi
v DRY_RUN=1 EXL3_WORK_DIR="$tmp/job-work" EXL3_RESUME=1 -- convert "$M/merged" "$tmp/out/c"
if (( rc == 0 )) && has "convert.py -w $tmp/job-work -r -cb mul1 --out_scales never -d 0,1" && has 'output scales never'; then
  ok "convert: EXL3_RESUME=1 passes the job's own output-scale mode, codebook and devices again (convert.py resets them)"
else no 'convert: resume' "rc=$rc; $out"; fi
job true mcg 0
v DRY_RUN=1 EXL3_WORK_DIR="$tmp/job-work" EXL3_RESUME=1 EXL3_DEVICES=2,3 -- convert "$M/merged" "$tmp/out/c"
if (( rc == 0 )) && has "convert.py -w $tmp/job-work -r -cb mcg --out_scales always -d 2,3"; then
  ok 'convert: resume keeps an mcg job on mcg and its always mode; EXL3_DEVICES outranks the saved devices'
else no 'convert: resume mcg' "rc=$rc; $out"; fi
job null mul1 0
v DRY_RUN=1 EXL3_WORK_DIR="$tmp/job-work" EXL3_RESUME=1 -- convert "$M/merged" "$tmp/out/c"
if (( rc == 0 )) && has "convert.py -w $tmp/job-work -r -cb mul1 --out_scales auto -d 0"; then ok 'convert: resume of an auto job says auto'
else no 'convert: resume auto' "rc=$rc; $out"; fi
job false mul1 0 "$tmp/out/elsewhere"
v DRY_RUN=1 EXL3_WORK_DIR="$tmp/job-work" EXL3_RESUME=1 -- convert "$M/merged" "$tmp/out/c"
if (( rc != 0 )) && has "converts $merged into $tmp/out/elsewhere, not $tmp/out/c" && has 'Not resuming'; then
  ok 'convert: a resume naming another OUT_DIR than the job is refused (check would look in the wrong place)'
else no 'convert: resume other out' "rc=$rc; $out"; fi
echo '{}' > "$tmp/job-work/args.json"
v DRY_RUN=1 EXL3_WORK_DIR="$tmp/job-work" EXL3_RESUME=1 -- convert "$M/merged" "$tmp/out/c"
if (( rc != 0 )) && has 'args.json names no out_dir: not a convert.py job'; then ok 'convert: an args.json that is no convert.py job is not resumed'
else no 'convert: resume not a job' "rc=$rc; $out"; fi

# EXL3_RECIPE: a copy of `variant.sh recipe` (its variant.sh line) follows the stock; a hand-written one keeps its own head.
v -- recipe "$M/stock"
printf '%s\n' "$out" > "$tmp/recipe-stock.yaml"
v DRY_RUN=1 VARIANT_STOCK_DIR="$tmp/nowhere" EXL3_RECIPE="$tmp/recipe-stock.yaml" -- convert "$M/merged" "$tmp/out/e"
if (( rc == 0 )) && has "-rcp $tmp/recipe-stock.yaml -hb 6 -mb 4 -vb 16 -cb mul1 --out_scales auto" && has 'made from a stock checkpoint' \
  && ! has 'not on disk at'; then
  ok "convert: EXL3_RECIPE made by variant.sh recipe on the Spark follows the stock with no stock on this box"
else no 'convert: copied stock recipe' "rc=$rc; $out"; fi
printf '%s\n' 'target_bpw: 2.6' 'head_bits: 5' 'tensors:' '  "*": 5' '  "*.mlp.experts.*": 2.5' > "$tmp/own-recipe.yaml"
v DRY_RUN=1 EXL3_RECIPE="$tmp/own-recipe.yaml" -- convert "$M/merged" "$tmp/out/e"
plan_line=$(grep -F 'convert.py -i' <<< "$out" || true); plan_line=${plan_line% }
if (( rc == 0 )) && [[ "$plan_line" == *"-rcp $tmp/own-recipe.yaml -hb 5 -vb 16 -cb mul1" ]] && has "no '# variant.sh:' line"; then
  ok "convert: a hand-written EXL3_RECIPE keeps its own head_bits (5, not 6); -mb and --out_scales are left to convert.py"
else no 'convert: own recipe' "rc=$rc; $out"; fi
v DRY_RUN=1 EXL3_RECIPE="$tmp/own-recipe.yaml" EXL3_HEAD_BITS=8 -- convert "$M/merged" "$tmp/out/e"
if (( rc == 0 )) && has "-rcp $tmp/own-recipe.yaml -hb 8 -vb 16"; then ok 'convert: EXL3_HEAD_BITS outranks the recipe'
else no 'convert: head override' "rc=$rc; $out"; fi
printf '%s\n' 'target_bpw: 2.6' 'tensors:' '  "*": 5' > "$tmp/nohead-recipe.yaml"
v DRY_RUN=1 EXL3_RECIPE="$tmp/nohead-recipe.yaml" -- convert "$M/merged" "$tmp/out/e"
plan_line=$(grep -F 'convert.py -i' <<< "$out" || true); plan_line=${plan_line% }
if (( rc == 0 )) && [[ "$plan_line" == *"-rcp $tmp/nohead-recipe.yaml -vb 16 -cb mul1" ]]; then ok "convert: a recipe without head_bits leaves -hb to convert.py"
else no 'convert: no head' "rc=$rc; $out"; fi

# The merged checkpoint's non-tensor files are what OUT_DIR gets: a missing one is said before converting.
v DRY_RUN=1 -- convert "$M/nogen" "$tmp/out/f"
if (( rc == 0 )) && has '[W_INPUT] no generation_config.json' && has 'from the base or stock checkpoint'; then
  ok 'convert: a merged checkpoint without generation_config.json is pointed out before converting'
else no 'convert: no generation_config' "rc=$rc; $out"; fi
# Merged into Z.AI's block-FP8 release (lora merge copies the untouched tensors as FP8): taken as it is, with no warning;
# the release itself gets one. The output estimate counts the weights, not the FP8 scales convert.py folds into them.
merged_fp8=$(cd "$M/merged-fp8" && pwd -P)
v DRY_RUN=1 -- convert "$M/merged-fp8" "$tmp/out/g"
if (( rc == 0 )) && has '[I_INPUT] block FP8 with 2 module(s) in modules_to_not_convert' && ! has '[W_INPUT] block FP8' \
  && has "convert.py -i $merged_fp8 -o $tmp/out/g"; then
  ok 'convert: a merge on the FP8 release (merged tensors bf16, the rest FP8) is planned with no warning'
else no 'convert: merged fp8' "rc=$rc; $out"; fi
v DRY_RUN=1 -- convert "$M/fp8-base" "$tmp/out/g"
if (( rc == 0 )) && has '[W_INPUT] block FP8' && has 'is this the base, not the merged output?'; then
  ok 'convert: the FP8 release itself (no merge report) is planned with a warning'
else no 'convert: fp8 base' "rc=$rc; $out"; fi
# Both signs are needed: a release that lists modules_to_not_convert itself, or a merge report beside an empty list,
# still gets the warning.
for case in fp8-base-listed fp8-merged-empty; do
  v DRY_RUN=1 -- convert "$M/$case" "$tmp/out/g"
  if (( rc == 0 )) && has '[W_INPUT] block FP8' && has 'is this the base, not the merged output?' && ! has '[I_INPUT] block FP8'; then
    ok "convert: block FP8 with only one of the merge's two signs ($case) is planned with the warning"
  else no "convert: $case" "rc=$rc; $out"; fi
done
est_bf16=$(python3 "$repo/scripts/variant.py" merged "$M/merged" | sed -n 's/^I\tN_EST_BYTES\t//p')
est_fp8=$(python3 "$repo/scripts/variant.py" merged "$M/merged-fp8" | sed -n 's/^I\tN_EST_BYTES\t//p')
if [[ -n "$est_bf16" && "$est_bf16" == "$est_fp8" ]]; then
  ok "convert: the output estimate is the same for the bf16 and the FP8 merge (scales not counted)"
else no 'convert: fp8 estimate' "bf16=$est_bf16 fp8=$est_fp8"; fi
v -- convert "$M/merged" "$tmp/out/d"
if (( rc != 0 )) && has '[E_DEPENDENCY] exllamav3 is not set up' && has "git clone https://github.com/turboderp-org/exllamav3.git $tmp/data/exllamav3"; then
  ok 'convert: without exllamav3, the set-up commands are printed, not run'
else no 'convert: not set up' "rc=$rc; $out"; fi

# A run against a stand-in convert.py that records its arguments and writes a converted checkpoint (the planted one).
mkdir -p "$tmp/exl3"
cat > "$tmp/exl3/convert.py" <<'PY'
import json, os, shutil, sys
args = sys.argv[1:]
json.dump(args, open(os.environ["FAKE_LOG"], "w"))
shutil.copytree(os.environ["FAKE_FROM"], args[args.index("-o") + 1], dirs_exist_ok=True)
print(" -- Finished compiling model")
PY
for dr in true yes 2; do
  v DRY_RUN="$dr" EXL3_DIR="$tmp/exl3" EXL3_PYTHON="$(command -v python3)" FAKE_LOG="$tmp/fake-dr.json" FAKE_FROM="$M/good" -- convert "$M/merged" "$tmp/out/dr"
  if (( rc != 0 )) && has '[E_CONFIG] DRY_RUN must be 0 or 1.' && ! has 'Running:' && [[ ! -e "$tmp/fake-dr.json" && ! -e "$tmp/out/dr" && ! -e "$STATE/recipe-dr.yaml" ]]; then
    ok "convert: DRY_RUN=$dr is refused: convert.py does not run and no recipe is written"
  else no "convert: DRY_RUN=$dr" "rc=$rc; $out"; fi
done
v EXL3_DIR="$tmp/exl3" EXL3_PYTHON="$(command -v python3)" FAKE_LOG="$tmp/fake.json" FAKE_FROM="$M/good" -- convert "$M/merged" "$tmp/out/run"
if (( rc == 0 )) && has 'convert.py finished' && has 'passes, 0 warning(s)' && python3 - "$tmp/fake.json" "$tmp/out/run" "$M/stock" <<'PY'
import json, subprocess, sys
args = json.load(open(sys.argv[1]))
assert args[:6] == ["-i", args[1], "-o", sys.argv[2], "-w", sys.argv[2] + "-work"], args
recipe = open(args[args.index("-rcp") + 1]).read()
assert "source=stock" in recipe and "tensors:" in recipe, recipe
assert args[args.index("-cb") + 1] == "mul1" and args[args.index("-vb") + 1] == "16", args
PY
then ok 'convert: runs convert.py with the written recipe, then checks the output'
else no 'convert: run' "rc=$rc; $out"; fi

if [[ -s "$tmp/net.log" ]]; then no 'no network' "$(tr '\n' ';' < "$tmp/net.log")"; else ok 'no network or docker command was run'; fi
exit "$fails"
