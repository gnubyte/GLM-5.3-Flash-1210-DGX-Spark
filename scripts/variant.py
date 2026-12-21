#!/usr/bin/env python3
"""Reads GLM-5.3-Flash checkpoints for scripts/variant.sh: config.json, the tokenizer files and the safetensors headers
only. It never reads the weights themselves, never writes a file and never touches the network.

  check DIR [options]  one line per finding, "I|W|E<TAB>CODE<TAB>text": can the engine (TensorFold with this recipe's
                       patches) load DIR as an EXL3 checkpoint, and does it fit one Spark
  recipe DIR           an exllamav3 per-tensor recipe (YAML on stdout) that gives every EXL3 tensor of DIR, a stock
                       checkpoint, the width it has there
  recipe-readme        the same from the README's description of the stock QUANT=2.5bpw checkpoint, when it is not on disk
  merged DIR           lines as for check: is DIR a merged checkpoint exllamav3's convert.py can take (bf16, or the
                       bf16 tensors a merge wrote beside the FP8 release's untouched ones)
  job WORK [--input IN --output OUT]
                       lines as for check: the interrupted convert.py job in WORK (its args.json), and the settings a
                       resume has to pass again (N_CODEBOOK, N_OUT_SCALES, N_DEVICES lines)

Where each rule comes from:
  - the engine: patches/engine/0055 (admit(): quant_method exl3, codebook "mcg" or "mul1", bits and avg_bits 1-8;
    refusalFor()/halvesFor(): int16 trellis [K/16, N/16, 8 x k2], mcg whole bits only; readMarker()/matrixInfo(): one
    int32 .mcg or .mul1 marker a module, one codebook for all routed experts of a layer (load()), no .out_scales
    tensors, non-expert sides multiples of 128, fp16 suh/svh) and
    0057 (linearSupported(): non-expert linears load natively when mul1 at 5 or 6 bits, else 0055 dequantizes them to
    bf16 at load);
  - start.sh and scripts/prepare.sh: model_type glm5_next, tokenizer.json, the effort line EFFORT_LINE=thinking rewrites;
  - exllamav3 at the commit variant.sh pins: the recipe format (conversion/allocation.py, convert_model.py), the module
    keys (architecture/glm5_next.py), how output scales are stored (folded into svh, no tensor of their own), the job
    file a resume reads (convert_model.py prepare(): args.json; --out_scales, -cb and -d come from the command line
    even on a resume) and the files the output gets from the input (conversion/compile.py: every non-tensor file);
  - README "Memory, Context & Concurrency": the stock checkpoint's TP=1 memory figures the size estimate starts from.
Nothing here was run against a real GLM-5.3-Flash checkpoint: these are file-format checks on what a checkpoint says.
"""
import argparse
import collections
import difflib
import fnmatch
import glob
import hashlib
import json
import os
import re
import struct
import sys

DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
               "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}
CODEBOOKS = ("mcg", "mul1")                      # patch 0055 admit()
MODEL_TYPE = "glm5_next"                         # prepare.sh inspect_model()
ARCH = "Glm5NextForConditionalGeneration"        # exllamav3 architecture/glm5_next.py arch_string
HALF_RATES = (1.5, 2.5, 3.5)                     # exllamav3 conversion/allocation.py (mul1 codebook only)
# The stock QUANT=2.5bpw checkpoint at TP=1 (README "Memory, Context & Concurrency" and its footnote): 94.76 GiB on disk
# (config.sh), 100.29 GiB in memory, a shared KV pool of about 2.7 GiB at MEMORY_RESERVE_GIB=7.
STOCK_DISK_GIB, STOCK_MEM_GIB, STOCK_POOL_GIB, STOCK_POOL_RESERVE = 94.76, 100.29, 2.7, 7.0
POOL_WARN_GIB = 1.5                              # below this, CONTEXT=auto settles on a much smaller window
SMALLER_GIB = 5.0                                # this much under the stock: it fits wherever the stock does
EXPERT_WIDTHS = (2, 2.5, 4)                      # the mul1 routed-expert widths patches 0055-0093 name (K2 = 4, 5, 8)
GIB = float(1 << 30)
EXPERT = re.compile(r"\.mlp\.experts\.\d+\.")
LAYER = re.compile(r"\.layers\.(\d+)\.")
# Special tokens every GLM-5.3 prompt carries besides the <|...|> ones the template names.
PLAIN_SPECIALS = ("[gMASK]", "<sop>", "<think>", "</think>")


def numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


def rate(bits):
    return int(bits) if float(bits).is_integer() else float(bits)


def read_header(path):
    """({name: (dtype, shape, start, end)}, problem or None) for one .safetensors file, from its header alone."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            return {}, "shorter than a safetensors header"
        n = struct.unpack("<Q", raw)[0]
        if n > 512 * 2**20 or 8 + n > size:
            return {}, "its header length runs past the end of the file"
        try:
            hdr = json.loads(f.read(n))
        except ValueError:
            return {}, "its header is not JSON"
    out, end = {}, 0
    for name, e in hdr.items():
        if name == "__metadata__":
            continue
        try:
            dt, shape, (a, b) = e["dtype"], list(e["shape"]), e["data_offsets"]
        except (KeyError, TypeError, ValueError):
            return {}, f"tensor {name}: no dtype, shape and data_offsets"
        out[name] = (dt, shape, int(a), int(b))
        end = max(end, int(b))
    if 8 + n + end > size:
        return out, (f"truncated: its tensors end at byte {8 + n + end:,} and the file has {size:,} "
                     "(an unfinished copy or conversion?)")
    return out, None


def read_shards(d, add):
    """All tensors of DIR's shards, their total bytes on disk and the shard count; problems go to add()."""
    shards = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    if not shards:
        add("E", "E_MODEL", "no *.safetensors files")
        return {}, 0, 0
    index = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            files = set((json.load(open(index)).get("weight_map") or {}).values())
        except ValueError:
            files = set()
            add("E", "E_MODEL", "model.safetensors.index.json is not JSON")
        missing = sorted(f for f in files if not os.path.isfile(os.path.join(d, f)))
        if missing:
            add("E", "E_MODEL", f"model.safetensors.index.json names {len(missing)} shard(s) that are not there, "
                f"e.g. {', '.join(missing[:3])}")
    tensors, total = {}, 0
    for s in shards:
        total += os.path.getsize(s)
        t, problem = read_header(s)
        if problem:
            add("E", "E_MODEL", f"{os.path.basename(s)}: {problem}")
        tensors.update(t)
    return tensors, total, len(shards)


def load_config(d, add):
    path = os.path.join(d, "config.json")
    if not os.path.isfile(path):
        add("E", "E_MODEL", "no config.json")
        return None
    try:
        return json.load(open(path))
    except ValueError as e:
        add("E", "E_MODEL", f"config.json is not JSON ({e})")
        return None


def quant_config(c):
    return c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config")


def classify(key, nlayers):
    """routed expert, head, mtp, vision or other (attention, dense MLP, shared experts, KDA, indexer...)."""
    if key.startswith("model.visual."):
        return "vision"
    if key == "lm_head":
        return "head"
    m = LAYER.search(key)
    if m and nlayers is not None and int(m.group(1)) >= nlayers:
        return "mtp"
    if EXPERT.search(key):
        return "expert"
    return "other"


def widths_text(counter):
    return ", ".join(f"{rate(b)} bpw x {n}" for b, n in sorted(counter.items()))


def vocab_of(tok):
    """Every token string tokenizer.json knows: its added tokens and its model's vocabulary (BPE dict or Unigram list)."""
    out = {t.get("content") for t in tok.get("added_tokens") or [] if isinstance(t, dict)}
    v = (tok.get("model") or {}).get("vocab")
    if isinstance(v, dict):
        out.update(v)
    elif isinstance(v, list):
        out.update(p[0] for p in v if isinstance(p, (list, tuple)) and p)
    return out


def added_of(tok):
    return {t.get("content") for t in tok.get("added_tokens") or [] if isinstance(t, dict)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def effort_base(start_sh):
    """The template line start.sh's effort_template() rewrites (EFFORT_LINE=thinking), read from start.sh itself."""
    if not start_sh or not os.path.isfile(start_sh):
        return None
    m = re.search(r'^base = "(.*)"$', open(start_sh, encoding="utf-8").read(), re.M)
    return m.group(1) if m else None


def template_tokens(path):
    text = open(path, encoding="utf-8").read()
    toks = sorted(set(re.findall(r"<\|[A-Za-z_]+\|>", text)))
    return toks + [t for t in PLAIN_SPECIALS if t in text]


def check(a):
    lines = []

    def add(kind, code, text):
        lines.append((kind, code, text))

    d = a.dir
    c = load_config(d, add)
    if c is None:
        return lines
    tc = c.get("text_config") or {}
    if c.get("model_type") != MODEL_TYPE:
        add("E", "E_MODEL", f"model_type {c.get('model_type')!r}: this recipe serves GLM-5.3-Flash ({MODEL_TYPE})")
    archs = c.get("architectures") or []
    if ARCH not in archs:
        add("W", "W_MODEL", f"architectures {archs}: GLM-5.3-Flash checkpoints name {ARCH}")
    q = quant_config(c)
    if not q:
        add("E", "E_QUANT", "no quantization_config: not converted yet (a merged bf16 GLM-5.3-Flash is ~640 GB); "
            "convert it first (./scripts/variant.sh convert)")
        q = {}
    elif q.get("quant_method") == "fp8":
        # Z.AI's block-FP8 release, or Periscope's lora merge on it (which keeps quant_method fp8 and lists the
        # modules it wrote in bf16 in modules_to_not_convert): either way the input to convert, not its output.
        add("E", "E_QUANT", "quant_method 'fp8': block FP8 (a merge on the FP8 release, or the release itself), not "
            "converted yet; this path serves EXL3 (./scripts/variant.sh convert)")
    elif q.get("quant_method") != "exl3":
        add("E", "E_QUANT", f"quant_method {q.get('quant_method')!r}: this path serves EXL3 "
            "(./scripts/variant.sh convert)")
    book = q.get("codebook")
    if q.get("quant_method") == "exl3" and book not in CODEBOOKS:
        add("E", "E_QUANT", f"codebook {book!r}: the engine reads \"mcg\" or \"mul1\" (patch 0055); "
            "the stock checkpoint is mul1")
    for key in ("bits", "avg_bits"):
        if key in q:
            v = q[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 1 <= v <= 8:
                add("E", "E_QUANT", f"quantization_config.{key} {v!r}: the engine takes a number from 1 to 8 (patch 0055)")
    if q.get("quant_method") == "exl3" and book in CODEBOOKS:
        if "bits" in q:
            add("I", "I_QUANT", f"EXL3, {q['bits']} bpw on average, codebook {book}, head {q.get('head_bits', '?')} "
                f"bits, output scales {q.get('out_scales', 'not recorded')}")
        else:
            add("I", "I_QUANT", f"EXL3, codebook {book}, no quantization_config.bits: start.sh mounts a config.json "
                "overlay that adds bits 4 (CONFIG_OVERLAY=auto)")

    tensors, total, nshards = read_shards(d, add)
    nlayers = tc.get("num_hidden_layers")
    trellis = {n[:-len(".trellis")]: v for n, v in tensors.items() if n.endswith(".trellis")}
    if tensors and not trellis and q.get("quant_method") == "exl3":
        add("E", "E_EXL3", "no EXL3 tensors (*.trellis) in the shards")
    out_scales = sorted(n for n in tensors if n.endswith(".out_scales"))
    if out_scales:
        add("E", "E_EXL3", f"{len(out_scales)} *.out_scales tensor(s), e.g. {out_scales[0]}: the engine's EXL3 loader "
            "refuses them (patch 0055 matrixInfo)")
    bad, books = [], collections.Counter()
    expert_books = collections.defaultdict(collections.Counter)   # layer -> codebook -> routed-expert modules
    widths = collections.defaultdict(collections.Counter)
    native = dequant = 0
    dequant_extra = 0                            # bytes a dequantized linear takes in memory beyond its trellis
    for mod, (dt, shape, start, end) in sorted(trellis.items()):
        why = None
        if dt != "I16" or len(shape) != 3:
            why = "not an int16 trellis [K/16, N/16, 8 x k2]"
        elif shape[2] % 8 or not 2 <= shape[2] // 8 <= 16:
            why = "a width other than 1 to 8 bits (16 to 128 int16 a tile)"
        elif end - start != numel(shape) * 2:
            why = "its bytes do not match its shape"
        cb = None
        for name in CODEBOOKS:
            m = tensors.get(f"{mod}.{name}")
            if m is not None:
                if m[0] != "I32" or numel(m[1]) != 1:
                    why = why or f"its .{name} marker is not one int32"
                cb = name
                break
        if cb is None:
            why = why or "no .mcg or .mul1 marker tensor"
        k2 = shape[2] // 8 if len(shape) == 3 else 0
        if why is None and cb == "mcg" and k2 % 2:
            why = "a half-bit width on the mcg codebook (mcg takes whole bits)"
        cls = classify(mod, nlayers)
        if why is None and cls in ("other", "head"):
            k, n = shape[0] * 16, shape[1] * 16
            suh, svh = tensors.get(f"{mod}.suh"), tensors.get(f"{mod}.svh")
            if k % 128 or n % 128:
                why = f"{k} x {n}: non-expert EXL3 linears need both sides a multiple of 128"
            elif not (suh and svh and suh[0] == "F16" and numel(suh[1]) == k and svh[0] == "F16" and numel(svh[1]) == n):
                why = "no fp16 suh/svh scales of its sides"
            elif cb == "mul1" and k2 in (10, 12):
                native += 1
            else:
                dequant += 1
                dequant_extra += k * n * 2 - (end - start)
        if why:
            bad.append((mod, why))
            continue
        books[cb] += 1
        widths[cls][k2 / 2] += 1
        if cls == "expert":
            m = LAYER.search(mod)
            expert_books[int(m.group(1)) if m else -1][cb] += 1
    if bad:
        eg = "; ".join(f"{m}: {w}" for m, w in bad[:3])
        add("E", "E_EXL3", f"{len(bad)} EXL3 module(s) the engine cannot read, e.g. {eg}")
    mixed = {layer: cbs for layer, cbs in sorted(expert_books.items()) if len(cbs) > 1}
    if mixed:
        eg = "; ".join(f"layer {layer}: {dict(cbs)}" for layer, cbs in list(mixed.items())[:3])
        add("E", "E_EXL3", f"the routed experts of {len(mixed)} layer(s) mix codebooks ({eg}): the engine reads one "
            "codebook for all experts of a layer (patch 0055 load()). A resume that changed -cb does this: convert "
            "again with one codebook")
    if books and book in CODEBOOKS and set(books) != {book}:
        add("W", "W_EXL3", f"the tensors' markers say {dict(books)} while quantization_config names {book}: the "
            "engine follows each non-expert module's own marker and each layer's one expert codebook (patch 0055), "
            "but the checkpoint was not made as its config says")
    if widths["expert"]:
        add("I", "I_EXL3", f"routed experts: {widths_text(widths['expert'])}")
        odd = sorted(b for b in widths["expert"] if b not in EXPERT_WIDTHS)
        if odd and books.get("mul1"):
            add("W", "W_EXL3", f"routed experts at {', '.join(str(rate(b)) for b in odd)} bpw: the GB10-tuned mul1 "
                "kernels these patches carry are for 2, 2.5 and 4 bpw (0055-0093); other widths were not checked here")
    elif trellis:
        add("W", "W_EXL3", "no EXL3 routed experts (.mlp.experts.N.*.trellis): not the layout of the stock checkpoint")
    if widths["other"] or widths["head"]:
        add("I", "I_EXL3", f"other EXL3 linears: {widths_text(widths['other'])}; lm_head: "
            f"{widths_text(widths['head']) or 'not EXL3'}; {native} load natively (5/6-bit mul1, patch 0057)")
    if dequant:
        add("W", "W_EXL3", f"{dequant} non-expert EXL3 linear(s) are not 5/6-bit mul1: the engine dequantizes them to "
            f"bf16 at load (patch 0055), {dequant_extra / GIB:.2f} GiB more memory than on disk and slower prompts; "
            "the stock keeps them 5/6-bit mul1")
    stock_vision = None
    if a.stock and os.path.isdir(a.stock):
        st, _, _ = read_shards(a.stock, lambda *x: None)
        stock_vision = any(n.startswith("model.visual.") and n.endswith(".trellis") for n in st)
    if widths["vision"]:
        if stock_vision:
            add("I", "I_EXL3", f"vision tower: EXL3 ({widths_text(widths['vision'])}), as in the stock checkpoint")
        else:
            add("W", "W_EXL3", f"vision tower: EXL3 ({widths_text(widths['vision'])}); whether the engine serves an EXL3 "
                "tower was not checked here (no stock checkpoint with one to compare); ./scripts/variant.sh convert "
                "keeps it bf16 (-vb 16)")
    if (tc.get("num_nextn_predict_layers") or 0) > 0 and nlayers is not None and tensors and not any(
            (m := LAYER.search(n)) and int(m.group(1)) >= nlayers for n in tensors):
        add("I", "I_MTP", "no MTP layer in the shards: start.sh turns num_nextn_predict_layers off in its config.json "
            "overlay; DRAFTER=mtp is refused there (dflash2 and none serve)")

    if tensors:
        size = total / GIB
        grow = size - STOCK_DISK_GIB + dequant_extra / GIB
        if a.tp == 1 and grow < -SMALLER_GIB:
            add("I", "I_MEMORY", f"{size:.2f} GiB on disk in {nshards} shard(s), {-grow:.1f} GiB less than the stock "
                f"checkpoint's {STOCK_DISK_GIB} (counting what the engine dequantizes at load): it fits where the stock "
                "does (the room estimate is made for checkpoints near the stock's size)")
        elif a.tp == 1:
            mem = STOCK_MEM_GIB + grow
            pool = STOCK_POOL_GIB + (STOCK_POOL_RESERVE - a.reserve) - grow
            text = (f"{size:.2f} GiB on disk in {nshards} shard(s) (stock: {STOCK_DISK_GIB}); about {mem:.1f} GiB in "
                    f"memory and {pool:.1f} GiB of shared KV pool at MEMORY_RESERVE_GIB={a.reserve:g}. An estimate "
                    f"from the README's TP=1 stock figures ({STOCK_MEM_GIB} GiB, ~{STOCK_POOL_GIB} GiB of pool at "
                    f"{STOCK_POOL_RESERVE:g}, PARALLEL=4, vision, DFlash2), not a measurement")
            if pool <= 0:
                add("E", "E_MEMORY", text + ": it does not fit one Spark")
            elif pool < POOL_WARN_GIB:
                add("W", "W_MEMORY", text + ": CONTEXT=auto will settle on a smaller window")
            else:
                add("I", "I_MEMORY", text)
        else:
            add("I", "I_MEMORY", f"{size:.2f} GiB on disk in {nshards} shard(s); TP={a.tp}: not estimated (this check "
                "is written for one Spark)")

    # Tokenizer and chat template.
    tok_path = os.path.join(d, "tokenizer.json")
    stock_tok = os.path.join(a.stock, "tokenizer.json") if a.stock else ""
    if not os.path.isfile(tok_path):
        add("E", "E_MODEL", "no tokenizer.json (start.sh refuses the checkpoint: prepare.sh inspect_model)")
    else:
        try:
            tok = json.load(open(tok_path, encoding="utf-8"))
        except ValueError as e:
            tok = None
            add("E", "E_MODEL", f"tokenizer.json is not JSON ({e})")
        if tok is not None and a.template and os.path.isfile(a.template):
            need = template_tokens(a.template)
            missing = [t for t in need if t not in vocab_of(tok)]
            if missing:
                add("W", "W_TEMPLATE", f"tokenizer.json lacks {', '.join(missing)}, which the served template writes "
                    f"({os.path.relpath(a.template, a.repo) if a.repo else a.template})")
            else:
                add("I", "I_TEMPLATE", f"tokenizer.json has the {len(need)} special tokens the served template writes")
        if tok is not None and stock_tok and os.path.isfile(stock_tok):
            if sha256(tok_path) == sha256(stock_tok):
                add("I", "I_TEMPLATE", "tokenizer.json is the stock checkpoint's")
            else:
                st = json.load(open(stock_tok, encoding="utf-8"))
                more, fewer = sorted(added_of(tok) - added_of(st)), sorted(added_of(st) - added_of(tok))
                add("W", "W_TEMPLATE", "tokenizer.json differs from the stock checkpoint's"
                    + (f" (added tokens new: {', '.join(more[:5])})" if more else "")
                    + (f" (added tokens gone: {', '.join(fewer[:5])})" if fewer else "")
                    + "; the served template and the smoke test were written for the stock tokenizer")
    for name, why in (("tokenizer_config.json", "the tokenizer's settings"),
                      ("generation_config.json", "the EOS ids the engine stops at (config.sh EXTRA_EOS)")):
        if not os.path.isfile(os.path.join(d, name)):
            add("W", "W_MODEL", f"no {name} ({why}); copy it from the base or stock checkpoint (convert.py copies "
                "every non-tensor file of its input, so the merged checkpoint lacked it too)")
    tpl = os.path.join(d, "chat_template.jinja")
    base = effort_base(a.start_sh)
    if a.chat_template == "auto" and a.vision == 0 and a.effort_line == "thinking":
        # start.sh serves the checkpoint's own template with its effort line rewritten, and stops when it can't
        if not os.path.isfile(tpl):
            add("E", "E_TEMPLATE", "no chat_template.jinja: with VISION=0 and EFFORT_LINE=thinking start.sh rewrites the "
                "checkpoint's own and stops without one (set EFFORT_LINE=always or CHAT_TEMPLATE)")
        elif base is not None and open(tpl, encoding="utf-8").read().count(base) != 1:
            add("E", "E_TEMPLATE", "chat_template.jinja lacks the effort line start.sh rewrites with VISION=0 and "
                "EFFORT_LINE=thinking, so the start stops (set EFFORT_LINE=always or CHAT_TEMPLATE)")
    served = {"auto": "templates/glm-5.3-flash-vision.jinja" if a.vision == 1 else "the checkpoint's chat_template.jinja",
              "none": "the checkpoint's own"}.get(a.chat_template, a.chat_template)
    stock_tpl = os.path.join(a.stock, "chat_template.jinja") if a.stock else ""
    if os.path.isfile(tpl):
        mine = open(tpl, encoding="utf-8").read()
        if stock_tpl and os.path.isfile(stock_tpl):
            theirs = open(stock_tpl, encoding="utf-8").read()
            if mine == theirs:
                add("I", "I_TEMPLATE", f"chat_template.jinja is the stock checkpoint's (served: {served})")
            else:
                n = sum(1 for x in difflib.ndiff(theirs.splitlines(), mine.splitlines()) if x[:1] in "+-")
                add("W", "W_TEMPLATE", f"chat_template.jinja differs from the stock checkpoint's in {n} line(s); start.sh "
                    f"serves {served}. If your LoRA was trained with your own template, serve it with "
                    "CHAT_TEMPLATE=/absolute/path (VISION=1 then needs a vision copy of it, as templates/ holds for the stock)")
        else:
            add("W", "W_TEMPLATE", "chat_template.jinja could not be compared with the stock checkpoint's (not on disk); "
                f"start.sh serves {served}. templates/glm-5.3-flash-vision.jinja is the stock's own with a media branch "
                "that writes image and video markers: compare yours with the stock's before trusting either")
    elif a.chat_template == "auto" and a.vision == 1:
        add("I", "I_TEMPLATE", f"no chat_template.jinja; start.sh serves {served} (VISION=0 would need one)")
    return lines


def resolver(entries):
    """exllamav3's create_q_strategy_from_recipe() lookup for (key or pattern, width) entries: an exact key, unless a
    later pattern matches too; among patterns, the last one that matches."""
    exact, patterns = {}, []
    for i, (k, v) in enumerate(entries):
        if any(ch in k for ch in "*?["):
            patterns.append((i, re.compile(fnmatch.translate(k)), v))
        else:
            exact[k] = (i, v)

    def look(key):
        best = exact.get(key)
        for i, rx, v in reversed(patterns):
            if best is not None and i < best[0]:
                break
            if rx.match(key):
                best = (i, v)
                break
        return best[1] if best else None
    return look, patterns


def compress(widths):
    """Ordered (key or pattern, width) entries reproducing widths: one pattern per group of keys that differ only in
    their numbers (layer, expert), at the group's most common width, then the keys at another width as exact entries,
    which exllamav3 lets override the patterns before them. Checked with exllamav3's own lookup; exact keys if that
    ever fails."""
    groups = collections.defaultdict(list)
    for k in widths:
        groups[re.sub(r"(?<=\.)\d+(?=\.)", "*", k)].append(k)
    out, exceptions = [], {}
    for g in sorted(groups):
        members = groups[g]
        if "*" not in g:
            exceptions.update((k, widths[k]) for k in members)
            continue
        top = max(collections.Counter(widths[k] for k in members).items(), key=lambda kv: (kv[1], kv[0]))[0]
        out.append((g, top))
        exceptions.update((k, widths[k]) for k in members if widths[k] != top)
    out += sorted(exceptions.items())
    look, patterns = resolver(out)
    if all(look(k) == v for k, v in widths.items()) and all(any(rx.match(k) for k in widths) for _, rx, _ in patterns):
        return out
    return sorted(widths.items())


def yaml_key(k):
    return json.dumps(k)


def recipe(a):
    d = a.dir
    problems = []
    c = load_config(d, lambda kind, code, text: problems.append(text))
    tensors, _, _ = read_shards(d, lambda kind, code, text: problems.append(text))
    if c is None or problems:
        sys.exit(f"{d}: {'; '.join(problems)}")
    tc = c.get("text_config") or {}
    nlayers = tc.get("num_hidden_layers")
    q = quant_config(c) or {}
    budget, numels = {}, {}
    head, mtp, vision, books = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for name, (dt, shape, _, _) in tensors.items():
        if not name.endswith(".trellis") or len(shape) != 3 or shape[2] % 8:
            continue
        mod = name[:-len(".trellis")]
        bits = rate(shape[2] // 8 / 2)
        for cb in CODEBOOKS:
            if f"{mod}.{cb}" in tensors:
                books[cb] += 1
        cls = classify(mod, nlayers)
        if cls == "head":
            head[bits] += 1
        elif cls == "mtp":
            mtp[bits] += 1
        elif cls == "vision":
            vision[bits] += 1
        else:
            budget[mod] = bits
            numels[mod] = shape[0] * shape[1] * 256
    if not budget:
        sys.exit(f"{d}: no EXL3 tensors (*.trellis) outside the head, MTP and vision tower to copy widths from")
    if len(books) > 1:
        sys.exit(f"{d}: mixed codebooks {dict(books)}: convert.py takes one (-cb)")
    book = next(iter(books)) if books else (q.get("codebook") or "mul1")
    if book != "mul1" and any(v in HALF_RATES for v in budget.values()):
        sys.exit(f"{d}: half-bit widths on the {book} codebook: convert.py takes those on mul1 only")
    head_bits = rate(max(head)) if head else (16 if "lm_head.weight" in tensors else 6)
    has_mtp = nlayers is not None and any((m := LAYER.search(n)) and int(m.group(1)) >= nlayers for n in tensors)
    mtp_bits = rate(mtp.most_common(1)[0][0]) if mtp else (16 if has_mtp else "none")
    has_vision = any(n.startswith("model.visual.") for n in tensors)
    vision_bits = rate(vision.most_common(1)[0][0]) if vision else 16
    if vision and not float(vision_bits).is_integer():
        vision_bits = int(vision_bits + 0.5)    # convert.py's -vb takes whole bits
    out_scales = q.get("out_scales") if q.get("out_scales") in ("auto", "always", "never") else "unknown"
    entries = compress(budget)
    total = sum(numels.values())
    target = sum(budget[k] * numels[k] for k in budget) / total
    experts = collections.Counter(v for k, v in budget.items() if EXPERT.search(k))
    others = collections.Counter(v for k, v in budget.items() if not EXPERT.search(k))
    print(f"# exllamav3 per-tensor recipe written by scripts/variant.sh from {d}: every EXL3 tensor's width as that")
    print("# checkpoint stores it (read from its safetensors headers), for convert.py --recipe (doc/convert.md).")
    print(f"# Routed experts: {widths_text(experts) or 'none'}. Other tensors: {widths_text(others) or 'none'}.")
    if mtp and len(mtp) > 1:
        print(f"# The MTP layers mix widths ({widths_text(mtp)}); convert.py takes one -mb, the most common.")
    if not has_vision:
        print("# No vision tower in that checkpoint.")
    print(f"# variant.sh: source=stock codebook={book} head_bits={head_bits} mtp_bits={mtp_bits} "
          f"vision_bits={vision_bits} out_scales={out_scales} tensors={len(budget)} entries={len(entries)}")
    print(f"target_bpw: {round(target, 4)}")
    print(f"head_bits: {head_bits}")
    print("tensors:")
    for k, v in entries:
        print(f"  {yaml_key(k)}: {v}")


def recipe_readme(_a):
    print("# exllamav3 per-tensor recipe written by scripts/variant.sh from the README's description of the stock")
    print("# QUANT=2.5bpw checkpoint: 'mul1' 2.5 bpw routed experts + native 5/6-bit 'mul1' dense/attention/lm_head.")
    print("# The stock checkpoint was not on disk to copy widths from. Which non-expert tensors it keeps at 5 bits and")
    print("# which at 6 is not published, so every one gets 6 here (UNCONFIRMED; a little more memory than 5 would take).")
    print("# With the stock checkpoint at VARIANT_STOCK_DIR, scripts/variant.sh copies its exact widths instead.")
    print("# variant.sh: source=readme codebook=mul1 head_bits=6 mtp_bits=4 vision_bits=16 out_scales=unknown")
    print("target_bpw: 2.5")
    print("head_bits: 6")
    print("tensors:")
    print('  "*": 6')
    print('  "*.mlp.experts.*": 2.5')


def merged(a):
    lines = []

    def add(kind, code, text):
        lines.append((kind, code, text))

    d = a.dir
    c = load_config(d, add)
    if c is None:
        return lines
    if c.get("model_type") != MODEL_TYPE:
        add("E", "E_INPUT", f"model_type {c.get('model_type')!r}: not GLM-5.3-Flash ({MODEL_TYPE})")
    archs = c.get("architectures") or []
    if not archs or archs[0] != ARCH:
        add("E", "E_INPUT", f"architectures {archs}: exllamav3 picks its GLM-5.3-Flash code by {ARCH} "
            "(architecture/glm5_next.py)")
    q = quant_config(c) or {}
    method = q.get("quant_method")
    if method == "exl3":
        add("E", "E_INPUT", "already EXL3: convert.py takes the merged checkpoint before conversion (bf16, or bf16 beside FP8)")
    elif method == "fp8":
        # Periscope's lora merge on Z.AI's block-FP8 release copies the tensors the adapter does not touch as they are
        # (FP8, with their weight_scale_inv), writes the merged ones in bf16 without a scale, lists those modules in
        # modules_to_not_convert and leaves its report, periscope-merge.json, beside them. exllamav3 reads both kinds.
        merged_fp8 = q.get("modules_to_not_convert") or []
        if os.path.isfile(os.path.join(d, "periscope-merge.json")) and merged_fp8:
            add("I", "I_INPUT", f"block FP8 with {len(merged_fp8)} module(s) in modules_to_not_convert and Periscope's "
                "periscope-merge.json: a merge on the FP8 release (merged tensors bf16, the rest still FP8). exllamav3 "
                "dequantizes FP8 weights with their weight_scale_inv as it loads them and reads the rest as plain "
                "floats (modules/linear.py)")
        else:
            add("W", "W_INPUT", "block FP8 (quantization_config fp8) with no periscope-merge.json or no module in "
                "modules_to_not_convert: exllamav3 dequantizes it as it loads (modules/linear.py), but a merge on the "
                "FP8 release lists the modules it wrote in bf16 there: is this the base, not the merged output? (The "
                "base on purpose, converted with the variant's settings as the like-for-like side of a comparison, is "
                "fine.)")
    elif method:
        add("E", "E_INPUT", f"quant_method {method!r}: convert.py takes a bf16 checkpoint, or block FP8 (modules/linear.py)")
    if not os.path.isfile(os.path.join(d, "tokenizer.json")):
        add("E", "E_INPUT", "no tokenizer.json (doc/convert.md: the input needs config.json, tokenizer.json and "
            "*.safetensors)")
    # convert.py copies every non-tensor file of its input into OUT_DIR (conversion/compile.py) and nothing else, so
    # what is missing here is missing there; check would only say so after the whole conversion.
    for name, why in (("tokenizer_config.json", "the tokenizer's settings"),
                      ("generation_config.json", "the EOS ids the engine stops at (config.sh EXTRA_EOS)"),
                      ("chat_template.jinja", "the template start.sh serves with VISION=0 and rewrites with "
                       "EFFORT_LINE=thinking (it stops without one)")):
        if not os.path.isfile(os.path.join(d, name)):
            add("W", "W_INPUT", f"no {name} ({why}): convert.py copies the input's non-tensor files into OUT_DIR, so "
                "it would be missing there too; copy it here from the base or stock checkpoint first")
    tensors, total, nshards = read_shards(d, lambda kind, code, text: add(kind, "E_INPUT", text))
    lora = sorted(n for n in tensors if "lora_A" in n or "lora_B" in n or "lora_embedding" in n)
    if lora:
        add("E", "E_INPUT", f"{len(lora)} LoRA tensor(s), e.g. {lora[0]}: an adapter or an unmerged checkpoint, not a "
            "merged one (python -m periscope.packs lora merge folds the adapter in)")
    tc = c.get("text_config") or {}
    nlayers = tc.get("num_hidden_layers")
    dtypes, est = collections.Counter(), 0
    for name, (dt, shape, start, end) in tensors.items():
        dtypes[dt] += 1
        if name.endswith(".weight_scale_inv"):
            continue  # an FP8 weight's block scales: folded into the weight as convert.py reads it, not written out
        linear = name.endswith(".weight") and len(shape) == 2 and not any(
            x in name for x in ("embed_tokens", "norm", ".mlp.gate.weight", "model.visual."))
        if linear:
            cls = classify(name[:-len(".weight")], nlayers)
            est += numel(shape) * {"expert": 2.5, "mtp": 4}.get(cls, 6) / 8
        else:
            est += end - start
    if tensors:
        add("I", "I_INPUT", f"{total / GIB:.1f} GiB in {nshards} shard(s) "
            f"({', '.join(f'{k} x {v}' for k, v in sorted(dtypes.items()))})")
        add("I", "N_EST_BYTES", str(int(est)))
    return lines


def job(a):
    """The convert.py job in WORK (its args.json, as exllamav3's prepare() saved it), for EXL3_RESUME=1: the codebook,
    output-scale mode and devices it was started with, which convert.py takes from the command line again on a
    resume (their parser defaults mul1, auto and GPU 0 when not given), and whether it converts the IN and OUT given."""
    lines = []

    def add(kind, code, text):
        lines.append((kind, code, text))

    path = os.path.join(a.dir, "args.json")
    try:
        j = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        add("E", "E_RESUME", f"{path} cannot be read as JSON ({e})")
        return lines
    if not isinstance(j, dict):
        add("E", "E_RESUME", f"{path} is not an exllamav3 job file (not a JSON object)")
        return lines
    for key, mine, flag in (("in_dir", a.input, "MERGED_DIR"), ("out_dir", a.output, "OUT_DIR")):
        saved = j.get(key)
        if not isinstance(saved, str) or not saved:
            add("E", "E_RESUME", f"args.json names no {key}: not a convert.py job")
        elif mine and os.path.realpath(saved) != os.path.realpath(mine):
            add("E", "E_RESUME", f"the job in {a.dir} converts {j.get('in_dir')} into {j.get('out_dir')}, not {mine} "
                f"({flag}): resume it with EXL3_RESUME=1 ./scripts/variant.sh convert {j.get('in_dir')} "
                f"{j.get('out_dir')}")
    if j.get("out_scales_hessian"):
        scales = "yaqa"
    elif "apply_out_scales" in j and j["apply_out_scales"] in (True, False, None):
        scales = {True: "always", False: "never", None: "auto"}[j["apply_out_scales"]]
    else:
        scales = ""
        add("W", "W_RESUME", "args.json records no output-scale mode (apply_out_scales): convert.py resumes in auto, "
            "which may not be the mode its first modules were quantized in")
    book = j.get("codebook")
    if book not in ("mcg", "mul1", "3inst"):
        add("W", "W_RESUME", f"args.json records codebook {book!r}: convert.py resumes with mul1 (its default)")
        book = ""
    devices = j.get("devices")
    devices = devices if isinstance(devices, str) and re.fullmatch(r"\d+(,\d+)*", devices) else ""
    add("I", "I_RESUME", f"the job in {a.dir}: {j.get('in_dir')} into {j.get('out_dir')}, codebook {book or '?'}, "
        f"output scales {scales or '?'}, head {j.get('head_bits', '?')} bits, recipe {j.get('recipe') or 'none'}, "
        f"devices {devices or '?'}; resumed with the same codebook and output scales")
    if book:
        add("I", "N_CODEBOOK", book)
    if scales:
        add("I", "N_OUT_SCALES", scales)
    if devices:
        add("I", "N_DEVICES", devices)
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("dir")
    c.add_argument("--stock", default="")
    c.add_argument("--template", default="")
    c.add_argument("--repo", default="")
    c.add_argument("--start-sh", default="")
    c.add_argument("--reserve", type=float, default=STOCK_POOL_RESERVE)
    c.add_argument("--tp", type=int, default=1)
    c.add_argument("--vision", type=int, default=1)
    c.add_argument("--effort-line", default="thinking")
    c.add_argument("--chat-template", default="auto")
    r = sub.add_parser("recipe")
    r.add_argument("dir")
    sub.add_parser("recipe-readme")
    m = sub.add_parser("merged")
    m.add_argument("dir")
    j = sub.add_parser("job")
    j.add_argument("dir")
    j.add_argument("--input", default="")
    j.add_argument("--output", default="")
    a = p.parse_args()
    if a.cmd == "recipe":
        recipe(a)
        return
    if a.cmd == "recipe-readme":
        recipe_readme(a)
        return
    for kind, code, text in {"check": check, "merged": merged, "job": job}[a.cmd](a):
        print(f"{kind}\t{code}\t{text}")


if __name__ == "__main__":
    main()
