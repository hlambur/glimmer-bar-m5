"""Muse Glimmer 1.5 text decoder. One sequence, configurable verification width."""

import logging
import os
import time
from collections import deque
from hashlib import sha256
from heapq import heappop, heappush
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx.utils import tree_unflatten

from metal import linear, pack
from buffer_kv import History, extend, commit
from reuse import CopySource
from edit_proposals import search_source
from draft_reuse import DraftHistory
from seek import Book
from rolling_archive import Archive, FileArchive


def adaptive_widths():
    """Six rows can cost almost as much as eight on the M1 Max."""
    rows = tuple(map(int, os.getenv("BAR_AUTO_WIDTHS", "4,6,8").split(",")))
    if rows not in ((4, 8), (4, 6, 8)):
        raise ValueError("Use 4,8 or 4,6,8 for the adaptive verification widths")
    return rows


REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
TARGET_REV = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
DRAFT_REV = "1966a87abdb368b106ae19d1382667ecf6d0b928"
WINDOW, CHUNK, CONTEXT = 2048, 128, int(os.getenv("GLIMMER_CONTEXT", "262144"))
WIDTH = int(os.getenv("BAR_WIDTH", "8"))
DRAFT_WIDTH = int(os.getenv("BAR_DRAFT_WIDTH", str(min(WIDTH, 16))))
if not 4 <= WIDTH <= 64 or not 4 <= DRAFT_WIDTH <= 16:
    raise ValueError("Use 4 to 64 verification rows and 4 to 16 assistant rows")
COMPILE_DRAFT = os.getenv("BAR_DRAFT_COMPILE", "0") == "1"
DRAFT_REUSE = int(os.getenv("BAR_DRAFT_REUSE", "0"))
EDIT_PROPOSALS = os.getenv("BAR_EDIT_PROPOSALS", "0") == "1"
COPY_REALIGN = int(os.getenv("BAR_COPY_REALIGN", "0"))
COPY_MIN = int(os.getenv("BAR_COPY_MIN", "0"))
COPY_LOCAL = int(os.getenv("BAR_COPY_LOCAL", "0"))
COPY_START = int(os.getenv("BAR_COPY_START", "32"))
COPY_MAX = int(os.getenv("BAR_COPY_MAX", "128"))
COPY_GUESS = os.getenv("BAR_COPY_GUESS", "0") == "1"
EDIT_TAIL = int(os.getenv("BAR_EDIT_TAIL", "0"))
SEEK = int(os.getenv("BAR_SEEK", "0"))
SEEK_SLOTS = int(os.getenv("BAR_SEEK_SLOTS", "10"))
ARCHIVE_AT = int(os.getenv("BAR_ARCHIVE_AT", "0"))
ARCHIVE_KIND = os.getenv("BAR_ARCHIVE_KIND", "file")
COMPILE_LAYERS = os.getenv("BAR_COMPILE_LAYERS", "0") == "1"
HEAD_SKIP = os.getenv("BAR_HEAD_SKIP", "0") == "1"
if not 0 <= EDIT_TAIL < WINDOW:
    raise ValueError("The editable suffix must fit inside the local history")
if COPY_START not in (16, 32, 64, 96, 128):
    raise ValueError("Invalid initial speculative copy size")
if COPY_MAX not in (128, 256, 384, 512):
    raise ValueError("Invalid speculative copy limit")
TARGET_WINDOW = os.getenv("BAR_TARGET_WINDOW", "0") == "1"
WINDOW_KERNEL = os.getenv("BAR_WINDOW", "0") == "1"
GROUPED_TREE = os.getenv("BAR_TREE", "original") == "grouped"
TREE_TEMPERATURE = float(os.getenv("BAR_TREE_TEMP", "1.5"))
TREE_LATE = float(os.getenv("BAR_TREE_LATE", str(TREE_TEMPERATURE)))
TREE_BIAS = float(os.getenv("BAR_TREE_BIAS", "1"))
TREE_COST = {
    int(k): float(v)
    for k, v in (pair.split("=") for pair in os.getenv("BAR_TREE_COST", "").split(",") if pair)
}
AUTO_MS = float(os.getenv("BAR_AUTO_MS", "0"))
ROW_NS = float(os.getenv("BAR_ROW_NS", "39"))
AUTO_AT = int(os.getenv("BAR_AUTO_AT", "65536"))
AUTO_WIDTHS = adaptive_widths()
if AUTO_MS < 0 or (AUTO_MS and (ROW_NS <= 0 or WIDTH != 8 or AUTO_AT < 0)):
    raise ValueError("Adaptive verification needs an eight-row tree and positive costs")
CHAIN_AT = int(os.getenv("BAR_CHAIN_AT", "-1"))
CHAIN_WIDTH = int(os.getenv("BAR_CHAIN_WIDTH", str(min(WIDTH, 16))))
BUFFER_AT = int(os.getenv("BAR_BUFFER_AT", "-1"))
BUFFER_STEP = int(os.getenv("BAR_BUFFER_STEP", "8192"))
NORMALIZED_AT = int(os.getenv("BAR_NORMALIZED_AT", "-1"))
BRANCH_AT = int(os.getenv("BAR_BRANCH_AT", "-1"))
BRANCH_PARTS = int(os.getenv("BAR_BRANCH_PARTS", "192"))
LONG_AT = int(os.getenv("BAR_LONG_AT", str(BRANCH_AT)))
LONG_WIDTH = int(os.getenv("BAR_LONG_WIDTH", "0"))
if LONG_WIDTH and not 4 <= LONG_WIDTH <= 32:
    raise ValueError("Long verification width must be 4 to 32")
if not 4 <= CHAIN_WIDTH <= 16 or not 128 <= BUFFER_STEP <= 32768:
    raise ValueError("Invalid long-context settings")
TRACE = os.getenv("BAR_TRACE") == "1"
if min(TREE_TEMPERATURE, TREE_LATE, TREE_BIAS) <= 0:
    raise ValueError("Proposal control parameters must be positive")
if any(not 4 <= k <= WIDTH or v <= 0 for k, v in TREE_COST.items()):
    raise ValueError("Verification costs must be positive and fit within BAR_WIDTH")
if not 1024 <= CONTEXT <= 1048576:
    raise ValueError("GLIMMER_CONTEXT must be in [1024, 1048576]")
PREFILL = int(os.getenv("BAR_PREFILL", "512"))
if not 128 <= PREFILL <= 2048 or PREFILL % 128:
    raise ValueError("BAR_PREFILL must be a multiple of 128 up to 2048")
# Native <|start|>assistant to header, followed by =self or =user.
ASSISTANT_TO = (200022, 140680, 328)
SELF, USER, MESSAGE = 19669, 76976, 200023
COPY_PATHS = [list(range(i + 1)) for i in range(COPY_MAX)]


def model_files(draft=False):
    repo = REPO + ("-assistant" if draft else "")
    rev = DRAFT_REV if draft else TARGET_REV
    # Shard four contains only the vision tower and projector.
    files = (
        ["model.safetensors"] if draft else [f"model-{i:05d}-of-00004.safetensors" for i in (1, 2, 3)]
    )
    return [(repo, name, rev) for name in files]


def model_path(repo, name, rev):
    return hf_hub_download(repo, name, revision=rev)


def load(draft=False):
    raw = {}
    for file in model_files(draft):
        path = model_path(*file)
        raw.update((k.removeprefix("model.language_model."), v) for k, v in mx.load(path).items())

    def matrix(*names, embed=False):
        parts = [
            mx.concatenate([raw.pop(f"{key}.weight_{attr}") for key in names])
            for attr in ("packed", "scale", "offset")
        ]
        weights = parts if embed else pack(*parts)
        mx.eval(weights)
        return weights

    weights = {}
    if draft:
        weights["fc"] = matrix("fc")
    else:
        weights["embed"] = matrix("embed_tokens", embed=True)
        weights["head"] = matrix("lm_head")
    for i in range(5 if draft else 52):
        p = f"layers.{i}."
        a, f = p + "self_attn.", p + "mlp."
        if draft:
            weights[p + "q"] = matrix(a + "q_proj")
            weights[p + "kv"] = matrix(a + "k_proj", a + "v_proj")
        else:
            weights[p + "qkvg"] = matrix(*(a + t + "_proj" for t in ("q", "k", "v", "gate")))
        weights[p + "o"] = matrix(a + "o_proj")
        weights[p + "ff"] = matrix(f + "gate_proj", f + "up_proj")
        weights[p + "down"] = matrix(f + "down_proj")
    for name, x in raw.items():
        x = x.astype(mx.float16 if draft else mx.float32)
        weights[name.removesuffix(".weight")] = x + 1 if not draft and "layernorm" in name else x
    mx.eval(weights)
    return tree_unflatten(weights)


def embed(weights, ids):
    packed, s, o = (v[ids] for v in weights["embed"])
    q = mx.stack([packed & 15, packed >> 4], axis=-1).reshape(len(ids), -1, 256)
    return ((q.astype(mx.float32) + o[..., None]) * s[..., None]).reshape(len(ids), -1)


def norm(x, w=None, eps=1e-5):
    return mx.fast.rms_norm(x, w, eps)


def heads(x):
    return x.reshape(1, len(x), -1, 128).swapaxes(1, 2)


def rope(x, pos):
    # A tree has one offset per row. MLX takes one offset per batch item.
    batch = isinstance(pos, mx.array)
    x = mx.fast.rope(
        x.swapaxes(0, 2) if batch else x,
        128,
        traditional=False,
        base=500000.0,
        scale=1.0,
        offset=pos,
    )
    return x.swapaxes(0, 2) if batch else x


@mx.compile
def masked_attention(q, k, v, mask):
    # Group the 16 query heads sharing each KV head into one matrix multiply.
    n = k.shape[2]
    queries = (q * 128**-0.5).reshape(1, 2, -1, 128)
    scores = (queries @ k.swapaxes(-1, -2)).reshape(1, 32, q.shape[2], n)
    p = mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1, precise=True)
    return (p.reshape(1, 2, -1, n) @ v).reshape(q.shape)


def attention_parts(past):
    # Shorter histories do not justify a 64-way reduction.
    return BRANCH_PARTS if past >= 65536 else min(32, BRANCH_PARTS)


def append_history(k, v, cache, layer, local):
    # Keep the entire tentative block until the target has decided how much to commit.
    k, v = k.astype(mx.float16), heads(v).astype(mx.float16)
    previous = cache.get(layer)
    if (
        not local
        and BUFFER_AT >= 0
        and (
            isinstance(previous, History)
            or (previous is not None and previous[0].shape[2] >= BUFFER_AT)
        )
    ):
        cache[layer] = extend(previous, (k, v), BUFFER_STEP)
        k, v = cache[layer].view()
    else:
        if previous is not None:
            k, v = (mx.concatenate(pair, axis=2) for pair in zip(previous, (k, v)))
        cache[layer] = (k, v)
    return k, v


def attention(q, k, v, cache, layer, local=True, mask="causal", *, target_window=False):
    q = q.astype(mx.float16)
    k, v = append_history(k, v, cache, layer, local)
    # Tree masks already account for the window at each branch depth.
    m, n = q.shape[2], k.shape[2]
    # The assistant also uses local attention, with learned gains. Only the
    # normalized target is eligible for the fixed-range attention kernel.
    if (
        local
        and target_window
        and TARGET_WINDOW
        and 512 <= n
        and m <= 128
        and (isinstance(mask, str) or (isinstance(mask, mx.array) and mask.shape == (m, n)))
    ):
        from global_metal import normalized_attention

        y = normalized_attention(q, k, v, None if isinstance(mask, str) else mask, window=WINDOW)
        return y.swapaxes(1, 2).reshape(m, -1).astype(mx.float32)
    fused_window = WINDOW_KERNEL and local and n > WINDOW and m > WIDTH and isinstance(mask, str)
    if local and n > WINDOW and not isinstance(mask, mx.array) and not fused_window:
        distance = mx.arange(n - m, n)[:, None] - mx.arange(n)
        mask = distance < WINDOW if mask is None else (distance < WINDOW) & (distance >= 0)
    if (
        not local
        and 0 <= NORMALIZED_AT <= n - m
        and 1 < m <= 2048
        and (isinstance(mask, str) or (isinstance(mask, mx.array) and mask.shape == (m, m)))
    ):
        from global_metal import normalized_attention

        y = normalized_attention(q, k, v, None if isinstance(mask, str) else mask)
    elif not local and 0 <= BRANCH_AT <= n - m and m <= 32 and isinstance(mask, mx.array):
        from branch_metal import branch_attention

        y = branch_attention(q, k, v, mask, parts=attention_parts(n - m))
    elif fused_window:
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=128**-0.5, mask="causal", window_size=WINDOW
        )
    elif (
        (
            m in (WIDTH, DRAFT_WIDTH, CHAIN_WIDTH, LONG_WIDTH)
            or m in TREE_COST
            or (AUTO_MS and m in AUTO_WIDTHS)
        )
        and k.shape[1] == 2
        and isinstance(mask, mx.array)
    ):
        if GROUPED_TREE and not local:
            y = mx.fast.scaled_dot_product_attention(
                q.reshape(1, 2, 16 * m, 128), k, v, scale=128**-0.5, mask=mask, force_fused=True
            ).reshape(q.shape)
        else:
            y = masked_attention(q, k, v, mask)
    else:
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
    return y.swapaxes(1, 2).reshape(m, -1).astype(mx.float32)


def trim(cache, rejected, draft=False, rows=None, verified=False, width=None):
    if width is None:
        width = WIDTH
    if verified and BUFFER_AT >= 0:
        commit(cache, rejected, rows, width)
    for i, pair in cache.items():
        if isinstance(pair, History):
            if not verified and rejected:
                cache[i] = pair.shorter(pair.end - rejected)
            continue
        end = pair[0].shape[2] - rejected
        start = max(0, end - WINDOW + 1) if draft or i % 4 != 3 else 0
        if rows is None:
            cache[i] = tuple(t[:, :, start:end] for t in pair)
        else:
            cache[i] = tuple(
                mx.concatenate([t[:, :, start:-width], t[:, :, rows]], axis=2) for t in pair
            )


@mx.compile
def mlp(x, ff, down, draft=False):
    pair = linear(x, ff, draft=draft)
    if not draft:
        return linear(pair, down, swiglu=True)
    gate, up = mx.split(pair, 2, axis=-1)
    return linear(mx.sigmoid(gate) * gate * up, down, draft=True)


@mx.compile
def heads_in(x, scale, packed):
    q, k, v, gate = mx.split(linear(norm(x, scale), packed), [4096, 4352, 4608], axis=-1)
    return norm(heads(q)) * 3.87, norm(heads(k)), v, gate


@mx.compile
def final_kv(x, scale, packed):
    # Complete 32-channel packs can be selected by output row. A middle
    # prefill piece only needs the 512 K/V channels in the final layer.
    codes, metadata = packed
    kv = codes[4096:4608], mx.contiguous(metadata[:, 4096:4608])
    k, v = mx.split(linear(norm(x, scale), kv), 2, axis=-1)
    return norm(heads(k)), v


@mx.compile
def block_out(x, y, gate, projection, post_attn, pre_ffn, ff, down, post_ffn):
    a = linear(y * mx.sigmoid(gate), projection)
    x = x + norm(a, post_attn, 1e-8)
    y = mlp(norm(x, pre_ffn), ff, down)
    return x + norm(y, post_ffn, 1e-8)


def target(w, ids, cache, pos, paths=None, *, need_logits=True):
    full_mask = local_mask = "causal"
    compact = 0 <= BRANCH_AT <= pos and len(ids) <= 32
    if paths and len(paths[-1]) != len(paths):
        # Rows see their own ancestors and the committed history at their depth.
        depth = mx.array([len(p) - 1 for p in paths])
        tree = mx.array([[j in p for j in range(len(paths))] for p in paths])
        past = mx.arange(-min(pos, WINDOW - 1), 0)
        full_mask = tree if compact else mx.pad(tree, ((0, 0), (pos, 0)), constant_values=True)
        if GROUPED_TREE and not compact:
            full_mask = mx.tile(full_mask, (16, 1))
        local_mask = mx.concatenate([depth[:, None] - past < WINDOW, tree], axis=1)
        pos = pos + depth
    elif compact and len(ids) > 8 and not 0 <= NORMALIZED_AT <= pos:
        # The native narrow causal kernel is effective through eight rows.
        # For wider blocks only the tentative suffix needs a triangular mask.
        full_mask = mx.tril(mx.ones((len(ids), len(ids)), dtype=mx.bool_))
    x = norm(embed(w, ids))
    features = []
    for i, layer in enumerate(w["layers"]):
        if i == 51 and not need_logits:
            assert paths is None
            k, v = final_kv(x, layer["input_layernorm"], layer["qkvg"])
            append_history(k, v, cache, i, False)
            return None, mx.concatenate(features, axis=-1)
        if COMPILE_LAYERS:
            q, k, v, gate = heads_in(x, layer["input_layernorm"], layer["qkvg"])
        else:
            u = norm(x, layer["input_layernorm"])
            q, k, v, gate = mx.split(linear(u, layer["qkvg"]), [4096, 4352, 4608], axis=-1)
            q, k = norm(heads(q)) * 3.87, norm(heads(k))
        local = i % 4 != 3
        if local:
            q, k = rope(q, pos), rope(k, pos)
        # All final-layer K/V rows are needed by later turns. Only the last
        # query can contribute to the next prediction, and it sees the entire
        # prompt. Verification still needs every proposed query.
        if paths is None and i == 51:
            x, q, gate = x[-1:], q[:, :, -1:], gate[-1:]
            full_mask = "causal"
        y = attention(q, k, v, cache, i, local, local_mask if local else full_mask, target_window=local)
        if COMPILE_LAYERS:
            x = block_out(
                x,
                y,
                gate,
                layer["o"],
                layer["post_attention_layernorm"],
                layer["pre_feedforward_layernorm"],
                layer["ff"],
                layer["down"],
                layer["post_feedforward_layernorm"],
            )
        else:
            y = linear(y * mx.sigmoid(gate), layer["o"])
            x = x + norm(y, layer["post_attention_layernorm"], 1e-8)
            y = mlp(norm(x, layer["pre_feedforward_layernorm"]), layer["ff"], layer["down"])
            x = x + norm(y, layer["post_feedforward_layernorm"], 1e-8)
        if i in (1, 13, 25, 37, 49):
            features.append(x)
    logits = linear(norm(x, w["norm"]), w["head"])
    return logits, mx.concatenate(features, axis=-1)


def convolve(x, kernel):
    lag = mx.concatenate([mx.zeros_like(x[:1]), x[:-1]])
    return kernel[:, 0] * x + kernel[:, 1] * lag


def conv_input(x, conv):
    dynamic = x.astype(mx.float16) @ conv["kernel_projection"].T
    kernel = mx.repeat(dynamic.reshape(len(x), 2, 2, -1), 16, axis=-1) + conv["base_kernel"]
    return convolve(x, kernel[:, 0]), kernel[:, 1]


# Fuse the small elementwise operations around the five DFlash layers.
# The target never uses these projections or their speculative choices.
compiled_conv_input = mx.compile(conv_input)
compiled_convolve = mx.compile(convolve)


def top16(logits):
    # Only the 16 groups with the largest maxima can contain a winner.
    groups = logits.reshape(len(logits), -1, 64)
    keep = mx.sort(mx.argsort(-groups.max(axis=-1))[:, :16])
    candidates = (keep[:, :, None] * 64 + mx.arange(64)).flatten(1)
    row = mx.arange(len(logits))[:, None]
    best = mx.argsort(-logits[row, candidates])[:, :16]
    ids = candidates[row, best]
    return ids, logits[row, ids]


def verification_costs(pos):
    """Estimated round cost in ms. Attention grows with keys times query rows."""
    if TREE_COST or not AUTO_MS or pos < AUTO_AT:
        return TREE_COST
    row_ms = pos * ROW_NS / 1e6
    return {rows: AUTO_MS + row_ms * rows for rows in AUTO_WIDTHS}


def propose(w, d, anchor, features, cache, pos, *, return_lattice=False):
    project_conv = compiled_conv_input if COMPILE_DRAFT else conv_input
    apply_conv = compiled_convolve if COMPILE_DRAFT else convolve
    chain = 0 <= CHAIN_AT <= pos
    width = CHAIN_WIDTH if chain else DRAFT_WIDTH
    ids = mx.array([anchor] + [201818] * (width - 1))
    x = embed(w, ids)
    context = norm(linear(features, d["fc"], draft=True), d["hidden_norm"])
    for i, layer in enumerate(d["layers"]):
        u, out = project_conv(norm(x, layer["input_layernorm"]), layer["attention_conv"])
        q = linear(u, layer["q"], draft=True)
        k, v = mx.split(linear(mx.concatenate([context, u]), layer["kv"], draft=True), 2, axis=-1)
        q = rope(norm(heads(q), layer["self_attn"]["q_norm"]), pos)
        k = rope(norm(heads(k), layer["self_attn"]["k_norm"]), pos - len(context))
        y = attention(q, k, v, cache, i, mask=None)
        x = x + apply_conv(linear(y, layer["o"], draft=True), out)
        u, out = project_conv(norm(x, layer["post_attention_layernorm"]), layer["mlp_conv"])
        x = x + apply_conv(mlp(u, layer["ff"], layer["down"], draft=True), out)
    trim(cache, width, draft=True)

    h = norm(x, d["norm"])
    prediction = (
        linear(h[1:], w["head"], draft=True) if HEAD_SKIP else linear(h, w["head"], draft=True)[1:]
    )
    top, unary = top16(prediction)
    selector = d["candidate_selector"]
    hidden = h[1:].astype(mx.float16) @ selector["hidden_projection"].T
    edges = hidden[:, None] * selector["successor_codebook"][top]
    prev = mx.concatenate([mx.full((1, 16), anchor), top[:-1]])
    scores = unary[:, None] + selector["predecessor_codebook"][prev] @ edges.swapaxes(1, 2)
    if return_lattice:
        return top, scores
    temp = TREE_TEMPERATURE
    if TREE_LATE != TREE_TEMPERATURE:
        t = mx.minimum(1.0, mx.arange(width - 1, dtype=mx.float32) / 7)
        temp = (TREE_TEMPERATURE + (TREE_LATE - TREE_TEMPERATURE) * t)[:, None, None]
    probs = mx.softmax(scores / temp, axis=-1).tolist()
    top = top.tolist()

    # With a large history, causal flash attention can be much cheaper than a
    # branch mask. Only the proposal changes. The target still verifies every row.
    if chain:
        tokens, k = [anchor], 0
        for i in range(width - 1):
            k = max(range(16), key=probs[i][k].__getitem__)
            tokens.append(top[i][k])
        return tokens, COPY_PATHS[:width]

    # Expand the most likely prefix first. The min-heap holds negative probabilities.
    queue = [(-1.0, [], 0, anchor)]
    tokens, paths = [], []
    # Split global attention as soon as the new kernel is advantageous.
    # Keep the wider proposal tree until long-history reads dominate a round.
    limit_long = LONG_WIDTH and 0 <= LONG_AT <= pos
    budget = LONG_WIDTH if limit_long else WIDTH
    costs = {} if limit_long else verification_costs(pos)
    best, best_width, mass = 0.0, budget, 0.0
    for i in range(budget):
        weight, parent, k, token = heappop(queue)
        tokens.append(token)
        paths.append(parent + [i])
        if costs:
            # Estimated accepted rows divided by measured total block time.
            # Undo the depth prior when counting the probability of a branch.
            mass += -weight / TREE_BIAS ** len(parent)
            if i + 1 in costs and mass / costs[i + 1] > best:
                best = mass / costs[i + 1]
                best_width = i + 1
        if i < budget - 1 and len(parent) < width - 1:
            for j, prob in enumerate(probs[len(parent)][k]):
                heappush(queue, (weight * prob * TREE_BIAS, paths[-1], j, top[len(parent)][j]))
    return tokens[:best_width], paths[:best_width]


def limit_tree(ids, paths, remaining):
    """Discard descendants beyond the reply budget. Siblings still help."""
    if len(paths[-1]) == len(paths):
        return ids[:remaining], paths[:remaining]
    if all(len(p) <= remaining for p in paths):
        return ids, paths
    retained = [i for i, path in enumerate(paths) if len(path) <= remaining]
    index = {i: j for j, i in enumerate(retained)}
    return [ids[i] for i in index], [[index[node] for node in paths[i]] for i in index]


def sample(logits, temperature):
    if not temperature:
        return mx.argmax(logits, axis=-1)
    return mx.random.categorical(20 * mx.tanh(logits * (0.19611613513818404 / 20)) / temperature)


def accept(ids, paths, picks, recent, tools=False):
    path, block = [], []
    token = ids[0]
    for i, branch in enumerate(paths):
        if branch[:-1] == path and ids[i] == token:
            path = branch
            recent.append(token)
            token = picks[i]
            # Without tools, only allow reasoning and a direct answer.
            if not tools and tuple(recent) == ASSISTANT_TO and token != SELF:
                token = USER
            block.append(token)
            if token in (200001, 200008):
                break
    return path, block


def system_cache(file, tokens, snapshot=None):
    """One private, replaceable checkpoint. Only the system prefix goes to disk."""
    if file is None or len(tokens) < 1024:
        return
    # A saved state belongs to one cache schema, model pair and math profile.
    options = sorted((k, v) for k, v in os.environ.items() if k.startswith("BAR_"))
    identity = (2, TARGET_REV, DRAFT_REV, CONTEXT, PREFILL, WINDOW_KERNEL, options, tokens)
    key = sha256(repr(identity).encode()).hexdigest()
    try:
        if snapshot is None:
            if not file.is_file():
                return
            data, meta = mx.load(file, return_metadata=True)
            if meta.get("prefix") == key:
                kv = {i: (data[f"k{i}"], data[f"v{i}"]) for i in range(52)}
                mx.eval(kv, data["hidden"])
                logging.info("Restored %d system tokens from disk", len(tokens))
                return tokens, kv, [data["hidden"]], {}
        else:
            _, kv, states, _ = snapshot
            data = {
                f"{name}{i}": t
                for i, pair in kv.items()
                for name, t in zip("kv", pair.view() if isinstance(pair, History) else pair)
            }
            data["hidden"] = mx.concatenate(states)[1 - WINDOW :]
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=file.parent) as tmp:
                path = Path(tmp) / file.name
                mx.save_safetensors(path, data, {"prefix": key})
                path.chmod(0o600)
                path.replace(file)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        logging.warning("Skipping system cache: %s", exc)


def overlap(prompt, tokens, start):
    # Never skip the final input. We need its logits to seed generation.
    hi = min(len(prompt) - 1, len(tokens))
    if hi < start or prompt[:start] != tokens[:start]:
        return 0
    if prompt[start:hi] == tokens[start:hi]:
        return hi
    lo = start
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if prompt[lo:mid] == tokens[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def fork_prefix(entry, end):
    # A prefix ending anywhere within the most recent window can be rebuilt
    # from two local snapshots. The global KV is already a complete history.
    tokens, full, final, draft, (start, local, prior) = entry
    count = end - start
    span = len(tokens) - start
    assert 0 <= count <= span < WINDOW
    cache = {}
    for i, pair in full.items():
        if i % 4 == 3:
            cache[i] = (
                pair.shorter(end) if isinstance(pair, History) else tuple(t[:, :, :end] for t in pair)
            )
            continue
        tail = tuple(t[:, :, t.shape[2] - span : t.shape[2] - span + count] for t in pair)
        if i in local:
            tail = tuple(
                mx.concatenate(pair, axis=2)[:, :, 1 - WINDOW :] for pair in zip(local[i], tail)
            )
        cache[i] = tail
    hidden = final[0]
    new = hidden[len(hidden) - span : len(hidden) - span + count]
    states = mx.concatenate(prior + [new])[1 - WINDOW :] if prior else new
    return end, cache, [states], draft.copy()


def edit_base(entry, length, matched):
    """Keep a rewind point across repeated branches of the same prompt."""
    if not EDIT_TAIL:
        return None
    start = max(0, length - EDIT_TAIL)
    if start >= matched:
        # The prefill loop will capture a new checkpoint on the way in.
        return None
    if entry[4][0] >= start:
        return entry[4]
    # A longer question has moved the earliest editable position. Advance
    # just that far, keeping target rows and assistant inputs in sync.
    _, snapshot, states, _ = fork_prefix(entry, start)
    local = {i: pair for i, pair in snapshot.items() if i % 4 != 3}
    mx.eval(local, states)
    return start, local, states


def cached_prefix(prompt, saved, system):
    best = 0, {}, [], {}
    candidates = [system, *(item for entry in saved for item in entry)]
    delayed = None
    for entry in filter(None, candidates):
        tokens, kv, states, draft = entry[:4]
        if len(entry) == 5 and len(tokens) > best[0]:
            start, _, prior = entry[4]
            # An archive restore begins with target KV only. If the next
            # question is shorter, its new rows may not fill the assistant
            # window. In that case try an older checkpoint or the archive.
            available = sum(map(len, prior)) + (draft[0][0].shape[2] if draft else 0)
            if available + len(prompt) - start < min(len(prompt), WINDOW - 1):
                continue
            match = overlap(prompt, tokens, start)
            # A common chat template alone is cheaper to read than to rebuild.
            if match > best[0] and (match >= 64 or match == min(len(prompt) - 1, len(tokens))):
                best = match, {}, [], {}
                delayed = entry
        elif (
            len(entry) == 4 and best[0] < len(tokens) < len(prompt) and prompt[: len(tokens)] == tokens
        ):
            best = len(tokens), kv.copy(), states, draft.copy()
            delayed = None
    if delayed is not None:
        base = edit_base(delayed, len(prompt), best[0])
        return *fork_prefix(delayed, best[0]), base
    return *best, None


def own_prefix(prefix, cache, pos, new_length=0):
    """Retire superseded large branches before donating a global buffer.

    This runs under the one-user lock after moving the edit archive into
    the new request. Shorter views can still observe only their valid prefix.
    Never move a write boundary through a live system or external checkpoint.
    """
    saved = prefix["entries"]
    history = cache.get(3)
    keep = []
    if isinstance(history, History):
        # Keep at most two distinct rewind points. A continuation can use a
        # newer draft state while the next question still edits the source.
        for anchor in (item for entry in saved for item in entry):
            if not (
                anchor
                and len(anchor) == 5
                and isinstance(anchor[1].get(3), History)
                and anchor[1][3].storage is history.storage
            ):
                continue
            start = anchor[4][0]
            if keep and (start >= keep[0][4][0] or pos - len(anchor[0]) >= WINDOW):
                continue
            if len(anchor[0]) <= pos:
                keep.append(anchor)
            elif start < pos and new_length - start > EDIT_TAIL:
                # The new input would move past this rewind point. Clip
                # its snapshot before the global buffer overwrites it.
                _, kv, hidden, draft = fork_prefix(anchor, pos)
                keep.append((anchor[0][:pos], kv, hidden, draft, anchor[4]))
            if len(keep) == 2:
                break
    saved.clear()
    if keep:
        saved.append(keep)
    if "archive" in prefix or "seek" in prefix:
        return
    system = prefix.get("system")
    if system and len(system[0]) > pos:
        return
    for pair in cache.values():
        if isinstance(pair, History) and pair.end == pos:
            pair.storage["high"] = pos


def generate(
    w,
    d,
    prompt,
    temperature=0,
    prefix=None,
    tools=False,
    thinking=True,
    limit=CONTEXT,
    shared=0,
    patch_sources=None,
    edit_tokens=None,
):
    cache, draft_cache = {}, {}
    pos, features = 0, []
    book = None
    archive = None
    fork_base = None
    system = min(shared, 8192) // CHUNK * CHUNK
    if prefix is not None:
        # A background title request can arrive between turns of the same chat.
        saved = prefix.setdefault("entries", deque(maxlen=2))
        if system and (not prefix.get("system") or prefix["system"][0] != prompt[:system]):
            prefix["system"] = system_cache(prefix.get("file"), prompt[:system])
        pos, cache, features, draft_cache, fork_base = cached_prefix(
            prompt, saved, prefix.get("system")
        )
        # The other project's K/V rows are sufficient for the target. The
        # new suffix must fill the assistant's complete feature window.
        fork = prefix.pop("fork", None)
        if fork:
            end = len(fork[0])
            if pos < end <= len(prompt) - WINDOW + 1 and prompt[:end] == fork[0]:
                pos, cache, features, draft_cache, fork_base = end, fork[1], [], {}, None
                logging.info("Shared %d input tokens with the other document", pos)
        del fork
        if ARCHIVE_AT and len(prompt) >= ARCHIVE_AT:
            archive_cls = FileArchive if ARCHIVE_KIND == "file" else Archive
            archive = archive_cls(prompt, WINDOW, mx)
            matched = pos
            pos, cache, features, draft_cache = archive.resume(
                prefix.get("archive"), (pos, cache, features, draft_cache), overlap
            )
            if pos != matched:
                fork_base = None
            # Capture into a new history. If a request is cancelled, a missing
            # archive costs a cache miss, without exposing uncommitted rows.
            prefix.pop("archive", None)
            prefix.pop("seek", None)
        elif SEEK and len(prompt) > SEEK:
            old = prefix.get("seek")
            reused = old.candidate(prompt, pos, overlap) if old else None
            inherited = []
            if reused:
                (pos, cache, features, draft_cache), inherited = reused
                fork_base = None
            elif old and pos:
                inherited = old.retained(prompt, pos, overlap)
            book = Book(prompt, SEEK, SEEK_SLOTS, inherited)
            book.next = (pos // book.step + 1) * book.step
            # Release unrelated snapshots. A short title or follow-up should
            # not evict the long document that another turn may still edit.
            if not pos:
                prefix.pop("seek", None)
            del old
        if len(prompt) + limit > min(32768, CONTEXT // 2):
            own_prefix(prefix, cache, pos, len(prompt))
        prefix["reused"] = pos
        current = [None, None, None]
    logging.info("Reading prompt (%d tokens, %d reused)", len(prompt), pos)
    reading_started = time.perf_counter()
    last_report = pos
    while pos < len(prompt):
        start = pos
        end = min(start + PREFILL, len(prompt))
        if start < system < end:
            end = system
        last = end == len(prompt)
        if prefix is not None and fork_base is None and len(prompt) - start <= EDIT_TAIL:
            fork_base = (start, {i: t for i, t in cache.items() if i % 4 != 3}, features)
        if prefix is not None and last and start and fork_base is None:
            current[0] = prompt[:start], cache.copy(), features, draft_cache.copy()
        ids = mx.array(prompt[start:end])
        logits, hidden = target(w, ids, cache, pos, need_logits=last)
        if archive:
            archive.capture(end, cache, force=last)
        if prefix is not None and last and len(ids) > 1 and fork_base is None:
            # Replaying an identical prompt only needs to read its final token.
            # Slice local history before trimming away the preceding row.
            replay = cache.copy()
            trim(replay, 1)
            replay_hidden = mx.concatenate(features + [hidden.astype(mx.float16)])[-WINDOW:-1]
            current[2] = prompt[:-1], replay, [replay_hidden], draft_cache.copy()
            mx.eval(replay_hidden)
        trim(cache, 0)
        pos += len(ids)
        hidden = hidden.astype(mx.float16)  # The draft projection takes FP16 inputs.
        features = features + [hidden]
        while sum(map(len, features[1:])) >= WINDOW:
            features = features[1:]
        mx.eval(hidden, cache, logits if last else None)
        if book and not last and pos >= book.next:
            checkpoint = mx.concatenate(features)[1 - WINDOW :]
            mx.eval(checkpoint)
            book.capture(pos, cache, [checkpoint], draft_cache)
        if prefix is not None and pos == system and not draft_cache:
            prefix["system"] = prompt[:pos], cache.copy(), features, {}
            system_cache(prefix.get("file"), prompt[:pos], prefix["system"])
        if pos - last_report >= 512 and not last:
            last_report = pos
            logging.info(
                "  %d/%d tokens (%.3f s, %.2f GiB peak MLX)",
                pos,
                len(prompt),
                time.perf_counter() - reading_started,
                mx.get_peak_memory() / 2**30,
            )
        if prefix is not None and not last:
            try:
                yield []  # Let the server observe a disconnect between chunks.
            except GeneratorExit:
                # A client timeout late in a cold read can cost nearly an hour.
                # At this point all these rows are committed and evaluated.
                partial = prompt[:pos]
                states = mx.concatenate(features)[1 - WINDOW :]
                mx.eval(states)
                saved.appendleft([None, (partial, cache, [states], draft_cache), None])
                if archive:
                    archive.prompt = partial
                    archive.capture(pos, cache, force=True)
                    if archive.parts:
                        archive.finish(cache)
                        prefix["archive"] = archive
                logging.info("Kept %d tokens for a possible retry", pos)
                raise
    if prefix is not None:
        if archive and archive.parts:
            archive.finish(cache)
            prefix["archive"] = archive
            logging.info("Archived local history in %d segments", len(archive.parts))
        if book and book.points:
            book.finish(cache)
            prefix["seek"] = book
        saved.appendleft(current)
        committed = prompt.copy()
    features = mx.concatenate(features)[1 - WINDOW :]
    if prefix is not None:
        # A cancelled request or a one-token reply may end before verification.
        current[1] = prompt, cache.copy(), [features], draft_cache.copy()
        if fork_base is not None:
            current[0] = (*current[1], fork_base)
    recent = deque(prompt[-2:], maxlen=3)
    anchor = sample(logits, temperature).item()
    yield [anchor]
    # Start with one 32-row tile. Only widen after a fully verified match.
    copies = None
    if COPY_MIN and not temperature:
        alternative = edit_tokens() if EDIT_PROPOSALS and edit_tokens and not tools else None
        search = search_source(prompt, alternative)
        copies = CopySource(search, COPY_MIN, COPY_LOCAL, realign=COPY_REALIGN)
        if alternative and not thinking and anchor == alternative[0]:
            # The target supplied this first token. Begin verifying the
            # proposed source immediately, with no assistant pass first.
            copies.cursor = len(search) - len(alternative)
    if copies is not None:
        copies.accept([anchor])
    stops = range(WIDTH, len(prompt) - WIDTH + 2)
    lookup = (
        {tuple(prompt[i - WIDTH : i]): i for i in stops} if not temperature and copies is None else {}
    )
    tail = deque([anchor], maxlen=WIDTH)
    width = COPY_START
    patches = {}
    block = [anchor]
    last_position = min(len(prompt) + limit, CONTEXT) - 1
    while pos < last_position:
        remaining = last_position - pos
        if TRACE:
            started = time.perf_counter()
        # Build a small diff index only once the reply contains a hunk marker.
        if patch_sources is not None and not temperature and 19821 in block:
            for source in patch_sources():
                for i in range(WIDTH, len(source) - WIDTH + 1):
                    patches.setdefault(tuple(source[i - WIDTH : i]), (source, i))
            patch_sources = None
        match = lookup.get(tuple(tail))
        extra = copies.continuation(width - 1) if copies is not None else []
        patch = patches.get(tuple(tail))
        if patch:
            source, at = patch
            extra = source[at : at + 15]
        if remaining == 1:
            # The target need only score the current token. No draft can
            # contribute another input to the reply.
            ids, paths = [anchor], COPY_PATHS[:1]
            match, extra = None, []
        elif match or extra:
            ids = [anchor]
        else:
            first_draft = prefix is not None and DRAFT_REUSE and pos == len(prompt)
            if first_draft:
                history = prefix.setdefault("draft_history", DraftHistory(WINDOW, DRAFT_REUSE, overlap))
                before = len(features)
                features, draft_cache = history.resume(prompt, features, draft_cache)
                if before > len(features):
                    logging.info("Reused %d projected assistant rows", before - len(features))
            ids, paths = propose(w, d, anchor, features, draft_cache, pos)
            if first_draft:
                history.remember(prompt, draft_cache)
            features = None
            if len(paths[-1]) == WIDTH:
                match = lookup.get(tuple(ids))
            if copies is not None and COPY_GUESS:
                # Follow the highest-priority child at each level. A strong
                # source match can extend this draft into one longer chain.
                path = [0]
                for j, branch in enumerate(paths[1:], 1):
                    if branch[:-1] == path:
                        path = branch
                prediction = [ids[j] for j in path[1:]]
                if len(prediction) + 1 >= COPY_MIN or (copies.edit and len(prediction) >= 2):
                    extra = copies.continuation(width - 1 - len(prediction), prediction)
                    if len(extra) >= 4:
                        ids = [anchor] + prediction
                    else:
                        extra = []
        if extra:
            ids = (ids + extra)[: max(1, limit + len(prompt) - pos)]
            paths = COPY_PATHS[: len(ids)]
        elif match:
            available = min(len(prompt) - match + len(ids), limit + len(prompt) - pos, width)
            size = max(WIDTH, available // 32 * 32)
            ids += prompt[match : match + size - len(ids)]
            paths = COPY_PATHS[:size]
        if len(ids) > remaining:
            ids, paths = limit_tree(ids, paths, remaining)
        if pos + len(ids) >= CONTEXT:
            # The final target row predicts the last token. Do not allocate a
            # new global buffer block just to evaluate speculative overflow.
            ids = ids[: CONTEXT - 1 - pos]
            paths = paths[: len(ids)]
        if TRACE:
            proposed = time.perf_counter()
        logits, hidden = target(w, mx.array(ids), cache, pos, paths=paths)
        if tools and not thinking and ASSISTANT_TO[-1] in ids:
            # Mask only the self recipient, never the same token in code or prose.
            for i, path in enumerate(paths):
                if tuple((list(recent) + [ids[j] for j in path])[-3:]) == ASSISTANT_TO:
                    logits[i, SELF] = -mx.inf
        picks = sample(logits, temperature)
        mx.eval(picks, hidden, cache, draft_cache)
        path, block = accept(ids, paths, picks.tolist(), recent, tools)
        if TRACE:
            logging.info(
                "round pos=%d rows=%d accepted=%d tree=%d copy=%d propose_ms=%.2f verify_ms=%.2f",
                pos,
                len(ids),
                len(path),
                len(paths[-1]) != len(paths),
                bool(match or extra),
                (proposed - started) * 1e3,
                (time.perf_counter() - proposed) * 1e3,
            )
        width = COPY_MAX if len(path) == len(ids) >= 32 else COPY_START
        # A straight prefix needs only a slice. Gather noncontiguous rows otherwise.
        rows = None if path[-1] == len(path) - 1 else mx.array(path) - len(ids)
        trim(cache, len(ids) - len(path), rows=rows, verified=True, width=len(ids))
        pos += len(path)
        accepted = hidden[: len(path)] if rows is None else hidden[mx.array(path)]
        # The drafter needs every committed feature since its last pass.
        features = accepted if features is None else mx.concatenate([features, accepted])[1 - WINDOW :]
        if prefix is not None and pos <= len(prompt) + limit:
            # Only inputs on the verified path have KV. The last prediction is still pending.
            committed.extend(ids[i] for i in path)
            current[1] = committed, cache.copy(), [features], draft_cache.copy()
            if archive:
                archive.append_verified(committed, cache)
            # Repeated prompts and continuations share the same full-attention history.
            if len(prompt) > 32768:
                for i in range(3, len(cache), 4):
                    for state in (current[0], current[2]):
                        if state is not None:
                            size = len(state[0])
                            state[1][i] = (
                                cache[i].shorter(size)
                                if isinstance(cache[i], History)
                                else tuple(t[:, :, :size] for t in cache[i])
                            )
        anchor = block[-1]
        tail.extend(block)
        if copies is not None:
            copies.accept(block)
        yield block[:remaining]
