"""Double pass: an inference-only option for letter-readout models on Qwen3.5 backbones that runs blocks of middle
decoder layers twice inside the one forward pass. No weights are added or changed.

Each block [a, b] (inclusive) is run P = 2 times with damped steps,

    x_k = x_{k-1} + (G(x_{k-1}) - x_{k-1}) / P,   k = 1 .. P,

where x_0 is the hidden state entering layer a, G is layers a..b with their usual weights, and x_P goes on to layer
b + 1. The first G(x_0) is the normal pass; blocks run in order. For Sieve-9B-v4 (32 layers) the blocks are 12-17 and
18-23, so a pass runs 44 layer computations instead of 32.

Every question is answered as without the double pass: one row per question, or, for a long state shared by several
questions, the state run once and the questions continuing from it (LetterModel.state_once_rows). In that case each
repeated run k >= 2 of a layer has its own cache: its own linear-attention (convolution and recurrent) states and its
own attention keys and values, taken from the state pass's run k of that layer. A question then sees in run k what its
own row would see in run k; only the order of floating-point operations differs.

    LetterModel.load(path, double_pass=True)          # the default blocks for a 32-layer Qwen3.5 model
    LetterModel.load(path, double_pass="12-17,18-23")  # explicit blocks
"""
import torch

PASSES = 2
DEFAULT_BLOCKS = {32: "12-17,18-23"}       # Qwen3.5-9B: the middle layers
OFF = ("", "0", "false", "off", "no", "none")
ON = ("1", "true", "on", "yes", "default")


def parse(spec):
    """'12-17,18-23' -> [(12, 17), (18, 23)]"""
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if part:
            a, _, b = part.partition("-")
            out.append((int(a), int(b or a)))
    return out


def blocks_of(spec, n_layers):
    """The blocks of a double_pass option (True, 'on' or a layer spec such as '12-17,18-23'), checked against the
    model's layer count; None when the option is off."""
    if spec is None or spec is False or (isinstance(spec, str) and spec.strip().lower() in OFF):
        return None
    if spec is True or (isinstance(spec, str) and spec.strip().lower() in ON):
        if n_layers not in DEFAULT_BLOCKS:
            raise ValueError(f"no default double-pass blocks for a {n_layers}-layer model; give them, e.g. '12-17,18-23'")
        spec = DEFAULT_BLOCKS[n_layers]
    blocks = sorted(parse(spec), key=lambda w: w[0])
    if not blocks:
        raise ValueError(f"double_pass: no blocks in {spec!r}")
    for i, (a, b) in enumerate(blocks):
        if not 0 <= a <= b < n_layers:
            raise ValueError(f"double_pass: block {a}-{b} is outside layers 0-{n_layers - 1}")
        if i and a <= blocks[i - 1][1]:
            raise ValueError(f"double_pass: blocks {blocks[i - 1]} and {(a, b)} overlap")
    return blocks


class _Ctx:
    def __init__(self, blocks, passes, cfg):
        self.blocks, self.passes, self.cfg = blocks, passes, cfg
        self.layers = None
        self.calls = {}      # layer index -> (args, kwargs) of the current forward
        self.x0 = {}         # block index -> its input hidden states
        self.mode = None     # the current forward: "capture" (the state pass), "prefix" (questions after it) or None
        self.kv = {}         # (layer, run) -> the state pass's attention keys / values of run k >= 2
        self.lin = {}        # (layer, run) -> the state pass's linear-attention (conv, recurrent) states after run k

    def detect_mode(self):
        attn = [getattr(w.inner, "self_attn", None) for w in self.layers]
        attn = [m for m in attn if m is not None]
        if any(getattr(m, "sieve_capture", None) is not None for m in attn):
            return "capture"
        if any(getattr(m, "sieve_prefix", None) is not None for m in attn):
            return "prefix"
        return None


class LoopLayer(torch.nn.Module):
    """A decoder layer that, at the end of a block, runs the block again (damped steps)."""

    def __init__(self, inner, idx, ctx):
        super().__init__()
        self.inner, self.idx = inner, idx
        object.__setattr__(self, "ctx", ctx)        # shared, not a submodule

    def forward(self, hidden_states, *args, **kw):
        c = self.ctx
        if self.idx == 0:
            c.mode = c.detect_mode()
            if c.mode == "capture":                 # a new state: forget the previous one's run-k states
                c.kv.clear()
                c.lin.clear()
        c.calls[self.idx] = (args, kw)
        for k, (a, b) in enumerate(c.blocks):
            if self.idx == a:
                c.x0[k] = hidden_states
        out = self.inner(hidden_states, *args, **kw)
        for k, (a, b) in enumerate(c.blocks):
            if self.idx == b and c.passes > 1:
                x = c.x0.pop(k)
                for step in range(1, c.passes + 1):
                    gx = out if step == 1 else self._block(x, a, b, step)
                    xf = x.float()
                    x = (xf + (gx.float() - xf) / c.passes).to(x.dtype)
                out = x
        return out

    def _block(self, x, a, b, step):
        c = self.ctx
        for j in range(a, b + 1):
            args, kw = c.calls[j]
            x = _run(c, j, step, x, args, kw)
        return x


def _run(c, j, step, x, args, kw):
    """Run k = step of layer j: without a cache as it is; with one, in this run's own cache slot (and, in the state /
    question passes of state_once_rows, with this run's own captured / continued attention keys and values)."""
    inner = c.layers[j].inner
    cache = kw.get("past_key_values")
    if cache is None:
        return inner(x, *args, **kw)
    key = (j, step)
    slots = cache.__dict__.setdefault("_sieve_loop_slots", {})
    if key not in slots:
        fresh = cache.__dict__.setdefault("_sieve_loop_fresh", {})
        if step not in fresh:
            from transformers import DynamicCache
            fresh[step] = DynamicCache(config=c.cfg)
        slot = fresh[step].layers[j]
        if c.mode == "prefix" and key in c.lin:     # the questions continue from the state's run-k linear states
            conv, rec = c.lin[key]
            B = x.shape[0]
            conv_b, rec_b = conv.expand(B, *conv.shape[1:]), rec.expand(B, *rec.shape[1:])
            slot.lazy_initialization(conv_states=conv_b, recurrent_states=rec_b, conv_kernel_size=conv.shape[-1])
            slot.conv_states[0].copy_(conv_b)
            slot.recurrent_states[0].copy_(rec_b)
            slot.has_previous_state[0] = True
        slots[key] = slot
    attn = getattr(inner, "self_attn", None)
    tmp = saved = None
    if attn is not None and c.mode == "capture":
        saved = attn.sieve_capture
        tmp = {"kv": {}, "sliding_keys": saved.get("sliding_keys", 0)}
        attn.sieve_capture = tmp
    elif attn is not None and c.mode == "prefix":
        saved = attn.sieve_prefix
        attn.sieve_prefix = c.kv[key]
    orig = cache.layers[j]
    cache.layers[j] = slots[key]
    try:
        out = inner(x, *args, **kw)
    finally:
        cache.layers[j] = orig
        if attn is not None and c.mode == "capture":
            attn.sieve_capture = saved
        elif attn is not None and c.mode == "prefix":
            attn.sieve_prefix = saved
    if c.mode == "capture":
        if tmp is not None:
            c.kv[key] = tmp["kv"][attn]
        s = slots[key]
        if getattr(s, "recurrent_states", None) is not None and s.recurrent_states.get(0) is not None:
            c.lin[key] = (s.conv_states[0], s.recurrent_states[0])
    return out


def attach(model, spec):
    """Turn the double pass on for a LetterModel (Qwen3.5 backbone, one device). Returns the blocks, or None if spec is
    off. Wraps the backbone's decoder layers in place; the weights are not touched."""
    lm = model.lm
    blocks = blocks_of(spec, len(lm.layers))
    if blocks is None:
        return None
    if getattr(model, "double_pass", None):
        raise ValueError("the double pass is already on")
    if not getattr(model, "recurrent", False):
        raise ValueError("double_pass is implemented for letter-readout models on Qwen3.5 backbones only")
    if getattr(model.full, "hf_device_map", None) and len(set(model.full.hf_device_map.values())) > 1:
        raise ValueError("double_pass does not work with a model split over several GPUs (devices)")
    ctx = _Ctx(blocks, PASSES, getattr(lm, "config", None))
    wrapped = torch.nn.ModuleList([LoopLayer(layer, i, ctx) for i, layer in enumerate(lm.layers)])
    ctx.layers = wrapped
    lm.layers = wrapped
    model.double_pass = blocks
    return blocks
