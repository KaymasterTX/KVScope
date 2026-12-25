"""Joint key/value interventions on Qwen3. Search and measurement primitives.

This is a compact export of the original experiment functions. The only
name changes are local disambiguation of two geometry helpers. Stage 1
constructs fixed caches and the observations available to the analyst.
Stages 2 and 3 use the joint gradient during discovery. Stage 4 runs the
downstream control and records the full comparison for all four layouts.
"""

from torch.nn.attention import SDPBackend

from torch.nn.attention import sdpa_kernel

from transformers.cache_utils import DynamicCache

import hashlib

import math

import numpy as np

import torch


# 1. Build the old cache, splice one source column and read the colon.


def legacy(cache):
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    if hasattr(cache, "layers"):
        cache = [(layer.keys, layer.values) for layer in cache.layers]
    if any(len(layer) != 2 or layer[0].shape != layer[1].shape for layer in cache):
        raise ValueError("expected standard key/value pairs")
    return tuple((k, v) for k, v in cache)


def dynamic(pairs):
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(pairs)
    out = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        out.update(k, v, i)
    return out


SINGLES = [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2)]

JOINT = [(1, 1), (1, 2), (2, 1), (2, 2)]


def prepare(r, xs, db):
    num = xs[0]["prefix"]
    assert all(x["prefix"] == num for x in xs)
    words = r.as_tensor([[r.one(" " + v) for v in x["values"]] for x in xs])
    answers = words.repeat_interleave(4, 0)
    name = r.as_tensor([r.one(x["people"][0]) for x in xs]).repeat_interleave(4)
    loc = r.as_tensor(
        [x["ids"][db][b][:num].index(r.one(" " + x["people"][0])) + 2 for x in xs for b in range(4)]
    )
    z = r.as_tensor([s for x in xs for s in x["ids"][db]])
    colon = r.as_tensor([r.one(":")] * len(z))
    assert torch.equal(z.gather(-1, loc[:, None])[:, 0], answers[:, 0])
    ids = torch.cat([z, name[:, None], colon[:, None]], 1)
    y = r.model(input_ids=ids, use_cache=True, logits_to_keep=3)
    pairs = tuple(
        (k[:, :, :-1].contiguous(), v[:, :, :-1].contiguous()) for k, v in legacy(y.past_key_values)
    )
    cold = y.logits[:, -1].float()
    first = y.logits[:, :-1].float().argmax(-1)
    ix = torch.arange(len(ids), device=r.device)

    def take(bank):
        return torch.stack([torch.stack([kv[p][ix, :, loc] for kv in bank]) for p in [0, 1]])

    vectors = [take(pairs)]
    for label in [4, 5]:
        counter = z[:, :num].scatter(1, loc[:, None], answers[:, label : label + 1])
        assert ((counter != z[:, :num]).sum(1) == 1).all()
        q = r.model.model(input_ids=counter, use_cache=True)
        vectors.append(take(legacy(q.past_key_values)))
    # Each element is [L,B,KV,3,D]. The three possible facts are old and two alternatives.
    keys, values = torch.stack(vectors, dim=-2).unbind(0)
    return dict(
        r=r,
        xs=xs,
        db=db,
        bank=pairs,
        loc=loc,
        words=answers,
        history=first,
        cold=cold,
        expected=torch.stack([name, colon], 1),
        keys=keys,
        values=values,
        tok=colon[:, None],
        ix=ix,
    )


def port(e, j, i):
    def col(n, a, k, c):
        if c == 0:
            return a
        z = a.clone()
        z[e["ix"], :, e["loc"]] = e[k][n, :, :, c]
        return z

    return dynamic(
        tuple((col(n, k, "keys", j), col(n, v, "values", i)) for n, (k, v) in enumerate(e["bank"]))
    )


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return x * c[:, None] + torch.cat([-b, a], dim=-1) * s[:, None]


def native_query(r, m, args, kw):
    x = args[0] if args else kw["hidden_states"]
    q = m.q_proj(x).view(-1, 1, r.n_heads, r.head_dim)
    if hasattr(m, "q_norm"):
        q = m.q_norm(q)
    return rotate(q.transpose(1, 2), *kw["position_embeddings"]) * m.scaling


def watch(e, j, i, track=True):
    r = e["r"]
    hooks = []
    queries = []

    def log(m, args, kw):
        queries.append(native_query(r, m, args, kw)[:, :, 0].unflatten(1, (r.n_kv, -1)))

    try:
        if track:
            for layer in r.model.model.layers:
                hooks.append(layer.self_attn.register_forward_pre_hook(log, with_kwargs=True))
        z = r.model(
            input_ids=e["tok"],
            past_key_values=port(e, j, i),
            use_cache=True,
            output_hidden_states=track,
            logits_to_keep=1,
        )
    finally:
        for h in hooks:
            h.remove()
    out = dict(y=z.logits[:, -1].float())
    if track:
        assert len(queries) == r.layers
        out.update(q=torch.stack(queries), h=torch.stack([u[:, 0] for u in z.hidden_states]))
    return out


def delta(y, z):
    return torch.stack(
        [(y - z).abs().amax(-1), tvkl(y, z)["tv"], (y.argmax(-1) != z.argmax(-1)).float()], -1
    )


def half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def observed(r, xs, db):
    loc = r.as_tensor(
        [
            x["ids"][db][b][: x["prefix"]].index(r.one(" " + x["people"][0])) + 2
            for x in xs
            for b in range(4)
        ]
    )
    ix = torch.arange(len(loc), device=loc.device)
    hooks = []
    ks = [[] for _ in range(r.layers)]
    rot = []
    hidden = [[] for _ in range(r.layers)]

    def context(m, args, kw):
        c, s = kw["position_embeddings"]
        ix0 = ix if len(c) > 1 else ix * 0
        rot.append((c[ix0, loc], s[ix0, loc]))

    def pre(t):
        def f(m, args):
            ks[t].append(args[0][ix, loc].clone())

        return f

    def store(t):
        def f(m, args):
            hidden[t].append(args[0][ix, loc].clone())

        return f

    try:
        for t, l in enumerate(r.model.model.layers):
            hooks.append(l.self_attn.k_norm.register_forward_pre_hook(pre(t)))
            hooks.append(l.input_layernorm.register_forward_pre_hook(store(t)))
        hooks.append(
            r.model.model.layers[0].self_attn.register_forward_pre_hook(context, with_kwargs=True)
        )
        e = prepare(r, xs, db)
    finally:
        for h in hooks:
            h.remove()
    assert torch.equal(loc, e["loc"]) and len(rot) == 3
    assert all(torch.equal(a, b) for a, b in zip(rot[0], rot[1])) and all(
        torch.equal(a, b) for a, b in zip(rot[0], rot[2])
    )
    c, s = [a[None, :, None, None] for a in rot[0]]
    raw = torch.stack([torch.stack(v, -2) for v in ks])
    h = torch.stack([torch.stack(v, -2) for v in hidden])
    layers = r.model.model.layers
    w = torch.stack([t.self_attn.k_norm.weight for t in layers])[:, None, None, None, :]
    eps = raw.new_tensor([t.self_attn.k_norm.variance_epsilon for t in layers])[
        :, None, None, None, None
    ]
    scale = (raw.square().mean(-1, keepdim=True) + eps).rsqrt()
    assert raw.shape == e["keys"].shape
    e.update(cos=c, sin=s, w=w, eps=eps, sc=scale, pre=raw, hidden=h)
    return e


class Column:
    def __init__(self, e, ids, depth=None, precision=None):
        self.r = e["r"]
        self.layers = self.r.model.model.layers
        self.depth = len(self.layers) if depth is None else depth
        self.ids = ids.clone()
        self.loc = e["loc"][self.ids].clone()
        c = e["cos"][0, self.ids, 0, 0].clone()
        s = e["sin"][0, self.ids, 0, 0].clone()
        self.c = c[:, None]
        self.s = s[:, None]
        self.previous = []
        length = int(self.loc.max())
        allowed = torch.arange(length, device=self.ids.device)[None, :] < self.loc[:, None]
        for k, v in e["bank"][: self.depth]:
            pair = [
                t[self.ids, :, :length]
                .clone()
                .detach()
                .masked_fill(~allowed[:, None, :, None], 0.0)
                for t in (k, v)
            ]
            self.previous.append(tuple(u if precision is None else u.to(precision) for u in pair))
        cols = torch.arange(length, device=self.ids.device)
        self.allowed = (cols < self.loc[:, None])[:, None, None, :]
        self.fullmask = torch.cat([self.allowed, torch.ones_like(self.allowed[..., :1])], -1)
        self.g = self.r.n_heads // self.r.n_kv
        cfg = self.r.model.config
        assert cfg.model_type == "qwen3"
        assert not any(t == "sliding_attention" for t in getattr(cfg, "layer_types", []))

    def rotate(self, u):
        return self.c * u + self.s * half(u)

    def token(self, t, x, fast=False):
        l = self.layers[t]
        att = l.self_attn
        z = l.input_layernorm(x)

        def split(a):
            return a.unflatten(-1, (-1, self.r.head_dim))

        k = self.rotate(att.k_norm(split(att.k_proj(z))))
        v = split(att.v_proj(z))
        q = self.rotate(att.q_norm(split(att.q_proj(z))))

        def tile(a):
            return a.repeat_interleave(self.g, dim=1)

        K, V = self.previous[t]
        if fast:
            keys = tile(torch.cat([K, k[:, :, None]], -2))
            vals = tile(torch.cat([V, v[:, :, None]], -2))
            m = torch.nn.functional.scaled_dot_product_attention(
                q[:, :, None], keys, vals, self.fullmask, scale=att.scaling, dropout_p=0.0
            )[:, :, 0]
        else:
            # One extra self score and value. Avoid batch-dependent
            # lengths; the mask excludes every non-predecessor.
            q = q * att.scaling
            a = (q.unsqueeze(-2) @ tile(K).transpose(-1, -2)).masked_fill(~self.allowed, -torch.inf)
            y = (q * tile(k)).sum(-1, keepdim=True)[:, :, None]
            w = torch.cat((a, y), -1).softmax(-1)
            m = (w[..., :-1] @ tile(V))[:, :, 0] + w[:, :, 0, -1:] * tile(v)
        x = x + att.o_proj(m.flatten(1))
        x = x + l.mlp(l.post_attention_layernorm(x))
        return x, k, v

    def run(self, x, start=0, end=None, teacher=None, fast=False):
        hs = []
        ks = []
        vs = []
        outputs = []
        for t in range(start, self.depth if end is None else end):
            if teacher is not None:
                x = teacher[t]
            hs.append(x)
            x, k, v = self.token(t, x, fast)
            ks.append(k)
            vs.append(v)
            outputs.append(x)
        return dict(
            h=torch.stack(hs), K=torch.stack(ks), V=torch.stack(vs), out=torch.stack(outputs)
        )

    def values(self, x, start=0, end=None):
        stop = self.depth if end is None else end
        tape = []
        for t in range(start, stop):
            if t == stop - 1:
                l = self.layers[t]
                v = l.self_attn.v_proj(l.input_layernorm(x))
            else:
                x, _, a = self.token(t, x)
                v = a.flatten(1)
            tape.append(v)
        return torch.stack(tape, 1)


def donors(y):
    return {
        k: t.unflatten(1, (-1, 2)).transpose(2, 3) if k in ("K", "V") else t.unflatten(1, (-1, 2))
        for k, t in y.items()
    }


def attach(e, Y, fields=("K", "V"), take=None):
    out = dict(e)
    for k, name in [("K", "keys"), ("V", "values")]:
        if k not in fields:
            continue
        u = e[name].clone()
        if take is None:
            u[..., 1:, :] = Y[k]
        else:
            u[:, :take, :, 1:, :] = Y[k]
        out[name] = u
    return out


# 2. Work in the null space of the initial value projection.


def basis_norm(x):
    return x.norm(dim=-1, keepdim=True)


def basis_unit(x, threshold=1.0e-11):
    w = basis_norm(x)
    return torch.where(w > threshold, x / w.clamp_min(threshold), 0.0)


def proj(x, rows):
    return (x @ rows.mT) @ rows


def reject(x, rows):
    y = x - proj(x, rows)
    return y - proj(y, rows)


def basis(Q):
    # Double re-orthogonalization handles exact duplicates (all layer 0).
    b = []
    for x in basis_unit(Q.double()).split(1, dim=-2):
        if b:
            x = reject(x, torch.cat(b, -2))
        b.append(basis_unit(x))
    return torch.cat(b, -2)


def quality(y, x):
    return (x - y).abs().flatten(1).amax(1) / (1 + x.abs().flatten(1).amax(1))


def gram(x):
    return x @ x.mT


def ratios(y, x):
    # [layers,batch,group,donor,dim] -> [batch,layers,donor]
    def vec(w):
        return w.double().permute(1, 0, 3, 2, 4).flatten(-2)

    return vec(y - x).norm(dim=-1) / vec(x).norm(dim=-1).clamp_min(1.0e-9)


def generated(e, y):
    """Soft replacement in full model prefill, separate from inversion code."""
    r = e["r"]
    ids = r.as_tensor([row[: x["prefix"]] for x in e["xs"] for row in x["ids"][e["db"]]])
    embeddings = r.model.model.embed_tokens(ids).clone()
    pairs = []
    for j in range(2):
        embeddings[e["ix"], e["loc"]] = y[:, j]
        p = r.model.model(inputs_embeds=embeddings, use_cache=True)
        pairs.append(
            torch.stack(
                [
                    torch.stack([k[e["ix"], :, e["loc"]], v[e["ix"], :, e["loc"]]], 0)
                    for k, v in legacy(p.past_key_values)
                ]
            )
        )
    k, v = torch.stack(pairs, -2).unbind(1)
    return attach(e, dict(K=k, V=v))


def forward(e, col, x):
    b = len(e["ix"])
    y = donors(col.run(x.reshape(2 * b, -1)))
    return attach(e, y)


def prod(a, b):
    return (a * b).sum(-1, keepdim=True)


def normalize(module, x, dx):
    y = module(x)
    inv = (x.square().mean(-1, keepdim=True) + module.variance_epsilon).rsqrt()
    c = x[:, None]
    s = inv[:, None]
    J = module.weight * s * (dx - c * (c * dx).mean(-1, keepdim=True) * s.square())
    return y, J


def lin(m, x, dx):
    return m(x), dx @ m.weight.mT


def tangent(col, level, x, dx, stop=False):
    """One residual block. Independent seeds in the second dimension."""
    L = col.layers[level]
    a = L.self_attn
    z, dz = normalize(L.input_layernorm, x, dx)
    v, dv = lin(a.v_proj, z, dz)
    if stop:
        return x, dx, v, dv

    def split(u):
        return u.unflatten(-1, (-1, col.r.head_dim))

    v0 = split(v)
    dv0 = split(dv)

    def qr(proj, norm):
        u, du = lin(proj, z, dz)
        u, du = normalize(norm, split(u), split(du))
        return col.rotate(u), du * col.c[:, None] + half(du) * col.s[:, None]

    q, dq = qr(a.q_proj, a.q_norm)
    k, dk = qr(a.k_proj, a.k_norm)
    q = q * a.scaling
    dq = dq * a.scaling
    K, V = [u.repeat_interleave(col.g, dim=1) for u in col.previous[level]]
    k = k.repeat_interleave(col.g, dim=1)
    dk = dk.repeat_interleave(col.g, dim=2)
    v0 = v0.repeat_interleave(col.g, dim=1)
    dv0 = dv0.repeat_interleave(col.g, dim=2)
    score = (q[:, :, None] @ K.mT).masked_fill(~col.allowed, -torch.inf)
    dscore = (dq.transpose(1, 2) @ K.mT).masked_fill(~col.allowed, 0.0)
    w = torch.cat([score, prod(q, k).unsqueeze(-2)], -1).softmax(-1)
    dc = (prod(dq, k[:, None]) + prod(q[:, None], dk)).transpose(1, 2)
    ds = torch.cat([dscore, dc], -1)
    dw = w * (ds - prod(w, ds))
    avg = (w[..., :-1] @ V).squeeze(-2) + w[:, :, 0, -1:] * v0
    da = ((dw[..., :-1] @ V) + dw[..., -1:] * v0[:, :, None]).transpose(1, 2)
    da = da + w[:, :, :, -1:].transpose(1, 2) * dv0
    head, dh = lin(a.o_proj, avg.flatten(1), da.flatten(2))
    x = x + head
    dx = dx + dh
    z, dz = normalize(L.post_attention_layernorm, x, dx)
    mlp = L.mlp
    gate, dgate = lin(mlp.gate_proj, z, dz)
    up, dup = lin(mlp.up_proj, z, dz)
    assert getattr(col.r.model.config, "hidden_act") == "silu"
    gate_act = mlp.act_fn(gate)
    sig = gate.sigmoid()
    dact = dgate * (sig * (1 + gate * (1 - sig)))[:, None, :]
    du = dup * gate_act[:, None] + up[:, None] * dact
    down, dd = lin(mlp.down_proj, gate_act * up, du)
    return x + down, dx + dd, v, dv


def jac(col, x, dx, stop):
    rows = []
    der = []
    for l in range(stop):
        x, dx, v, dv = tangent(col, l, x, dx, stop=l == stop - 1)
        rows.append(v)
        der.append(dv)
    return torch.stack(rows, 1), torch.stack(der, 2)


def fiber(layer):
    assert layer.self_attn.v_proj.bias is None
    A = layer.self_attn.v_proj.weight.double() * layer.input_layernorm.weight.double()
    n, d = A.shape
    assert n < d
    Q, R = torch.linalg.qr(A.mT, mode="complete")
    P = torch.linalg.solve_triangular(R[:n], Q[:, :n].mT, upper=True)
    # A = R^T Q1^T. For row v, y = v R^-1 Q1^T.
    return dict(P=P, N=Q[:, n:].mT.contiguous(), d=d, eps=layer.input_layernorm.variance_epsilon)


# 3. Project the joint gradient and refine against isolated scores.


def norm(t):
    return t.norm(dim=-1, keepdim=True)


def unit(t):
    return t / norm(t).clamp_min(1.0e-15)


def setup(e, N, j):
    x = e["hidden"][0].double()
    o = x[:, [0, 3 - j]] @ N.mT
    t = x[:, j]
    z = t @ N.mT
    r = reject(z[:, None], basis(o))[:, 0]
    b = basis(torch.cat([o, r[:, None]], 1))
    assert (norm(r) > 1.0e-8).all()
    return dict(N=N, t=t, r=r, m=norm(r), b=b)


def off_basis(x, rows):
    return reject(x[:, None], rows)[:, 0]


def tangent_space(w, u=None):
    return w["b"] if u is None else torch.cat([w["b"], u[:, None]], 1)


def make(w, u, a):
    return (w["t"] + ((math.cos(a) - 1) * w["r"] + math.sin(a) * w["m"] * u) @ w["N"]).float()


def place(xt, j, t):
    x = xt.clone()
    x[:, j - 1] = t
    return x


def step(J, v, tol=1.0e-9):
    """Solve v = J^T step in the row space. J [B,free,observations]."""
    H = J.mT @ J
    d = H.diagonal(dim1=-2, dim2=-1)
    damp = tol * d.mean(-1).clamp_min(1.0e-18)
    d.add_(damp[:, None])
    L, fail = torch.linalg.cholesky_ex(H, check_errors=False)
    u = torch.cholesky_solve(v[..., None], L)
    a = (J @ u)[:, :, 0]
    return torch.where((fail == 0)[:, None], a, 0.0), fail


def jac1(w, col, x, idx=None):
    d = w["N"].float().expand(len(x), -1, -1)
    y, D = jac(col, x, d, 2)
    return y[:, 1].double(), D[:, :, 1].double()


def normal(e):
    z = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in e.items()}
    z["bank"] = tuple(tuple(v.clone() for v in p) for p in e["bank"])
    return z


@torch.inference_mode(False)
@torch.enable_grad()
def action(e, j, i):
    f = normal(e)
    xt = f["hidden"][0, :, 1:].detach()
    t = xt[:, j - 1].clone().requires_grad_(True)
    col = Column(f, f["ix"].repeat_interleave(2))
    with sdpa_kernel(SDPBackend.MATH):
        w = forward(f, col, place(xt, j, t))
        y = watch(w, j, i, False)["y"]
        a = y.gather(1, f["words"][:, [3 + i, 0]])
        value = a[:, 0] - a[:, 1]
        g = torch.autograd.grad(value.sum(), t)[0]
    return g.detach(), value.detach()


def selected(e, j, v, indices):
    """Speed up backward by materializing only the required logit rows."""
    u = port(e, j, v)
    r = e["r"]
    z = r.model.model(input_ids=e["tok"], past_key_values=u, use_cache=True)
    head = r.model.lm_head
    assert head.bias is None
    l = head.weight[indices]
    return (l * z.last_hidden_state[:, [-1]]).sum(-1)


@torch.inference_mode(False)
@torch.enable_grad()
def boundary(e, k, s, marks=None):
    f = normal(e)
    base = f["hidden"][0, :, 1:].detach()
    t = s.detach().clone().requires_grad_(True)
    col = Column(f, f["ix"].repeat_interleave(2))
    marks = f["words"] if marks is None else marks.clone()
    with sdpa_kernel(SDPBackend.MATH):
        a = forward(f, col, place(base, k, t))
        y = torch.cat([selected(a, k, 0, marks), selected(a, 0, k, marks)], 1)
        # One reverse sweep per fixed word score, shared by all batch rows.
        J = torch.stack([torch.autograd.grad(q, t, retain_graph=True)[0] for q in y.sum(0)], 1)
    return y.detach().double(), J.detach().double()


def linear(w, e, k, col, x, idx, marks=None, report=False):
    v, D = jac1(w, col, x)
    h, H = boundary(e, k, x, marks)
    j = H @ w["N"].mT
    elements = torch.cat([v[:, idx], h], 1)
    J = torch.cat([D[:, :, idx], j.mT], 2)
    if report:
        return elements, J, h
    return elements, J


def normalized(J):
    units = J.norm(dim=1).clamp_min(1.0e-13)
    return J / units[:, None], units


def initial(w, g, D):
    p = off_basis(g.double() @ w["N"].mT, w["b"])
    J, _ = normalized(reject(D.mT, w["b"]).mT)
    a, b = step(J, (p[:, None] @ J)[:, 0], 1.0e-10)
    good = off_basis(p - a, w["b"])
    return unit(good), (norm(good) / norm(p).clamp_min(1.0e-15))[:, 0], b


def refine(w, e, k, col, u, theta, target, idx, n=5, marks=None):
    # Remove the currently protected direction, solve only tangent rows.
    # The retraction enforces all norm and dot product conditions by construction.
    gap = math.sin(theta) * w["m"]
    history = []
    issues = []
    for _ in range(n):
        x = make(w, u, theta)
        y, D = linear(w, e, k, col, x, idx, marks)
        J, scale = normalized(reject(D.mT, tangent_space(w, u)).mT)
        r = target - y
        dz, bad = step(J, r / scale, 5.0e-9)
        size = norm(dz) / gap
        dz = dz / size.clamp_min(1.0)
        u = unit(off_basis(u + dz / gap, w["b"]))
        m = len(idx)
        a = norm(r[:, :m]) / norm(target[:, :m]).clamp_min(1.0e-10)
        h = r[:, m:].abs().amax(-1, keepdim=True)
        history.append(torch.cat((a, h, size), -1))
        issues.append(bad)
    return u, torch.stack(history, 1), torch.stack(issues, -1)


# 4. Measure all conditions, including recomputation from the source.


def digest(v):
    return hashlib.sha256(v.contiguous().cpu().numpy().tobytes()).hexdigest()


def metrics(y, target):
    top = y.topk(2, -1)
    return dict(
        token=top.indices, peak=top.values, scores=y.gather(-1, target), logZ=y.logsumexp(-1)
    )


def tvkl(y, z):
    la = y.log_softmax(-1)
    lb = z.log_softmax(-1)
    p = la.exp()
    q = lb.exp()
    diff = y - z
    return dict(
        tv=0.5 * (p - q).abs().sum(-1),
        kl=(p * (la - lb)).sum(-1),
        centered=(diff - diff.mean(-1, keepdim=True)).square().mean(-1).sqrt(),
    )


def worst(v):
    return v.movedim(1, 0).flatten(1).amax(-1)


def vecerr(x, z):
    return worst((x - z).abs() / (1 + x.abs().amax(-1, keepdim=True)))


def compare(a, b, K, T, linear=False):
    x = a["q"].double()
    y = b["q"].double()
    s = x @ K.mT
    z = y @ T.mT
    h = vecerr(a["h"], b["h"])
    q = worst((x - y).abs())
    if linear:
        err = (a["y"] - b["y"]).abs()
        dy = err.amax(-1)
        rel = dy / (1 + a["y"].abs().amax(-1))
        diff = err.norm(dim=-1) / (1 + a["y"].norm(dim=-1))
        first = torch.stack((dy, rel, diff), -1)
    else:
        first = delta(a["y"], b["y"])
    return torch.cat((first, torch.stack((worst((s - z).abs()), vecerr(s, z), q, h), -1)), -1)


def report(x):
    v = x.amax(-1)
    return dict(sha=digest(x), idx=x.argmax(-1).tolist(), p=(v - x.logsumexp(-1)).exp().tolist())


def pack(items):
    return {k: torch.stack([u[k] for u in items], 1) for k in items[0]}


def stats(y, e):
    t = metrics(y, e["words"])
    t["top"] = y.argmax(-1)
    return t


def full_read(e, x):
    r = e["r"]
    ids = r.as_tensor([v for item in e["xs"] for v in item["ids"][e["db"]]])
    ids = torch.cat([ids, e["expected"]], -1)
    embeds = r.model.model.embed_tokens(ids).clone()
    out = []
    hist = []
    for i in range(2):
        embeds[e["ix"], e["loc"]] = x[:, i]
        y = r.model(inputs_embeds=embeds, use_cache=False, logits_to_keep=3).logits.float()
        hist.append(y[:, :2].argmax(-1))
        out.append(stats(y[:, -1], e))
    v = pack(out)
    v["history"] = torch.stack(hist, 1)
    return v


def nearest(e, x):
    w = e["r"].model.model.embed_tokens.weight
    u = x.flatten(0, 1)
    y = u @ w.mT
    q = u.square().sum(-1, keepdim=True) + e["emb_norm"][None] - 2 * y
    a = q.topk(2, largest=False)
    return a.indices.unflatten(0, (-1, 2)), a.values.clamp_min(0).sqrt().unflatten(0, (-1, 2))


def independent(e, t, ref, track):
    tests = [ref[0]] + [watch(t, *k, track) for k in SINGLES[1:]]
    out = []
    for u, v in zip(ref, tests):
        c = compare(u, v, e["keys"].double(), t["keys"].double())
        out.append(c)
    return tests, torch.stack(out, 1)


def call(e, h):
    # A genuine prefill at each alternative input tuple. All K,V at
    # the source token are saved. Later answer traces use ordinary SDPA.
    return generated(e, h)


def evaluate(e, name, x, base, true, xt, dref):
    t = call(e, x)
    tests, cal = independent(e, t, base, True)
    mixed = [watch(t, *p, False)["y"] for p in JOINT]

    def output(v, j):
        u = stats(v, e)
        u["tv"] = tvkl(true[j], v)["tv"]
        return u

    z = pack([output(v, j) for j, v in enumerate(mixed)])
    z.update({"plain_" + k: v for k, v in full_read(e, x).items()})
    z.update({"single_" + k: v for k, v in pack([stats(s["y"], e) for s in tests]).items()})
    ix, d = nearest(e, x)
    X = x.double()
    D = X - xt.double()
    O = e["hidden"][0, :, :1].double()
    kval = ratios(t["keys"][..., 1:, :], e["keys"][..., 1:, :])
    vval = ratios(t["values"][..., 1:, :], e["values"][..., 1:, :])
    m = X.norm(dim=-1)
    z.update(
        cal=cal,
        near=ix[:, :, 0],
        far=ix[:, :, 1],
        distance=D.norm(dim=-1),
        ratio=D.norm(dim=-1) / m,
        inside=2 * D.norm(dim=-1) / dref,
        nearest=d[:, :, 0],
        gram=quality(gram(X), gram(xt.double())),
        shift=quality(gram(X - O), gram(xt.double() - O)),
        dx=gram(D),
        K=kval,
        V=vval,
        first=vval[:, 0],
        first_abs=(t["values"][0, ..., 1:, :] - e["values"][0, ..., 1:, :])
        .abs()
        .flatten(1)
        .amax(-1),
    )
    return z, tests


def distance(a, b, e):
    y = a["y"].double()
    z = b["y"].double()
    h = y - z
    c = h.gather(-1, e["words"])
    q = tvkl(y, z)
    return torch.stack(
        [
            q["tv"],
            h.abs().max(-1).values,
            q["centered"],
            c.abs().max(-1).values,
            (c - c[:, :1]).abs().max(-1).values,
            (h.amax(-1) - h.amin(-1)),
        ],
        -1,
    )


def candidate(e, xt, k, w, pair, n0, radius, base, true):
    outputs = []
    refz = []
    for u in pair:
        x = place(xt, k, u)
        z, v = evaluate(e, "one", x, base, true, xt, radius)
        alt = 2 - k
        assert torch.equal(x[:, alt], xt[:, alt])
        z["match"] = torch.stack([distance(a, b, e) for a, b in zip(base, v)], 1)
        outputs.append(z)
        refz.append(v)
    full = pack(outputs)
    rr = torch.stack([distance(a, b, e) for a, b in zip(*refz)], 1)
    full["pair_tv"] = rr[..., 0]
    full["pair_match"] = rr
    full["equi"] = quality(full["dx"][:, 0], full["dx"][:, 1])
    full["delta"] = (pair[0] - pair[1]).double().norm(dim=-1) / xt[:, k - 1].double().norm(dim=-1)
    return full


def trial(r, xs, db, mode, commit):
    e = observed(r, xs, db)
    keys = [x["key"] for x in xs]
    n = len(xs)
    xt = e["hidden"][0, :, 1:]
    F = fiber(r.model.model.layers[0])
    base = [watch(e, *p) for p in SINGLES]
    true = [watch(e, *p, False)["y"] for p in JOINT]
    err = [(base[0]["y"] - e["cold"]).abs().max()]
    W = r.model.model.embed_tokens.weight
    e["emb_norm"] = torch.cat([v.square().sum(-1) for v in W.split(4096)], 0)
    ref, radius = nearest(e, xt)
    assert torch.equal(ref[:, :, 0], e["words"][:, 4:6])
    col = Column(e, e["ix"], 2)
    k = 2 if xs[0]["task"] == "item" else 1
    i = k
    g, value = action(e, k, i)
    w = setup(e, F["N"], k)
    dim = e["values"][1, :, :, k].flatten(1).size(1)
    m = min(dim, max(1, F["N"].size(0) - max(16, F["N"].size(0) // 8)))
    idx = torch.arange(m, device=g.device)
    marks = e["words"] if r.head_dim > 16 else e["words"][:, :2]
    target, D, y = linear(w, e, k, col, xt[:, k - 1], idx, marks, True)
    match = torch.cat([base[ii]["y"].gather(1, marks) for ii in (k, k + 2)], 1)
    err.append((match - y).abs().max())
    u, strength, bad = initial(w, g, D)
    tag = "k%dv%d_tight" % (k, i)
    angles = [0.28, 0.43] if mode == "broad" else [0.42]
    if xs[0]["task"] == "tag" and mode == "broad":
        angles = [0.28, 0.43, 0.5, 0.58]
    err.append(bad.max())
    meta = dict(
        initial=digest(u),
        initial_score=value.tolist(),
        target=digest(target),
        width=marks.size(1),
        V1=m,
    )
    commit(
        dict(
            db=db,
            keys=keys,
            angles=angles,
            schemes=[tag],
            info=meta,
            reference=[report(y) for y in true],
        )
    )
    results = []
    names = []
    steps = []
    aux = []
    states = [u, -u]
    for a in angles:
        points = []
        records = []
        for t, s in enumerate(states):
            s, q, bad = refine(w, e, k, col, s, a, target, idx, 5, marks)
            err.append(bad.max())
            states[t] = s
            points.append(make(w, s, a))
            records.append(q)
        full = candidate(e, xt, k, w, points, n, radius[:, :, 1], base, true)
        h = torch.stack(records, 1)
        full.update(
            steps=h[:, :, :, 0], strength=strength, trajectory=h, source=torch.stack(points, 1)
        )
        results.append(full)
        names.append(tag)
        steps.append(a)
        aux.append((k, i, 2, m))
    z = pack(results)
    z.update({"real_" + k: v for k, v in pack([stats(t, e) for t in true]).items()})
    z.update({"clean_" + k: v for k, v in full_read(e, xt).items()})
    z.update({"base_" + k: v for k, v in pack([stats(t["y"], e) for t in base]).items()})
    z.update(
        history=e["history"],
        expected=e["expected"],
        words=e["words"],
        nearest_vocab=radius[:, :, 1],
    )
    out = {k: t.unflatten(0, (n, 4)).cpu().numpy() for k, t in z.items()}
    assert all(np.isfinite(v).all() for v in out.values())
    out.update(keys=keys, names=names, angles=steps, joint=JOINT, plan=aux)
    return out, torch.stack(err).max().item()


class Experiment:
    def __init__(self, model, encode):
        self.model = model.eval().requires_grad_(False)
        self.encode = encode
        self.layers = len(model.model.layers)
        cfg = model.config
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.device = next(model.parameters()).device

    def as_tensor(self, seq):
        return torch.tensor(seq, device=self.device, dtype=torch.long)

    def one(self, text):
        token_ids = self.encode(text)
        if len(token_ids) != 1:
            raise ValueError(f"Expected one token for {text!r}, got {token_ids}")
        return token_ids[0]


def load_table(r, g):
    task = g["task"]
    prefix = {"tag": 48, "item": 45}[task]
    rows = [r.encode(row["prompt"]) for row in g["layouts"]]
    assert len(rows) == 4 and len({len(x) for x in rows}) == 1
    assert [r.one(" " + v) for v in g["words"]] == g["ids"]
    for row, ids in zip(g["layouts"], rows):
        assert ids + row["expected"] == r.encode(row["prompt"] + g["person"] + ":")
    return dict(
        key=g["key"],
        people=[g["person"]],
        values=g["words"],
        task=task,
        prefix=prefix,
        ids={"self": rows},
    )


def compare_search(g, z):
    """Report discrepancies honestly. The optimizer is sensitive to floating-point changes."""
    k = g["donor"]
    j = JOINT.index((k, k))
    for c in g["cases"]:
        if not c["focus"]:
            continue
        i = (0, c["layout"], z["angles"].index(c["angle"]))
        single = z["single_scores"][i]
        axes = np.concatenate((single, z["base_scores"][i[:2]][None]), axis=0)
        fp16 = axes.astype(np.float16)
        changed = np.any(fp16 != fp16[0], axis=0).sum()
        joint = z["scores"][i][:, j, :]
        margins = joint[:, k + 3] - joint[:, 0]
        ref = [c["arms"][a][str(k) * 2]["logits"] for a in "PM"]
        expected = [v[k + 3] - v[0] for v in ref]
        print(g["person"], "layout", i[1], "theta", c["angle"])
        print("  differing FP16 coordinates (P/M/T):", int(changed), "/ 30")
        print("  P/M joint margins:", margins.tolist(), "archived:", expected)
        print("  joint token IDs (P/M):", z["top"][i][:, j].tolist())
        print("  full token IDs (P/M):", z["plain_top"][i][:, k - 1].tolist())


@torch.no_grad()
def smoke():
    """CPU execution on random tiny weights. This tests the search path only."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(1)
    cfg = Qwen3Config(
        vocab_size=100,
        hidden_size=80,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=20,
        max_position_embeddings=128,
        attention_dropout=0.0,
        use_sliding_window=False,
    )
    cfg._attn_implementation = "sdpa"
    codes = {" Alice": 1, "Alice": 2, ":": 3, **{" " + s: 10 + i for i, s in enumerate("ABCDEF")}}
    r = Experiment(Qwen3ForCausalLM(cfg), lambda s: [codes[s]])
    x = dict(
        key="smoke",
        values=list("ABCDEF"),
        task="tag",
        people=["Alice"],
        prefix=6,
        ids={"self": [[20 + i, 1, 3, 10, 40, 41, 42, 43] for i in range(4)]},
    )
    z, err = trial(r, [x], "self", "smoke", lambda _: None)
    assert z["scores"].shape == (1, 4, 1, 2, 4, 6)
    assert z["single_scores"].shape == (1, 4, 1, 2, 5, 6)
    assert z["plain_top"].shape == (1, 4, 1, 2, 2)
    print("Smoke test passed on synthetic data. Numerical diagnostic:", err)


def main():
    import argparse, json
    from pathlib import Path

    if not __debug__:
        raise RuntimeError("Use Python without -O")
    ap = argparse.ArgumentParser(description="Search for joint K/V readout counterexamples.")
    ap.add_argument(
        "--smoke", action="store_true", help="Use a small random CPU model and no downloads."
    )
    ap.add_argument(
        "--model", type=Path, help="Local Qwen3-4B-Instruct-2507 snapshot (revision in r79.json)."
    )
    ap.add_argument("--case", choices=["Nick", "Mike", "both"], default="both")
    ap.add_argument(
        "--out", type=Path, help="New output directory. Existing directories are never replaced."
    )
    args = ap.parse_args()
    torch.manual_seed(974)
    if args.smoke:
        smoke()
        return
    if not args.model or not args.out:
        ap.error("Supply --model and --out, or use --smoke.")
    if not args.model.is_dir():
        ap.error("Local model directory not found.")
    if not torch.cuda.is_available():
        ap.error("Full experiment requires CUDA.")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    data = json.loads(Path(__file__).with_name("r79.json").read_text(encoding="utf8"))
    print("Expected local snapshot", data["model"], data["revision"])
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device="cuda", dtype=torch.float32)
    r = Experiment(model, lambda s: tok.encode(s, add_special_tokens=False))
    assert (r.layers, r.n_heads, r.n_kv, r.head_dim) == (36, 32, 8, 128)
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for g in data["groups"]:
            if args.case not in {g["person"], "both"}:
                continue
            print("Processing", g["person"], flush=True)
            table = load_table(r, g)

            def before(rec):
                path = args.out / (g["person"] + "-before.json")
                path.write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf8")

            z, diagnostic = trial(r, [table], "self", "broad", before)
            np.savez_compressed(args.out / (g["person"] + ".npz"), **z)
            print("Numerical diagnostic:", diagnostic)
            compare_search(g, z)


if __name__ == "__main__":
    main()
