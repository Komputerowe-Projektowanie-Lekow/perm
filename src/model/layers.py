"""MembranePairformer: an AlphaFold-style architecture for membrane permeability.
 (1) Molecule trunk (Pairformer-lite on the heavy-atom graph): single representation s [B, A, d] and pair representation z [B, A, A, cz] (graph distance, bond type and, for the MD compounds, 3D mean / sd distances of a conformer ensemble); N_b blocks of {pair-biased self-attention on s, triangle multiplicative update (outgoing, incoming) on z, transitions}, weight-tied over R recycles (AlphaFold recycling: the previous s and z re-enter through a LayerNorm; gradient only through the last k cycles, random R in training).
 (2) Membrane field decoder (structure-module-like): 16 role slots (0-3 membrane channels IM/pore x neutral/cation, 4 efflux q, 5 retention, 6 ionisation, 7-8 concepts, 11 descriptor target) and 4 x NG depth queries (z-bins of the 4 channels, Fourier depth embedding + channel embedding + FiLM from the pooled molecule) iterate M times (weight-tied): self-attention among all queries (couples the depths, smooth profiles), cross-attention to the atom singles and the global tokens (descriptor / Morgan / foundation-embedding, MD rows only), FFN.
 (3) Heads: G(z) and log D(z) per channel from the depth queries, log10P_ISD = log10(100 / sum exp(G/kT)/D dz) (differentiable physics), direct log10P / barrier from the role slots, q / retention / ionisation (pKa, presence) as in LoopMemV2; wide path (linear on the standardised descriptors).
Interface identical to LoopMemV2 for train_v2: forward(ids, mask, desc, mor, fm, gr, T, k) -> dict(direct, barrier, G, logD, isd, q, ret, ion, concept, desc, z, deep); ids / mask are ignored (no MoLFormer)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
NG = 31; KT = 0.0083145 * 310; NC = 5
class Trans(nn.Module):
    fused = None
    def __init__(s, d, mult=2, p=0.1): super().__init__(); s.n = nn.LayerNorm(d); s.a = nn.Linear(d, 2 * mult * d); s.b = nn.Linear(mult * d, d); s.dp = nn.Dropout(p)
    def forward(s, x):
        ag = s.a(s.n(x))
        if s.fused: y = s.fused(ag)
        else: a, g = ag.chunk(2, -1); y = F.silu(a) * g
        return s.dp(s.b(y))
class Tri(nn.Module):   # triangle multiplicative update (AlphaFold 2 / 3), outgoing or incoming edges
    def __init__(s, cz, c, out): super().__init__(); s.out = out; s.n = nn.LayerNorm(cz); s.pa = nn.Linear(cz, 2 * c); s.ga = nn.Linear(cz, 2 * c); s.n2 = nn.LayerNorm(c); s.o = nn.Linear(c, cz); s.g = nn.Linear(cz, cz)
    def forward(s, z, m):   # z [B,A,A,cz], m [B,A] atom mask
        x = s.n(z); a, b = (s.pa(x) * torch.sigmoid(s.ga(x))).chunk(2, -1); mm = (m[:, :, None] * m[:, None, :])[..., None].to(a.dtype); a, b = a * mm, b * mm
        t = torch.einsum('bikc,bjkc->bijc', a, b) if s.out else torch.einsum('bkic,bkjc->bijc', a, b)
        return s.o(s.n2(t)) * torch.sigmoid(s.g(x))
class PBlock(nn.Module):
    def __init__(s, d, cz, h, ct, p):
        super().__init__(); s.h = h; s.n = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.pb = nn.Linear(cz, h); s.o = nn.Linear(d, d); s.dp = nn.Dropout(p); s.ts = Trans(d, 2, p); s.t1 = Tri(cz, ct, True); s.t2 = Tri(cz, ct, False); s.tz = Trans(cz, 2, p)
    def forward(s, sg, z, m, need_pair=True):
        B, A, d = sg.shape; q, k, v = s.qkv(s.n(sg)).view(B, A, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4); bias = s.pb(z).permute(0, 3, 1, 2) + (~m.bool())[:, None, None, :].to(z.dtype) * -1e4
        sg = sg + s.dp(s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).reshape(B, A, d))); sg = sg + s.ts(sg)
        if not need_pair: return sg, None
        z = z + s.dp(s.t1(z, m)) + s.dp(s.t2(z, m)); z = z + s.tz(z); return sg, z
class QBlock(nn.Module):   # decoder block: self-attention among the queries, cross-attention to the molecule tokens, FFN
    def __init__(s, d, h, p): super().__init__(); s.h = h; s.n1, s.n2, s.n3, s.nk = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o1 = nn.Linear(d, d); s.q = nn.Linear(d, d); s.kv = nn.Linear(d, 2 * d); s.o2 = nn.Linear(d, d); s.ff = Trans(d, 2, p); s.dp = nn.Dropout(p)
    def project_kv(s, tok):
        B, A, d = tok.shape
        return s.kv(s.nk(tok)).view(B, A, 2, s.h, d // s.h).permute(2, 0, 3, 1, 4)
    def forward(s, x, tok, tm, grp=None, kv=None):   # grp: [(query index, tokens, token mask)] = charge-conditioned routing: every query group attends to its own token set
        B, Q, d = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, Q, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4); x = x + s.dp(s.o1(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, Q, d)))
        qq = s.q(s.n2(x)).view(B, Q, s.h, d // s.h).transpose(1, 2)
        if grp is None: kk, vv = s.project_kv(tok) if kv is None else kv; x = x + s.dp(s.o2(F.scaled_dot_product_attention(qq, kk, vv, attn_mask=tm[:, None, None, :]).transpose(1, 2).reshape(B, Q, d)))
        else:
            ca = x.new_zeros(B, Q, d)
            for j, (idx, tk_, tm_) in enumerate(grp): kk, vv = s.project_kv(tk_) if kv is None else kv[j]; ca[:, idx] = F.scaled_dot_product_attention(qq[:, :, idx], kk, vv, attn_mask=tm_[:, None, None, :]).transpose(1, 2).reshape(B, len(idx), d).to(ca.dtype)
            x = x + s.dp(s.o2(ca))
        return x + s.ff(x)
LN10 = math.log(10.0)
class Adapt(nn.Module):   # low-rank per-source adapters (LayerNorm + Linear to r) + gated fusion over sources (softmax per atom) + Linear r -> d; optional source dropout mask (keep [B, n])
    def __init__(s, dims, r, d): super().__init__(); s.n = len(dims); s.sp = nn.ModuleList([nn.Sequential(nn.LayerNorm(dd), nn.Linear(dd, r)) for dd in dims]); s.gate = nn.Linear(r * s.n, s.n); s.out = nn.Linear(r, d)
    def forward(s, xs, keep=None):
        h = torch.stack([p(x) for p, x in zip(s.sp, xs)], -2); lg = s.gate(h.flatten(-2))
        if keep is not None: lg = lg.masked_fill(~keep[:, None, :], -1e4)
        return s.out((torch.softmax(lg, -1)[..., None] * h).sum(-2))
class Transport(nn.Module):
    """Compartment transport graph with triangle updates (the cell-specific analogue of AlphaFold's triangle updates).
    Nodes: 0 medium, 1 porin lumen, 2 outer-membrane lipid, 3 periplasm, 4 inner membrane, 5 cytoplasm, 6 efflux pump (AcrAB-TolC). Directed edges (opening / closing transfers) carry a pair representation z_ij [B, 7, 7, cz] initialised from a learned edge embedding plus a FiLM term of the molecule (predicted channel permeabilities, role slots); N triangle multiplicative updates over compartment triples (path i -> k -> j) refine it; each allowed edge then gets a log-resistance l_ij. Soft path composition in the log-resistance semiring (series: logaddexp, parallel alternatives: -logsumexp(-l)) run as Floyd-Warshall relaxations gives the effective resistance medium -> cytoplasm (entry) and cytoplasm -> medium (exit) without the pump (tolC deletion strain) and with it (wild type). Heads: retention(tolC) / retention(WT) logits from the entry / exit resistances, efflux-linked loss q from their difference."""
    NODES = 7; EDGES = [(0, 1), (1, 3), (0, 2), (2, 3), (3, 4), (4, 5), (5, 4), (4, 3), (3, 1), (1, 0), (3, 2), (2, 0), (4, 6), (3, 6), (6, 0)]
    def __init__(s, d, cz=16, layers=2, nin=8):
        super().__init__(); n = s.NODES; s.n = n; s.emb = nn.Parameter(torch.randn(n, n, cz) * 0.1); s.film = nn.Sequential(nn.Linear(d + nin, 128), nn.GELU(), nn.Linear(128, n * n * cz)); nn.init.normal_(s.film[2].weight, std=0.02); nn.init.zeros_(s.film[2].bias)
        s.t1 = nn.ModuleList([Tri(cz, cz, True) for _ in range(layers)]); s.t2 = nn.ModuleList([Tri(cz, cz, False) for _ in range(layers)]); s.tz = nn.ModuleList([Trans(cz, 2, 0.0) for _ in range(layers)]); s.lo = nn.Linear(cz, 1); s.a = nn.Parameter(torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]))
        mask = torch.zeros(n, n, dtype=torch.bool); [mask.__setitem__(e, True) for e in s.EDGES]; s.register_buffer('mask', mask); nopump = mask.clone(); nopump[:, 6] = False; nopump[6, :] = False; s.register_buffer('mask_np', nopump)
    def paths(s, l, mask):   # soft Floyd-Warshall in the log-resistance semiring
        L = torch.where(mask[None], l, torch.full_like(l, 30.0))
        for k in range(s.n): via = torch.logaddexp(L[:, :, k:k + 1], L[:, k:k + 1, :]); L = -torch.logsumexp(torch.stack([-L, -via]), 0).clamp(min=-30.0)   # parallel(existing path, path through k)
        return L
    def forward(s, role, direct, ion):
        B = role.shape[0]; h = torch.cat([role, direct.float() / 3, ion.float()[:, :4].clamp(-6, 6) / 3], -1); z = s.emb[None] + s.film(h).view(B, s.n, s.n, -1); m = torch.ones(B, s.n, device=role.device)
        for t1, t2, tz in zip(s.t1, s.t2, s.tz): z = z + t1(z, m) + t2(z, m); z = z + tz(z)
        l = s.lo(z)[..., 0]; Lw = s.paths(l, s.mask); Ln = s.paths(l, s.mask_np); entry = Ln[:, 0, 5]; exit_np = Ln[:, 5, 0]; exit_wt = Lw[:, 5, 0]; a = s.a
        ret_tolc = a[0] * (exit_np - entry) + a[2]; ret_wt = a[1] * (exit_wt - entry) + a[3]; q = (ret_tolc - ret_wt) * 2.0 + a[4]
        return torch.stack([ret_tolc, ret_wt], 1), q, dict(entry=entry, exit_np=exit_np, exit_wt=exit_wt)
class MemPairformer(nn.Module):
    def __init__(s, nf=38, d=192, cz=32, heads=8, n_blocks=2, recycles=3, mloops=3, mblocks=2, p=0.1, stats=None, slot_drop=0.1, K=16, deep=(1, 2), ct=32, ext_dim=0, phys=0, kl=4, tg=0, enc=(), nb=0, nbg=0, opts=None):
        super().__init__(); o_ = dict(opts or {}); s.d, s.K, s.R, s.M, s.deep, s.slot_drop = d, K, recycles, mloops, tuple(deep), slot_drop; s.enc = nn.Identity(); s.use_fm = False; s.use_wide = False
        s.ae = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d)); s.gd = nn.Embedding(10, cz); s.bt = nn.Embedding(5, cz); s.d3m = nn.Linear(16, cz); s.d3s = nn.Linear(4, cz); s.register_buffer('d3c', torch.linspace(0, 16, 16)); s.rs = nn.LayerNorm(d); s.rz = nn.LayerNorm(cz)
        s.dproj = nn.Sequential(nn.Linear(206, d), nn.GELU(), nn.Linear(d, d)); s.mproj = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, d)); s.fproj = nn.Sequential(nn.Linear(2560, d), nn.GELU(), nn.Linear(d, d)); s.typ = nn.Parameter(torch.zeros(4, d)); s.cnorm = nn.LayerNorm(d); s.ext_dim = ext_dim
        if ext_dim: s.eproj = nn.Sequential(nn.Linear(ext_dim, d), nn.GELU(), nn.Linear(d, d))
        s.layers = nn.ModuleList([PBlock(d, cz, heads, ct, p) for _ in range(n_blocks)]); s.q0 = nn.Parameter(torch.randn(K, d)); s.dq = nn.Parameter(torch.randn(4 * NG, d) * 0.1); s.freq = nn.Parameter(torch.randn(8) * 2.0, requires_grad=False); s.zproj = nn.Linear(16 + 4, d); s.film = nn.Linear(d, 2 * d); s.qb = nn.ModuleList([QBlock(d, heads, p) for _ in range(mblocks)]); s.slot_bias = nn.Parameter(torch.randn(K + 4 * NG, d) * 0.1); s.qn = nn.LayerNorm(d)
        s.cond = nn.ModuleList([nn.Linear(d, 2 + 2 * NG) for _ in range(4)]); s.gp = nn.Linear(d, 2); s.qh = nn.Linear(d, 1); s.rh = nn.Linear(d, 2); s.ih = nn.Linear(d, 5); s.obl = nn.Parameter(torch.zeros(4)); s.ch = nn.ModuleList([nn.Linear(d, NC) for _ in range(2)]); s.cin = nn.ModuleList([nn.Linear(NC, d, bias=False) for _ in range(2)]); s.dh = nn.Linear(d, 206); s.wide = nn.Linear(206, 4); nn.init.zeros_(s.wide.weight); nn.init.zeros_(s.wide.bias)
        s.phys = phys; s.tg = Transport(d) if tg else None; s.nb = nb; s.nbg = nbg; s.nbin = bool(nb or nbg); s.encs = tuple(enc); s.aenc = nn.ModuleList([nn.Sequential(nn.LayerNorm(dd), nn.Linear(dd, d)) for dd in enc]) if (enc and not o_.get('adapter', 0)) else None   # per-atom frozen encoder states (MoLFormer-XL 2 x 768, CheMeleon 2048) each projected and added to the atom track (ESMFold-style encoder input); gr[-1] = their concatenation
        if nb: s.nbl = nn.Linear(5, d); s.typ_nb = nn.Parameter(torch.zeros(d)); nn.init.normal_(s.nbl.weight, std=0.02); nn.init.zeros_(s.nbl.bias)   # neighbour tokens (as the looped ablation nbM): projection of the neighbour's label / similarity features
        if nbg:   # gated residual correction (--nb_mode gate): pred_c += g_c(x) * sum_j softmax(kappa_c * sim_j) * r_cj * sd_c, r = ridge-LOO residual of neighbour j; the gate g sees the target representation + number / mean similarity of the valid neighbours, starts almost closed
            s.kap = nn.Parameter(torch.full((2,), 5.0)); s.gate = nn.ModuleList([nn.Sequential(nn.Linear(d + 2, 64), nn.GELU(), nn.Linear(64, 1)) for _ in range(2)])
            for g_ in s.gate: nn.init.constant_(g_[-1].bias, -2.0); nn.init.normal_(g_[-1].weight, std=0.02)
        if phys:   # layered-solvent additive skeleton (IMM1 / COSMOmic / PerMM style): per-atom transfer energies for kl layer types x 4 channels, universal depth weights w_k(z) per channel, universal log D(z) table; the cross-attention path only adds an L2-penalised residual
            s.ag = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4 * kl)); s.wz = nn.Parameter(torch.randn(4, NG, kl) * 0.1); s.logd0 = nn.Parameter(torch.zeros(4, NG)); s.dsz = nn.Parameter(torch.zeros(4)); s.kl = kl; nn.init.zeros_(s.gp.weight); nn.init.zeros_(s.gp.bias)
        s.spK = o_.get('spline', 0); s.field = o_.get('field', 0); s.field_adapt = o_.get('field_adapt', 0); s.loopback = o_.get('loopback', 0); s.isd_base = o_.get('isd_base', 0); s.unc = o_.get('unc', 0); s.avail = o_.get('avail', 0); s.grid_fix = o_.get('grid_fix', 0); s.grid_mask = o_.get('grid_mask', 0); s.src_drop = o_.get('src_drop', 0.0); s.prof_off = o_.get('prof_off', 0); s.LB = [23, 23, 31, 31]; s.LBM = mloops
        s.cache_kv = o_.get('cache_kv', False); s.adapt = None; s.charge = o_.get('charge', 0); s._grp = None; s._ext = None
        if s.charge:   # charge-conditioned (deterministically routed) experts: neutral queries (slots 0, 2, 7; depth queries of channels 0, 2) read tokens h_n = h + f_n(h), cation queries (slots 1, 3, 8; channels 1, 3) read h_c = h + f_c(h, m) with the Martini / physics vector m (only this stream gets the --ext token), all other role slots the shared tokens h
            s.fn = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, d)); s.fc = nn.Sequential(nn.Linear(2 * d, d // 2), nn.GELU(), nn.Linear(d // 2, d)); nn.init.zeros_(s.fn[2].weight); nn.init.zeros_(s.fn[2].bias); nn.init.zeros_(s.fc[2].weight); nn.init.zeros_(s.fc[2].bias)
        if o_.get('adapter', 0) and enc: s.adapt_dims = sum([[768, 768] if e == 1536 else [e] for e in enc], []); s.adapt = Adapt(s.adapt_dims, o_['adapter'], d)   # adapters replace the per-encoder projections
        if s.spK:   # B-spline / PCA profile decoder: G = prior + sum_k a_k B_k(z), logD likewise, coefficients from the channel role slots (no depth queries); basis and prior come from the training profiles (stats spB [4, 2, K, NG], gpr, dpr)
            s.spc = nn.ModuleList([nn.Linear(d, 2 * s.spK) for _ in range(4)]); [(nn.init.normal_(l.weight, std=0.02), nn.init.zeros_(l.bias)) for l in s.spc]; s.register_buffer('spB', torch.zeros(4, 2, s.spK, NG)); s.register_buffer('gpr', torch.zeros(4, NG)); s.register_buffer('dpr', torch.zeros(4, NG))
        if s.field:   # iterative field refinement: G_t = G_{t-1} + alpha_t dG_t (alpha_t learned per loop, optionally per example), feedback of the current field (summary + per-bin resistance + ISD logP) into the next loop; zero-initialised feedback
            s.fa_raw = nn.Parameter(torch.full((mloops,), 0.5413)); s.fb_sum = nn.Linear(7, d); nn.init.zeros_(s.fb_sum.weight); nn.init.zeros_(s.fb_sum.bias)
            if s.field_adapt: s.fad = nn.Linear(d, 1); nn.init.zeros_(s.fad.weight); nn.init.zeros_(s.fad.bias)
            if not s.spK: s.fb_bin = nn.Linear(3, d); nn.init.zeros_(s.fb_bin.weight); nn.init.zeros_(s.fb_bin.bias)
        if s.loopback:   # Loopback / depth memory: state_t = sum_j alpha_tj dh_j, alpha init 1 (1: scalar per loop pair, 2: per channel, 3: per example gate from the pooled states)
            s.lb = nn.Parameter(torch.ones(mloops, mloops, d if s.loopback == 2 else 1))
            if s.loopback == 3: s.lbq = nn.Linear(d, 32, bias=False); s.lbk = nn.Linear(d, 32, bias=False); s.lbb = nn.Parameter(torch.zeros(mloops, mloops))
        s.aux = o_.get('aux', 0); s.aux_slots = o_.get('aux_slots')
        if s.aux and s.aux_slots is None: s.auxh = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, s.aux))
        if s.aux and s.aux_slots is not None:   # one reserve role slot per group of aux tasks (slots 9, 10, 12-15); every task reads its own group's slot
            uq = sorted(set(s.aux_slots)); s.register_buffer('aux_slot_ids', torch.tensor(uq)); s.register_buffer('aux_ix', torch.tensor([uq.index(x) for x in s.aux_slots])); s.auxn = nn.LayerNorm(d); s.auxw = nn.Parameter(torch.randn(s.aux, d) * 0.02); s.auxb = nn.Parameter(torch.zeros(s.aux))
        if False: pass   # aux co-training head (unified release tasks), read from the reserve role slot 12
        if s.unc: s.uh = nn.ModuleList([nn.Linear(d, 1) for _ in range(4)]); [nn.init.constant_(l.bias, math.log(0.45)) for l in s.uh]; [nn.init.normal_(l.weight, std=0.01) for l in s.uh]
        s.register_buffer('mu', torch.zeros(4)); s.register_buffer('sd', torch.ones(4)); s.register_buffer('gmu', torch.zeros(2, NG)); s.register_buffer('gsd', torch.ones(2)); s.register_buffer('dmu', torch.full((2,), -0.7)); s.register_buffer('dsd', torch.full((2,), 0.3))
        if stats: [getattr(s, k).copy_(v) for k, v in stats.items()]
        zg = torch.cat([torch.linspace(-5.5, 5.5, NG)[None].expand(2, -1), torch.linspace(-7.5, 7.5, NG)[None].expand(2, -1)])
        if s.grid_fix: zg = torch.cat([(-5.5 + 0.5 * torch.arange(NG))[None].expand(2, -1), (-7.5 + 0.5 * torch.arange(NG))[None].expand(2, -1)])   # the true 0.5 nm grid of the MD profiles (IM has 23 real bins: -5.5 .. 5.5; the old linspace(-5.5, 5.5, 31) stretched them)
        s.register_buffer('zgrid', zg / 7.5); s.register_buffer('kidx', torch.cat([c * NG + torch.arange(s.LB[c]) for c in range(4)]) if s.grid_mask else torch.arange(4 * NG))   # depth coordinate of the 4 channels, normalised
        if s.charge:
            nk_ = 0 if s.spK else len(s.kidx); ch_ = (s.kidx // NG); qn_ = [0, 2, 7] + [K + j for j in range(nk_) if int(ch_[j]) in (0, 2)]; qc_ = [1, 3, 8] + [K + j for j in range(nk_) if int(ch_[j]) in (1, 3)]; qs_ = [i_ for i_ in range(K + nk_) if i_ not in set(qn_) | set(qc_)]
            s.register_buffer('gi_n', torch.tensor(qn_)); s.register_buffer('gi_c', torch.tensor(qc_)); s.register_buffer('gi_s', torch.tensor(qs_))
    def train(s, mode=True): super().train(mode); return s
    def atom_enc(s, aen, m):   # per-atom frozen-encoder states -> atom track (adapters + gated fusion, or one projection per encoder), optional source dropout during training
        n = s.adapt.n if s.adapt is not None else len(s.aenc); keep = None
        if s.training and s.src_drop > 0: keep = torch.rand(aen.shape[0], n, device=aen.device) >= s.src_drop; keep[~keep.any(1), torch.randint(0, n, (1,)).item()] = True
        if s.adapt is not None: return s.adapt(list(torch.split(aen.float(), s.adapt_dims, -1)), keep) * m[..., None]
        outs = [f(p) for f, p in zip(s.aenc, torch.split(aen.float(), list(s.encs), -1))]
        if keep is not None: outs = [o * keep[:, i, None, None] for i, o in enumerate(outs)]
        return sum(outs) * m[..., None]
    def pair_embed(s, GD, Bt, D3, has3):
        z = s.gd(GD.long()) + s.bt(Bt.long())
        mu3, sd3 = D3[:, 0].float(), D3[:, 1].float()
        return z + has3[:, None, None, None] * (s.d3m(torch.exp(-((mu3[..., None] - s.d3c) ** 2) / 2.0)) + s.d3s(torch.stack([sd3, sd3 ** 2, (sd3 > 0.5).float(), (sd3 > 1.5).float()], -1)))
    def embed(s, gr, desc, mor, fm, groups=None):
        X, GD, Bt, D3, has3 = gr[:5]; ex_ = list(gr[5:]); (ex_.pop() if s.prof_off else None); nbd = ex_.pop() if s.nbin else None; aen = ex_.pop() if (s.aenc is not None or s.adapt is not None) else None; ext = ex_.pop(0) if (s.ext_dim and ex_) else None; m = (X[..., :9].abs().sum(-1) > 0).float(); sg = s.ae(X.float()) + (s.atom_enc(aen, m) if aen is not None else 0)
        z = s.pair_embed(GD, Bt, D3, has3) if groups is None else [s.pair_embed(GD[idx, :w, :w], Bt[idx, :w, :w], D3[idx, :, :w, :w], has3[idx]) for w, idx in groups]
        tk = [(s.dproj(desc) + s.typ[0])[:, None], (s.mproj(mor) + s.typ[1])[:, None]]; tm = [(desc.abs().sum(1) > 0).float()[:, None], (mor.abs().sum(1) > 0).float()[:, None]] if s.avail else [torch.ones_like(m[:, :1]), torch.ones_like(m[:, :1])]   # --avail_mask: tokens of absent modalities (all-zero input, e.g. S3 rows) are masked out instead of being bias-only tokens
        if s.use_fm and fm is not None: tk.append((s.fproj(fm) + s.typ[2])[:, None]); tm.append((fm.abs().sum(1) > 0).float()[:, None] if s.avail else torch.ones_like(m[:, :1]))
        s._ext = None
        if ext is not None and s.charge: s._ext = (s.eproj(ext) + s.typ[3], ext.abs().sum(1) > 0)
        elif ext is not None: tk.append((s.eproj(ext) + s.typ[3])[:, None]); tm.append((ext.abs().sum(1) > 0).float()[:, None])   # Martini bead counts + physics descriptors (MD rows only; zero rows give no token)
        if nbd is not None and s.nb: t_ = s.dproj(nbd['dn']) + s.mproj(nbd['mn']) + s.nbl(nbd['lab']) + s.typ_nb + (s.eproj(nbd['en']) if nbd['en'] is not None else 0); tk.append(t_); tm.append(nbd['valid'].float())
        return sg, z, m, torch.cat(tk, 1), torch.cat(tm, 1)
    def trunk(s, sg0, z0, m, T, k, need_pair=True):
        sg, z = torch.zeros_like(sg0), torch.zeros_like(z0)
        for t in range(T):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t >= T - k):
                sg1, z1 = sg0 + s.rs(sg), z0 + s.rz(z)
                for i, blk in enumerate(s.layers): sg1, z1 = blk(sg1, z1, m, need_pair or t + 1 < T or i + 1 < len(s.layers))
                sg, z = sg1, z1
        return sg, z
    def decode(s, sg, m, gtok, gtm):
        B = sg.shape[0]; pool = (sg * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1); tok = s.cnorm(torch.cat([sg, gtok], 1)); tm = torch.cat([m, gtm], 1) > 0
        if s.spK: return s.q0[None].expand(B, -1, -1) + s.slot_bias[:s.K], tok, tm
        zg = s.zgrid.flatten()[:, None]; fe = torch.cat([torch.sin(zg * s.freq[None] * math.pi), torch.cos(zg * s.freq[None] * math.pi)], -1)   # [4NG, 16]
        ch = F.one_hot(torch.arange(4, device=sg.device).repeat_interleave(NG), 4).float(); depth = s.zproj(torch.cat([fe, ch], -1)) + s.dq; gam, bet = s.film(pool).chunk(2, -1); depth = depth[None] * (1 + gam[:, None]) + bet[:, None]
        x0 = torch.cat([s.q0[None].expand(B, -1, -1), depth[:, s.kidx]], 1) + torch.cat([s.slot_bias[:s.K], s.slot_bias[s.K:][s.kidx]], 0); return x0, tok, tm
    def decoder_kv(s, tok):
        if not s.cache_kv: return [None] * len(s.qb)
        return [qb.project_kv(tok) if s._grp is None else [qb.project_kv(tk) for _, tk, _ in s._grp] for qb in s.qb]
    def run_dec(s, x0, tok, tm, T, k, collect=False):
        x = torch.zeros_like(x0); zs = {}; cache = s.decoder_kv(tok)
        for t in range(T):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t >= T - k):
                h = x0 + x
                for qb, kv in zip(s.qb, cache): h = qb(h, tok, tm, s._grp, kv)
                x = h
            if collect and (t + 1) in s.deep: zs[t + 1] = s.qn(x)
        return (s.qn(x), zs) if collect else s.qn(x)
    def depth_full(s, xq):   # depth-query states [B, K + nkeep, d] -> [B, 4, NG, d] (bins removed by --grid_mask are zero)
        B = xq.shape[0]; full = xq.new_zeros(B, 4 * NG, xq.shape[-1]); full[:, s.kidx] = xq[:, s.K:]; return full.view(B, 4, NG, -1)
    def coef(s, z):   # role slots -> spline / PCA coefficients [B, 4, 2 (G, logD), K]
        return torch.stack([s.spc[i](z[:, i]).float() for i in range(4)], 1).view(len(z), 4, 2, s.spK)
    def prof_from_acc(s, acc):   # accumulated field (spline coefficients, or z-score profile increments of the depth queries) -> physical G [B,4,NG] and log10 D [B,4,NG]
        if s.spK: return s.gpr[None] + torch.einsum('bck,ckn->bcn', acc[:, :, 0], s.spB[:, 0]), s.dpr[None] + torch.einsum('bck,ckn->bcn', acc[:, :, 1], s.spB[:, 1])
        seg = [0, 0, 1, 1]; return torch.stack([s.gmu[seg[i]] + s.gsd[seg[i]] * acc[:, i, :, 0] for i in range(4)], 1), torch.stack([s.dmu[seg[i]] + s.dsd[seg[i]] * acc[:, i, :, 1] for i in range(4)], 1)
    def isd_of(s, Gp, Dp):   # log10 P[cm/s] = log10(100 / (sum_j exp(G_j/kT) / D_j * dz)), z in nm (dz = 0.5), D in nm^2/ns (nm/ns = 100 cm/s); log-space (logsumexp), 23 real IM bins
        return 2.30102999566 - torch.logsumexp(Gp[:, :2, :23] / KT - LN10 * Dp[:, :2, :23], -1) / LN10
    def readout(s, xq): return s.coef(xq[:, :s.K]) if s.spK else s.gp(s.depth_full(xq)).float()
    def fstep(s, xq, t):   # step size alpha_t of the field update (softplus, init 1; optionally per example)
        a = s.fa_raw[min(t, s.LBM - 1)]
        if s.field_adapt: a = a + s.fad(xq[:, :s.K].mean(1)).float()[:, 0]
        return F.softplus(a).reshape(-1, 1, 1, 1) if a.dim() else F.softplus(a).reshape(1, 1, 1, 1)
    def feedback(s, acc, Q):   # features of the CURRENT field (per channel: mean / min / max G, mean logD, log10 total resistance, ISD logP) -> role slots 0-3; depth queries also get per-bin (G, logD, log resistance)
        Gp, Dp = s.prof_from_acc(acc); isd = s.isd_of(Gp, Dp); fs = []
        for c in range(4):
            n = s.LB[c]; g = Gp[:, c, :n]; d_ = Dp[:, c, :n]; res = g / (KT * LN10) - d_; fs.append(torch.stack([g.mean(-1) / 20, g.min(-1).values / 20, g.max(-1).values / 20, d_.mean(-1), torch.logsumexp(res * LN10, -1) / LN10 / 5, isd[:, c] / 3 if c < 2 else torch.zeros_like(g[:, 0]), torch.ones_like(g[:, 0])], -1))
        fb = F.pad(s.fb_sum(torch.stack(fs, 1)), (0, 0, 0, Q - 4))
        if not s.spK: B = acc.shape[0]; fbin = s.fb_bin(torch.stack([acc[..., 0], acc[..., 1], (Gp / (KT * LN10) - Dp) / 5], -1)); fb = fb + F.pad(fbin.reshape(B, 4 * NG, -1)[:, s.kidx], (0, 0, s.K, 0))
        return fb
    def lb_state(s, U, t):   # loopback: state_t = sum_j alpha_tj dh_j (alpha init 1; rows / columns beyond the trained number of loops reuse the last ones)
        i = min(t, s.LBM - 1); ws = [s.lb[i, min(j, s.LBM - 1)] for j in range(len(U))]
        if s.loopback == 3: q = s.lbq(U[-1].mean(1)); gs = [2 * torch.sigmoid((q * s.lbk(u.mean(1))).sum(-1) / 32 ** 0.5 + s.lbb[i, min(j, s.LBM - 1)])[:, None, None] for j, u in enumerate(U)]; return sum(g * w * u for g, w, u in zip(gs, ws, U))
        return sum(w * u for w, u in zip(ws, U))
    def run_dec2(s, x0, tok, tm, T, k, collect=False, Mmax=None):   # general decoder loop: plain recurrence (x = h), or loopback memory, and / or iterative field refinement; returns the list of (qn(x_t), field accumulator) for every loop
        B, Q = x0.shape[:2]; Tn = Mmax or T; cache = s.decoder_kv(tok); x = torch.zeros_like(x0); U = []; outs = []; zs = {}; acc = None; reg = x0.new_zeros(())
        if s.field: acc = x0.new_zeros(B, 4, 2, s.spK) if s.spK else x0.new_zeros(B, 4, NG, 2)
        for t in range(Tn):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t >= Tn - k):
                hin = x0 + x
                if s.field and t > 0: hin = hin + s.feedback(acc, Q).to(hin.dtype)
                h = hin
                for qb, kv in zip(s.qb, cache): h = qb(h, tok, tm, s._grp, kv)
                if s.loopback: U.append(h - hin); x = s.lb_state(U, t)
                else: x = h
                xq = s.qn(x)
                if s.field: step = s.fstep(xq, t) * s.readout(xq); acc = acc + step; reg = reg + (step ** 2).mean()
            outs.append((xq, acc))
            if collect and (t + 1) in s.deep: zs[t + 1] = (xq, acc)
        return outs, zs, reg / Tn
    def heads2(s, xq, desc, add=None, acc=None, poff=None):
        z = xq[:, :s.K]; con = torch.stack([s.ch[0](z[:, 7]), s.ch[1](z[:, 8])], 1).float(); z2 = torch.cat([(z[:, 0] + s.cin[0](con[:, 0].to(z.dtype)))[:, None], (z[:, 1] + s.cin[1](con[:, 1].to(z.dtype)))[:, None], z[:, 2:]], 1)
        cc = [s.cond[i](z2[:, i]).float() for i in range(4)]; o = {}
        if acc is not None: Gp, Dp = s.prof_from_acc(acc)   # field-refinement result
        elif s.spK: Gp, Dp = s.prof_from_acc(s.coef(z2))
        else:
            gl = s.gp(s.depth_full(xq)).float()
            if add is not None: o['resid'] = (gl ** 2).mean(); gl = torch.stack([gl[..., 0] + add[0], gl[..., 1] + add[1]], -1)   # additive skeleton + penalised residual
            Gp, Dp = s.prof_from_acc(gl)
        o['G'], o['logD'] = (Gp, Dp) if poff is None else (Gp + poff[0], Dp + poff[1])   # --prof_off: cross-fitted ridge profile baseline, the network learns the correction
        o['barrier'] = torch.stack([cc[i][:, 1] * 10 + 12 for i in range(4)], 1); o['isd'] = s.isd_of(o['G'], o['logD'])
        if s.isd_base: dl = torch.stack([s.sd[i] * cc[i][:, 0] for i in range(2)], 1); o['delta_reg'] = (dl / s.sd[:2]).pow(2).mean(); o['direct'] = torch.stack([o['isd'][:, 0] + dl[:, 0], o['isd'][:, 1] + dl[:, 1]] + [s.mu[i] + s.sd[i] * cc[i][:, 0] for i in (2, 3)], 1)   # ISD + regularised direct correction
        else: o['direct'] = torch.stack([s.mu[i] + s.sd[i] * cc[i][:, 0] for i in range(4)], 1)
        o['q'] = s.qh(z2[:, 4]).float()[:, 0]; o['ret'] = s.rh(z2[:, 5]).float(); o['ion'] = s.ih(z2[:, 6]).float(); o['concept'] = con
        if s.tg is not None: o['ret'], o['q'], o['tg'] = s.tg(z2[:, 4:7].mean(1), o['direct'], o['ion'])
        o['desc'] = s.dh(z2[:, 11]).float(); o['z'] = z2
        if s.aux and s.aux_slots is None: o['aux'] = s.auxh(z2[:, 12]).float()
        if s.aux and s.aux_slots is not None: o['aux'] = ((s.auxn(z2[:, s.aux_slot_ids])[:, s.aux_ix] * s.auxw[None]).sum(-1) + s.auxb).float()
        if s.unc: o['logsig'] = torch.stack([s.uh[i](z2[:, i]).float()[:, 0] for i in range(4)], 1)   # predicted label-independent residual log-sd per channel
        if s.use_wide: w = s.wide(desc.float()); o['direct'] = o['direct'] + w
        return o
    def heads_t(s, xq, acc, desc, add, poff): return s.heads2(xq, desc, add, acc=acc if s.field else None, poff=poff)
    def nb_correct(s, o, nbd):
        lab, v = nbd['lab'].float(), nbd['valid']; sim = lab[..., 4]; D = []; G_ = []
        for c in range(2):
            ok = v & (lab[..., 2 + c] > 0); a = torch.softmax((s.kap[c] * sim).masked_fill(~ok, -1e4), -1) * ok.any(-1, keepdim=True); r = (a * lab[..., c]).sum(-1); nv = ok.float().sum(-1, keepdim=True) / 8; ms_ = (sim * ok).sum(-1, keepdim=True) / ok.sum(-1, keepdim=True).clamp_min(1)
            g = torch.sigmoid(s.gate[c](torch.cat([o['z'][:, c].float(), nv, ms_], -1))[:, 0]); D.append(g * r * s.sd[c]); G_.append((g * ok.any(-1)).sum() / ok.any(-1).sum().clamp_min(1))
        dl = torch.stack(D, 1); o['direct'] = o['direct'] + F.pad(dl, (0, 2)); o['isd'] = o['isd'] + dl; o['nb_delta'] = (dl / s.sd[:2]).pow(2).mean(); o['nb_g'] = torch.stack(G_).mean().detach(); return o
    def forward(s, ids, mask, desc, mor, fm=None, gr=None, T=None, k=2, all_loops=0, atom_groups=None, compact_pairs=False):
        T = T or s.R; sg0, z0, m, gtok, gtm = s.embed(gr, desc, mor, fm, atom_groups[0] if compact_pairs else None)
        cycles = T if s.training else min(T, s.R)
        if atom_groups is None: sg, _ = s.trunk(sg0, z0, m, cycles, k)
        else:
            groups, restore = atom_groups
            singles = [s.trunk(sg0[idx, :width], z0[g] if compact_pairs else z0[idx, :width, :width], m[idx, :width], cycles, k, need_pair=False)[0] for g, (width, idx) in enumerate(groups)]
            sg = torch.cat([F.pad(h, (0, 0, 0, m.size(1) - h.size(1))) for h in singles])[restore]
        x0, tok, tm = s.decode(sg, m, gtok, gtm); add = None
        if s.phys:
            ga = s.ag(sg).view(sg.shape[0], sg.shape[1], 4, s.kl) * m[..., None, None]; w = torch.softmax(s.wz, -1); gadd = torch.einsum('bacl,cjl->bcj', ga, w); na = m.sum(1)[:, None, None].clamp_min(1); add = (gadd, s.logd0[None] + s.dsz[None, :, None] * torch.log(na) / 3)   # G additive over atoms; log D: universal depth table + size term
        s._grp = None
        if s.charge:
            ev, em = s._ext if s._ext is not None else (torch.zeros_like(tok[:, 0]), None); tn = tok + s.fn(tok); tcc = tok + s.fc(torch.cat([tok, ev[:, None].expand(-1, tok.shape[1], -1)], -1)); tmc = tm
            if em is not None: tcc = torch.cat([tcc, ev[:, None]], 1); tmc = torch.cat([tm, em[:, None]], 1)
            s._grp = [(s.gi_n, tn, tm), (s.gi_c, tcc, tmc), (s.gi_s, tok, tm)]
        poff = gr[-1] if s.prof_off else None; nbd = gr[-2 if s.prof_off else -1] if s.nbg else None
        if s.field or s.loopback or all_loops:
            if s.training: outs, zs, reg = s.run_dec2(x0, tok, tm, s.M, 2, collect=True)
            else: outs, zs, reg = s.run_dec2(x0, tok, tm, s.M, 0, Mmax=all_loops or None)
            xq, acc = outs[min(s.M, len(outs)) - 1]; o = s.heads_t(xq, acc, desc, add, poff)
            if s.training: o['deep'] = [s.heads_t(xq_, acc_, desc, add, poff) for xq_, acc_ in zs.values()]
            if s.field: o['field_reg'] = reg
            if all_loops: o['loops'] = [{k_: v for k_, v in s.heads_t(xq_, acc_, desc, add, poff).items() if k_ in ('direct', 'isd', 'G', 'logD')} for xq_, acc_ in outs]
        elif s.training: xq, zs = s.run_dec(x0, tok, tm, s.M, 2, collect=True); o = s.heads_t(xq, None, desc, add, poff); o['deep'] = [s.heads_t(v, None, desc, add, poff) for v in zs.values()]
        else: o = s.heads_t(s.run_dec(x0, tok, tm, s.M, 0), None, desc, add, poff)
        return s.nb_correct(o, nbd) if s.nbg else o


class SwiGLU:
    """CPU equivalent of the Triton SwiGLU kernel: y = silu(a) * g, where [a, g] = x.chunk(2, -1). The released weights hold no parameters of that kernel."""
    @staticmethod
    def apply(x):
        a, g = x.chunk(2, -1); return F.silu(a) * g
# PairNorm (Triton kernel) is numerically a plain LayerNorm in fp32 with the same parameters/state_dict keys; the CPU version uses nn.LayerNorm unchanged.
