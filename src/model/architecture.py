"""perm-1-mono architecture: FlagshipReasoningPairformer (Pairformer-lite on the atom graph + looped membrane-field decoder).
Code copied verbatim from the research implementation (only the imports were changed). Inheritance chain:
MemPairformer (layers.py) -> LoopedPairformer -> FoundationLoopedPairformer -> FlagshipReasoningPairformer.
Training code is omitted: this file contains forward/inference only (losses, training and distillation are not part of the release)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from .layers import MemPairformer, NG, KT, LN10, Trans, Tri, SwiGLU

# ---------------------------------------------------------------- LoopedPairformer
LOOP_NEW_PFX = ('rec_q', 'step_emb', 'adaln.', 'sc_bin.', 'sc_role.', 'f2a.', 'q_carry.', 'agate.', 'l8_proj.', 'anc_g', 'km_step', 'km_time.', 'sc_v.', 'sc_z.')

class LoopedPairformer(MemPairformer):
    def __init__(s, *args, loop_opts=None, **kwargs):
        super().__init__(*args, **kwargs)
        lo = dict(loop_opts or {}); d = s.d; cz = s.rz.normalized_shape[0]
        s.loop_norm = int(lo.get('loop_norm', 0))
        s.km_loop = int(lo.get('km_loop', 0))
        s.sc_prof = int(lo.get('sc_prof', 0))
        s.sc_pair = int(lo.get('sc_pair', 0))
        s.coupled_R = int(lo.get('coupled_R', 1))
        s.af_recycles = int(lo.get('af_recycles', 0))
        s.rec_ens = int(lo.get('rec_ens', 0))
        s.esm_gate = int(lo.get('esm_gate', 0))
        s.max_loops = 16
        s.train_qblocks = s.train_sc = s.train_heads = s.train_trunk = s.train_atoms = s.train_pairs = s.train_loop_in = s.train_qn = None
        if s.loop_norm:
            s.rec_q = nn.LayerNorm(d)
            s.rec_q_gate = nn.Parameter(torch.zeros(s.max_loops, 1, d))
            s.step_emb = nn.Parameter(torch.zeros(s.max_loops, d))
            s.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
            nn.init.zeros_(s.adaln[1].weight); nn.init.zeros_(s.adaln[1].bias)
        if s.km_loop:
            s.anc_g = nn.Parameter(torch.tensor(-2.0))
            s.km_step = nn.Parameter(torch.full((s.max_loops,), 0.45))
            s.km_time = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.zeros_(s.km_time[-1].weight); nn.init.zeros_(s.km_time[-1].bias)
        if s.sc_prof:
            mk = torch.zeros(1, 4, NG, dtype=torch.bool)
            for c in range(4): mk[:, c, :s.LB[c]] = True
            s.register_buffer('sc_mk', mk)
            s.sc_bin = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            s.sc_role = nn.Sequential(nn.LayerNorm(6), nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(s.sc_bin[-1].weight); nn.init.zeros_(s.sc_bin[-1].bias)
            nn.init.zeros_(s.sc_role[-1].weight); nn.init.zeros_(s.sc_role[-1].bias)
        if s.coupled_R > 1 or s.af_recycles > 1:
            s.f2a = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            s.q_carry = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
            nn.init.zeros_(s.f2a[-1].weight); nn.init.zeros_(s.f2a[-1].bias)
            nn.init.zeros_(s.q_carry[-1].weight); nn.init.zeros_(s.q_carry[-1].bias)
        if s.sc_pair:
            s.register_buffer('sc_rbf_c', torch.linspace(0.0, 3.5, 8))
            s.sc_v = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 16, bias=False))
            s.sc_z = nn.Linear(8, cz)
            nn.init.zeros_(s.sc_z.weight); nn.init.zeros_(s.sc_z.bias)
        if s.esm_gate and s.aenc is not None:
            s.agate = nn.Linear(38, len(s.encs))
            s.l8_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d))
            nn.init.zeros_(s.agate.weight); nn.init.zeros_(s.agate.bias)
            nn.init.zeros_(s.l8_proj[1].weight); nn.init.zeros_(s.l8_proj[1].bias)

    def atom_enc_gated(s, X, aen, m):
        if not s.esm_gate or s.aenc is None: return super().atom_enc(aen, m)
        g = 1.0 + 0.5 * torch.tanh(s.agate(X.float()))
        parts = [f(p) * g[:, :, i:i + 1] for i, (f, p) in enumerate(zip(s.aenc, torch.split(aen.float(), list(s.encs), -1)))]
        l8_diff = s.l8_proj(aen[..., :768].float() - aen[..., 768:1536].float())
        return (sum(parts) + l8_diff) * m[..., None]

    def pair_embed_onehot(s, GD, Bt, D3, has3):   # pair_embed with both lookups as one fp32 one-hot matmul (bit-identical forward, the weight gradient becomes a GEMM instead of contended atomics); compiled by --compile_embed
        with torch.autocast('cuda', enabled=False): z = torch.cat([F.one_hot(GD.long(), s.gd.num_embeddings), F.one_hot(Bt.long(), s.bt.num_embeddings)], -1).float() @ torch.cat([s.gd.weight, s.bt.weight])
        mu3, sd3 = D3[:, 0].float(), D3[:, 1].float()
        return z + has3[:, None, None, None] * (s.d3m(torch.exp(-((mu3[..., None] - s.d3c) ** 2) / 2.0)) + s.d3s(torch.stack([sd3, sd3 ** 2, (sd3 > 0.5).float(), (sd3 > 1.5).float()], -1)))

    def atom_track(s, X, aen, m): return s.ae(X.float()) + s.atom_enc_gated(X, aen, m)   # compiled by --compile_embed (training only)

    def embed(s, gr, desc, mor, fm, groups=None):
        if not s.esm_gate: return super().embed(gr, desc, mor, fm, groups)
        X, GD, Bt, D3, has3 = gr[:5]; ex_ = list(gr[5:]); (ex_.pop() if s.prof_off else None); nbd = ex_.pop() if s.nbin else None
        aen = ex_.pop() if (s.aenc is not None or s.adapt is not None) else None; ext = ex_.pop(0) if (s.ext_dim and ex_) else None
        m = (X[..., :9].abs().sum(-1) > 0).float(); fast = s.training and s.train_atoms is not None; pe = s.train_pairs if fast else s.pair_embed
        sg = s.train_atoms(X, aen, m) if fast else s.ae(X.float()) + (s.atom_enc_gated(X, aen, m) if aen is not None else 0)
        z = pe(GD, Bt, D3, has3) if groups is None else [pe(GD[idx, :w, :w], Bt[idx, :w, :w], D3[idx, :, :w, :w], has3[idx]) for w, idx in groups]
        tk = [(s.dproj(desc) + s.typ[0])[:, None], (s.mproj(mor) + s.typ[1])[:, None]]
        tm = [(desc.abs().sum(1) > 0).float()[:, None], (mor.abs().sum(1) > 0).float()[:, None]] if s.avail else [torch.ones_like(m[:, :1]), torch.ones_like(m[:, :1])]
        if s.use_fm and fm is not None: tk.append((s.fproj(fm) + s.typ[2])[:, None]); tm.append((fm.abs().sum(1) > 0).float()[:, None] if s.avail else torch.ones_like(m[:, :1]))
        s._ext = None
        if ext is not None: tk.append((s.eproj(ext) + s.typ[3])[:, None]); tm.append((ext.abs().sum(1) > 0).float()[:, None])
        return sg, z, m, torch.cat(tk, 1), torch.cat(tm, 1)

    def sc_delta(s, xq, desc, poff):
        with torch.no_grad():
            ot = s.heads2(xq, desc, poff=poff)
            Gp, Dp = ot['G'].float(), ot['logD'].float()
            seg = [0, 0, 1, 1]
            gz = torch.stack([(Gp[:, i] - s.gmu[seg[i]]) / s.gsd[seg[i]] for i in range(4)], 1).clamp(-6, 6)
            dz = torch.stack([(Dp[:, i] - s.dmu[seg[i]]) / s.dsd[seg[i]] for i in range(4)], 1).clamp(-6, 6)
            raw_r = Gp / KT - LN10 * Dp; mk = s.sc_mk
            wz = torch.softmax(raw_r.masked_fill(~mk, -1e4), -1) * mk.float()
            rz = (raw_r / 5.0).clamp(-6, 6) * mk.float()
            bf = torch.stack([gz * mk, dz * mk, rz, wz], -1).reshape(len(xq), 4 * NG, 4)[:, s.kidx]
            dir_s = (ot['direct'].float() / 3.0).clamp(-4, 4)
            isd_s = F.pad((ot['isd'].float() / 3.0).clamp(-4, 4), (0, 2))
            gap_s = F.pad(((ot['direct'][:, :2].float() - ot['isd'].float()) / 2.0).clamp(-4, 4), (0, 2))
            rf = torch.stack([(gz * mk).sum(-1) / mk.sum(-1), gz.masked_fill(~mk, -1e4).max(-1).values,
                              gz.masked_fill(~mk, 1e4).min(-1).values, dir_s, isd_s, gap_s], -1)
        db = s.sc_bin(bf.to(xq.dtype)); dr = F.pad(s.sc_role(rf.to(xq.dtype)), (0, 0, 0, s.K - 4))
        return torch.cat([dr, db], 1)

    def pair_sc_term(s, sg_p):
        v = s.sc_v(sg_p.float())
        dist = torch.cdist(v, v).clamp(max=6.0)
        rbf = torch.exp(-((dist[..., None] - s.sc_rbf_c) ** 2) * 2.0)
        return s.sc_z(rbf.to(sg_p.dtype))

    def loop_in(s, x0, x, ti):   # loop_norm input of decoder loop ti > 0 and the normed state for sc_delta (compiled by --compile_dec_glue)
        gam, bet = s.adaln(s.step_emb[ti]).chunk(2, -1); rec = s.rec_q(x) * (1.0 + torch.tanh(s.rec_q_gate[ti]))
        return (x0 + rec) * (1.0 + gam[None, None]) + bet[None, None], s.qn(x)

    def run_looped_dec(s, x0, tok, tm, M, k, desc, poff, collect=False, x_init=None, xq_prev=None):
        zs = {}; cache = s.decoder_kv(tok); all_xq = []
        sc_delta = s.train_sc if s.training and s.train_sc is not None else s.sc_delta
        blocks = s.train_qblocks if s.training and s.train_qblocks is not None else s.qb
        if s.km_loop:
            x = None
            for t in range(M):
                with torch.set_grad_enabled(torch.is_grad_enabled() and t >= M - k):
                    if t == 0:
                        hin = x0
                        if xq_prev is not None:
                            hin = hin + s.q_carry(xq_prev) + (sc_delta(xq_prev, desc, poff) if s.sc_prof else 0)
                        h = hin
                        for qb, kv in zip(blocks, cache): h = qb(h, tok, tm, s._grp, kv)
                        x = h
                    else:
                        tf = x0.new_tensor([t / (t + 2.0), 1.0 / (t + 1.0)])
                        hin = x + torch.sigmoid(s.anc_g) * (x0 - x) + s.km_time(tf)[None, None]
                        if s.sc_prof: hin = hin + sc_delta(s.qn(x), desc, poff)
                        h = hin
                        for qb, kv in zip(blocks, cache): h = qb(h, tok, tm, s._grp, kv)
                        x = x + torch.tanh(s.km_step[min(t, s.max_loops - 1)]) * (h - hin)
                    xq = s.qn(x)
                all_xq.append(xq)
                if collect and (t + 1) < M: zs[t + 1] = xq
            return xq, zs, all_xq
        x = x_init; glue = s.training and s.train_loop_in is not None
        for t in range(M):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t >= M - k):
                ti = min(t, s.max_loops - 1)
                if glue and x is not None: hin, xn = s.train_loop_in(x0, x, ti); hin = hin + sc_delta(xn, desc, poff)
                elif s.loop_norm:
                    if x is None: hin = x0
                    else:
                        gam, bet = s.adaln(s.step_emb[ti]).chunk(2, -1)
                        rec = s.rec_q(x) * (1.0 + torch.tanh(s.rec_q_gate[ti]))
                        hin = (x0 + rec) * (1.0 + gam[None, None]) + bet[None, None]
                else:
                    hin = x0 if x is None else (x0 + x)
                if s.sc_prof and x is not None and not glue:
                    hin = hin + sc_delta(s.qn(x), desc, poff)
                h = hin
                for qb, kv in zip(blocks, cache): h = qb(h, tok, tm, s._grp, kv)
                x = h; xq = s.train_qn(x) if glue else s.qn(x)
            all_xq.append(xq)
            if collect and (t + 1) < M: zs[t + 1] = xq
        return xq, zs, all_xq

    def _pblk(s, i, blk, sg1, z1, m, keep_pair):   # pair_skip_last=1: the last block does not update the pair (its t1/t2/tz never get a gradient, because the pair of the last recycle is unused); the next recycle receives the pair from block N-1
        last = i + 1 == len(s.layers); skip = last and getattr(s, 'pair_skip_last', 0); sg2, z2 = blk(sg1, z1, m, (keep_pair and not skip) or not last)
        return sg2, (z1 if (skip and z2 is None) else z2)

    def trunk_group(s, sg0_g, z0_g, sp_g, zp_g, f2a_g, m_g, keep_pair, sc):   # one atom group of one recycle: recycling norms, AF2 recycling distogram, trunk blocks
        sg1 = sg0_g + s.rs(sp_g) + (f2a_g if f2a_g is not None else 0); z1 = z0_g + s.rz(zp_g) + (s.pair_sc_term(sp_g) if sc else 0)
        for i, blk in enumerate(s.layers): sg1, z1 = s._pblk(i, blk, sg1, z1, m_g, keep_pair)
        return sg1, z1

    def run_trunk_step(s, sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair):
        if atom_groups is None:
            sg1 = sg0 + s.rs(torch.zeros_like(sg0) if sg_prev is None else sg_prev) + (f2a_add if f2a_add is not None else 0)
            z1 = z0 + s.rz(torch.zeros_like(z0) if z_prev is None else z_prev) + (s.pair_sc_term(sg_prev) if (s.sc_pair and sg_prev is not None) else 0)
            for i, blk in enumerate(s.layers): sg1, z1 = s._pblk(i, blk, sg1, z1, m, keep_pair)
            return sg1, z1
        groups, restore = atom_groups; sgs, zs = [], []; trunk = s.train_trunk if s.training and s.train_trunk is not None else s.trunk_group
        for g, (w, idx) in enumerate(groups):
            sg0_g, m_g = sg0[idx, :w], m[idx, :w]
            z0_g = z0[g] if compact_pairs else z0[idx, :w, :w]
            sp_g = torch.zeros_like(sg0_g) if sg_prev is None else sg_prev[idx, :w]
            zp_g = torch.zeros_like(z0_g) if z_prev is None else (z_prev[g] if compact_pairs else z_prev[idx, :w, :w])
            sg1, z1 = trunk(sg0_g, z0_g, sp_g, zp_g, f2a_add[idx, :w] if f2a_add is not None else None, m_g, keep_pair, bool(s.sc_pair and sg_prev is not None))
            sgs.append(F.pad(sg1, (0, 0, 0, m.size(1) - w))); zs.append(z1)
        return torch.cat(sgs)[restore], (zs if compact_pairs else None)

    def forward(s, ids, mask, desc, mor, fm=None, gr=None, T=None, k=2, all_loops=0, atom_groups=None, compact_pairs=False, eval_recycles=0):
        if not (s.loop_norm or s.km_loop or s.sc_prof or s.sc_pair or s.coupled_R > 1 or s.af_recycles > 1 or s.esm_gate):
            return super().forward(ids, mask, desc, mor, fm, gr, T, k, all_loops, atom_groups, compact_pairs)
        heads = s.train_heads if s.training and s.train_heads is not None else s.heads2
        T = T or s.R; sg0, z0, m, gtok, gtm = s.embed(gr, desc, mor, fm, atom_groups[0] if compact_pairs else None)
        poff = gr[-1] if s.prof_off else None
        M_run = all_loops if all_loops else s.M
        k_dec = M_run if s.training else 0
        deep_outs = []; loop_outs = []; rec_outs = []; xq_prev = None; sg_prev = None; z_prev = None
        if eval_recycles > 0: Rc = eval_recycles
        elif s.af_recycles > 1: Rc = int(torch.randint(1, s.af_recycles + 1, (1,)).item()) if s.training else s.af_recycles
        else: Rc = s.coupled_R
        for r in range(Rc):
            is_last = (r == Rc - 1)
            with torch.set_grad_enabled(s.training and is_last):
                f2a_add = None
                if r > 0:
                    ctx = torch.cat([xq_prev[:, :4].mean(1), xq_prev[:, 4:7].mean(1)], -1)
                    f2a_add = s.f2a(ctx)[:, None] * m[..., None]
                if Rc == 1 and (T if s.training else min(T, s.R)) > 1:
                    cycles = T if s.training else min(T, s.R)
                    if atom_groups is None: sg, _ = s.trunk(sg0, z0, m, cycles, k)
                    else:
                        groups, restore = atom_groups
                        singles = [s.trunk(sg0[idx, :w], z0[g] if compact_pairs else z0[idx, :w, :w], m[idx, :w], cycles, k, need_pair=False)[0] for g, (w, idx) in enumerate(groups)]
                        sg = torch.cat([F.pad(h, (0, 0, 0, m.size(1) - h.size(1))) for h in singles])[restore]
                else:
                    sg, z_out = s.run_trunk_step(sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair=not is_last)
                    if not is_last:
                        sg_prev = sg.detach(); z_prev = [zg.detach() for zg in z_out] if compact_pairs else z_out.detach()
                x0, tok, tm = s.decode(sg, m, gtok, gtm)
                x_init = s.q_carry(xq_prev.detach()) if (r > 0 and xq_prev is not None and not s.km_loop) else None
                m_this = M_run if (is_last or s.km_loop) else min(2, M_run)
                xq, zs, all_xq = s.run_looped_dec(x0, tok, tm, m_this, k_dec if is_last else 0, desc, poff, collect=(s.training and is_last), x_init=x_init, xq_prev=(xq_prev.detach() if xq_prev is not None else None))
                xq_prev = xq.detach()
            if not s.training and (s.rec_ens or eval_recycles > 0):
                rec_outs.append(heads(xq, desc, poff=poff))
            if s.training and is_last:
                deep_outs.extend([heads(v, desc, poff=poff) for v in zs.values()])
            if all_loops and is_last:
                loop_outs = [{k_: v for k_, v in heads(vq, desc, poff=poff).items() if k_ in ('direct', 'isd', 'G', 'logD')} for vq in all_xq]
        if not s.training and s.rec_ens and len(rec_outs) > 1:
            o = dict(rec_outs[-1])
            ws = torch.arange(1, len(rec_outs) + 1, dtype=torch.float32, device=xq.device); ws = ws / ws.sum()
            for k_ in ('direct', 'G', 'logD', 'barrier', 'q', 'ret', 'ion'):
                if k_ in o: o[k_] = sum(w_ * ro[k_].float() for w_, ro in zip(ws, rec_outs))
            o['isd'] = s.isd_of(o['G'], o['logD'])
        else:
            o = heads(xq, desc, poff=poff)
        if eval_recycles > 0:
            o['rec_loops'] = [{k_: v for k_, v in ro.items() if k_ in ('direct', 'isd', 'G', 'logD')} for ro in rec_outs]
        if s.training: o['deep'] = deep_outs
        if all_loops: o['loops'] = loop_outs
        return o


# ---------------------------------------------------------------- FoundationLoopedPairformer
FOUNDATION_NEW_PFX = LOOP_NEW_PFX + ('ssl_ah.', 'ssl_msk', 'ssl_lat_h.', 'ssl_pair_h.', 'mdcg_h.', 'untied_qb.')

class HeadRMSNorm(nn.Module):
    def __init__(s, dim): super().__init__(); s.w = nn.Parameter(torch.ones(dim))
    def forward(s, x): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * s.w

def drop_path(x, p: float, training: bool):
    if p <= 0.0 or not training: return x
    keep = 1.0 - p
    mask = (torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device, dtype=x.dtype) < keep).to(x.dtype) / keep
    return x * mask

class FoundationPBlock(nn.Module):
    def __init__(s, d, cz, h, ct, p, qk_norm=0, dp_rate=0.0):
        super().__init__(); hd = d // h; s.h, s.dp_rate = h, dp_rate
        s.n = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.pb = nn.Linear(cz, h); s.o = nn.Linear(d, d); s.dp = nn.Dropout(p)
        s.q_norm = HeadRMSNorm(hd) if qk_norm else None; s.k_norm = HeadRMSNorm(hd) if qk_norm else None
        s.ts = Trans(d, 2, p); s.t1 = Tri(cz, ct, True); s.t2 = Tri(cz, ct, False); s.tz = Trans(cz, 2, p)
    def forward(s, sg, z, m, need_pair=True):
        B, A, d = sg.shape; q, k, v = s.qkv(s.n(sg)).view(B, A, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        if s.q_norm is not None: q, k = s.q_norm(q), s.k_norm(k)
        bias = s.pb(z).permute(0, 3, 1, 2) + (~m.bool())[:, None, None, :].to(z.dtype) * -1e4
        att = s.dp(s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).reshape(B, A, d)))
        sg = sg + drop_path(att, s.dp_rate, s.training)
        sg = sg + drop_path(s.ts(sg), s.dp_rate, s.training)
        if not need_pair: return sg, None
        z = z + drop_path(s.dp(s.t1(z, m)) + s.dp(s.t2(z, m)), s.dp_rate, s.training)
        z = z + drop_path(s.tz(z), s.dp_rate, s.training)
        return sg, z

class FoundationQBlock(nn.Module):
    def __init__(s, d, h, p, qk_norm=0, dp_rate=0.0):
        super().__init__(); hd = d // h; s.h, s.dp_rate = h, dp_rate
        s.n1, s.n2, s.n3, s.nk = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d); s.o1 = nn.Linear(d, d); s.q = nn.Linear(d, d); s.kv = nn.Linear(d, 2 * d); s.o2 = nn.Linear(d, d)
        s.q1_norm = HeadRMSNorm(hd) if qk_norm else None; s.k1_norm = HeadRMSNorm(hd) if qk_norm else None
        s.q2_norm = HeadRMSNorm(hd) if qk_norm else None; s.k2_norm = HeadRMSNorm(hd) if qk_norm else None
        s.ff = Trans(d, 2, p); s.dp = nn.Dropout(p)
    def project_kv(s, tok):
        B, A, d = tok.shape
        kk, vv = s.kv(s.nk(tok)).view(B, A, 2, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        return (s.k2_norm(kk), vv) if s.k2_norm is not None else (kk, vv)
    def forward(s, x, tok, tm, grp=None, kv=None):
        B, Q, d = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, Q, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        if s.q1_norm is not None: q, k = s.q1_norm(q), s.k1_norm(k)
        x = x + drop_path(s.dp(s.o1(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, Q, d))), s.dp_rate, s.training)
        qq = s.q(s.n2(x)).view(B, Q, s.h, d // s.h).transpose(1, 2)
        if s.q2_norm is not None: qq = s.q2_norm(qq)
        kk, vv = s.project_kv(tok) if kv is None else kv
        x = x + drop_path(s.dp(s.o2(F.scaled_dot_product_attention(qq, kk, vv, attn_mask=tm[:, None, None, :]).transpose(1, 2).reshape(B, Q, d))), s.dp_rate, s.training)
        return x + drop_path(s.ff(x), s.dp_rate, s.training)

class FoundationLoopedPairformer(LoopedPairformer):
    def __init__(s, nf=38, d=128, cz=16, heads=8, n_blocks=2, recycles=1, mloops=3, mblocks=2, p=0.1, stats=None, ct=None, fnd_opts=None, **kwargs):
        fo = dict(fnd_opts or {}); ct_eff = int(ct if ct is not None else max(32, cz))
        super().__init__(nf, d, cz, heads, n_blocks, recycles, mloops, mblocks, p, stats, ct=ct_eff, **kwargs)
        s.qk_norm = int(fo.get('qk_norm', 0))
        s.dp_rate = float(fo.get('drop_path', 0.0))
        s.untie_dec = int(fo.get('untie_dec', 0))
        s.ssl_atom = int(fo.get('ssl_atom', 0))
        s.ssl_lat = int(fo.get('ssl_lat', 0))
        s.ssl_pair = int(fo.get('ssl_pair', 0))
        s.ssl_mid = int(fo.get('ssl_mid', 0))
        s.readout_btl = int(fo.get('readout_btl', 0)); s.s3_v2 = int(fo.get('s3_v2', 0)); s.s3_detach = int(fo.get('s3_detach', 0)); assert not (s.s3_v2 or s.s3_detach) or s.readout_btl > 0
        s.mdcg_head = int(fo.get('mdcg_head', 0))
        s.rec_ens_min = int(fo.get('rec_ens_min', 1))
        s.slot_btl = None
        if s.readout_btl > 0 and s.readout_btl != d:
            btl = s.readout_btl; s.slot_btl = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, btl))
            if s.s3_v2: s.qh_all = nn.Linear(s.K * btl, 1); s.rh_all = nn.Linear(s.K * btl, 2); s.qh_wide = nn.Linear(206, 1); s.rh_wide = nn.Linear(206, 2); [nn.init.zeros_(p_) for l_ in (s.qh_all, s.rh_all, s.qh_wide, s.rh_wide) for p_ in l_.parameters()]
            s.cond = nn.ModuleList([nn.Linear(btl, 2 + 2 * NG) for _ in range(4)]); s.qh = nn.Linear(btl, 1); s.rh = nn.Linear(btl, 2); s.ih = nn.Linear(btl, 5)
            s.ch = nn.ModuleList([nn.Linear(btl, 5) for _ in range(2)]); s.cin = nn.ModuleList([nn.Linear(5, btl, bias=False) for _ in range(2)]); s.dh = nn.Linear(btl, 206)
            if s.aux and s.aux_slots is None: s.auxh = nn.Sequential(nn.LayerNorm(btl), nn.Linear(btl, s.aux))
            if s.aux and s.aux_slots is not None: s.auxn = nn.LayerNorm(btl); s.auxw = nn.Parameter(torch.randn(s.aux, btl) * 0.02)
            if s.unc: s.uh = nn.ModuleList([nn.Linear(btl, 1) for _ in range(4)])
        hd_z = s.readout_btl if s.slot_btl is not None else d
        if s.qk_norm or s.dp_rate > 0:
            s.layers = nn.ModuleList([FoundationPBlock(d, cz, heads, ct_eff, p, s.qk_norm, s.dp_rate * (i + 1) / max(n_blocks, 1)) for i in range(n_blocks)])
            s.qb = nn.ModuleList([FoundationQBlock(d, heads, p, s.qk_norm, s.dp_rate * (i + 1) / max(mblocks, 1)) for i in range(mblocks)])
        if s.untie_dec:
            s.untied_qb = nn.ModuleList([nn.ModuleList([FoundationQBlock(d, heads, p, s.qk_norm, s.dp_rate) for _ in range(mblocks)]) for _ in range(max(mloops - 1, 1))])
        if s.ssl_atom:
            s.ssl_msk = nn.Parameter(torch.zeros(d))
            s.ssl_ah = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, nf))
        if s.ssl_lat:
            s.ssl_lat_h = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3584))
        if s.ssl_pair:
            s.ssl_pair_h = nn.Sequential(nn.LayerNorm(cz), nn.Linear(cz, cz), nn.GELU(), nn.Linear(cz, 17))
        if s.mdcg_head:
            s.mdcg_h = nn.Sequential(nn.LayerNorm(2 * hd_z), nn.Linear(2 * hd_z, hd_z), nn.GELU(), nn.Linear(hd_z, 1))

    def heads2(s, xq, desc, add=None, acc=None, poff=None):
        if s.slot_btl is None:
            o = super().heads2(xq, desc, add=add, acc=acc, poff=poff)
        else:
            z = s.slot_btl(xq[:, :s.K]); con = torch.stack([s.ch[0](z[:, 7]), s.ch[1](z[:, 8])], 1).float()
            z2 = torch.cat([(z[:, 0] + s.cin[0](con[:, 0].to(z.dtype)))[:, None], (z[:, 1] + s.cin[1](con[:, 1].to(z.dtype)))[:, None], z[:, 2:]], 1)
            cc = [s.cond[i](z2[:, i]).float() for i in range(4)]; gl = s.gp(s.depth_full(xq)).float(); Gp, Dp = s.prof_from_acc(gl)
            o = dict(G=Gp if poff is None else Gp + poff[0], logD=Dp if poff is None else Dp + poff[1], concept=con, desc=s.dh(z2[:, 11]).float(), z=z2)
            o['barrier'] = torch.stack([cc[i][:, 1] * 10 + 12 for i in range(4)], 1); o['isd'] = s.isd_of(o['G'], o['logD'])
            o['direct'] = torch.stack([s.mu[i] + s.sd[i] * cc[i][:, 0] for i in range(4)], 1)
            zs = z2.detach() if s.s3_detach else z2; o['q'] = s.qh(zs[:, 4]).float()[:, 0]; o['ret'] = s.rh(zs[:, 5]).float(); o['ion'] = s.ih(zs[:, 6]).float()
            if s.s3_v2: zf = zs.flatten(1); df = desc.float(); o['q'] = o['q'] + s.qh_all(zf).float()[:, 0] + s.qh_wide(df).float()[:, 0]; o['ret'] = o['ret'] + s.rh_all(zf).float() + s.rh_wide(df).float()
            if s.aux and s.aux_slots is None: o['aux'] = s.auxh(z2[:, 12]).float()
            if s.aux and s.aux_slots is not None: o['aux'] = ((s.auxn(z2[:, s.aux_slot_ids])[:, s.aux_ix] * s.auxw[None]).sum(-1) + s.auxb).float()
            if s.unc: o['logsig'] = torch.stack([s.uh[i](z2[:, i]).float()[:, 0] for i in range(4)], 1)
            if s.use_wide: o['direct'] = o['direct'] + s.wide(desc.float())
        if s.mdcg_head:
            z2 = o['z']
            o['mdcg'] = s.mdcg_h(torch.cat([z2[:, 0], z2[:, 12]], -1)).float()[:, 0]
        return o

    def trunk_group(s, sg0_g, z0_g, sp_g, zp_g, f2a_g, m_g, keep_pair, sc):
        if not (s.ssl_mid and (s.ssl_atom or s.ssl_lat or s.ssl_pair)): return super().trunk_group(sg0_g, z0_g, sp_g, zp_g, f2a_g, m_g, keep_pair, sc)
        sg1 = sg0_g + s.rs(sp_g) + (f2a_g if f2a_g is not None else 0); z1 = z0_g + s.rz(zp_g) + (s.pair_sc_term(sp_g) if sc else 0)
        bm = max(0, len(s.layers) // 2 - 1); sg_m = z_m = None
        for i, blk in enumerate(s.layers):
            last = i + 1 == len(s.layers); skip = last and getattr(s, 'pair_skip_last', 0); sg1, z2 = blk(sg1, z1, m_g, (keep_pair and not skip) or not last or i == bm); z1 = z1 if (skip and z2 is None) else z2
            if i == bm: sg_m, z_m = sg1, z1
        return sg1, z1, sg_m, z_m

    def run_trunk_mid(s, sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair):
        if atom_groups is None:
            sp = torch.zeros_like(sg0) if sg_prev is None else sg_prev; zp = torch.zeros_like(z0) if z_prev is None else z_prev
            return s.trunk_group(sg0, z0, sp, zp, f2a_add, m, keep_pair, bool(s.sc_pair and sg_prev is not None))
        groups, restore = atom_groups; sgs, zs, sgms, zms = [], [], [], []; trunk = s.train_trunk if s.training and s.train_trunk is not None else s.trunk_group
        for g, (w, idx) in enumerate(groups):
            sg0_g, m_g = sg0[idx, :w], m[idx, :w]; z0_g = z0[g] if compact_pairs else z0[idx, :w, :w]
            sp_g = torch.zeros_like(sg0_g) if sg_prev is None else sg_prev[idx, :w]
            zp_g = torch.zeros_like(z0_g) if z_prev is None else (z_prev[g] if compact_pairs else z_prev[idx, :w, :w])
            sg1, z1, sgm, zm = trunk(sg0_g, z0_g, sp_g, zp_g, f2a_add[idx, :w] if f2a_add is not None else None, m_g, keep_pair, bool(s.sc_pair and sg_prev is not None))
            sgs.append(F.pad(sg1, (0, 0, 0, m.size(1) - w))); zs.append(z1)
            sgms.append(F.pad(sgm, (0, 0, 0, m.size(1) - w))); zms.append(zm)
        return torch.cat(sgs)[restore], (zs if compact_pairs else None), torch.cat(sgms)[restore], (zms if compact_pairs else None)

    def run_untied_dec(s, x0, tok, tm, M, k, desc, poff, collect=False, x_init=None):
        zs = {}; all_xq = []; x = x_init
        sc_delta = s.train_sc if s.training and s.train_sc is not None else s.sc_delta
        for t in range(M):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t >= M - k):
                ti = min(t, s.max_loops - 1)
                if s.loop_norm and x is not None:
                    gam, bet = s.adaln(s.step_emb[ti]).chunk(2, -1)
                    hin = (x0 + s.rec_q(x) * (1.0 + torch.tanh(s.rec_q_gate[ti]))) * (1.0 + gam[None, None]) + bet[None, None]
                else:
                    hin = x0 if x is None else (x0 + x)
                if s.sc_prof and x is not None:
                    hin = hin + sc_delta(s.qn(x), desc, poff)
                bset = s.qb if t == 0 else s.untied_qb[min(t - 1, len(s.untied_qb) - 1)]
                h = hin
                for qb in bset: h = qb(h, tok, tm, s._grp, None)
                x = h; xq = s.qn(x)
            all_xq.append(xq)
            if collect and (t + 1) < M: zs[t + 1] = xq
        return xq, zs, all_xq

    def forward(s, ids, mask, desc, mor, fm=None, gr=None, T=None, k=2, all_loops=0, atom_groups=None, compact_pairs=False, eval_recycles=0, max_rec_override=0, ssl_mask=None, need_pair_out=False):
        heads = s.train_heads if s.training and s.train_heads is not None else s.heads2
        T = T or s.R; sg0, z0, m, gtok, gtm = s.embed(gr, desc, mor, fm, atom_groups[0] if compact_pairs else None)
        if ssl_mask is not None and s.ssl_atom:
            m = torch.maximum(m, ssl_mask.to(m.dtype)); sg0 = torch.where(ssl_mask[..., None], s.ssl_msk[None, None].to(sg0.dtype), sg0) * m[..., None]
        poff = gr[-1] if s.prof_off else None
        M_run = all_loops if all_loops else s.M
        k_dec = M_run if s.training else 0
        deep_outs = []; loop_outs = []; rec_outs = []; xq_prev = None; sg_prev = None; z_prev = None
        rmax_cfg = max_rec_override if max_rec_override > 0 else s.af_recycles
        if eval_recycles > 0: Rc = eval_recycles
        elif rmax_cfg > 1: Rc = int(torch.randint(1, rmax_cfg + 1, (1,)).item()) if s.training else rmax_cfg
        else: Rc = s.coupled_R
        dec_fn = s.run_untied_dec if s.untie_dec else s.run_looped_dec
        use_mid = bool(s.ssl_mid and (s.ssl_atom or s.ssl_lat or s.ssl_pair))
        want_pair_ssl = bool(s.ssl_pair and (ssl_mask is not None or need_pair_out))
        keep_pair_last = want_pair_ssl and not use_mid
        sg_ssl = z_ssl = None
        for r in range(Rc):
            is_last = (r == Rc - 1)
            with torch.set_grad_enabled(s.training and is_last):
                f2a_add = None
                if r > 0:
                    ctx = torch.cat([xq_prev[:, :4].mean(1), xq_prev[:, 4:7].mean(1)], -1)
                    f2a_add = s.f2a(ctx)[:, None] * m[..., None]
                if use_mid:
                    sg, z_out, sg_m, z_m = s.run_trunk_mid(sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair=(not is_last) or keep_pair_last)
                else:
                    sg, z_out = s.run_trunk_step(sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair=(not is_last) or keep_pair_last)
                if is_last:
                    sg_ssl, z_ssl = (sg_m, z_m) if use_mid else (sg, z_out)
                    sg_prev = z_prev = sg_m = z_m = None
                else:
                    sg_prev = sg.detach(); z_prev = [zg.detach() for zg in z_out] if compact_pairs else z_out.detach()
                    sg_m = z_m = z_out = None
                x0, tok, tm = s.decode(sg, m, gtok, gtm)
                x_init = s.q_carry(xq_prev.detach()) if (r > 0 and xq_prev is not None and not s.km_loop) else None
                m_this = M_run if (is_last or not s.training or s.km_loop) else min(2, M_run)
                if s.untie_dec:
                    xq, zs, all_xq = dec_fn(x0, tok, tm, m_this, k_dec if is_last else 0, desc, poff, collect=(s.training and is_last), x_init=x_init)
                else:
                    xq, zs, all_xq = dec_fn(x0, tok, tm, m_this, k_dec if is_last else 0, desc, poff, collect=(s.training and is_last), x_init=x_init, xq_prev=(xq_prev.detach() if xq_prev is not None else None))
                xq_prev = xq.detach()
            if not s.training and (s.rec_ens or eval_recycles > 0):
                rec_outs.append(heads(xq, desc, poff=poff))
            if s.training and is_last:
                deep_outs.extend([heads(v, desc, poff=poff) for v in zs.values()])
            if all_loops and is_last:
                loop_outs = [{k_: v for k_, v in heads(vq, desc, poff=poff).items() if k_ in ('direct', 'isd', 'G', 'logD')} for vq in all_xq]
        if not s.training and s.rec_ens and len(rec_outs) > 1:
            r_sub = rec_outs[min(s.rec_ens_min - 1, len(rec_outs) - 1):] if s.rec_ens_min > 1 else rec_outs
            o = dict(r_sub[-1])
            ws = torch.arange(1, len(r_sub) + 1, dtype=torch.float32, device=xq.device); ws = ws / ws.sum()
            for k_ in ('direct', 'G', 'logD', 'barrier', 'q', 'ret', 'ion'):
                if k_ in o: o[k_] = sum(w_ * ro[k_].float() for w_, ro in zip(ws, r_sub))
            o['isd'] = s.isd_of(o['G'], o['logD'])
        else:
            o = heads(xq, desc, poff=poff)
        if s.ssl_atom and ssl_mask is not None:
            o['atom_pred'] = s.ssl_ah(sg_ssl).float()
        if s.ssl_lat and ssl_mask is not None:
            o['lat_pred'] = s.ssl_lat_h(sg_ssl).float()
        if want_pair_ssl:
            o['pair_pred'] = [s.ssl_pair_h(0.5 * (zg + zg.transpose(1, 2))).float() for zg in z_ssl] if compact_pairs else s.ssl_pair_h(0.5 * (z_ssl + z_ssl.transpose(1, 2))).float()
        if eval_recycles > 0:
            o['rec_loops'] = [{k_: v for k_, v in ro.items() if k_ in ('direct', 'isd', 'G', 'logD')} for ro in rec_outs]
        if s.training: o['deep'] = deep_outs
        if all_loops: o['loops'] = loop_outs
        return o


# ---------------------------------------------------------------- FlagshipReasoningPairformer
REASONING_EFFORT_MAP = {
    'low':    (1, 3),   'l':  (1, 3),
    'medium': (2, 6),   'm':  (2, 6),
    'high':   (4, 8),   'h':  (4, 8),
    'xhigh':  (8, 12),  'xh': (8, 12),
    'ultra':  (16, 24), 'u':  (16, 24),
}
REASONING_TIERS = ((1, 3), (2, 6), (4, 8), (8, 12), (16, 24))
FLAGSHIP_NEW_PFX = FOUNDATION_NEW_PFX + ('loop_t_mlp.', 'dec_damp_b', 'dec_damp_w.', 'rec_damp_b', 'rec_damp_w.')

def resolve_reasoning_effort(effort):
    key = str(effort).strip().lower()
    if not key or key in ('none', 'default', 'auto'): return None
    if '/' in key:
        r_s, m_s = key.split('/', 1)
        return int(r_s), int(m_s)
    if key not in REASONING_EFFORT_MAP:
        raise ValueError(f"Unknown reasoning_effort '{effort}'; valid: {list(REASONING_EFFORT_MAP.keys())} or 'R/M'")
    return REASONING_EFFORT_MAP[key]

def _make_loop_feat_buf(max_steps=32):
    ts = torch.arange(max_steps, dtype=torch.float32)
    return torch.stack([
        ts / 24.0,
        torch.log1p(ts) / math.log1p(24.0),
        1.0 / (ts + 1.0),
        torch.sin(math.pi * ts / 6.0),
        torch.cos(math.pi * ts / 6.0),
        torch.sin(math.pi * ts / 24.0),
        torch.cos(math.pi * ts / 24.0),
        torch.tanh(ts / 8.0),
    ], dim=-1)

class FlagshipReasoningPairformer(FoundationLoopedPairformer):
    def __init__(s, nf=38, d=128, cz=16, heads=8, n_blocks=2, recycles=1, mloops=8, mblocks=2, p=0.1, stats=None, ct=None, fnd_opts=None, **kwargs):
        super().__init__(nf, d, cz, heads, n_blocks, recycles, mloops, mblocks, p, stats, ct=ct, fnd_opts=fnd_opts, **kwargs)
        s.injection_mode = (fnd_opts or {}).get('injection_mode', 'base')
        s.max_loops = 32
        s.max_recycles = 32
        s.register_buffer('loop_feat_buf', _make_loop_feat_buf(s.max_loops), persistent=False)
        s.register_buffer('rec_feat_buf', _make_loop_feat_buf(s.max_recycles), persistent=False)
        # Replace fixed 16-slot discrete step table with smooth 32-step Fourier-log conditioning + contractive KM damping
        if s.loop_norm:
            # Remove legacy unused discrete tables so DDP has zero unused parameters
            if hasattr(s, 'step_emb'): delattr(s, 'step_emb')
            if hasattr(s, 'rec_q_gate'): delattr(s, 'rec_q_gate')
            if hasattr(s, 'adaln'): delattr(s, 'adaln')
            s.loop_t_mlp = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, 3 * d))
            nn.init.zeros_(s.loop_t_mlp[2].weight); nn.init.zeros_(s.loop_t_mlp[2].bias)
            s.dec_damp_b = nn.Parameter(torch.tensor(1.5))
            s.dec_damp_w = nn.Linear(8, d)
            nn.init.zeros_(s.dec_damp_w.weight); nn.init.zeros_(s.dec_damp_w.bias)
        s.rec_damp_b = nn.Parameter(torch.tensor(1.5))
        s.rec_damp_w = nn.Linear(8, 1)
        nn.init.zeros_(s.rec_damp_w.weight); nn.init.zeros_(s.rec_damp_w.bias)
        s.aen_noise = float((fnd_opts or {}).get('aen_noise', 0.0)); s.aen_fdrop = float((fnd_opts or {}).get('aen_fdrop', 0.0)); s.eval_match = int((fnd_opts or {}).get('eval_match', 0)); s.pair_skip_last = int((fnd_opts or {}).get('pair_skip_last', 0))

    def atom_enc_gated(s, X, aen, m):
        if not s.esm_gate or s.aenc is None: return super().atom_enc(aen, m)
        af = aen.float()
        if s.training and s.aen_noise > 0:
            af = af + s.aen_noise * torch.randn_like(af)
        if s.training and s.aen_fdrop > 0: af = F.dropout(af, s.aen_fdrop, True)
        g = 1.0 + 0.5 * torch.tanh(s.agate(X.float()))
        splits = torch.split(af, list(s.encs), -1)
        parts = [f(p) * g[:, :, i:i + 1] for i, (f, p) in enumerate(zip(s.aenc, splits))]
        l8_diff = s.l8_proj(af[..., :768] - af[..., 768:1536])
        if s.training and s.src_drop > 0 and len(parts) == 2:
            r_ = torch.rand(af.shape[0], 1, 1, device=af.device)
            k0 = (r_ >= s.src_drop).float(); k1 = ((r_ < s.src_drop) | (r_ >= 2.0 * s.src_drop)).float()
            scale = 1.0 / max(1.0 - s.src_drop, 0.5)
            return ((parts[0] + l8_diff) * k0 + parts[1] * k1) * scale * m[..., None]
        return (sum(parts) + l8_diff) * m[..., None]

    def loop_in_continuous(s, x0, x, t_feat):
        """Static-shape inner loop conditioning (t_feat: [8]) -> zero Inductor recompiles across all M in 1..32."""
        dt = x0.dtype; tf = t_feat.to(dt)
        gam, bet, gate = s.loop_t_mlp(tf).chunk(3, dim=-1)
        rec = s.rec_q(x).to(dt) * (1.0 + torch.tanh(gate)[None, None])
        if s.injection_mode == 'ortho':
            q = x0.float()
            rec = (rec.float() - q * ((q * rec.float()).sum(-1, keepdim=True) / (q.square().sum(-1, keepdim=True) + 1e-8))).to(dt)
        gain = 1.0 + gam[None, None]
        if s.injection_mode == 'bounded':
            injected_gain = gain / gain.abs().amax().clamp_min(1.)
            hin = (x0 * injected_gain + rec * gain + bet[None, None]).to(dt)
        else:
            hin = ((x0 + rec) * gain + bet[None, None]).to(dt)
        alp = torch.sigmoid(s.dec_damp_b.to(dt) + s.dec_damp_w(tf))[None, None].to(dt)
        return hin, s.qn(x), alp

    def run_looped_dec(s, x0, tok, tm, M, k, desc, poff, collect=False, x_init=None, xq_prev=None):
        zs = {}; cache = s.decoder_kv(tok); all_xq = []
        need_ng = (not torch.is_grad_enabled()) or (k < M)
        cache_ng = [(kk.detach(), vv.detach()) for kk, vv in cache] if (s.cache_kv and need_ng) else cache
        tok_ng = tok.detach() if need_ng else tok
        x0_ng = x0.detach() if need_ng else x0
        sc_delta = s.train_sc if s.training and s.train_sc is not None else s.sc_delta
        blocks = s.train_qblocks if s.training and s.train_qblocks is not None else s.qb
        glue_fn = s.train_loop_in if (s.training and s.train_loop_in is not None) else s.loop_in_continuous
        x = x_init
        for t in range(M):
            grad_on = torch.is_grad_enabled() and (t >= M - k)
            with torch.set_grad_enabled(grad_on):
                ti = min(t, s.max_loops - 1)
                x0_t = x0 if grad_on else x0_ng
                tok_t = tok if grad_on else tok_ng
                kv_t = cache if grad_on else cache_ng
                x_t = (x if grad_on else x.detach()) if x is not None else None
                alp = None
                if s.loop_norm and x_t is not None:
                    hin, xn, alp = glue_fn(x0_t, x_t, s.loop_feat_buf[ti])
                    if s.sc_prof: hin = hin + sc_delta(xn, desc, poff)
                else:
                    hin = x0_t if x_t is None else (x0_t + x_t)
                    if s.sc_prof and x_t is not None: hin = hin + sc_delta(s.qn(x_t), desc, poff)
                h = hin
                for qb, kv in zip(blocks, kv_t): h = qb(h, tok_t, tm, s._grp, kv)
                h = h.to(x0.dtype)
                x = h if alp is None else (x_t + alp * (h - x_t)).to(x0.dtype)
                if s.injection_mode == 'halpern':
                    x = torch.lerp(x, x0.to(x.dtype), 1 / (t + 2))
                xq = s.train_qn(x) if (s.training and s.train_qn is not None) else s.qn(x)
            all_xq.append(xq)
            if collect and (t + 1) < M and t >= M - k:
                zs[t + 1] = xq
        return xq, zs, all_xq

    def forward(s, ids, mask, desc, mor, fm=None, gr=None, T=None, k=8, all_loops=0, atom_groups=None, compact_pairs=False, eval_recycles=0, max_rec_override=0, ssl_mask=None, need_pair_out=False, reasoning_effort=''):
        eff = resolve_reasoning_effort(reasoning_effort) if reasoning_effort else None
        if eff is not None:
            eval_recycles, all_loops = eff
        heads = s.train_heads if s.training and s.train_heads is not None else s.heads2
        T = T or s.R; sg0, z0, m, gtok, gtm = s.embed(gr, desc, mor, fm, atom_groups[0] if compact_pairs else None)
        if ssl_mask is not None and s.ssl_atom:
            m = torch.maximum(m, ssl_mask.to(m.dtype)); sg0 = torch.where(ssl_mask[..., None], s.ssl_msk[None, None].to(sg0.dtype), sg0) * m[..., None]
        poff = gr[-1] if s.prof_off else None
        M_run = all_loops if all_loops else s.M
        k_dec = min(M_run, max(int(k), 1)) if s.training else 0
        deep_outs = []; loop_outs = []; rec_outs = []; xq_prev = None; sg_prev = None; z_prev = None
        rmax_cfg = max_rec_override if max_rec_override > 0 else s.af_recycles
        if eval_recycles > 0: Rc = eval_recycles
        elif rmax_cfg > 1: Rc = int(torch.randint(1, rmax_cfg + 1, (1,)).item()) if s.training else rmax_cfg
        else: Rc = s.coupled_R

        use_mid = bool(s.ssl_mid and (s.ssl_atom or s.ssl_lat or s.ssl_pair))
        want_pair_ssl = bool(s.ssl_pair and (ssl_mask is not None or need_pair_out))
        keep_pair_last = want_pair_ssl and not use_mid
        sg_ssl = z_ssl = None

        for r in range(Rc):
            is_last = (r == Rc - 1); ri = min(r, s.max_recycles - 1)
            with torch.set_grad_enabled(s.training and is_last):
                gate_r = torch.sigmoid(s.rec_damp_b + s.rec_damp_w(s.rec_feat_buf[ri]))[0]
                f2a_add = None
                if r > 0:
                    ctx = torch.cat([xq_prev[:, :4].mean(1), xq_prev[:, 4:7].mean(1)], -1)
                    f2a_add = (s.f2a(ctx) * gate_r.to(xq_prev.dtype))[:, None] * m[..., None]
                if use_mid:
                    sg, z_out, sg_m, z_m = s.run_trunk_mid(sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair=(not is_last) or keep_pair_last)
                else:
                    sg, z_out = s.run_trunk_step(sg0, z0, sg_prev, z_prev, f2a_add, m, atom_groups, compact_pairs, keep_pair=(not is_last) or keep_pair_last)
                if is_last:
                    sg_ssl, z_ssl = (sg_m, z_m) if use_mid else (sg, z_out)
                    sg_prev = z_prev = sg_m = z_m = None
                    if r == 0: sg = sg + (0.0 * gate_r).to(sg.dtype)
                else:
                    beta_r = float(gate_r.detach().item())
                    sg_d = sg.detach()
                    sg_prev = sg_d if sg_prev is None else (sg_prev + beta_r * (sg_d - sg_prev))
                    if compact_pairs:
                        z_prev = [zg.detach() for zg in z_out] if z_prev is None else [zp + beta_r * (zg.detach() - zp) for zp, zg in zip(z_prev, z_out)]
                    else:
                        z_d = z_out.detach()
                        z_prev = z_d if z_prev is None else (z_prev + beta_r * (z_d - z_prev))
                    sg_m = z_m = z_out = None
                x0, tok, tm = s.decode(sg, m, gtok, gtm)
                x_init = (s.q_carry(xq_prev.detach()) * gate_r.to(x0.dtype)).to(x0.dtype) if (r > 0 and xq_prev is not None and not s.km_loop) else None
                m_this = M_run if (is_last or s.km_loop or (not s.training and not s.eval_match)) else min(3, M_run)
                xq, zs, all_xq = s.run_looped_dec(x0, tok, tm, m_this, k_dec if is_last else 0, desc, poff, collect=(s.training and is_last), x_init=x_init, xq_prev=(xq_prev.detach() if xq_prev is not None else None))
                xq_prev = xq.detach()
            if not s.training and (s.rec_ens or eval_recycles > 0):
                rec_outs.append(heads(xq, desc, poff=poff))
            if s.training and is_last:
                deep_outs.extend([heads(v, desc, poff=poff) for v in zs.values()])
            if all_loops and is_last and not s.training:
                loop_outs = [{k_: v for k_, v in heads(vq, desc, poff=poff).items() if k_ in ('direct', 'isd', 'G', 'logD')} for vq in all_xq]

        if not s.training and s.rec_ens and len(rec_outs) > 1:
            start_ix = len(rec_outs) // 2
            r_sub = rec_outs[start_ix:]
            o = dict(r_sub[-1])
            ws = torch.arange(1, len(r_sub) + 1, dtype=torch.float32, device=xq.device); ws = ws / ws.sum()
            for k_ in ('direct', 'G', 'logD', 'barrier', 'q', 'ret', 'ion'):
                if k_ in o: o[k_] = sum(w_ * ro[k_].float() for w_, ro in zip(ws, r_sub))
            o['isd'] = s.isd_of(o['G'], o['logD'])
        else:
            o = heads(xq, desc, poff=poff)

        if s.training and len(all_xq) >= 2:
            o['fp_diff'] = (all_xq[-1].float() - all_xq[-2].detach().float()).pow(2).mean()
        if s.ssl_atom and ssl_mask is not None:
            o['atom_pred'] = s.ssl_ah(sg_ssl).float()
        if s.ssl_lat and ssl_mask is not None:
            o['lat_pred'] = s.ssl_lat_h(sg_ssl).float()
        if want_pair_ssl:
            o['pair_pred'] = [s.ssl_pair_h(0.5 * (zg + zg.transpose(1, 2))).float() for zg in z_ssl] if compact_pairs else s.ssl_pair_h(0.5 * (z_ssl + z_ssl.transpose(1, 2))).float()
        if eval_recycles > 0 and not s.training:
            o['rec_loops'] = [{k_: v for k_, v in ro.items() if k_ in ('direct', 'isd', 'G', 'logD')} for ro in rec_outs]
        if s.training: o['deep'] = deep_outs
        if all_loops and not s.training: o['loops'] = loop_outs
        return o
