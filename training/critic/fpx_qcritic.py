"""FailPoint-X one-step Q critics on the action-sample cache.
CQL-R2 uses a SARSA critic of the behaviour (data) policy with a CQL-style mixed-candidate
regulariser (data chunk + K cached BC chunks + uniform chunks in the logsumexp), bootstrapping from the BC cache only at
stored final observations, then used to rerank fixed Takeover-BC candidates. It is not the original CQL(H) (finite,
uncorrected candidate set; no SAC actor) and does not inherit its guarantees. Mini-data smoke test (3k updates): data Q
takeover 1.57 / prefix 0.54, cached BC chunks ~ -43 (the regulariser saturates); unsuccessful attempts are valued
pessimistically (-8.8) because their truncation points bootstrap from BC chunks that the regulariser pushes down -- the
usual CQL pessimism toward policy actions, here only at stored final observations. AWAC-R2 is unchanged.

Both critics evaluate the FIXED Takeover-BC policy pi_BC with SARSA-style TD over the same transitions, features,
normalisation and end-of-episode semantics as fpx_critic.py (IQL, variant r2: takeover +1 / d=1, failure prefix -1 / d=1,
unsuccessful 0 / bootstrap from the final observation); twin Q MLPs, gamma = 0.99 per chunk, Polyak 0.005, Adam 3e-4,
batch 512, 50k updates, seed 42. The policy's next action is the cache (fpx_action_cache.py, K = 8 chunks of pi_BC per
state):   y = r + gamma (1 - d) * mean_k min(Q1', Q2')(s', a'_k).
This is the "one-step" version of the original algorithms (no alternating actor/critic updates), as stated in doc 5.
  awac  critic as above; A(s, a) = min Q(s, a) - mean_k min Q(s, a_k) (baseline = Q averaged over pi_BC's cached
        chunks at s); weights w = min(exp(BETA * A / std_eligible(A)), 100) with the SAME eligibility, standardisation,
        beta and clip as IQL -> awac_takeover.npy / awac_prefix.npy for openpi config pi05_fpx_awac.
  cql   (rev 3) TD bootstraps from the DATA next chunk, y = r + gamma (1 - d) min Q'(s', a_data(s')) (cache mean only
        where s' is a stored final observation): with a cache bootstrap the penalised values fed back into the target and
        Q diverged on the mini-data smoke test (data Q 0.23 -> -794 in 3k updates, still falling);
        + ALPHA * [logsumexp_j Q(s, c_j) - Q(s, a_data)] for each twin, candidates c_j = the data chunk itself (rev 3:
        without it the -Q(data) term pushed data Q up without bound, +26 after 3k updates), the K cached
        pi_BC chunks at s and N_UNIF chunks drawn uniformly in the per-dimension range of the normalised data actions
        (CQL(H) without importance weights, since pi_BC has no tractable density). Used only for reranking:
        critic_cql_r2.pt is loaded by fpx_policy_server.py --mode rerank (same Critic class / stats format as IQL).
Cached and uniform candidate chunks are truncated with the row's validity mask
exactly like the data chunk; the cache must come from the formal actor (--actor-digest); products are written to temp
names, published together, then <tag>.manifest.json (sha256 of every product) is written last -- launchers verify it.
Usage:
  python fpx_qcritic.py --selftest
  python fpx_qcritic.py --algo awac --features F --cache C --out W --actor-digest <takeover_bc ckpt digest>   (cql likewise)
"""
import argparse, json, math, pathlib, sys, time
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fpx_critic import (TAKEOVER_SHARDS, H, GAMMA, BETA, WMAX, Critic, build_episodes, chunk_transitions,  # noqa: E402
                        load_lerobot_columns)

K = 8
ALPHA, N_UNIF = 5.0, 10          # CQL: conservative weight (CQL paper's offline default) and uniform samples per state
POLYAK, LR, BATCH = 0.005, 3e-4, 512
ACTOR_CONFIG = "pi05_fpx_takeover_bc"   # the cache must be sampled with the formal actor's own (LoRA) config


# ----------------------------------------------------------------------------------------------- pure pieces (unit-tested)
def qmin(net, s, a):
    return torch.min(*net.q(s, a))


def cache_value(net, s, c):
    """mean_k min(Q1, Q2)(s, c_k); s [b, ds], c [b, K, da] -> [b]."""
    b, k, da = c.shape
    return qmin(net, s[:, None, :].expand(b, k, s.shape[1]).reshape(b * k, -1), c.reshape(b * k, da)).view(b, k).mean(1)


def td_target(tgt, r, d, s2, c2):
    return r + GAMMA * (1 - d) * cache_value(tgt, s2, c2)


def cql_target(tgt, r, d, s2, a2, c2, fin):
    """CQL bootstrap (rev 3): the DATA next chunk a2 at s' (conservative evaluation of the behaviour policy), so the
    penalised candidate values never feed back into the target; rows whose s' is a stored final observation (no data
    action exists) use the cache mean."""
    return r + GAMMA * (1 - d) * torch.where(fin, cache_value(tgt, s2, c2), qmin(tgt, s2, a2))


def cql_penalty(net, s, a, cand):
    """sum over twins of mean_b [logsumexp_j Q_i(s, cand_j) - Q_i(s, a)]; cand [b, J, da]."""
    b, j, da = cand.shape
    sr = s[:, None, :].expand(b, j, s.shape[1]).reshape(b * j, -1)
    qc1, qc2 = net.q(sr, cand.reshape(b * j, da))
    q1, q2 = net.q(s, a)
    return (torch.logsumexp(qc1.view(b, j), 1) - q1).mean() + (torch.logsumexp(qc2.view(b, j), 1) - q2).mean()


def uniform_chunks(b, n, lo, hi, gen, mask=None):
    """n uniform chunks per state in the box [lo, hi] (normalised action space, H*7-d). With mask [b, H] the chunk is
    truncated like the state's data chunk (positions past the episode end zeroed, mask appended); default all ones."""
    u = torch.rand((b, n, lo.shape[0]), device=lo.device, generator=gen) * (hi - lo) + lo
    m = torch.ones((b, H), device=lo.device) if mask is None else mask
    u = (u.view(b, n, H, -1) * m[:, None, :, None]).reshape(b, n, -1)
    return torch.cat([u, m[:, None, :].expand(b, n, H)], -1)


def train_q(S, A, R, D, NXT, C, algo, steps, lo=None, hi=None, alpha=ALPHA, seed=42, batch=BATCH, device="cuda", log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    S = torch.as_tensor(S, device=device); A = torch.as_tensor(A, device=device); C = torch.as_tensor(C, device=device)
    R = torch.as_tensor(R, device=device); D = torch.as_tensor(D, device=device)
    NXT = torch.as_tensor(np.where(NXT < 0, 0, NXT), device=device)
    if algo == "cql":
        lo = torch.as_tensor(lo, device=device); hi = torch.as_tensor(hi, device=device)
    net = Critic(S.shape[1], A.shape[1]).to(device); tgt = Critic(S.shape[1], A.shape[1]).to(device)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(list(net.q1.parameters()) + list(net.q2.parameters()), LR)
    n = len(R); g = torch.Generator(device=device).manual_seed(seed); hist = []
    nA = len(A)                                  # rows >= nA are final observations (no data action)
    for it in range(steps):
        idx = torch.randint(0, n, (batch,), device=device, generator=g)
        s, a, r, d, nx = S[idx], A[idx], R[idx], D[idx], NXT[idx]
        with torch.no_grad():
            if algo == "cql":
                fin = nx >= nA
                y = cql_target(tgt, r, d, S[nx], A[torch.where(fin, torch.zeros_like(nx), nx)], C[nx], fin)
            else:
                y = td_target(tgt, r, d, S[nx], C[nx])
        q1, q2 = net.q(s, a)
        ltd = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        pen = torch.zeros((), device=device)
        if algo == "cql":
            # the data chunk is part of the logsumexp set (CQL(H) integrates over all actions): the penalty is >= 0 and
            # saturates once Q(data) clearly exceeds the candidates, so neither push is unbounded (rev 3)
            cand = torch.cat([a[:, None], C[idx], uniform_chunks(batch, N_UNIF, lo, hi, g, a[:, -H:])], 1)
            pen = cql_penalty(net, s, a, cand)
        loss = ltd + (alpha * pen if algo == "cql" else 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.mul_(1 - POLYAK).add_(POLYAK * p)
        if (it + 1) % 5000 == 0 or it == 0:
            hist.append(dict(step=it + 1, ltd=float(ltd), pen=float(pen), q_data=float(torch.min(q1, q2).mean()), y=float(y.mean())))
            log(hist[-1])
    return net, hist


@torch.no_grad()
def evaluate(net, S, A, C, device="cuda", bs=8192):
    """min-Q of the data chunk and the mean min-Q of the cached chunks, per row."""
    qa, qc = [], []
    for i in range(0, len(A), bs):
        s = torch.as_tensor(S[i:i + bs], device=device)
        qa.append(qmin(net, s, torch.as_tensor(A[i:i + bs], device=device)).cpu().numpy())
        qc.append(cache_value(net, s, torch.as_tensor(C[i:i + bs], device=device)).cpu().numpy())
    return np.concatenate(qa), np.concatenate(qc)


# ----------------------------------------------------------------------------------------------- data
def _save_npy(p, v):
    with open(p, "wb") as fh:
        np.save(fh, v)


def _save_json(p, obj):
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1)


def encode_cache(acts, am, asd, mask):
    """[n, K, 10, 7] raw chunks -> [n, K, 80], encoded exactly like the data chunk of the same row: normalised, positions
    past the episode end zeroed with the row's validity mask [n, 10], mask appended (a state near the
    episode end must be valued with the same truncation as its data chunk; final observations use an all-ones mask)."""
    n, k = acts.shape[:2]
    x = ((acts - am) / asd) * mask[:, None, :, None]
    return np.concatenate([x.reshape(n, k, -1), np.repeat(mask[:, None, :], k, 1)], -1).astype(np.float32)


def main(args):
    import os
    root = pathlib.Path(os.environ["HF_LEROBOT_HOME"]); fdir = pathlib.Path(args.features); cdir = pathlib.Path(args.cache)
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    blocks, cache_ckpt = [], set()
    def add(repo, kind):
        name = repo.replace("/", "__")
        ep, fr, act = load_lerobot_columns(root, repo)
        mk = json.load(open(fdir / f"{name}.json"))
        assert mk["repo"] == repo and mk["frames"] == len(act) and not mk.get("limit"), (repo, mk)
        ck = json.load(open(cdir / f"{name}.cache.json"))
        assert ck["repo"] == repo and ck["frames"] == len(act) and ck["K"] == K, (repo, ck)
        # the formal actor = this checkpoint digest AND the LoRA inference config, seed 42, 10 sampling steps
        assert (ck.get("config"), ck.get("seed"), ck.get("num_steps")) == (ACTOR_CONFIG, 42, 10), (repo, ck)
        assert kind != "truncated" or (mk.get("final") and ck.get("final")), (repo, "final observations missing")
        cache_ckpt.add(ck["ckpt_digest"])
        feat = np.load(fdir / f"{name}.feat.npy"); st = np.load(fdir / f"{name}.state.npy")
        ca = np.load(cdir / f"{name}.acts.npy", mmap_mode="r")
        assert len(feat) == len(st) == len(act) == len(ca), (repo, len(feat), len(act), len(ca))
        side = [json.loads(l) for l in open(root / repo / "meta" / "fpx_episodes.jsonl")]
        ff = np.load(fdir / f"{name}.final_feat.npy") if kind == "truncated" else None
        fs = np.load(fdir / f"{name}.final_state.npy") if kind == "truncated" else None
        fa = np.load(cdir / f"{name}.final_acts.npy", mmap_mode="r") if kind == "truncated" else None
        blocks.append(dict(repo=repo, feat=feat, st=st, act=act, ca=ca, eps=build_episodes(ep, fr), kind=kind, ff=ff, fs=fs,
                           fa=fa, side=side, fr=fr))
    for b in TAKEOVER_SHARDS:
        add(f"local/fpx_takeover_success_v1/{b}", "success")
    add("local/fpx_failure_prefix_v1", "failure")
    add("local/fpx_unsuccessful_v1", "truncated")
    assert cache_ckpt == {args.actor_digest}, f"cache actor digests {cache_ckpt} != required --actor-digest {args.actor_digest}"
    nframes = sum(len(b["feat"]) for b in blocks); nfinal = sum(len(b["ff"]) for b in blocks if b["kind"] == "truncated")
    F = np.empty((nframes + nfinal, 2048), np.float16); ST = np.empty((nframes + nfinal, 8), np.float32)
    CA = np.empty((nframes + nfinal, K, H, 7), np.float32)
    Aall, Mall, Rall, Dall, Nall = [], [], [], [], []
    off, foff, spans = 0, nframes, {}
    for b in blocks:
        n = len(b["feat"]); F[off:off + n] = b["feat"]; ST[off:off + n] = b["st"]; CA[off:off + n] = b["ca"]
        final_rows = None
        if b["kind"] == "truncated":
            m = len(b["ff"]); assert m == len(b["eps"]) == len(b["fa"])
            F[foff:foff + m] = b["ff"]; ST[foff:foff + m] = b["fs"]; CA[foff:foff + m] = b["fa"]
            final_rows = [r - off for r in range(foff, foff + m)]; foff += m
        A, M, R, D, NXT, _ = chunk_transitions(b["eps"], b["act"], b["kind"], final_rows)
        Aall.append(A); Mall.append(M); Rall.append(R); Dall.append(D); Nall.append(np.where(NXT >= 0, NXT + off, -1))
        spans[b["repo"]] = (off, n, b["kind"]); off += n
    A = np.concatenate(Aall); M = np.concatenate(Mall); R = np.concatenate(Rall); D = np.concatenate(Dall); NXT = np.concatenate(Nall)
    assert ((NXT >= 0) | (D == 1)).all()
    # normalisation: identical formulas to fpx_critic.py (stats over all frames / all data chunk positions)
    fm, fsd = F[:nframes].astype(np.float32).mean(0), F[:nframes].astype(np.float32).std(0) + 1e-6
    sm, ssd = ST[:nframes].mean(0), ST[:nframes].std(0) + 1e-6
    am, asd = A.reshape(-1, A.shape[-1]).mean(0), A.reshape(-1, A.shape[-1]).std(0) + 1e-6
    S = np.concatenate([(F.astype(np.float32) - fm) / fsd, (ST - sm) / ssd], 1).astype(np.float32); del F
    Ain = np.concatenate([((A - am) / asd * M[..., None]).reshape(len(A), -1), M], 1).astype(np.float32)
    Mrow = np.concatenate([M, np.ones((nfinal, H), np.float32)])   # final observations: full chunks
    C = encode_cache(CA, am, asd, Mrow); del CA
    full = M.sum(1) == H
    xa = Ain[full][:, :H * 7]                                  # full data chunks, normalised
    lo, hi = xa.min(0), xa.max(0)
    print(f"{args.algo}: {nframes} frames, {nfinal} final obs, K = {K}, cache actor {args.actor_digest[:12]}", flush=True)
    t0 = time.time()
    net, hist = train_q(S, Ain, R, D, NXT, C, args.algo, args.steps, lo=lo, hi=hi, device=args.device)
    qa, qc = evaluate(net, S[:nframes], Ain, C[:nframes], device=args.device)
    adv = qa - qc
    elig = np.zeros(nframes, bool)
    for blk in blocks:
        o, n, kind = spans[blk["repo"]]
        if kind == "success":
            elig[o:o + n] = True
        elif kind == "failure":
            for e, (s, T) in enumerate(blk["eps"]):
                elig[o + s:o + s + T] = blk["fr"][s:s + T] >= blk["side"][e]["actor_window"][0]
    actor_elig = elig & full[:nframes]
    tk_sl = [spans[f"local/fpx_takeover_success_v1/{b}"] for b in TAKEOVER_SHARDS]
    take = lambda x: np.concatenate([x[o:o + n] for o, n, _ in tk_sl])  # noqa: E731
    po, pn, _ = spans["local/fpx_failure_prefix_v1"]; uo, un, _ = spans["local/fpx_unsuccessful_v1"]
    rep = dict(algo=args.algo, steps=args.steps, gamma=GAMMA, K=K, actor_digest=args.actor_digest, train_seconds=time.time() - t0, history=hist,
               q_data_mean={"takeover": float(take(qa).mean()), "prefix": float(qa[po:po + pn].mean()), "unsuccessful": float(qa[uo:uo + un].mean())},
               q_cache_mean={"takeover": float(take(qc).mean()), "prefix": float(qc[po:po + pn].mean()), "unsuccessful": float(qc[uo:uo + un].mean())},
               adv_mean={"takeover": float(take(adv).mean()), "prefix": float(adv[po:po + pn].mean()), "unsuccessful": float(adv[uo:uo + un].mean())})
    tag = f"{args.algo}_r2"
    manifest = out / f"{tag}.manifest.json"
    if manifest.exists():
        manifest.unlink()                      # no valid manifest while products are being replaced
    staged = {}
    def stage(name, saver):                    # write to a temp name; published together below
        tmp = out / f".{name}.tmp"; saver(tmp); staged[name] = tmp
    if args.algo == "awac":
        sd = max(float(adv[actor_elig].std()), 1e-3)
        w = np.where(elig, np.minimum(np.exp(BETA * adv / sd), WMAX), 0.0)
        tk, tk_full = take(w), take(full[:nframes]); tks = tk[tk_full]
        pw = w[po:po + pn]; pe = actor_elig[po:po + pn]
        for k, v, mem in [("takeover", tk, [f"local/fpx_takeover_success_v1/{b}" for b in TAKEOVER_SHARDS]),
                          ("prefix", pw, ["local/fpx_failure_prefix_v1"])]:
            stage(f"awac_{k}.npy", lambda p, v=v: _save_npy(p, v))
            stage(f"awac_{k}.npy.json", lambda p, mem=mem, v=v: _save_json(
                p, {"members": mem, "frames": int(len(v)), "variant": "awac_r2", "actor_digest": args.actor_digest}))
        rep.update(beta=BETA, adv_std=sd, adv_std_set="actor-sampleable frames", takeover_w_mean=float(tks.mean()),
                   clip_rate_takeover=float((tks >= WMAX).mean()), ess_takeover=float(tks.sum() ** 2 / (tks ** 2).sum() / len(tks)),
                   prefix_w_mean_sampleable=float(pw[pe].mean()), diagnostic_mean_w_success_gt_failure=bool(tks.mean() > pw[pe].mean()))
    else:
        rep.update(alpha=ALPHA, n_unif=N_UNIF, uniform_box="per-dimension min/max of normalised full data chunks",
                   diagnostic_q_data_gt_q_cache_takeover=bool(take(qa).mean() > take(qc).mean()))
    stage(f"critic_{tag}.pt", lambda p: torch.save({"state_dict": net.state_dict(), "fm": fm, "fsd": fsd, "sm": sm, "ssd": ssd,
                                                     "am": am, "asd": asd, "sdim": S.shape[1], "adim": Ain.shape[1],
                                                     "algo": args.algo, "actor_digest": args.actor_digest}, p))
    stage(f"{tag}_report.json", lambda p: _save_json(p, rep))
    import hashlib, os
    for name, tmp in staged.items():           # publish all products, then the manifest (sha256 of each) last
        os.replace(tmp, out / name)
    man = {"tag": tag, "actor_digest": args.actor_digest,
           "files": {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in staged}}
    _save_json(out / f".{tag}.manifest.tmp", man); os.replace(out / f".{tag}.manifest.tmp", manifest)
    print(json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


# ----------------------------------------------------------------------------------------------- self-test
def selftest():
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Fake(torch.nn.Module):  # Q1 = sum(a), Q2 = sum(a) + 1 -> min = sum(a)
        def q(self, s, a):
            v = a.sum(-1); return v, v + 1
    f = Fake()
    s = torch.zeros(3, 4); c = torch.arange(3 * K * 2, dtype=torch.float32).view(3, K, 2)
    exp = c.sum(-1).mean(1)
    assert torch.allclose(cache_value(f, s, c), exp)
    r = torch.tensor([1.0, -1.0, 0.0]); d = torch.tensor([1.0, 1.0, 0.0])
    y = td_target(f, r, d, s, c)
    assert torch.allclose(y, torch.tensor([1.0, -1.0, GAMMA * float(exp[2])])), y
    a2 = torch.full((3, 2), 0.5); fin = torch.tensor([False, False, True])
    yc = cql_target(f, r, d, s, a2, c, fin)               # data next action (sum 1.0) unless s' is a final observation
    assert torch.allclose(yc, torch.tensor([1.0, -1.0, GAMMA * float(exp[2])])), yc
    yc2 = cql_target(f, r, torch.zeros(3), s, a2, c, torch.tensor([False, False, False]))
    assert torch.allclose(yc2, r + GAMMA * 1.0), yc2
    a = torch.zeros(3, 2); cand = torch.zeros(3, 5, 2)   # all candidates = data action (Q = 0): penalty = 2 * log(5)
    assert abs(float(cql_penalty(f, s, a, cand)) - 2 * math.log(5)) < 1e-5
    g = torch.Generator().manual_seed(0); lo = -torch.ones(70); hi = 2 * torch.ones(70)
    u = uniform_chunks(4, 6, lo, hi, g)
    assert u.shape == (4, 6, 80) and (u[..., :70] >= -1).all() and (u[..., :70] <= 2).all() and (u[..., 70:] == 1).all()
    mk = torch.ones(4, H); mk[1, 4:] = 0               # a truncated row: positions 4..9 past the episode end
    u = uniform_chunks(4, 6, lo, hi, g, mk)
    assert (u[1, :, 28:70] == 0).all() and (u[1, :, 70:] == mk[1]).all() and (u[0, :, 70:] == 1).all()
    # cache encoding = data encoding of the same row, for every phase of a real episode (all truncation lengths)
    T = 25; acts_d = np.random.randn(T, 7).astype(np.float32); am = np.random.randn(7).astype(np.float32); asd = np.full(7, 2, np.float32)
    Ad, Md, *_ = chunk_transitions([(0, T)], acts_d, "success")
    Ain_d = np.concatenate([((Ad - am) / asd * Md[..., None]).reshape(T, -1), Md], 1)
    e = encode_cache(np.repeat(Ad[:, None], K, 1), am, asd, Md)   # cache holding exactly the data chunk of each row
    assert e.shape == (T, K, 80) and all(np.allclose(e[t, k], Ain_d[t], atol=1e-6) for t in range(T) for k in range(K))
    print("selftest: target / cache value / penalty / uniform / encoding OK")

    # policy evaluation on a deterministic success chain: cache = the data chunk -> Q = gamma^(n-1), A = 0
    T = 25; S = np.concatenate([np.eye(T + 1, dtype=np.float32)[:T], np.zeros((T, 1), np.float32)], 1)
    Ac, M, R, D, N, _ = chunk_transitions([(0, T)], np.zeros((T, 2), np.float32), "success")
    Ain = np.concatenate([Ac.reshape(T, -1), M], 1)
    C = encode_cache(np.repeat(Ac[:, None], K, 1), np.zeros(2, np.float32), np.ones(2, np.float32), M)  # real encoding
    assert np.allclose(C[:, 0], Ain)
    exp_q = np.array([GAMMA ** (math.ceil((T - t) / H) - 1) for t in range(T)])
    for algo in ["awac", "cql"]:
        net, _ = train_q(S, Ain, R, D, N, C, algo, 4000, lo=np.full(20, -1, np.float32), hi=np.ones(20, np.float32), alpha=0.0,
                         batch=64, device=dev, log=lambda *_: None)
        qa, qc = evaluate(net, S, Ain, C, device=dev)
        err = np.abs(qa - exp_q).max()
        print(f"selftest {algo} (alpha 0): chain max |Q - target| = {err:.4f}")
        assert err < 0.03, err

    # two actions at one state: chunk "good" (x = +1) succeeds, chunk "bad" (x = -1) fails (both terminal).
    # pi_BC's cache at s0 holds half good, half bad -> baseline ~ 0, A(good) ~ +1, A(bad) ~ -1.
    S2 = np.ones((2, 3), np.float32)
    def ch(x):
        return np.concatenate([np.full(H * 2, x, np.float32), np.ones(H, np.float32)])
    A2 = np.stack([ch(1.0), ch(-1.0)]); R2 = np.array([1.0, -1.0], np.float32); D2 = np.ones(2, np.float32); N2 = np.full(2, -1)
    C2 = np.repeat(np.stack([ch(1.0)] * (K // 2) + [ch(-1.0)] * (K // 2))[None], 2, 0)
    net, _ = train_q(S2, A2, R2, D2, N2, C2, "awac", 3000, batch=64, device=dev, log=lambda *_: None)
    qa, qc = evaluate(net, S2, A2, C2, device=dev)
    adv = qa - qc
    print(f"selftest awac baseline: Q(good) {qa[0]:.3f} Q(bad) {qa[1]:.3f} baseline {qc[0]:.3f} A {adv.round(3)}")
    assert abs(qa[0] - 1) < 0.05 and abs(qa[1] + 1) < 0.05 and abs(qc[0]) < 0.05 and adv[0] > 0.9 and adv[1] < -0.9
    # CQL with alpha > 0 on the same data: out-of-distribution (uniform) chunks must be pushed below the data chunks
    lo2, hi2 = np.full(H * 2, -3, np.float32), np.full(H * 2, 3, np.float32)
    net, _ = train_q(S2, A2, R2, D2, N2, C2, "cql", 3000, lo=lo2, hi=hi2, alpha=1.0, batch=64, device=dev, log=lambda *_: None)
    with torch.no_grad():
        u = uniform_chunks(256, 1, torch.as_tensor(lo2), torch.as_tensor(hi2), torch.Generator().manual_seed(1))[:, 0].to(dev)
        q_u = float(qmin(net, torch.ones(256, 3, device=dev), u).mean())
    qa, _ = evaluate(net, S2, A2, C2, device=dev)
    print(f"selftest cql: Q(good) {qa[0]:.3f} > Q(bad) {qa[1]:.3f}; mean Q(uniform) {q_u:.3f} < Q(good)")
    assert qa[0] > qa[1] and q_u < qa[0]
    print("SELFTEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--algo", choices=["awac", "cql"])
    ap.add_argument("--features"); ap.add_argument("--cache"); ap.add_argument("--out")
    ap.add_argument("--actor-digest", help="required: ckpt digest of the formal Takeover-BC actor that built the cache")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not a.selftest and not a.actor_digest:
        ap.error("--actor-digest is required")
    selftest() if a.selftest else main(a)
