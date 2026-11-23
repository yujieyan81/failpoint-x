"""FailPoint-X IQL critic on frozen pi0.5 VLM features, and the actor sampling weights it induces.

Training transitions are 10-step action chunks starting at every frame;
gamma = 0.99 per chunk; IQL expectile tau = 0.7; twin Q + V MLPs on [VLM prefix feature (2048) | state (8)] and the
action chunk (70) with its validity mask (10); 50k updates. End-of-episode semantics:
  accepted takeover  reaches s[T]: r = +1, d = 1
  failure prefix     reaches the failure point m: r = -1, d = 1   (variant r2 only)
  unsuccessful       reaches s[T] (operator stop / time limit): r = 0, d = 0, bootstrap from V(final_obs)  (r2 only)
  otherwise          r = 0, d = 0, next state = frame t+k of the same episode.
Advantage A = min(Q1,Q2) - V; A_hat = A / max(std_eligible(A), 1e-3); weight w = min(exp(beta * A_hat), 100).
Eligible (actor) frames: every takeover frame; failure-prefix frames with frame_index >= actor_window[0] (= a - 50);
all other frames get w = 0. (The openpi loader additionally drops chunk starts within 9 frames of an episode end.)
Outputs in --out: <variant>_takeover.npy (aligned with the takeover shards concatenated in _FPX_BATCHES order),
<variant>_prefix.npy (r2), critic_<variant>.pt (+ normalisation stats, for IDQL reranking), <variant>_report.json.
Usage:
  python fpx_critic.py --selftest
  python fpx_critic.py --variant r2 --features $FPX_ROOT/features --out $FPX_WEIGHTS_DIR [--steps 50000]
"""
import argparse, json, math, pathlib, sys, time
import numpy as np
import torch, torch.nn as nn

TAKEOVER_SHARDS = ["formal_r000_v1", "formal_r004_v1", "formal_r005_v1", "formal_r006_v1", "formal_r007_v1",
                   "formal_r009_v3", "formal_r012_v1", "formal_r014_v1", "formal_r015_v1", "formal_r017_v1"]
H, GAMMA, TAU, BETA, WMAX = 10, 0.99, 0.7, 1.0, 100.0


# ----------------------------------------------------------------------------------------------- transitions
def build_episodes(ep_index, frame_index):
    """Return list of (start_row, length) for contiguous episodes; asserts rows are ordered by episode/frame."""
    ep_index = np.asarray(ep_index); frame_index = np.asarray(frame_index)
    starts = np.flatnonzero(frame_index == 0)
    lens = np.diff(np.append(starts, len(frame_index)))
    for s, L in zip(starts, lens):
        assert (frame_index[s:s + L] == np.arange(L)).all() and (ep_index[s:s + L] == ep_index[s]).all()
    return list(zip(starts.tolist(), lens.tolist()))


def chunk_transitions(episodes, actions, end_kind, final_rows=None):
    """Per frame t of each episode: action chunk a[t:t+k] (k = min(H, T-t)) padded with the last action, its mask,
    reward, done and the row of the next state. end_kind in {'success', 'failure', 'truncated'}; truncated needs
    final_rows[e] = row of s[T] in the global feature matrix. Rows are local to `actions`; offsets added by caller."""
    n = len(actions)
    A = np.zeros((n, H, actions.shape[1]), np.float32); M = np.zeros((n, H), np.float32)
    R = np.zeros(n, np.float32); D = np.zeros(n, np.float32); NXT = np.full(n, -1, np.int64); FINAL = np.zeros(n, bool)
    for e, (s, T) in enumerate(episodes):
        for t in range(T):
            r = s + t; k = min(H, T - t)
            A[r, :k] = actions[r:r + k]; A[r, k:] = actions[r + k - 1]; M[r, :k] = 1.0
            if t + k < T:
                NXT[r] = r + k
            elif end_kind == "success":
                R[r], D[r] = 1.0, 1.0
            elif end_kind == "failure":
                R[r], D[r] = -1.0, 1.0
            else:  # truncated: bootstrap from the stored final observation
                NXT[r] = final_rows[e]; FINAL[r] = True
    return A, M, R, D, NXT, FINAL


# ----------------------------------------------------------------------------------------------- networks
def mlp(i, o, h=512):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
                         nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, o))


class Critic(nn.Module):
    def __init__(self, sdim, adim):
        super().__init__()
        self.q1, self.q2, self.v = mlp(sdim + adim, 1), mlp(sdim + adim, 1), mlp(sdim, 1)
    def q(self, s, a):
        x = torch.cat([s, a], -1); return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
    def value(self, s):
        return self.v(s).squeeze(-1)


def expectile(diff, tau):
    w = torch.where(diff > 0, tau, 1 - tau); return (w * diff ** 2).mean()


def train_iql(S, A, R, D, NXT, steps, seed=42, batch=512, lr=3e-4, device="cuda", log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    S = torch.as_tensor(S, device=device); A = torch.as_tensor(A, device=device)
    R = torch.as_tensor(R, device=device); D = torch.as_tensor(D, device=device)
    NXT = torch.as_tensor(np.where(NXT < 0, 0, NXT), device=device)
    net = Critic(S.shape[1], A.shape[1]).to(device); tgt = Critic(S.shape[1], A.shape[1]).to(device)
    tgt.load_state_dict(net.state_dict())
    opt_q = torch.optim.Adam(list(net.q1.parameters()) + list(net.q2.parameters()), lr)
    opt_v = torch.optim.Adam(net.v.parameters(), lr)
    n = len(R); g = torch.Generator(device=device).manual_seed(seed); hist = []
    for it in range(steps):
        idx = torch.randint(0, n, (batch,), device=device, generator=g)
        s, a, r, d, s2 = S[idx], A[idx], R[idx], D[idx], S[NXT[idx]]
        with torch.no_grad():
            tq = torch.min(*tgt.q(s, a))
        lv = expectile(tq - net.value(s), TAU)
        opt_v.zero_grad(); lv.backward(); opt_v.step()
        with torch.no_grad():
            y = r + GAMMA * (1 - d) * net.value(s2)
        q1, q2 = net.q(s, a)
        lq = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        opt_q.zero_grad(); lq.backward(); opt_q.step()
        with torch.no_grad():
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.mul_(0.995).add_(0.005 * p)
        if (it + 1) % 5000 == 0 or it == 0:
            hist.append(dict(step=it + 1, lv=float(lv), lq=float(lq), v_mean=float(net.value(s).mean())))
            log(hist[-1])
    return net, hist


@torch.no_grad()
def advantages(net, S, A, device="cuda", bs=8192):
    out = []
    for i in range(0, len(S), bs):
        s = torch.as_tensor(S[i:i + bs], device=device); a = torch.as_tensor(A[i:i + bs], device=device)
        out.append((torch.min(*net.q(s, a)) - net.value(s)).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- data
def load_lerobot_columns(root, repo):
    import pyarrow.parquet as pq
    files = sorted((pathlib.Path(root) / repo / "data").rglob("episode_*.parquet"))
    t = [pq.read_table(f, columns=["episode_index", "frame_index", "index", "actions"]).to_pydict() for f in files]
    idx = np.concatenate([np.asarray(x["index"]) for x in t])
    assert (idx == np.arange(len(idx))).all(), repo
    return (np.concatenate([np.asarray(x["episode_index"]) for x in t]), np.concatenate([np.asarray(x["frame_index"]) for x in t]),
            np.concatenate([np.asarray(x["actions"], dtype=np.float32) for x in t]))


def main(args):
    import os
    root = pathlib.Path(os.environ["HF_LEROBOT_HOME"]); fdir = pathlib.Path(args.features); out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = []  # (name, feat, state, actions, episodes, end_kind, final_feat, final_state, sidecar)
    def add(repo, kind):
        name = repo.replace("/", "__")
        ep, fr, act = load_lerobot_columns(root, repo)
        mk = json.load(open(fdir / f"{name}.json"))  # completion marker written last by fpx_features.py
        assert mk["repo"] == repo and mk["frames"] == len(act) and not mk.get("limit"), (repo, mk)
        assert kind != "truncated" or mk.get("final"), (repo, "final observations missing")
        feat = np.load(fdir / f"{name}.feat.npy"); st = np.load(fdir / f"{name}.state.npy")
        assert len(feat) == len(st) == len(act), (repo, len(feat), len(act))
        side = [json.loads(l) for l in open(root / repo / "meta" / "fpx_episodes.jsonl")]
        ff = np.load(fdir / f"{name}.final_feat.npy") if kind == "truncated" else None
        fs = np.load(fdir / f"{name}.final_state.npy") if kind == "truncated" else None
        blocks.append((repo, feat, st, act, build_episodes(ep, fr), kind, ff, fs, side, fr))
    for b in TAKEOVER_SHARDS:
        add(f"local/fpx_takeover_success_v1/{b}", "success")
    if args.variant == "r2":
        add("local/fpx_failure_prefix_v1", "failure")
        add("local/fpx_unsuccessful_v1", "truncated")
    # global matrices: all frames of all blocks, then the final observations of truncated blocks
    nframes = sum(len(b[1]) for b in blocks)
    finals = [(i, b) for i, b in enumerate(blocks) if b[5] == "truncated"]
    nfinal = sum(len(b[6]) for _, b in finals)
    F = np.empty((nframes + nfinal, 2048), np.float16); ST = np.empty((nframes + nfinal, 8), np.float32)
    Aall, Mall, Rall, Dall, Nall = [], [], [], [], []
    off, foff, spans = 0, nframes, {}
    for i, (repo, feat, st, act, eps, kind, ff, fs, side, fr) in enumerate(blocks):
        n = len(feat); F[off:off + n] = feat; ST[off:off + n] = st
        final_rows = None
        if kind == "truncated":
            F[foff:foff + len(ff)] = ff; ST[foff:foff + len(fs)] = fs
            final_rows = list(range(foff, foff + len(ff)))
            assert len(ff) == len(eps)
        A, M, R, D, NXT, FIN = chunk_transitions(eps, act, kind, None if final_rows is None else [r - off for r in final_rows])
        NXT = np.where(NXT >= 0, NXT + off, -1)
        Aall.append(A); Mall.append(M); Rall.append(R); Dall.append(D); Nall.append(NXT)
        spans[repo] = (off, n, kind); off += n
        if kind == "truncated":
            foff += len(ff)
    A = np.concatenate(Aall); M = np.concatenate(Mall); R = np.concatenate(Rall); D = np.concatenate(Dall); NXT = np.concatenate(Nall)
    assert ((NXT >= 0) | (D == 1)).all(), "non-terminal transition without a next state"
    # normalisation (stats over all frames)
    fm, fsd = F[:nframes].astype(np.float32).mean(0), F[:nframes].astype(np.float32).std(0) + 1e-6
    sm, ssd = ST[:nframes].mean(0), ST[:nframes].std(0) + 1e-6
    am, asd = A.reshape(-1, A.shape[-1]).mean(0), A.reshape(-1, A.shape[-1]).std(0) + 1e-6
    S = np.concatenate([(F.astype(np.float32) - fm) / fsd, (ST - sm) / ssd], 1).astype(np.float32)
    Ain = np.concatenate([((A - am) / asd * M[..., None]).reshape(len(A), -1), M], 1).astype(np.float32)
    print(f"variant {args.variant}: {nframes} frames, {nfinal} final obs, terminal +1 {int((R == 1).sum())}, terminal -1 {int((R == -1).sum())}, bootstrap-from-final {int((NXT >= nframes).sum())}", flush=True)
    t0 = time.time()
    net, hist = train_iql(S, Ain, R, D, NXT, args.steps, device=args.device)
    adv = advantages(net, S[:nframes], Ain, device=args.device)
    # eligibility and weights
    elig = np.zeros(nframes, bool)
    for repo, (o, n, kind) in spans.items():
        if kind == "success":
            elig[o:o + n] = True
        elif kind == "failure":
            b = next(x for x in blocks if x[0] == repo); side, fr = b[8], b[9]
            eps = b[4]
            for e, (s, T) in enumerate(eps):
                w0 = side[e]["actor_window"][0]
                elig[o + s:o + s + T] = fr[s:s + T] >= w0
    full = M[:nframes].sum(1) == H                      # the openpi loader drops chunk starts within H-1 of an end
    actor_elig = elig & full
    sd = max(float(adv[actor_elig].std()), 1e-3)
    w = np.where(elig, np.minimum(np.exp(BETA * adv / sd), WMAX), 0.0)
    tk = np.concatenate([w[spans[f"local/fpx_takeover_success_v1/{b}"][0]:][:spans[f"local/fpx_takeover_success_v1/{b}"][1]] for b in TAKEOVER_SHARDS])
    np.save(out / f"iql_{args.variant}_takeover.npy", tk)
    tk_full = np.concatenate([full[spans[f"local/fpx_takeover_success_v1/{b}"][0]:][:spans[f"local/fpx_takeover_success_v1/{b}"][1]] for b in TAKEOVER_SHARDS])
    tks = tk[tk_full]
    rep = dict(variant=args.variant, steps=args.steps, beta=BETA, tau=TAU, gamma=GAMMA, adv_std=sd, adv_std_set="actor-sampleable frames",
               train_seconds=time.time() - t0, takeover_frames=int(len(tk)), takeover_sampleable=int(len(tks)),
               takeover_w_mean=float(tks.mean()), clip_rate_takeover=float((tks >= WMAX).mean()),
               ess_takeover=float(tks.sum() ** 2 / (tks ** 2).sum() / len(tks)), history=hist)
    if args.variant == "r2":
        o, n, _ = spans["local/fpx_failure_prefix_v1"]; pw = w[o:o + n]
        np.save(out / f"iql_{args.variant}_prefix.npy", pw)
        pe = actor_elig[o:o + n]
        rep.update(prefix_frames=int(n), prefix_sampleable=int(pe.sum()), prefix_w_mean_sampleable=float(pw[pe].mean()),
                   diagnostic_mean_w_success_gt_failure=bool(tks.mean() > pw[pe].mean()))
        o, n, _ = spans["local/fpx_unsuccessful_v1"]
        rep.update(unsuccessful_adv_mean=float(adv[o:o + n].mean()), takeover_adv_mean=float(adv[:len(tk)].mean()))
    for k, v in [("takeover", tk)] + ([("prefix", pw)] if args.variant == "r2" else []):
        json.dump({"members": [f"local/fpx_takeover_success_v1/{b}" for b in TAKEOVER_SHARDS] if k == "takeover" else ["local/fpx_failure_prefix_v1"],
                   "frames": int(len(v)), "variant": args.variant}, open(out / f"iql_{args.variant}_{k}.npy.json", "w"))
    torch.save({"state_dict": net.state_dict(), "fm": fm, "fsd": fsd, "sm": sm, "ssd": ssd, "am": am, "asd": asd,
                "sdim": S.shape[1], "adim": Ain.shape[1]}, out / f"critic_iql_{args.variant}.pt")
    json.dump(rep, open(out / f"iql_{args.variant}_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


# ----------------------------------------------------------------------------------------------- self-test
def selftest():
    acts = np.arange(25 * 2, dtype=np.float32).reshape(25, 2)
    # one episode of 25 frames
    for kind in ["success", "failure", "truncated"]:
        A, M, R, D, N, FIN = chunk_transitions([(0, 25)], acts, kind, final_rows=[99])
        assert N[0] == 10 and N[10] == 20 and M[0].sum() == 10 and M[20].sum() == 5 and M[24].sum() == 1
        assert (A[20, 5:] == acts[24]).all() and (A[20, :5] == acts[20:25]).all()
        if kind == "success":
            assert (R[15:] == 1).all() and (D[15:] == 1).all() and (N[15:] == -1).all() and R[:15].sum() == 0
        if kind == "failure":
            assert (R[15:] == -1).all() and (D[15:] == 1).all()
        if kind == "truncated":
            assert (R == 0).all() and (D == 0).all() and (N[15:] == 99).all() and FIN[15:].all()
    # value check on a deterministic chain: success episodes of length 25; state = one-hot frame index
    T = 25; S = np.eye(T + 1, dtype=np.float32)[:T]; S = np.concatenate([S, np.zeros((T, 1), np.float32)], 1)
    A, M, R, D, N, _ = chunk_transitions([(0, T)], np.zeros((T, 2), np.float32), "success")
    Ain = np.concatenate([A.reshape(T, -1), M], 1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, _ = train_iql(S, Ain, R, D, N, 4000, batch=64, device=dev, log=lambda *_: None)
    with torch.no_grad():
        q = torch.min(*net.q(torch.as_tensor(S, device=dev), torch.as_tensor(Ain, device=dev))).cpu().numpy()
    # chunk start t: number of chunks to the end = ceil((T - t) / H); value = gamma^(n-1)
    exp_q = np.array([GAMMA ** (math.ceil((T - t) / H) - 1) for t in range(T)])
    err = np.abs(q - exp_q).max()
    print("selftest: transitions OK; deterministic chain max |Q - target| =", round(float(err), 4))
    assert err < 0.02, err
    print("SELFTEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", choices=["r2", "r0"])
    ap.add_argument("--features"); ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
