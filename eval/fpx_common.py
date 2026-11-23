"""Shared helpers for the FailPoint-X evaluators."""
import hashlib, json, pathlib
import numpy as np


def reset_observables(env):
    """Clear robosuite observation state so the next observation depends only on the MuJoCo state: empty the obs cache
    and reset every observable, including `_sampled` (Observable.reset() leaves it set)."""
    inner = getattr(env, "env", env)
    inner._obs_cache = {}
    for ob in inner._observables.values():
        ob.reset()
        ob._sampled = False
    return inner._get_observations(force_update=True)


def identity_check(out: pathlib.Path, identity: dict, compare_keys):
    """Bind an output file to a run identity. Refuse to resume if the output exists without an identity file, or if
    the compared (content) fields differ; paths and other audit fields are stored but not compared."""
    idf = out.with_name(out.name + ".identity.json")
    has_rows = out.exists() and out.stat().st_size > 0
    if idf.exists():
        old = json.load(open(idf))
        cur = json.loads(json.dumps(identity))
        diff = [k for k in compare_keys if old.get(k) != cur.get(k)]
        if diff:
            raise SystemExit(f"refusing to resume {out}: identity fields differ: {diff}")
    elif has_rows:
        raise SystemExit(f"refusing to resume {out}: rows exist but {idf.name} is missing")
    else:
        json.dump(identity, open(idf, "w"), indent=1)


def server_content_identity(meta: dict):
    """Server metadata without paths (content digests and mode only)."""
    return {k: v for k, v in meta.items() if k not in ("ckpt", "critic")}


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def resume_state(out: pathlib.Path, key_fn):
    """Completed keys from the output, and attempt counts from the attempts log (started jobs)."""
    done = {}
    if out.exists():
        for r in map(json.loads, open(out)):
            k = key_fn(r)
            if k in done:
                raise SystemExit(f"duplicate row for {k} in {out}")
            done[k] = r
    attempts = {}
    att = out.with_name(out.name + ".attempts.jsonl")
    if att.exists():
        for a in map(json.loads, open(att)):
            attempts[tuple(a["key"])] = attempts.get(tuple(a["key"]), 0) + 1
    return done, attempts, att


def reconnect_or_stop(make_client, expected_meta):
    """After an exception the openpi server closes the connection; reconnect and verify the server is unchanged."""
    try:
        c = make_client()
        if server_content_identity(c.get_server_metadata()) != server_content_identity(expected_meta):
            raise SystemExit("server identity changed after reconnect; stopping")
        return c
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"cannot reconnect to the policy server ({type(e).__name__}: {e}); stopping before new jobs")
