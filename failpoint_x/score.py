"""Score complete native JSONL outputs against the frozen FailPoint-X rosters."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

PROTOCOL_DIR = Path(__file__).parent / "protocol"


def roster(name):
    with (PROTOCOL_DIR / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(row, field, kind):
    value = row.get(field)
    if type(value) is not kind:
        raise ValueError(f"{field} must be {kind.__name__}")
    return value


def validate_native_outcome(row, step):
    if "success" in row and require(row, "success", bool) != (step is not None):
        raise ValueError("success disagrees with success_step")
    if "steps" in row:
        steps = require(row, "steps", int)
        if steps < 0 or (step is not None and step > steps):
            raise ValueError("success_step exceeds executed steps or steps is negative")
    if "restore_ok" in row and not require(row, "restore_ok", bool) and step is not None:
        raise ValueError("success recorded after an unsuccessful restore")
    for horizon in (600, 1800):
        field = f"success_{horizon}"
        if field in row and require(row, field, bool) != (step is not None and step <= horizon):
            raise ValueError(f"{field} disagrees with success_step")


def outcomes(paths, tags, servers):
    identity = None
    for path in paths:
        sidecar = path.with_name(path.name + ".identity.json")
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError(f"invalid run identity in {sidecar}")
            # Paths identify storage locations. Clients bind the scientific run to content digests.
            comparable = {k: v for k, v in metadata.items() if k != "server_paths"}
            if identity is not None and identity != comparable:
                raise ValueError(f"shards have different evaluator or checkpoint identities: {sidecar}")
            server = metadata.get("server")
            if not isinstance(server, dict):
                raise ValueError(f"invalid policy server identity in {sidecar}")
            servers.add(json.dumps(server, sort_keys=True))
            if len(servers) > 1:
                raise ValueError("inputs have different policy server or checkpoint identities")
            identity = comparable
        with path.open(encoding="utf-8") as handle:
            for line_num, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    tag = require(row, "tag", str)
                    if not tag.strip():
                        raise ValueError("empty policy tag")
                    if identity is not None and identity.get("tag") != tag:
                        raise ValueError("policy tag disagrees with evaluator identity")
                    tags.add(tag)
                    if len(tags) > 1:
                        raise ValueError("inputs contain more than one policy tag")
                    step = row["success_step"]
                    if step is not None and (type(step) is not int or step < 1):
                        raise ValueError("success_step must be null or a positive integer")
                    validate_native_outcome(row, step)
                    if require(row, "success_1200", bool) != (step is not None and step <= 1200):
                        raise ValueError("success_1200 disagrees with success_step")
                    if step is not None and row.get("error") is not None:
                        raise ValueError("a failed rollout cannot also have a successful step")
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_num}: {exc}") from exc
                yield row


def check_key(key, expected, seen):
    if key not in expected:
        raise ValueError(f"unexpected rollout {key!r}")
    if key in seen:
        raise ValueError(f"duplicate rollout {key!r}")
    seen.add(key)


def complete(seen, expected, label):
    if len(seen) != len(expected):
        missing = sorted(expected.keys() - seen)
        raise ValueError(f"incomplete {label}: {len(seen)}/{len(expected)}. First missing: {missing[0]!r}")


def hierarchy(config_scores, levels):
    by_family = defaultdict(list)
    for (family, level), point_scores in config_scores.items():
        if level in levels:
            by_family[family].append(mean(point_scores))
    return 100 * mean(mean(levels_in_family) for levels_in_family in by_family.values())


def recovery(paths, tags, servers):
    expected = {(p["point_id"], k): (int(p["family"]), p["level"])
                for p in roster("recovery") for k in range(3)}
    points = defaultdict(list)
    seen = set()
    for row in outcomes(paths, tags, servers):
        point = require(row, "point_id", str)
        key = point, require(row, "k", int)
        check_key(key, expected, seen)
        family, level = expected[key]
        if require(row, "family", int) != family or require(row, "level", str) != level:
            raise ValueError(f"incorrect family or level for {key!r}")
        if row["success_step"] is not None and row["success_step"] > 1800:
            raise ValueError(f"recovery success beyond evaluation horizon for {key!r}")
        points[family, level, point].append(row["success_1200"])
    complete(seen, expected, "recovery")
    configs = defaultdict(list)
    for (family, level, point), repeats in points.items():
        configs[family, level].append(mean(repeats))
    return {
        "rollouts": len(seen),
        "points": len(points),
        "l1_l3_pct": hierarchy(configs, {"LEVEL1", "LEVEL2", "LEVEL3"}),
        "l4_l5_pct": hierarchy(configs, {"LEVEL4", "LEVEL5"}),
        "pooled_successes_1200": sum(sum(repeats) for repeats in points.values()),
    }


def nominal(paths, tags, servers):
    expected = {(p["eval_level"], p["task_name"], int(p["ep_id"])): p for p in roster("nominal")}
    seen = set()
    count = success_1200 = success_1p1x = 0
    for row in outcomes(paths, tags, servers):
        key = require(row, "eval_level", str), require(row, "task_name", str), require(row, "ep_id", int)
        check_key(key, expected, seen)
        p = expected[key]
        valid = p["valid"] == "1"
        limit = int(p["limit_1p1x"])
        if require(row, "family", int) != int(p["family"]):
            raise ValueError(f"family differs from roster for {key!r}")
        if require(row, "start_valid", bool) != valid or require(row, "limit_1p1x", int) != limit:
            raise ValueError(f"start validity or deadline differs from roster for {key!r}")
        step = row["success_step"]
        if step is not None and step > 1200:
            raise ValueError(f"nominal success beyond evaluation horizon for {key!r}")
        if require(row, "success_1p1x", bool) != (step is not None and step <= limit):
            raise ValueError(f"success_1p1x disagrees with success_step for {key!r}")
        if valid:
            count += 1
            success_1200 += row["success_1200"]
            success_1p1x += row["success_1p1x"]
    complete(seen, expected, "nominal")
    return {
        "starts": len(seen),
        "valid_starts": count,
        "successes_1200": success_1200,
        "successes_1p1x": success_1p1x,
        "sr_1200_pct": 100 * success_1200 / count,
        "sr_1p1x_pct": 100 * success_1p1x / count,
    }


def score(recovery_paths=(), nominal_paths=()):
    recovery_paths = list(recovery_paths or ())
    nominal_paths = list(nominal_paths or ())
    paths = recovery_paths + nominal_paths
    if not paths:
        raise ValueError("supply --recovery, --nominal, or both")
    missing_identity = [p for p in paths if not p.with_name(p.name + ".identity.json").is_file()]
    if missing_identity and len(missing_identity) != len(paths):
        raise ValueError(f"missing run identity for {missing_identity[0]}; keep sidecars with all shards")
    tags, servers = set(), set()
    reports = {}
    if recovery_paths:
        reports["recovery"] = recovery(recovery_paths, tags, servers)
    if nominal_paths:
        reports["nominal"] = nominal(nominal_paths, tags, servers)
    identity_status = "tag_only"
    if servers:
        server = json.loads(next(iter(servers)))
        digest = server.get("ckpt_digest") or server.get("params_digest")
        identity_status = "checkpoint_digest_present" if digest else "server_metadata_only"
    return {"policy": tags.pop(), "identity_check": identity_status, **reports}
