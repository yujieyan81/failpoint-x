"""Identity and exclusive access for frozen feature exports."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path


def checkpoint_digest(params):
    root = Path(params)
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
    if not files:
        raise ValueError(f"empty checkpoint: {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


@contextmanager
def feature_export(output, limit, digest):
    import fcntl  # The GPU training environment uses POSIX file locks.

    if limit < 0:
        raise ValueError("--limit must be nonnegative")
    root = Path(output)
    if limit:
        root = root / f"preview-{limit}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".features.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding = root / ".feature-identity.json"
        wanted = {"params_digest": digest, "limit": limit}
        if binding.exists():
            if json.loads(binding.read_text()) != wanted:
                raise ValueError(f"{root} belongs to different extraction inputs; use a fresh --out")
        elif any(root.glob("*.json")):
            raise ValueError(f"{root} contains a legacy export of unknown identity; use a fresh --out")
        else:
            tmp = binding.with_suffix(".tmp")
            tmp.write_text(json.dumps(wanted))
            tmp.replace(binding)
        yield root


def completed(marker, expected, products):
    if not marker.exists():
        return False
    old = json.loads(marker.read_text())
    if any(old.get(k) != v for k, v in expected.items()):
        raise ValueError(f"incompatible feature marker {marker}; use a fresh --out")
    if not all(p.is_file() and p.stat().st_size > 0 for p in products):
        raise ValueError(f"incomplete feature arrays for {marker}; use a fresh --out")
    return True
