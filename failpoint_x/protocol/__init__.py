"""Shared launch parameters and identity fields emitted by the pinned clients."""

import hashlib
import json
from pathlib import Path

PROTOCOL_DIR = Path(__file__).parent
BUNDLED_KIT = PROTOCOL_DIR.parent / "eval"
RECOVERY_REPEATS = 3
RECOVERY_HORIZON = 1800
NOMINAL_TRIALS = 10
NOMINAL_HORIZON = 1200


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


KITS = {
    "bundled": read_json(PROTOCOL_DIR / "bundled.json"),
    "original": read_json(PROTOCOL_DIR / "sources.json"),
}


def json_digest(value):
    # Match fpx_common.sha256_json, including JSON whitespace and key order.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def code_digest(pins):
    # The original recovery client checks trajectory_utils at launch only.
    files = {
        name: digest
        for name, digest in pins.items()
        if name.endswith(".py") and name != "vendor/workspace/trajectory_utils.py"
    }
    return json_digest(files)


def expected_identity(track):
    pins = KITS["bundled"][track]
    bundle = BUNDLED_KIT / "test_bundle"
    if track == "recovery":
        manifest = read_json(bundle / "test_manifest.json")
        return {
            "k": RECOVERY_REPEATS,
            "horizon": RECOVERY_HORIZON,
            "manifest_sha256": pins["test_bundle/test_manifest.json"],
            "points_sha256": manifest["sha256"],
            "selected_points_sha256": json_digest(sorted(p["point_id"] for p in manifest["points"])),
        }
    return {
        "trials": NOMINAL_TRIALS,
        "max_steps": NOMINAL_HORIZON,
        "configs_sha256": pins["test_bundle/nominal_configs.json"],
        # The client records the digest of the records array, not the file.
        "validity_sha256": read_json(bundle / "nominal_validity.json")["sha256"],
        "l5_prompts_sha256": read_json(PROTOCOL_DIR / "liberox.json")["l5_prompts_sha256"],
    }
