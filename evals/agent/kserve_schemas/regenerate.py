"""Reproduce the schema fixtures from the pinned upstream KServe CRDs."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

RELEASE = "v0.15.2"
CRD_DIR = "config/crd/full"
SCHEMAS = {
    "inferenceservices": (
        "v1beta1",
        "43bcb3aef9c6308135ef122f48800230058b710eae98c26ff03da29940525e4e",
    ),
    "servingruntimes": (
        "v1alpha1",
        "361eb7b56c3335e114cec9edc22ca1b40029cf0d487dad5a366baccaf3c66cd6",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crd_directory", type=Path, help="Local KServe config/crd/full directory")
    parser.add_argument("--check", action="store_true", help="Verify without rewriting fixtures")
    args = parser.parse_args()
    for resource, (version, expected_hash) in SCHEMAS.items():
        name = f"serving.kserve.io_{resource}.yaml"
        source = args.crd_directory / name
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            parser.error(f"Unexpected SHA-256 for {source}")
        crd = yaml.safe_load(raw)["spec"]
        schema = next(
            item["schema"]["openAPIV3Schema"] for item in crd["versions"] if item["name"] == version
        )
        fixture = {
            "api_version": f"{crd['group']}/{version}",
            "kind": crd["names"]["kind"],
            "release": RELEASE,
            "schema": schema,
            "source": f"https://raw.githubusercontent.com/kserve/kserve/{RELEASE}/{CRD_DIR}/{name}",
        }
        content = (json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n").encode()
        destination = Path(__file__).with_name(f"{resource}.json")
        if args.check:
            if destination.read_bytes() != content:
                parser.error(f"Fixture differs from the upstream schema: {destination}")
        else:
            destination.write_bytes(content)


if __name__ == "__main__":
    main()
