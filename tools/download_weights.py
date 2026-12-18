"""Download independently named checkpoints; preserve existing files."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["modules", "detectors", "all"], default="modules")
    parser.add_argument("--verify-only", action="store_true")
    cli = parser.parse_args()
    links = json.loads((ROOT / "download_links.json").read_text())
    for relative, spec in links.items():
        if cli.group != "all" and spec["group"] != cli.group:
            continue
        import sys
        sys.path.insert(0, str(ROOT))
        from project_paths import resource
        kind, name = relative.split("/", 1)
        path = Path(resource(kind, name))
        if not path.exists():
            if cli.verify_only:
                raise FileNotFoundError(path)
            import gdown
            path.parent.mkdir(parents=True, exist_ok=True)
            result = gdown.download(spec["url"], str(path), fuzzy=True)
            if not result:
                raise RuntimeError("Download failed; check Drive access: " + spec["url"])
        if "sha256" in spec:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != spec["sha256"]:
                raise RuntimeError("SHA-256 mismatch: " + str(path))
        print("OK", relative, path.stat().st_size)

if __name__ == "__main__":
    main()
