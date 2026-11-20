"""One-off script: vendor a pinned mcmeta snapshot into frozen/data/raw/.

Keeps only crafting/smelting inputs we need: recipe JSONs and item tags.
Run by hand:  uv run python frozen/data/vendor.py
"""

import shutil
import tarfile
import urllib.request
from pathlib import Path

VERSION = "26.3"
TAG = f"{VERSION}-data-json"
REPO = "misode/mcmeta"
TARBALL_URL = f"https://codeload.github.com/{REPO}/tar.gz/refs/tags/{TAG}"
COMMIT_URL = f"https://api.github.com/repos/{REPO}/commits/{TAG}"

# Path prefixes inside the archive (after the top-level folder) -> output subfolder.
KEEP = {
    "data/minecraft/recipe/": "recipe",
    "data/minecraft/tags/item/": "tags/item",
}

OUT = Path(__file__).parent / "raw"


def resolve_commit() -> str:
    req = urllib.request.Request(COMMIT_URL, headers={"Accept": "application/vnd.github.sha"})
    with urllib.request.urlopen(req) as resp:
        return resp.read().decode().strip()


def main() -> None:
    commit = resolve_commit()
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {sub: 0 for sub in KEEP.values()}

    with urllib.request.urlopen(TARBALL_URL) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            inner = member.name.split("/", 1)[-1]  # drop the top-level archive folder
            for prefix, sub in KEEP.items():
                if not inner.startswith(prefix):
                    continue
                rel = inner[len(prefix):]
                if ".." in Path(rel).parts or rel.startswith("/"):
                    raise ValueError(f"unsafe path in archive: {member.name}")
                dest = OUT / sub / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tar.extractfile(member).read())
                counts[sub] += 1

    (OUT / "SOURCE").write_text(
        f"repo: https://github.com/{REPO}\ntag: {TAG}\ncommit: {commit}\n"
    )
    for sub, n in counts.items():
        print(f"{sub}: {n} files")
    print(f"commit: {commit}")


if __name__ == "__main__":
    main()
