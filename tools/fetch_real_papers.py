"""Download the real papers the evaluation uses. They aren't ours to redistribute, so they stay out of git."""

import hashlib
import sys
import time
from pathlib import Path

from credcheck.engine import net

PAPERS = {
    "1512.03385": "1e0651b6810ecba34a3dbc5b5b0209226f889004607c1f203540a48d64e5a93a",
    "2404.04824": "e0fc432c140d3298d03f8a207c0d4f5082c1952a6a809b1d307207db7eb916bc",
    "2409.15374": "3695e26e7fe8b43970966b23c334753498faf2aab5c5871f706ea15043f1b3a9",
    "1710.09412": "bd732bc08024198e0c87b8e1c57e3e18fe49279084a0431479f718772b062385",
}
FOLDER = Path(__file__).resolve().parent.parent / "eval" / "papers" / "real"


def main() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for arxiv_id, expected in PAPERS.items():
        path = FOLDER / f"{arxiv_id}.pdf"
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            path.write_bytes(net.get(f"https://arxiv.org/pdf/{arxiv_id}v1", max_bytes=40_000_000).content)
            time.sleep(3)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            print(f"{arxiv_id}: not the file the case was written for")
            return 1
        print(f"{arxiv_id}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
