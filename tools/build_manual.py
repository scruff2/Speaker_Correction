"""Build the single-file user manual by embedding the images as data URIs.

    python tools/build_manual.py

Reads docs/manual_src.html and docs/images/*.png, writes
"speakercal User Manual.html" in the project folder.
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "manual_src.html"
OUT = ROOT / "speakercal User Manual.html"


def main() -> int:
    html = SRC.read_text(encoding="utf-8")
    missing: list[str] = []

    def embed(match: re.Match) -> str:
        rel = match.group(1)
        path = SRC.parent / rel
        if not path.exists():
            missing.append(rel)
            return match.group(0)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{data}"'

    out, count = re.subn(r'src="(images/[^"]+\.png)"', embed, html)
    if missing:
        print("Missing images:", ", ".join(missing))
        return 1
    OUT.write_text(out, encoding="utf-8")
    print(f"{OUT.name}: {count} images embedded, {OUT.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
