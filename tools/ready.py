"""For `Start speakercal.bat`.

Alone: can the program start? Exit code 0: yes. 1: packages are missing or of another version. 3: it is open already.
With --start: starts it, and waits until it is open. Exit code 0: it is. 1: it ended or never came; what it said is printed.
"""
import re
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def missing(requirements: Path) -> list[str]:
    """The packages of this list that are not here in the version it names."""
    out = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([\w.-]+)==([\w.]+)", line)
        if not m:
            continue
        try:
            found = metadata.version(m[1])
        except metadata.PackageNotFoundError:
            found = None
        if found != m[2]:
            out.append(m[1])
    return out


def start(command: list[str], is_open, patience: float = 120.0, settle: float = 2.0) -> int:
    """Runs this command, which goes on by itself, and waits until `is_open()` and it has not ended within `settle` seconds."""
    said = Path(tempfile.gettempdir()) / "speakercal_start.txt"
    with open(said, "wb") as log:
        p = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    end, since = time.monotonic() + patience, None
    while time.monotonic() < end and p.poll() is None:
        since = (since or time.monotonic()) if is_open() else None
        if since is not None and time.monotonic() - since >= settle:
            return 0
        time.sleep(0.2)
    if p.returncode == 0:  # opened and closed again at once
        return 0
    print("\n" + said.read_text(encoding="utf-8", errors="replace")[-3000:])
    return 1


def main() -> int:
    sys.path.insert(0, str(ROOT))
    if sys.argv[1:2] == ["--start"]:
        from speakercal import single

        # while an AI measures, the program says so in a window of its own
        return start([str(Path(sys.executable).with_name("pythonw.exe")), "-m", "speakercal.scope_ui", *sys.argv[2:]],
                     lambda: single.held(single.WINDOW) or single.held(single.AI))
    if missing(ROOT / "requirements.txt"):
        return 1
    from speakercal import single

    return 3 if single.held(single.WINDOW) else 0


if __name__ == "__main__":
    sys.exit(main())
