"""The file a user double-clicks. It is not run here: it would install things and open a window."""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import ready  # noqa: E402

BAT = (ROOT / "Start speakercal.bat").read_bytes()


def test_cmd_can_read_it():
    """cmd loses its way between labels without CRLF, and shows other letters than these wrongly."""
    assert BAT.count(b"\n") == BAT.count(b"\r\n") > 100 and BAT.isascii()
    assert "*.bat -text" in (ROOT / ".gitattributes").read_text()  # so that GitHub's ZIP file has them too


def test_what_it_names_is_there():
    text = BAT.decode()
    labels = set(re.findall(r"^:(\w+)", text, re.M))
    assert set(re.findall(r"goto (\w+)", text)) | set(re.findall(r"call :(\w+)", text)) == labels
    for name in (r"speakercal\scope_ui.py", r"tools\ready.py", "requirements.txt", r"speakercal\speakercal.ico"):
        assert name in text and (ROOT / name.replace("\\", "/")).is_file()


def test_it_sees_what_is_missing(tmp_path):
    assert ready.missing(ROOT / "requirements.txt") == []
    lines = (ROOT / "requirements.txt").read_text().split()
    other = tmp_path / "requirements.txt"
    other.write_text("\n".join([*lines[1:], "numpy==0.0.1", "no-such-package==1.0"]))
    assert ready.missing(other) == ["numpy", "no-such-package"]


def test_it_waits_until_the_program_is_open(capfd):
    here = [sys.executable, "-c"]
    t0 = time.monotonic()
    assert ready.start([*here, "import time; time.sleep(4)"], lambda: time.monotonic() - t0 > 0.5, settle=0.3) == 0
    assert 0.8 <= time.monotonic() - t0 < 3.5
    assert ready.start([*here, "raise SystemExit('no such thing')"], lambda: False) == 1
    assert "no such thing" in capfd.readouterr().out
    assert ready.start([*here, "import time; time.sleep(3)"], lambda: False, patience=0.5) == 1
