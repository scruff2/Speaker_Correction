"""The tests never use the settings, or the microphone calibration, of whoever runs them."""
import tempfile
from pathlib import Path

import pytest

from speakercal import ui_common

_folder = tempfile.TemporaryDirectory(prefix="speakercal_tests_", ignore_cleanup_errors=True)
ui_common.SETTINGS = Path(_folder.name) / "settings.json"


@pytest.fixture(scope="session", autouse=True)
def made_up_calibration(tmp_path_factory):
    """Every test sees the same two made-up UMIK-1 files, and never those of whoever runs it."""
    from speakercal import mic_cal
    from test_mic_cal import write_minidsp

    folder = tmp_path_factory.mktemp("Microphone")
    write_minidsp(folder / "7000001.txt")
    write_minidsp(folder / "7000001_90deg.txt", -3.0, ['"Auto-generated 90-degree calibration file"'])
    with pytest.MonkeyPatch.context() as m:
        m.setattr(mic_cal, "MIC_DIR", folder)
        yield folder
