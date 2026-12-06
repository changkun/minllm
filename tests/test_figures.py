import filecmp
import os
import subprocess
import sys

import pytest

# The figures of the notes are drawn by scripts/make_figures.py from the logs in
# runs/: the English set into docs/figures, and with --lang zh the same figures in
# Chinese into docs/zh/figures. Both sets are committed, so drawn again, each must
# come out byte for byte as it is. The Chinese run also stops on a string that has
# no Chinese and on an entry of its table that no figure prints.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("lang, folder", [("en", "docs/figures"), ("zh", "docs/zh/figures")])
def test_figures_as_committed(tmp_path, lang, folder):
    option = [] if lang == "en" else ["--lang", lang]
    run = subprocess.run([sys.executable, "scripts/make_figures.py", *option, "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    committed = os.path.join(ROOT, folder)
    names = sorted(name for name in os.listdir(committed) if name.endswith(".svg"))
    assert sorted(os.listdir(tmp_path)) == names
    _, differ, missing = filecmp.cmpfiles(tmp_path, committed, names, shallow=False)
    assert not differ and not missing, f"drawn differently: {differ + missing}"
