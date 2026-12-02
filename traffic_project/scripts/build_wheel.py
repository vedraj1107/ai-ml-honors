import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "traffic_audit"
DIST = ROOT / "dist"


def run(cmd, cwd=None):
    print("$", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def build_wheel():
    DIST.mkdir(exist_ok=True)
    for old in DIST.glob("traffic_audit-*.whl"):
        old.unlink()
    run([sys.executable, "-m", "build", "--wheel", "--outdir", str(DIST)], cwd=PKG)
    return next(DIST.glob("traffic_audit-*.whl"))


def install_wheel(wheel):
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(wheel)])


def check_import():
    # run from a temp folder so nothing in the repo can shadow the installed package
    code = "import traffic_audit; print(traffic_audit.__file__)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tempfile.gettempdir(), capture_output=True, text=True, check=True,
    ).stdout.strip()
    print("traffic_audit.__file__ =", out)
    if "site-packages" not in out:
        raise SystemExit("import did not come from site-packages")
    return out


if __name__ == "__main__":
    wheel = build_wheel()
    print("built", wheel)
    install_wheel(wheel)
    check_import()