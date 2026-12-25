"""Install/uninstall the R79 native tool on a pinned editable POSIX checkout."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
PATCH = HERE / "native.patch"
PIN = "435df0cf4f1c0c915777a4ebeaaa78f32b8bbbfc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbench", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    wb = args.workbench.resolve(strict=True)
    def git(*args, check=True):
        return sp.run(["git", "-C", str(wb), *args], text=True, capture_output=True, check=check)

    if (Path(git("rev-parse", "--show-toplevel").stdout.strip()).resolve() != wb or
            git("rev-parse", "HEAD").stdout.strip() != PIN):
        sys.exit("Select the Workbench repository at " + PIN)
    dest = wb / "intr_wrkbnch" / "tools" / "r79.py"
    if dest.parent.resolve() != dest.parent:
        sys.exit("Refusing to follow a redirected plugin directory.")
    src = HERE / "r79.py"
    linked = dest.is_symlink() and dest.resolve() == src
    if not linked and (dest.is_symlink() or dest.exists()):
        sys.exit("An unrelated r79.py already exists. No files changed.")
    reverse = git("apply", "--reverse", "--check", str(PATCH), check=False).returncode == 0
    clean = git("apply", "--check", str(PATCH), check=False).returncode == 0
    if reverse == clean or linked != reverse:
        sys.exit("Mixed patch state or local edit. Inspect git diff. No changes made.")
    if not args.remove:
        sp.run([sys.executable, "-I", "-B", str(HERE / "verify.py")], check=True)
    print("R79 is installed." if linked else "R79 is absent. Patch applies cleanly.")
    if args.check or args.remove != linked:
        return
    if args.remove:
        git("apply", "--reverse", str(PATCH))
        try:
            dest.unlink()
        except OSError:
            git("apply", str(PATCH))
            raise
    else:
        dest.symlink_to(os.path.relpath(src, dest.parent))
        try:
            git("apply", str(PATCH))
        except Exception:
            dest.unlink()
            raise
    print("Removed." if args.remove else "Installed. Restart Workbench and open /ui?tool=r79")


if __name__ == "__main__":
    main()
