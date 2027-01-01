"""Records the GIFs and takes the screenshots of the README: `python3 scripts/record [NAME…]`.

What they show comes from a real Hub, solver, agents, CLI, MCP server and dashboard, which run here as
`x-sched demo --live`. Only the GPUs are emulated. waste-guard.gif shows the invented cluster of `x-sched demo`.

Needs Chrome and ffmpeg, and takes a few minutes.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path += [str(REPO), str(REPO / "scripts")]

import agent      # noqa: E402
import chrome     # noqa: E402
import dashboard  # noqa: E402
import lab        # noqa: E402
import terminal   # noqa: E402

DEMOS, SCREENSHOTS = REPO / "docs" / "demos", REPO / "docs" / "screenshots"
OF_THE_LAB = {
    "terminal": lambda page, lab: terminal.record(page, lab, DEMOS / "terminal.gif"),
    "agent": lambda page, lab: agent.record(page, lab, DEMOS / "agent.gif"),
    "dashboard": lambda page, lab: dashboard.record_burst(page, lab, DEMOS / "dashboard.gif"),
    "lending": lambda page, lab: dashboard.record_lending(page, lab, DEMOS / "lending.gif"),
    "screenshots": lambda page, lab: dashboard.take_screenshots(page, lab, SCREENSHOTS),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known = ["waste-guard", *OF_THE_LAB]
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"one of: {', '.join(known)} (default: all)")
    names = parser.parse_args().names or known
    if unknown := [name for name in names if name not in known]:
        parser.error(f"there is no {unknown[0]}")
    with chrome.Chrome() as page:
        if "waste-guard" in names:
            dashboard.record_guard(page, DEMOS / "waste-guard.gif")
        if wanted := [record for name, record in OF_THE_LAB.items() if name in names]:
            with lab.started() as running:
                page.open(running.link)
                for record in wanted:
                    record(page, running)
        if page.errors:
            sys.exit("Errors on the page:\n" + "\n".join(page.errors))


if __name__ == "__main__":
    main()
