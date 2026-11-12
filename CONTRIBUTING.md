# Contributing

Use Python 3.10 or newer on Linux. Install `python -m pip install -e '.[dev]'`,
then run `playwright install chromium` and `python -m pytest -q`.
Unit, isolated CPU lifecycle, HTTP and headless browser checks run without real
GPU jobs or remote writes. `scripts/capture_demo.py` generates synthetic screenshots.

Keep deployment facts and credentials outside the repository. Add behavior tests
for admission or recovery changes, preserve schema compatibility, and keep numeric
thresholds in policy. Do not weaken hard limits to make a fixture pass. UI changes
need desktop/mobile and both language/theme checks. Run a secret scanner and your
private deployment denylist on both the release tree and Git history before sharing.
