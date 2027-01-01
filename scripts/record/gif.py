"""Pictures of a page to a GIF, with ffmpeg."""
import subprocess
import tempfile
from pathlib import Path


def save(frames, path, cover=None, at=(0, 0), width=None):
    """`frames` are (PNG, milliseconds). `cover` is a larger PNG with a hole that shows them, `at` where the hole is. `width` is that of the GIF, if it is to be smaller."""
    with tempfile.TemporaryDirectory() as folder:
        folder, listed = Path(folder), ["ffconcat version 1.0"]
        for i, (png, ms) in enumerate(frames):
            (folder / f"{i}.png").write_bytes(png)
            listed += [f"file {i}.png", f"duration {ms / 1000:.3f}"]
        (folder / "list.txt").write_text("\n".join([*listed, f"file {len(frames) - 1}.png"]) + "\n")       # or ffmpeg forgets how long the last one stays
        inputs, scene = ["-i", folder / "list.txt"], "[0]null"
        if cover:
            (folder / "cover.png").write_bytes(cover)
            inputs += ["-i", folder / "cover.png"]
            size = ":".join(str(int.from_bytes(cover[k:k + 4], "big")) for k in (16, 20))
            scene = f"[0]pad={size}:{at[0]}:{at[1]}[padded];[padded][1]overlay"
        if width:
            scene += f",scale={width}:-1:flags=lanczos"
        colors = "split[a][b];[a]palettegen=max_colors=256:stats_mode=full[colors];[b][colors]paletteuse=dither=none:diff_mode=rectangle"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", f"{scene},{colors}", "-fps_mode", "vfr", "-loop", "0", path], check=True)
    print(f"{path.name}: {sum(ms for _, ms in frames) / 1000:.0f} s, {path.stat().st_size / 1e6:.1f} MB", flush=True)
