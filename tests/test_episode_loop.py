"""The whole loop, run through the command line: init, collect, brief, check, render.

The other tests cover each piece. This one covers what the steps hand to each other
(`selected.json`, `brief.md`, `script.md`, `state/`), so a change in one that the next
does not expect fails here. Feeds come from a local server and the voice is a tone.
"""

from __future__ import annotations

import json
import sys
import threading
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import agentpodcast
import audio
import core
from helpers import needs_ffmpeg, script

FIXTURES = Path(__file__).parent / "fixtures"
EDITION = "2026-11-25"
NEXT_EDITION = "2026-11-26"

# Stands in for a TTS command: one second of tone, and a log of what it was told to say.
FAKE_TTS = """
import math, struct, sys, wave
with open(sys.argv[2], "a", encoding="utf-8") as log:
    log.write(sys.stdin.buffer.read().decode("utf-8") + "\\n")
with wave.open(sys.argv[1], "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(24000)
    out.writeframes(b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * n / 24000))) for n in range(24000)
    ))
"""


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture()
def feeds():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(FIXTURES)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def clock(monkeypatch):
    """A clock the test moves by hand, for the feeds' fixed dates."""

    class Clock(datetime):
        current = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(agentpodcast, "datetime", Clock)
    monkeypatch.setattr(core, "datetime", Clock)
    return Clock


def write_config(home: Path, feeds: str, spoken: Path) -> None:
    tts = home / "fake_tts.py"
    tts.write_text(FAKE_TTS, encoding="utf-8")
    show = {
        "show": {"title": "Loop Show", "target_words": 20},
        "edition": {"target_stories": 3, "max_per_source": 2},
        "hosts": [{"name": "Ana", "voice": "a"}, {"name": "Bo", "voice": "b"}],
        "topics": {"world": {"weight": 1.2}, "tech": {"weight": 1.0}},
        "audio": {
            "provider": "command",
            "command": [sys.executable, str(tts), "{out}", str(spoken)],
            "line_pause_ms": 100,
            "block_pause_ms": 200,
        },
    }
    sources = [
        {"id": "world", "name": "World Desk", "url": f"{feeds}/feed_world.xml", "topic": "world"},
        {"id": "tech", "name": "Tech Desk", "url": f"{feeds}/feed_tech.xml", "topic": "tech"},
    ]
    # JSON is valid YAML, and it escapes Windows paths.
    (home / "config" / "show.yaml").write_text(json.dumps(show), encoding="utf-8")
    (home / "config" / "sources.yaml").write_text(json.dumps({"sources": sources}), encoding="utf-8")


def probe(mp3: Path) -> dict:
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags", "-of", "json", str(mp3)]
    return json.loads(audio.run(command).stdout)["format"]


@needs_ffmpeg()
def test_an_episode_from_the_feeds_to_the_mp3(tmp_path, feeds, clock):
    home, spoken = tmp_path / "show", tmp_path / "spoken.txt"

    def run(*args) -> None:
        assert agentpodcast.main([*map(str, args), "--home", str(home)]) == 0

    def collect(edition: str) -> list[dict]:
        run("collect", "--date", edition)
        return json.loads((home / "data" / edition / "selected.json").read_text(encoding="utf-8"))["selected"]

    run("init")
    write_config(home, feeds, spoken)

    # The bridge is in both feeds and counts as one story; the old item is out of the window.
    stories = collect(EDITION)
    assert {story["title"]: len(story["links"]) for story in stories} == {
        "City council approves the new harbour bridge": 2,
        "Museum reopens after a decade of repairs": 1,
        "Open source painting app adds layers": 1,
    }

    run("brief")
    edition_dir = home / "data" / EDITION
    brief = (edition_dir / "brief.md").read_text(encoding="utf-8")
    assert all(story["title"] in brief and story["url"] in brief for story in stories)

    # What the agent does: write the script with the ids of the selection.
    ids = {story["url"]: number for number, story in enumerate(stories, 1)}
    bridge, layers = ids["https://world.example/bridge"], ids["https://tech.example/layers"]
    script_path = edition_dir / "script.md"
    script_path.write_text(
        script(
            "## 01 · The bridge\n"
            "ANA: The new bridge will cost 40 million euros.\n"
            "BO: And it opens in 2029.\n"
            f"[Sources: {bridge}]\n\n"
            "## 02 · Layers\n"
            "ANA: A painting app is 25% faster.\n"
            "BO: Even on old laptops.\n"
            f"[Sources: {layers}]\n",
            subtitle="A bridge and a brush",
            edition=EDITION,
        ),
        encoding="utf-8",
    )
    run("check", script_path, "--strict")
    run("render", script_path)

    assert spoken.read_text(encoding="utf-8").splitlines() == [
        "The new bridge will cost 40 million euros.",
        "And it opens in 2029.",
        "A painting app is 25% faster.",
        "Even on old laptops.",
    ]
    episode = probe(home / "output" / f"{EDITION}.mp3")
    # Four lines of one second and short pauses: a missing line would not fit the margin.
    assert float(episode["duration"]) == pytest.approx(4.5, abs=0.3)
    tags = {key.lower(): value for key, value in episode["tags"].items()}
    assert tags["title"] == "Loop Show #1 · A bridge and a brush"
    assert (tags["artist"], tags["album"], tags["track"], tags["date"]) == ("Ana, Bo", "Loop Show", "1", EDITION)

    listed = (edition_dir / "sources.md").read_text(encoding="utf-8")
    assert "https://world.example/bridge" in listed and "https://tech.example/layers" in listed
    assert "https://world.example/museum" not in listed
    assert core.load_ledger(home) == {EDITION: 1}

    # The next episode does not repeat what this one cited, from either feed.
    clock.current += timedelta(hours=12)
    assert [story["url"] for story in collect(NEXT_EDITION)] == ["https://world.example/museum"]
