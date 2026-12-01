import asyncio
import contextlib
import logging
import socket
import threading
import time

from core.actor import SourceActor
from core.models import Album, Artist, Source, TlTrack, Track
from core.types import PlaybackState

logger = logging.getLogger(__name__)


class MpdClient:
    """Minimal MPD protocol client — stdlib socket only, no python-mpd2.

    Speaks just enough of the protocol for source watching: the connection
    banner, `idle player` (blocks until the player subsystem changes),
    `status` and `currentsong` (key: value responses terminated by OK).
    """

    def __init__(self, host: str, port: int, timeout: int = 10):
        self._host = host
        self._port = port
        self._timeout = timeout
        self._sock: socket.socket | None = None
        self._file = None

    def _require_sock(self) -> socket.socket:
        if self._sock is None:
            raise ConnectionError("MPD client is not connected")
        return self._sock

    def _require_file(self):
        if self._file is None:
            raise ConnectionError("MPD client is not connected")
        return self._file

    def connect(self):
        self.close()
        self._sock = socket.create_connection(
            (self._host, self._port), timeout=self._timeout
        )
        self._file = self._sock.makefile("r", encoding="utf-8", errors="replace")
        banner = self._file.readline()
        if not banner.startswith("OK MPD"):
            self.close()
            raise ConnectionError(f"Unexpected MPD banner: {banner!r}")
        # `idle` blocks for as long as nothing changes — no read timeout.
        self._sock.settimeout(None)

    def close(self):
        # shutdown() first: it wakes a reader blocked in recv on another
        # thread — closing the buffered file without it deadlocks on the
        # reader's internal lock.
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.shutdown(socket.SHUT_RDWR)
        for closer in (self._file, self._sock):
            try:
                if closer is not None:
                    closer.close()
            except OSError:
                pass
        self._file = None
        self._sock = None

    def _read_pairs(self) -> dict:
        """Read key: value lines until OK; repeated keys become lists."""
        pairs = {}
        for line in self._require_file():
            line = line.rstrip("\n")
            if line == "OK":
                return pairs
            if line.startswith("ACK"):
                raise RuntimeError(f"MPD error: {line}")
            if ": " in line:
                key, value = line.split(": ", 1)
                if key in pairs:
                    prev = pairs[key]
                    if isinstance(prev, list):
                        prev.append(value)
                    else:
                        pairs[key] = [prev, value]
                else:
                    pairs[key] = value
        raise ConnectionError("MPD closed the connection")

    def command(self, cmd: str) -> dict:
        self._require_sock().sendall(cmd.encode() + b"\n")
        return self._read_pairs()

    def idle_player(self) -> list:
        """Block until the player subsystem changes; return changed names."""
        self._require_sock().sendall(b"idle player\n")
        changed = []
        for line in self._require_file():
            line = line.rstrip("\n")
            if line == "OK":
                return changed
            if line.startswith("ACK"):
                raise RuntimeError(f"MPD error: {line}")
            if line.startswith("changed: "):
                changed.append(line.split(": ", 1)[1])
        raise ConnectionError("MPD closed the connection")


class DlnaExtension(SourceActor):
    def __init__(self, name, core, db, config):
        super().__init__()
        self._name = name
        self._core = core
        self._db = db
        self._config = config
        self._mpd_host = self._config[self._name].get("mpd_host", "127.0.0.1")
        self._mpd_port = int(self._config[self._name].get("mpd_port", 6600))
        self._restore_previous = bool(
            self._config[self._name].get("restore_previous_source", True)
        )
        self._source = Source(
            name="DLNA",
            uri=self._name,
            index=15,
            enabled=False,
            controls=[],
            state={"connected": False},
        )
        self._track = Track()
        self._source_active = False
        self._previous_source = None
        self._mpd = None
        self._mpd_state = None
        self._sample_rate = 44100
        self._watcher = None
        self._running = False
        self._timer = None
        self._timer_running = False
        self._timer_paused = True
        self._elapsed_timer_count = 0
        self._loop = None

    # --- lifecycle -------------------------------------------------------

    async def on_start(self):
        self._loop = asyncio.get_running_loop()
        self._probe()
        self._running = True
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._watcher.start()
        logger.info("Started")

    async def on_event(self, message):
        pass

    async def on_stop(self):
        self._running = False
        self._stop_timer()
        if self._mpd is not None:
            self._mpd.close()  # unblocks a pending `idle`
        if self._watcher is not None and self._watcher.is_alive():
            self._watcher.join(timeout=5)
        logger.info("Stopped")

    async def on_stop_service(self):
        await self._core.request("playback.clear")
        self._source_active = False
        self._previous_source = None
        self._stop_timer()
        logger.info("Stopped service")
        return True

    async def on_start_service(self):
        self._source_active = True
        logger.info("Starting service")
        await self._core.request(
            "dsp.set_capture_device",
            samplerate=self._sample_rate,
            ext=self._name,
        )
        return self._source

    async def on_start_stream(self):
        # The core calls {uri}.start_stream after start_service; mpd and
        # upmpdcli are unmanaged systemd services, so there is nothing to
        # spawn — the watcher already follows MPD state.
        logger.debug("Start stream (no-op, MPD is unmanaged)")

    # --- MPD watcher (daemon thread) --------------------------------------

    def _probe(self):
        """One-shot availability check; the watcher keeps retrying after."""
        try:
            probe = MpdClient(self._mpd_host, self._mpd_port)
            probe.connect()
            probe.close()
            self._source.enabled = True
        except OSError as e:
            self._source.enabled = False
            logger.warning(f"MPD not reachable on {self._mpd_host}:{self._mpd_port}: {e}")

    def _watch(self):
        backoff = 1
        while self._running:
            try:
                mpd = MpdClient(self._mpd_host, self._mpd_port)
                mpd.connect()
                self._mpd = mpd
                backoff = 1
                self._on_mpd_connected(mpd)
                while self._running:
                    mpd.idle_player()
                    self._sync_state(mpd)
            except (OSError, ConnectionError, RuntimeError) as e:
                if self._running:
                    logger.debug(f"MPD connection lost: {e}")
                self._on_mpd_disconnected()
            finally:
                if self._mpd is not None:
                    self._mpd.close()
            if self._running:
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

    def _on_mpd_connected(self, mpd: MpdClient):
        logger.info(f"Connected to MPD on {self._mpd_host}:{self._mpd_port}")
        self._source.enabled = True
        if self._source.state is not None:
            self._source.state.connected = True
        self._mpd_state = None
        if self._source_active:
            self._core._request("source.update_source", source=self._source)
        # Catch up on whatever is already playing.
        self._sync_state(mpd)

    def _on_mpd_disconnected(self):
        self._stop_timer()
        self._mpd_state = None
        was_connected = (
            self._source.state.connected if self._source.state is not None else False
        )
        if self._source.state is not None:
            self._source.state.connected = False
        if was_connected and self._source_active:
            self._core._request(
                "playback.set_state", state=PlaybackState.STOPPED
            )
            self._core._request("source.update_source", source=self._source)

    def _sync_state(self, mpd: MpdClient):
        """Read status + currentsong and apply transitions/metadata."""
        status = mpd.command("status")
        state = status.get("state")

        audio = status.get("audio")  # e.g. "44100:16:2"
        if audio:
            parts = audio.split(":")
            if parts and parts[0].isdigit():
                self._sample_rate = int(parts[0])
                self._track = self._track.copy(
                    update={
                        "sample_rate": int(parts[0]),
                        "bit_depth": parts[1] if len(parts) > 1 else None,
                        "channels": (
                            int(parts[2])
                            if len(parts) > 2 and parts[2].isdigit()
                            else None
                        ),
                    }
                )

        if "elapsed" in status:
            with contextlib.suppress(ValueError):
                self._elapsed_timer_count = int(float(status["elapsed"]))

        if state == "play":
            if self._mpd_state != "play":
                # Select the source first so the metadata push below is
                # not dropped by the _source_active guard.
                self._on_play_started()
            song = mpd.command("currentsong")
            self._apply_song(song, status)
            self._resume_timer()
            if self._source_active:
                self._core._request(
                    "playback.set_state", state=PlaybackState.PLAYING
                )
                self._core._request(
                    "playback.set_time_position",
                    position_ms=self._elapsed_timer_count * 1000,
                )
        elif state == "pause":
            self._pause_timer()
            if self._mpd_state != "pause" and self._source_active:
                self._core._request(
                    "playback.set_state", state=PlaybackState.PAUSED
                )
        elif state == "stop":
            self._pause_timer()
            # Push STOPPED while still the active source, then restore.
            if self._source_active:
                self._core._request(
                    "playback.set_state", state=PlaybackState.STOPPED
                )
            if self._mpd_state not in (None, "stop"):
                self._on_play_stopped()

        self._mpd_state = state

    def _apply_song(self, song: dict, status: dict):
        def _first(value):
            return value[0] if isinstance(value, list) else value

        title = _first(song.get("Title")) or _first(song.get("Name"))
        artist = _first(song.get("Artist"))
        album = _first(song.get("Album"))
        length_ms = None
        for key in ("duration", "Time"):
            raw = status.get(key) or song.get(key)
            if raw:
                with contextlib.suppress(ValueError):
                    length_ms = int(float(raw) * 1000)
                    break

        if title:
            self._track = self._track.copy(update={"name": title})
        if artist:
            self._track = self._track.copy(
                update={"artists": frozenset([Artist(name=artist)])}
            )
        if album:
            self._track = self._track.copy(update={"album": Album(name=album)})
        if length_ms is not None:
            self._track = self._track.copy(update={"length": length_ms})

        if self._source_active:
            self._core._request(
                "playback.set_metadata",
                tl_track=TlTrack(tlid=0, track=self._track),
            )

    def _on_play_started(self):
        """MPD transitioned into play: make DLNA the selected source."""
        if self._source_active or self._loop is None:
            return
        try:
            current = asyncio.run_coroutine_threadsafe(
                self._core.request("source.get"), self._loop
            ).result(timeout=5)
        except Exception as e:
            logger.error(f"source.get failed: {e}")
            return

        current_uri = getattr(current, "uri", None)
        if current_uri == self._name:
            return  # already selected manually

        self._previous_source = current_uri
        logger.info(f"Cast started, switching source (was: {current_uri})")
        try:
            # 30s: start_service blocks ~10s on dsp.set_capture_device
            # waiting for a snapserver restart on some boxes.
            asyncio.run_coroutine_threadsafe(
                self._core.request("source.set", uri=self._name), self._loop
            ).result(timeout=30)
        except TimeoutError:
            # Non-fatal: the switch may still complete after we stop waiting.
            logger.warning("source.set(dlna) timed out; switch may still complete")
        except Exception as e:
            logger.error(f"source.set failed: {e}")

    def _on_play_stopped(self):
        """MPD stopped: hand the source back to whatever was playing before."""
        if not self._restore_previous or not self._previous_source:
            return
        if self._loop is None:
            return
        previous = self._previous_source
        logger.info(f"Cast stopped, restoring source: {previous}")
        try:
            asyncio.run_coroutine_threadsafe(
                self._core.request("source.set", uri=previous), self._loop
            ).result(timeout=30)
        except TimeoutError:
            logger.warning(
                f"source.set({previous}) timed out; switch may still complete"
            )
        except Exception as e:
            logger.error(f"source.set({previous}) failed: {e}")
        self._previous_source = None

    # --- elapsed ticker (mirrors shairportsync) ----------------------------

    def _pause_timer(self):
        self._timer_paused = True

    def _resume_timer(self):
        if self._timer is None or not self._timer.is_alive():
            self._start_timer()
        self._timer_paused = False

    def _stop_timer(self):
        self._timer_running = False
        self._timer_paused = True
        self._elapsed_timer_count = 0
        if self._timer and self._timer.is_alive():
            self._timer.join(timeout=2)
        self._timer = None

    def _start_timer(self):
        self._timer_running = True
        self._timer_paused = False
        self._timer = threading.Thread(target=self._elapsed_timer, daemon=True)
        self._timer.start()

    def _elapsed_timer(self):
        """Set track position every second."""
        while self._timer_running:
            if not self._timer_paused:
                self._elapsed_timer_count += 1
                if self._source_active:
                    self._core._request(
                        "playback.set_time_position",
                        position_ms=int(self._elapsed_timer_count * 1000),
                    )
                time.sleep(1)
            else:
                time.sleep(0.1)
