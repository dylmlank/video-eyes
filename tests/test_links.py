import functools
import http.server
import threading

import pytest

from video_eyes import media


@pytest.fixture
def site(shots):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(shots.parent)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_link_opens_and_is_kept_for_next_time(site, tmp_path, monkeypatch):
    monkeypatch.setattr(media, "CACHE", tmp_path)
    m = media.open_source(f"{site}/shots.mp4")
    assert m.duration == pytest.approx(4.5, abs=0.1) and m.has_audio
    monkeypatch.setattr(media, "_run", None)  # a second download would now blow up
    monkeypatch.setattr(media, "_probe", lambda p, title: p)
    assert str(media.open_source(f"{site}/shots.mp4")) == m.path


@pytest.mark.parametrize("path,words", [("/nothing.mp4", "download"), ("/", "download")])
def test_bad_link_says_so(site, tmp_path, monkeypatch, path, words):
    monkeypatch.setattr(media, "CACHE", tmp_path)
    with pytest.raises(media.VideoError, match=words):
        media.open_source(site + path)


@pytest.mark.parametrize("bad", ["ftp://a.b/c.mp4", "--exec=calc", "file:///C:/x.mp4"])
def test_only_web_links_and_files(bad):
    with pytest.raises(media.VideoError):
        media.open_source(bad)
