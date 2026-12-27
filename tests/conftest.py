import pytest

import clips


@pytest.fixture(scope="session")
def shots(tmp_path_factory):
    d = tmp_path_factory.mktemp("shots")
    return clips.write(d / "shots.mp4", clips.three_shots(), audio=clips.clicks(4.5, clips.HITS))
