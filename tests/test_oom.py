import json

import pytest

from deep_image_matching.utils.oom import OomReport, is_oom, oom_guard


def test_is_oom() -> None:
    assert is_oom(MemoryError())
    assert is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not is_oom(ValueError("bad value"))


def test_skip_records_failure(tmp_path) -> None:
    report = OomReport()
    with oom_guard(
        "matching", "a-b", {"quality": "HIGH"}, on_oom="skip", report=report
    ):
        raise MemoryError("boom")
    assert [f.item for f in report.failures] == ["a-b"]
    report.save(tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())[0]["step"] == "matching"


def test_raise_and_non_oom() -> None:
    with pytest.raises(MemoryError):
        with oom_guard("extraction", "img", on_oom="raise"):
            raise MemoryError()
    with pytest.raises(ValueError):
        with oom_guard("extraction", "img"):
            raise ValueError()
