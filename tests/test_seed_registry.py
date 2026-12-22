"""Seed registry: test ranges are used once, only after their freeze, and never by validation."""
import json

import pytest

from visor import seeds
from visor.seeds import SeedError, checkout, guard_validation, in_checked_out, load


@pytest.fixture()
def reg(tmp_path):
    return tmp_path / "reg.json"


def test_defaults_cover_every_v4_test_range(reg):
    r = load(reg)
    for s in (900000, 950001, 970000, 980000, 985000, 995000, 996110, 995200, 997000, 999000):
        assert any(x.used for x in seeds.test_ranges_of(s, r)), s
    for s in (850000, 960000, 965000, 990000, 1050000, 600000):
        assert not seeds.test_ranges_of(s, r), s


def test_validation_guard(reg):
    guard_validation([1050000, 1050010, 850003], reg)
    with pytest.raises(SeedError):
        guard_validation([1050000, 1100000], reg)            # v5 test range, not yet used
    with pytest.raises(SeedError):
        guard_validation([995205], reg)                       # used v4 test range


def test_checkout_needs_freeze_and_happens_once(reg, tmp_path):
    with pytest.raises(SeedError, match="freeze"):
        checkout("v5_test_official", "test", reg, root=tmp_path)
    (tmp_path / "results" / "v5").mkdir(parents=True)
    (tmp_path / "results" / "v5" / "freeze.json").write_text("{}")
    r = checkout("v5_test_official", "test", reg, root=tmp_path)
    assert r.used and 1100000 in r
    in_checked_out([1100000, 1100990], "v5_test_official", reg)
    with pytest.raises(SeedError, match="already used"):
        checkout("v5_test_official", "again", reg, root=tmp_path)
    assert json.loads(reg.read_text())["ranges"]          # persisted
    with pytest.raises(SeedError):
        checkout("v5_val", "x", reg, root=tmp_path)           # validation ranges are not checked out
    with pytest.raises(SeedError):
        checkout("v4_test", "x", reg, root=tmp_path)          # history: used
    with pytest.raises(SeedError):
        in_checked_out([1150000], "v5_test_disturb", reg)


def test_repo_registry_is_valid():
    r = load()
    assert "v5_test_official" in r and r["v4_test"].used
