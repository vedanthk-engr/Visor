"""Arm port and cameras: recognised by themselves, overruled by the operator, never another device silently."""
from types import SimpleNamespace as N

import pytest
import yaml

from visor.hw import arm_reader as A
from visor.hw import devices as D
from visor.hw import dshow

BOARD, OTHER = 0x1A86, 0x2341


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A laptop with an own camera, both robot cameras and the servo board."""
    monkeypatch.setenv("VISOR_DEVICES", str(tmp_path / "devices.yaml"))
    monkeypatch.delenv("VISOR_ARM", raising=False)
    r = N(cams=["Laptop HD", "GENERAL WEBCAM", "Innomaker"], ports=[("COM7", BOARD)], hw=dict(port="COM3", cameras=str(tmp_path / "cameras.yaml")))
    (tmp_path / "cameras.yaml").write_text(yaml.safe_dump(dict(
        overhead=dict(index=0, device="GENERAL WEBCAM", exposure=-4.0), wrist=dict(index=1, device="Innomaker", exposure=-6.0))), encoding="utf-8")
    monkeypatch.setattr(dshow, "names", lambda: list(r.cams))
    from serial.tools import list_ports
    monkeypatch.setattr(list_ports, "comports", lambda: [N(device=d, vid=v, description=f"Serial ({d})") for d, v in r.ports])
    return r


def test_everything_is_recognised(rig):
    o = D.overview(rig.hw)
    assert o["port"]["device"] == "COM7" and o["overhead"]["index"] == 1 and o["wrist"]["index"] == 2       # not the saved COM3, 0, 1
    assert o["ports"][0]["board"] and not o["same"] and not D.choice_file().exists()


def test_choice_wins_and_auto_goes_back(rig):
    rig.ports.append(("COM9", BOARD))
    o = D.choose(rig.hw, dict(port="COM9", overhead=2, wrist=1))
    assert (o["port"]["device"], o["overhead"]["index"], o["wrist"]["index"]) == ("COM9", 2, 1)
    assert A.find_port("COM7") == "COM9"
    rig.cams.insert(0, "New camera")                                                     # numbers move, the choice stays with the camera
    assert D.overview(rig.hw)["overhead"]["index"] == 3
    o = D.choose(rig.hw, dict(port="auto", overhead="auto", wrist="auto"))
    assert o["overhead"]["index"] == 2 and not D.choice_file().exists()


def test_two_cameras_of_one_name(rig):
    rig.cams[:] = ["USB Camera", "USB Camera", "Laptop HD"]
    o = D.choose(rig.hw, dict(overhead=1, wrist=0))
    assert o["overhead"]["index"] == 1 and o["wrist"]["index"] == 0


def test_a_missing_device_is_said_not_replaced(rig):
    D.choose(rig.hw, dict(port="COM7", overhead=1))
    rig.cams.remove("GENERAL WEBCAM")
    rig.ports[:] = [("COM8", BOARD)]
    o = D.overview(rig.hw)
    assert o["overhead"]["index"] is None and "not plugged in" in o["overhead"]["error"]
    assert o["port"]["device"] is None and "COM7" in o["port"]["error"]
    D.choose(rig.hw, dict(wrist="auto"))                                                  # the rest can still be changed
    assert D.choice()["port"] == "COM7"
    with pytest.raises(D.DeviceError):
        D.choose(rig.hw, dict(overhead=9))


def test_one_camera_cannot_be_both(rig):
    with pytest.raises(D.DeviceError, match="same camera"):
        D.choose(rig.hw, dict(overhead=2))
    assert D.choice() == {}


def test_camera_opens_the_choice_with_its_own_exposure(rig, monkeypatch):
    from visor.hw.factory import open_usb_camera
    c = open_usb_camera(dict(hw=rig.hw), "overhead")
    assert (c.index, c.device, c.exposure) == (1, "GENERAL WEBCAM", -4.0)
    D.choose(rig.hw, dict(overhead=2, wrist=1))
    c = open_usb_camera(dict(hw=rig.hw), "overhead")
    assert (c.index, c.device, c.exposure) == (2, "Innomaker", -6.0)


def test_launcher_finds_the_arm_on_any_port(rig):
    from visor.app import engines as E
    assert E.port_of(rig.hw) == ("COM7", "")
    rig.ports.clear()
    assert not E.port_there(rig.hw) and "No arm found" in E.why("ArmError: " + E.port_of(rig.hw)[1])


def test_both_cameras_from_the_start():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from mission_control import Launcher
    from visor.app import engines as E
    assert set(Launcher(N(camera_mode=None, config="config.yaml", port=1)).mode.values()) == {"overhead_wrist"}
    assert "wrist camera" in E.why("The wrist camera sends black pictures: overhead_wrist does not start.")


def test_window_api(rig):
    from fastapi.testclient import TestClient

    from visor.app.server import create_app
    app = create_app(runtime=False)
    app.state.cfg["hw"].update(rig.hw)
    c = TestClient(app)
    assert c.get("/api/devices").json()["port"]["device"] == "COM7"
    assert c.post("/api/devices", json=dict(overhead=2)).status_code == 409
    r = c.post("/api/devices", json=dict(overhead=2, wrist=1)).json()
    assert r["ok"] and r["overhead"]["chosen"]["name"] == "Innomaker"
    assert c.post("/api/devices", json=dict(port="auto"), headers=dict(origin="http://evil.example")).status_code == 409
