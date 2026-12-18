"""Provide USB attributes to the unpacked copy while capture still opens real PTYs via pyserial."""

from __future__ import annotations

import os
from pathlib import Path

from serial.tools.list_ports_common import ListPortInfo


def h743(path: Path) -> ListPortInfo:
    port = ListPortInfo(str(path))
    port.vid, port.pid = 0xCAFE, 0x4001
    port.manufacturer, port.product = "PolicyKF", "H743PRO CDC"
    return port


def comports() -> list[ListPortInfo]:
    home = Path.home()
    case = os.environ["TEST_CASE"]
    ports = []
    stlink_sn = os.environ.get("TEST_STLINK_SN", "CAFEBABE0000000000000001")
    if case in ("stlink", "no_cdc"):
        link = ListPortInfo(str(home / "cu.usbmodemTEST01"))
        link.vid, link.pid = 0x0483, 0x374B
        link.serial_number = stlink_sn
        ports.append(link)
    if case == "other":
        # Cover devices with only PID/VID, only serial number, other TinyUSB firmware, and non-USB devices.
        link = ListPortInfo(str(home / "cu.link"))
        link.vid, link.pid = 0x0483, 0x374E
        known_sn = h743(home / "cu.known")
        known_sn.serial_number = stlink_sn.lower()
        other = h743(home / "cu.other")
        other.product = "TinyUSB example"
        ports.extend([link, known_sn, other, ListPortInfo(str(home / "cu.bluetooth"))])
    if case == "stale":
        ports.append(h743(home / "cu.stale"))
    for path in home.glob("cu.usbmodem*"):
        ports.append(h743(path))
        if case == "multi_cdc":
            # Return both ports in a single enumeration to avoid races between creating two symlinks.
            ports.append(h743(home / "cu.second"))
            break
    return ports
