r"""Save the factory table that corrects the sensitivity of a spectrometer's pixels.

The spectrum plot and the analysis notebook multiply by this table. Run this script once
per spectrometer, on a PC where it is connected by USB:

    .venv\Scripts\python.exe scripts\save_sensitivity.py ccs100
    .venv\Scripts\python.exe scripts\save_sensitivity.py cct11

Close ThorSpectra and Micro-Manager first. The script needs NI-VISA, and for the CCS100
also Thorlabs' driver TLCCS.

The table gets saved next to wvl_cal.csv as sensitivity_<serial number>.csv, with one
factor per pixel. Nothing is written to the spectrometer.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import os
import struct
import sys
import winreg
from pathlib import Path

import numpy as np

from pymmcore_gui._wavelength_calibration import (
    load_wavelength_calibration,
    sensitivity_file,
)

NO_TABLE = (
    "This spectrometer contains no factory correction. "
    "Only a calibration by Thorlabs can add one."
)


def save_ccs100() -> None:
    """Read the table through Thorlabs' driver TLCCS."""
    visa = ct.WinDLL("visa64.dll")
    tlccs_file = Path(os.environ["VXIPNPPATH64"], "Win64", "Bin", "TLCCS_64.dll")
    tlccs = ct.WinDLL(str(tlccs_file))

    def check(status: int) -> None:
        if status < 0:
            sys.exit(f"Thorlabs' driver reports error 0x{status & 0xFFFFFFFF:08X}.")

    manager, session, count = ct.c_uint32(), ct.c_uint32(), ct.c_uint32()
    resource = ct.create_string_buffer(256)
    # All CCS models: a CCS100 can also report the USB ID of a CCS200 (8089)
    model = b"(VI_ATTR_MODEL_CODE>=0x8081 && VI_ATTR_MODEL_CODE<=0x8089)"
    pattern = b"USB?*?{VI_ATTR_MANF_ID==0x1313 && " + model + b"}"
    check(visa.viOpenDefaultRM(ct.byref(manager)))
    found = visa.viFindRsrc(manager, pattern, None, ct.byref(count), resource)
    visa.viClose(manager)
    if found < 0:
        sys.exit("No CCS100 found. Is it connected?")

    serial, by_thorlabs = ct.create_string_buffer(256), ct.c_uint64()
    wavelengths, factors = np.zeros(3648), np.zeros(3648)
    check(tlccs.tlccs_init(resource, 1, 1, ct.byref(session)))
    try:
        check(tlccs.tlccs_identificationQuery(session, None, None, serial, None, None))
        data = wavelengths.ctypes.data_as(ct.c_void_p)
        check(tlccs.tlccs_getWavelengthData(session, 0, data, None, None))
        # 0: from pixel 0 of the table that the driver itself doesn't apply.
        # 1: only read. Mode 2 could overwrite the table in the spectrometer.
        data = factors.ctypes.data_as(ct.c_void_p)
        check(tlccs.tlccs_getAmplitudeData(session, data, 0, factors.size, 1))
        check(tlccs.tlccs_getAttribute(session, 0x3FFA0000, ct.byref(by_thorlabs)))
    finally:
        tlccs.tlccs_close(session)

    print("CCS100", serial.value.decode())
    difference = np.abs(wavelengths - load_wavelength_calibration()).max()
    print(f"Its wavelengths are at most {difference:.3f} nm away from wvl_cal.csv.")
    if difference > 0.05:
        print(
            "ThorSpectra can save vacuum wavelengths. They are 0.1 to 0.2 nm higher "
            "than the air wavelengths in the CCS100, which the GUI uses."
        )
    save(serial.value.decode(), factors)
    covered = wavelengths[factors > 0.001001]  # Thorlabs' driver allows no smaller one
    print(
        f"The table covers {covered[0]:.1f} to {covered[-1]:.1f} nm. "
        "Corrected spectra are almost zero elsewhere."
    )
    if not by_thorlabs.value:
        print("The CCS100 doesn't tell whether Thorlabs made this table.")


def save_cct11(resource: str = "") -> None:
    """Read the table from the memory of the CCT11."""
    board = Board(resource or find_cct11())
    try:
        serial = board.ask("*PARA:DEVNUM?")
        n_pixels = int(board.ask("*PARA:PIXEL?"))
        fit = [float(board.ask(f"*PARA:FIT{i}?")) for i in range(5)]
        factors: list[float] = []
        for i in range(100):
            if not (data := board.read_file(f"ampcorrdata.{i:02}")):
                break
            # the first pixel, the number of pixels, then one factor per pixel
            start, count = struct.unpack("<II", data[:8])
            if start != len(factors) or len(data) != 8 + 8 * count:
                sys.exit("The table in this CCT11 has an unknown format.")
            factors.extend(struct.unpack(f"<{count}d", data[8:]))
    finally:
        board.close()

    print("CCT11", serial)
    if not factors:
        sys.exit(NO_TABLE)
    if len(factors) != n_pixels:
        sys.exit(f"The table has {len(factors)} factors for {n_pixels} pixels.")
    first, last = np.polynomial.polynomial.polyval([0, n_pixels - 1], fit)
    # The adapter puts the shortest wavelength first
    save(serial, np.array(factors if first < last else factors[::-1]))


def find_cct11() -> str:
    """Return the VISA name of the connected CCT11. Windows knows it by its USB ID."""
    control_set = r"SYSTEM\CurrentControlSet"
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, rf"{control_set}\Services\usbser\Enum"
    ) as key:
        for i in range(winreg.QueryValueEx(key, "Count")[0]):
            device = winreg.QueryValueEx(key, str(i))[0]
            if "VID_1313&PID_8113" in device.upper():
                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    rf"{control_set}\Enum\{device}\Device Parameters",
                ) as parameters:
                    port = winreg.QueryValueEx(parameters, "PortName")[0]
                return f"ASRL{port.removeprefix('COM')}::INSTR"
    sys.exit("No CCT11 found. Is it connected?")


class Board:
    """The board in the CCT11, a virtual COM port. This only asks it questions."""

    def __init__(self, resource: str) -> None:
        self._visa = ct.WinDLL("visa64.dll")
        self._manager, self._port = ct.c_uint32(), ct.c_uint32()
        self._visa.viOpenDefaultRM(ct.byref(self._manager))
        name = resource.encode()
        if self._visa.viOpen(self._manager, name, 0, 3000, ct.byref(self._port)) < 0:
            sys.exit("The CCT11 cannot be opened. Does another program use it?")
        self._set(0x3FFF0021, 115200)  # VI_ATTR_ASRL_BAUD
        # No character may end a transfer, because files are binary
        self._set(0x3FFF00B3, 0)  # VI_ATTR_ASRL_END_IN
        self._read(65536, 200)  # what an earlier program has left over

    def close(self) -> None:
        """Release the COM port."""
        self._visa.viClose(self._port)
        self._visa.viClose(self._manager)

    def ask(self, question: str) -> str:
        """Return the answer to a question such as "*VERS?"."""
        self._write(question)
        answer = b""
        while not answer.endswith(b"\r"):
            if (byte := self._read(1)) in (b"", b"\x15"):  # 15: refused
                sys.exit(f"The CCT11 doesn't answer {question}")
            answer += byte
        return answer.decode("ascii").strip()

    def read_file(self, name: str) -> bytes:
        """Return a file from the memory of the board, or b"" if it doesn't exist."""
        self._write(f"*MMEM:DATA? {name}")
        # For example "#42040", then 2040 bytes: 4 digits tell the number of bytes
        if self._read(1) != b"#":
            return b""
        digits = int(self._read(1))
        size = int(self._read(digits))
        data = self._read(size)
        if len(data) != size:
            sys.exit("The connection to the CCT11 was interrupted.")
        return data

    def _set(self, attribute: int, value: int) -> None:
        self._visa.viSetAttribute(self._port, attribute, ct.c_uint64(value))

    def _write(self, line: str) -> None:
        data = line.encode() + b"\r"
        self._visa.viWrite(self._port, data, len(data), ct.byref(ct.c_uint32()))

    def _read(self, size: int, timeout_ms: int = 2000) -> bytes:
        """Return `size` bytes, or fewer if no more arrive in time."""
        self._set(0x3FFF001A, timeout_ms)  # VI_ATTR_TMO_VALUE
        buffer, count = ct.create_string_buffer(size), ct.c_uint32()
        self._visa.viRead(self._port, buffer, size, ct.byref(count))
        return buffer.raw[: count.value]


def save(serial: str, factors: np.ndarray) -> None:
    """Save the table where the GUI looks for it."""
    if np.allclose(factors, 1.0, atol=0.005):
        sys.exit(NO_TABLE)
    file = sensitivity_file(serial)
    if file.exists():
        file.replace(file.with_suffix(".old"))  # it could be your own calibration
    np.savetxt(file, factors, fmt="%.9e")
    print(f"Factors from {factors.min():.4g} to {factors.max():.4g}, saved in {file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("spectrometer", choices=("ccs100", "cct11"))
    if parser.parse_args().spectrometer == "ccs100":
        save_ccs100()
    else:
        save_cct11()
