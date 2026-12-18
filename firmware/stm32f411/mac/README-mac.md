# STM32F411 On-Board Capture Guide

Host builds run only numerical and emulated checks; the steps below flash STM32F411 internal Flash and restore the original firmware afterward. Verify 3.3 V power, 25 MHz HSE crystal, BOOT0 low, USB power + SWD connected, PB6 (USART1 TX) -> debugger RX, PB7 (USART1 RX) -> debugger TX, shared ground. Close any other serial terminals or ST-Link tools.

Unpack the release kit and its `.sha256` into a clean directory:

```bash
shasum -a 256 -c mac-kit-f411.tar.gz.sha256
tar -xzf mac-kit-f411.tar.gz
cd mac-kit-f411
cp device.json.example device.json   # fill in ST-Link serial, F411 96-bit UID, and serial port
./run.sh all
```

## Notes

- Requires Python 3, `pyserial`, and `STM32CubeProgrammer` 2.24.0+st.1 (override via `--cli` or `STM32_PROGRAMMER_CLI`). Uses SWD at 1000 kHz with explicit ST-Link serial and checks Device ID `0x431` + 96-bit UID at `0x1FFF7A10` before every flash/reset operation.
- Serial port is 115200 8N1, no flow control; must match the ST-Link serial (`python3 -m serial.tools.list_ports -v`).
- Each run backs up the 512 KiB Flash to `results/<UTC>/before.bin` + `echo.hex`, verifies echo before flashing, runs all images in `manifest.json` (or a single image, e.g. `./run.sh pack4-O3-small`), validates `CLOCK`, 10-column CSV, `STACK_FREE`, and per-step CRC32 against QEMU expectations, and automatically restores and byte-verifies `echo.hex` (emitting `RESTORED` and `PASS`).
- Disable host idle sleep during long captures (e.g., `caffeinate -i ./run.sh all` on macOS).

## Recovery After Interruption

If interrupted before `RESTORED` is written, restore from the backup directory created before the first write of that run:

```bash
./run.sh --restore results/<RUN>
```
