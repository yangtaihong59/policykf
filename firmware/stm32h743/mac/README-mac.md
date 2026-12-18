# STM32H743VIT6 PRO On-Board Capture Guide

Run `./run.sh smoke` first after configuring `device.json` (or passing `--dfu-serial`). Proceed to full runs only after `smoke` reports `PASS` and returns the same serial number to ROM DFU.

## Hardware Setup

1. Verify board revision (Rev V, 2 MiB Flash, internal LDO, 25 MHz HSE crystal, D2 on PC0 active-low, Type-C data on PA11/PA12). Connect only this board via USB Type-C data cable and close any other serial/CubeProgrammer tools.
2. Enter ROM DFU before the first run: hold **K_BOOT**, press and release **K_RST**, then release **K_BOOT**.
3. D2 (PC0, active-low) stays off during measurement and turns solid on when finished (shortly before USB CDC enumerates). If D2 blinks repeatedly in groups, consult the boot fault table below.

### D2 Boot Fault Codes

| Blinks | Check | Blinks | Check |
|---:|---|---:|---|
| 1 | HSI ready | 7 | SYSCLK switch back to HSI |
| 2 | VOS1 ready | 8 | PLL1/2/3 disable |
| 3 | HSE crystal start | 9 | HSE disable |
| 4 | PLL1 lock | 10 | VOS0 ready after ODEN |
| 5 | SYSCLK switch to PLL1 | 11 | Flash ACR readback |
| 6 | Chip ID or Rev V mismatch | 12 | ACTVOSRDY after LDO setup |

## Host Setup and Execution

```bash
shasum -a 256 mac-kit-h743pro.tar.gz
tar -xzf mac-kit-h743pro.tar.gz
cd mac-kit-h743pro
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install pyserial==3.5
cp device.json.example device.json   # set dfu_serial from `STM32_Programmer_CLI -l usb`

./run.sh smoke
./run.sh mixed-O2-W16-L2-resln-2026311101
./run.sh all
```

- Before the first write, the script backs up the full 2 MiB Flash (`0x08000000`) to `backups/` with SHA-256 verification. It never issues mass-erase or modifies option bytes.
- During timing, USB is held in reset and clocks are gated; CDC (`CAFE:4001`, `H743PRO CDC`) enumerates only after measurement completes. The script sends `READ\n`, validates headers, 480 MHz DWT/TIM2 consistency, `STACK_FREE`, and QEMU CRC32, then sends `DFU\n` to return the board to ROM DFU.
- If prompted on timeout, press **K_RST** once (keep **K_BOOT** released). Retain all `results/` logs and `backups/`.
