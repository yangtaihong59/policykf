# NUCLEO-H753ZI On-Board Capture Guide

Install Python 3 and `pyserial` (`python3 -m pip install pyserial`) on the capture host (macOS or Linux). Connect a single MB1364 board via Micro-USB data cable on **CN1** (ST-LINK) and wait for the mass-storage volume and virtual COM port to enumerate.

```bash
tar -xzf mac-kit.tar.gz
cd mac-kit
./run.sh smoke     # verify Rev V, 480 MHz (+/-0.1%), I/D cache, DWT, and FP64
./run.sh fp64-O3   # single optimization profile (~5 min)
./run.sh all       # smoke -> fp64-O2/O3 -> fp32-O2/O3 (~16-20 min)
```

- Single methods can also be run by name (e.g., `fp32-O2-AORKF`; see `manifest.json`).
- By default, binaries are copied to the ST-LINK mass-storage volume (`NOD_H753ZI` / `NODE_H753ZI`). Pass `--flasher cube` (STM32CubeProgrammer) or `--flasher st-flash` as alternatives, and `--port` to override the VCP path (USART3, 115200 8N1).
- Successful CSVs and raw serial logs are written to `results/` with UTC timestamps; all step CRC32 values are verified against QEMU expectations.
