# STM32F411 Classical Baseline Timing Capture (`f411c`)

Packaged by `firmware/classic/build.py` into `kit-f411c/`. Flashes STM32F411 internal Flash and automatically restores the original echo firmware afterward. Requires Python 3, `pyserial` 3.5, `STM32CubeProgrammer`, and an ST-Link with VCP (PB6 TX -> debugger RX, PB7 RX -> debugger TX, 3.3 V, 25 MHz HSE, BOOT0 low).

```bash
sha256sum -c kit-f411c.tar.gz.sha256
tar -xzf kit-f411c.tar.gz
cd kit-f411c
cp device.json.example device.json   # set stlink_sn, 96-bit chip UID, and serial port
./run.sh all > all-f411c.log 2>&1
```

## Images (All-FP32 `-O3 -DPOLICYKF_REAL_FLOAT -DSWRKF_LMAX=16`)

| Order | Image | Methods | Expected Rows (OK / ECONFIG / NONFINITE) | Est. Time |
|---:|---|---:|---|---:|
| 1 | `fp32-O3-mb` | 5 (Nominal KF; default & tuned NUV-OIKF, MCKF) | 20 (20 / 0 / 0) | ~25 s |
| 2 | `fp32-O3-vb17` | 17 (tuned VB except `SWRKF@YH21`) | 68 (60 / 4 / 4) | 4–5 min |
| 3 | `fp32-O3-swrkf` | 1 (`SWRKF@YH21`, L=15, N=6) | 4 (4 / 0 / 0) | 8–10 min |

- Verifies Device ID `0x431` and chip UID at `0x1FFF7A10` before every write; backs up Flash to `results/<UTC>/before.bin` + `echo.hex`, validates CRC32, and restores + byte-verifies Flash afterward (`RESTORED` + `PASS`).
- On interruption before `RESTORED`, run `./run.sh --restore results/<RUN>`.
- Summarize results with `python3 firmware/classic/summarize.py --f411 results/`.
