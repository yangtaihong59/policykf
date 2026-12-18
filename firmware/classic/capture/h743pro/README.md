# STM32H743PRO Classical Baseline Timing Capture (`v5`)

Packaged by `firmware/classic/build.py` into `kit-h743pro-v5/`. Requires Python 3, `pyserial` 3.5, `STM32CubeProgrammer`, and a USB Type-C data cable connected to the board's USB FS port.

Put the board into ROM DFU before starting (hold K_BOOT, press/release K_RST, release K_BOOT):

```bash
sha256sum -c kit-h743pro-v5.tar.gz.sha256
tar -xzf kit-h743pro-v5.tar.gz
cd kit-h743pro-v5
cp device.json.example device.json   # set dfu_serial (and optional exclude_stlink_sn)
./run.sh all > all-v5.log 2>&1
```

## Images (FP64, Filter Core `-O3`, Platform `-O2`, `-DSWRKF_LMAX=16`)

| Order | Image | Methods | Rows | Est. Time |
|---:|---|---:|---:|---:|
| 1 | `smoke` | Clock & FPU check | 1 | ~3 s |
| 2 | `fp64-O3-mb` | 5 (Nominal KF; default & tuned NUV-OIKF, MCKF) | 20 | ~15 s |
| 3 | `fp64-O3-vb17` | 17 (tuned VB except `SWRKF@YH21`) | 68 | 3–4 min |
| 4 | `fp64-O3-swrkf` | 1 (`SWRKF@YH21`, L=15, N=6) | 4 | 3.5–4.5 min |

- Backs up the full 2 MiB Flash to `backups/` before the first write.
- USB CDC (`CAFE:4001`, `H743PRO CDC`) enumerates only after each image completes timing; validates 480 MHz DWT/TIM2 consistency, `STACK_FREE >= 4096 B`, and QEMU CRC32, then resets back to ROM DFU.
- Summarize results with `python3 firmware/classic/summarize.py --h743 results/`.
