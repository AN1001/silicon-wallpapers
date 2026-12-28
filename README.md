# Silicon wallpapers

Angled, iridescent chip wallpapers, rendered from procedurally generated floorplans. No photographs are used.

| File in `wallpapers/` | Size |
|---|---|
| `m1-ultra-bridge-sharp-*.png`: close-up of the join between two dies | 2560x1600, 3840x2400 |
| `m1-ultra-wide-sharp-*.png`: the full chip | 2560x1600, 3840x2400 |
| `wafer-macro-4k.png`: rainbow wafer | 3840x2400 |

The 2560x1600 files match a 13-inch MacBook Pro display.

## Regenerate

```bash
pip install -r requirements.txt
```

M1 Ultra (`bridge` or `ultra` for the wide view; the arguments are scene, width, samples per pixel, output folder):

```bash
cd m1-ultra
python3 floorplan.py
python3 render.py bridge 3840 32 out
python3 finish.py out/bridge.png out/m1-ultra-bridge
```

Wafer:

```bash
cd wafer
python3 floorplan.py
OFF=0.24,0.12 python3 render.py macro 3840 80 out
python3 grade.py B out/macro.png out/wafer-macro-4k.png
```

Floorplans are seeded; the renderer's sampling is not, so noise differs slightly between runs. The wafer renderer
can show a faint kink a few pixels from the image edge.

## Accuracy

The M1 Ultra image follows the chip's overall arrangement (two dies joined at the interconnect, with the CPU, neural
engine and GPU as separate areas). Unit shapes and interiors are invented. Not affiliated with or endorsed by Apple.
