# Tournament Results Auto-Labeler

Small Python CLI for generating tournament result posts from a raw group photo.

It detects faces, sorts them from left to right, then draws smart labels above each person: optional team prefix on top (`CPS`, `PLG`), and placement number on the same line as nickname (`3. Guido`).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Font setup (BigNoodleTitle)

Place your TTF file here:

- `fonts/BigNoodleTitle.ttf`

The sample config already points to that path. If the file is missing, the tool falls back to Arial Bold.

## Run with config

```bash
python src/main.py --config data/config.example.json --debug
```

## Run with CLI arguments

```bash
python src/main.py ^
  --image "path/to/input.png" ^
  --output "outputs/result.png" ^
  --names "Adamska" "PLG SKPeter" "CPS Guido" "CPS Micky" ^
  --font-path "fonts/BigNoodleTitle.ttf" ^
  --font-size 42 ^
  --prefix-font-scale 0.72 ^
  --line-gap 2 ^
  --min-gap 10 ^
  --y-margin 24 ^
  --debug
```

## Manual override mode

Use this when auto face selection catches extra faces (like posters/background).

1. Run once to generate a preview with numbered face boxes.
2. Pick the indexes that correspond to real players.
3. Run again with `--face-indexes`.

```bash
python src/main.py ^
  --image "path/to/input.png" ^
  --output "outputs/result.png" ^
  --names "Adamska" "PLG SKPeter" "CPS Guido" "CPS Micky" ^
  --manual-override ^
  --preview-output "outputs/manual_face_preview.png"
```

Then:

```bash
python src/main.py ^
  --image "path/to/input.png" ^
  --output "outputs/result.png" ^
  --names "Adamska" "PLG SKPeter" "CPS Guido" "CPS Micky" ^
  --face-indexes 0 1 2 4 ^
  --preview-output "outputs/manual_face_preview.png"
```

## Notes

- Names are mapped to faces by left-to-right order.
- Team prefix (if present) is rendered above nickname in smaller text.
- Placement number stays on the nickname line.
- Number colors: 1st gold, 2nd silver/gray, 3rd bronze, 4th+ white.
- If two labels overlap, the layout pushes labels vertically while keeping each label centered on its corresponding face.
- If detected faces count is higher than provided names, the tool auto-selects the best matching subset unless you use manual override.
- Manual override has a safeguard that rejects selected detections that are too low in the frame or too small.
- The tool renders exactly the nicknames you provide; it does not append extra text.
