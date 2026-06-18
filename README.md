# Panel Cutting Optimizer

Professional web-based panel cutting optimization tool for woodworking / sheet material companies. Built with Streamlit.

## Features

- Define required parts (with optional grain lock) and available stock sheets
- Configurable saw kerf, trim allowance, max stack height
- Multiple optimization goals: minimize sheets, minimize waste, minimize cost/saw meters, balanced
- Strict grain direction handling (90° rotation only when allowed)
- Stack / book cutting support with layer count display and reduced operation count
- Clear graphical cutting layouts (matplotlib)
- Detailed summary: sheets, waste, sawing meters, cost breakdown, # operations
- Professional PDF report export
- Realistic `.cut` machine file export for panel/beam saws
- Save / load projects (JSON)

## Setup & Run

1. Ensure you have Python 3.10+ installed (recommended: disable "App execution aliases" for python in Windows Settings > Apps > Advanced if `python` command shows Microsoft Store prompt).

2. Create and activate venv (or use global):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Run:

```powershell
streamlit run app.py
```

The app opens in your browser (usually http://localhost:8501).

## Usage Tips

- Start with example data button.
- Use data editors to edit parts and stock.
- Choose optimization goal prominently.
- Click **Calculate Optimization**.
- Review each sheet layout (stack indicators shown).
- Export PDF or .cut file.
- Download / upload project JSON to save your work.

## Notes on Optimization

The core uses a practical recursive guillotine packing heuristic with:
- Area / length sorting tuned per goal
- Kerf + trim considered in placement
- Multiple packing attempts + selection of best according to goal
- Post-processing for identical pattern detection to apply stack cutting

Cut length is estimated from the guillotine cut tree (realistic for beam saw programming).

## .cut File

A practical structured text format intended for import into saw controllers or post-processors. Includes:
- Job + param header
- Sheets + stack info
- Part placements with coordinates
- Suggested primary cut lines

Adapt the exporter or post-process if your machine uses a specific dialect (Holzma PTX, SCM, etc.).

## License / Use

Internal production use. Extend as needed.
