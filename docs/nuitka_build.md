# Nuitka build for the GUI

This project ships a **standalone folder** build of the PySide6 GUI (`ycn-gui`), produced by [Nuitka](https://nuitka.net/) and driven by [`scripts/build_gui.py`](../scripts/build_gui.py). The build is **not** a single-file executable: you distribute the whole output directory.

## Prerequisites

| Requirement | Purpose |
|-------------|---------|
| **Python 3.13+** and **uv** | Same as normal development (`pyproject.toml`). |
| **`uv sync --group dev`** | Installs `nuitka>=4` from the `dev` dependency group. |
| **`uv sync --extra neural`** | Installs **PyTorch**. Required for the build script (it exits if `torch` is missing) and for **Neural HJM**, **Self-driving NN**, and **KAN** in Evolution Settings. |
| **Windows: MSVC toolchain** | Nuitka compiles C extensions; use a Visual Studio Build Tools install or the compiler Nuitka downloads when prompted (`--assume-yes-for-downloads`). |

Optional but typical on a dev machine:

```powershell
uv sync --group dev --extra neural
```

## Build

From the repository root:

```powershell
uv run --no-sync python scripts/build_gui.py
```

`--no-sync` avoids a full lockfile resolve on every build; run `uv sync` when dependencies change.

The script invokes Nuitka with entry point [`src/ycn/gui/app.py`](../src/ycn/gui/app.py) (same as the `ycn-gui` console script: `ycn.gui.app:main`).

**Expect a long run** (tens of minutes on first build, especially with `torch` included) and a large `dist/` tree (hundreds of MB).

## Output layout

Nuitka writes under **`dist/`** (gitignored). For this entry module you typically get:

```text
dist/
  app.build/          # intermediate C/build artifacts (safe to delete after success)
  app.dist/
    ycn-gui.exe       # main launcher (--output-filename)
    *.dll, *.pyd      # Python runtime, Qt, torch, etc.
    ...               # data files for ycn, graspologic, matplotlib, torch, ...
```

**Run the app:**

```powershell
.\dist\app.dist\ycn-gui.exe
```

**Distribute:** zip or copy the entire **`app.dist`** folder. Do not ship only `ycn-gui.exe`; imports and Qt plugins live beside the binary.

If Nuitka fails, it may write **`nuitka-crash-report.xml`** in the repo root (also gitignored). Attach that when debugging build failures.

## How the frozen build behaves

- **`--standalone`**: portable folder with bundled interpreter and dependencies (not `--onefile`).
- **`--windows-console-mode=attach`**: no console window when double-clicking; if you start the exe from an existing terminal, **stderr/stdout still attach** there (useful for tracebacks).
- **`multiprocessing.freeze_support()`** in `app.py` supports worker processes when analysis runs out-of-process in the frozen app.

Development vs frozen:

| | `uv run ycn-gui` | `dist/app.dist/ycn-gui.exe` |
|--|------------------|-------------------------------|
| Code | Editable `src/ycn` | Compiled/bundled snapshot at build time |
| Deps | Current `.venv` | Whatever Nuitka collected at build time |
| PyTorch models | If `neural` extra installed | If `torch` was present when you built |

## Options in `scripts/build_gui.py`

The build script is the single source of truth for flags. Summary:

### Plugins and Qt

| Flag | Role |
|------|------|
| `--enable-plugin=pyside6` | Bundle PySide6 / Shiboken. |
| `--enable-plugin=matplotlib` | Matplotlib backends and data for in-GUI plots. |
| `--include-qt-plugins=platforms,styles,imageformats,iconengines` | Minimum Qt plugins for Windows UI and icons. |
| `--include-module=PySide6.QtWebEngine*` / `QtWebChannel` | WebEngine widgets used in the UI. |

### Packages explicitly included

| Flag | Role |
|------|------|
| `--include-package=ycn` | Whole application package. |
| `--include-package=array_api_compat` | Distance-correlation path uses dynamic sub-imports; see eager imports in `app.py`. |
| `--include-package=torch` + `--include-package-data=torch` | Torch-backed curve models and Evolution Settings checkboxes. |
| `--include-module=ycn.analysis.af_neural` (and `af_selfdriving`, `af_kan`) | Lazy torch fitters Nuitka might not trace from the GUI alone. |
| `--include-package-data=graspologic` | Package data; `app.py` imports `graspologic` early to avoid a frozen import hook issue. |

### Excluded import branches (`NOFOLLOW`)

These get `--nofollow-import-to=…` so Nuitka does not pull huge or unused trees into the binary:

- `sympy`, `mpmath` — not needed at runtime for the GUI path.
- `redis` — unused in the GUI build.
- `array_api_compat.vendor_tests` — test subtree only.

**Torch is intentionally not in this list.** Older builds that nofollowed `torch` produced an exe where Neural HJM / Self-driving / KAN stayed disabled in Evolution Settings.

### Other

| Flag | Role |
|------|------|
| `--assume-yes-for-downloads` | Allow Nuitka to fetch tooling (e.g. dependency walker, compilers) without prompts. |
| `--output-dir=dist` | All build products under `dist/`. |
| `--output-filename=ycn-gui.exe` | Launcher name inside `app.dist`. |

To experiment, edit `scripts/build_gui.py` and rebuild; avoid duplicating flag lists in other docs.

## Troubleshooting

| Symptom | Likely cause | Action |
|---------|----------------|--------|
| Build exits immediately: *torch not installed* | `neural` extra missing | `uv sync --extra neural`, then rebuild. |
| `ModuleNotFoundError` at runtime (e.g. `array_api_compat…`) | Dynamic import not followed | Check `app.py` eager imports and `--include-package` list; add an `--include-module` if needed. |
| Evolution torch models greyed out | Built without torch or old nofollow build | Rebuild with current `build_gui.py` after `uv sync --extra neural`. |
| Qt platform plugin error | Incomplete Qt plugins | Confirm `--include-qt-plugins=…` and run from `app.dist`, not a copied lone exe. |
| Very slow or huge binary | Expected with `torch` + Qt + graspologic | Normal; prune only via `NOFOLLOW` or Nuitka docs, not by dropping `torch` if you need neural models. |

## Cleaning

```powershell
Remove-Item -Recurse -Force dist\app.build, dist\app.dist   # keep dist\ if you use it for other outputs
```

Or delete all of `dist/` before a clean rebuild.

## Related

- Dev GUI: `uv run ycn-gui`
- Arbitrage-free / neural models: [arbitrage_free_models.md](arbitrage_free_models.md)
- Entry-point workarounds for frozen runs: [`src/ycn/gui/app.py`](../src/ycn/gui/app.py)