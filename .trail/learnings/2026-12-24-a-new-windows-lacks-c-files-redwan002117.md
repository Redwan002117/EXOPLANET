---
title: "A new Windows lacks C++ files that torch needs, so the dashboard starter brings them"
author: Redwan002117
date: 2026-12-24
branch: feat/clear-charts
cost: { minutes: 47, tokens: 456191 }
id: l-021818e2
scope: repo
status: active
src: agent
touches:
  - README.md
  - SESSION_LOGS.md
  - docs/USER_GUIDE.md
  - prototype/exoplanet_dashboard_single_file.html
  - prototype/exoplanet_prototype.html
  - prototype/server.py
  - src/build_dataset.py
  - src/dashboard.py
  - tests/test_dashboard.py
  - start_dashboard.cmd
---

## Decided
The starter installs its own small set of pinned packages in `.venv` and copies Microsoft's C++ files into torch's folder. It asks once before installing.
In the code: `start_dashboard.cmd`, `requirements-dashboard.txt` (`msvc-runtime`), Python 3.12 to 3.14 only, because `msvc-runtime` has no build for 3.11.

## Tried and ruled out
- Relying on Python and the torch package alone: on a new Windows torch stops with "WinError 126". `torch_cpu.dll` imports `vcruntime140_threads.dll`, and torch needs `msvcp140.dll`; neither comes with Python or torch.
- Installing `msvc-runtime` without copying: it puts the files in the root of the environment, where torch does not look.
- The Visual C++ Redistributable from Microsoft: needs administrator rights.

## Watch out
A developer's PC hides this, because other programs put these files in System32. To test, rename the imported names inside a copy of the torch DLLs to names that exist nowhere, then add the files under those names.
To rehearse a computer without Python, leave C:\Windows out of PATH (it holds `py.exe`) and point LOCALAPPDATA to an empty folder.
