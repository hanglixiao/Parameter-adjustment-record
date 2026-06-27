# Parameter-adjustment-record

This repository holds hyperparameter-tuning ablation results for an image-segmentation
study. The source of truth is the PDF `调参记录.pdf` ("tuning records"), which contains
the result tables (loss-function ablations and cross-architecture experiments). Work in
this repo is Python data analysis: parse/transcribe the PDF data, then produce figures and
reports with pandas / numpy / matplotlib (and Jupyter notebooks).

## Cursor Cloud specific instructions

- This is a Python (3.12) data-analysis repo, not a long-running service. There is nothing
  to "serve"; you run analysis scripts or Jupyter notebooks ad hoc.
- Dependencies (pandas, numpy, matplotlib, jupyter, nbconvert, ipykernel, pdfplumber) are
  installed via the startup update script (`pip install --user`). They go to the user site
  (`~/.local`), so console scripts live in `~/.local/bin`. That directory is NOT on `PATH`
  by default — prefix it (e.g. `export PATH="$HOME/.local/bin:$PATH"`) before calling
  `jupyter`/`jupyter-nbconvert`, or invoke via `python3 -m` (e.g.
  `python3 -m jupyter nbconvert ...`, `python3 -m notebook`).
- The PDF filename and most generated docs are Chinese (UTF-8). Reference the data file as
  `调参记录.pdf`. `pdfplumber` parses it correctly (10 pages of result tables).
- For headless figure generation set the matplotlib backend to Agg (`matplotlib.use("Agg")`)
  before importing `pyplot`; analysis scripts in feature branches already do this.
- To run a notebook non-interactively:
  `python3 -m jupyter nbconvert --to notebook --execute <nb>.ipynb --output out.ipynb`.
