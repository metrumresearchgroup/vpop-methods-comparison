# map — brief README

Short description

This directory contains R scripts and a C++ helper used for the mapping workflow in the vpop-forge project. The repository uses renv to manage dependencies; the project library is included under `renv/`.

Files

- `map.r` — main R script that orchestrates the mapping workflow (entry point; source or run with Rscript).
- `funcs.r` — helper functions used by `map.r`.
- `mapk-bayes.cpp` — C++ source (likely a performance/Bayesian helper; compiled via Rcpp or sourceCpp when needed).
- `renv.lock` — lockfile for the project environment.
- `renv/` — local renv sandbox with installed packages and metadata (included in this workspace).
- `staging/` — staging or temporary outputs (project-specific).

Quick start

From a shell (zsh) in the project root or this directory:

cd ~/ghe/vpop-forge/script/map
R -e "renv::restore(prompt = FALSE)"
Rscript map.r

Or from an interactive R session:

renv::activate()
renv::restore()
source("funcs.r")
source("map.r")

Notes

- If `map.r` expects to compile `mapk-bayes.cpp`, use `Rcpp::sourceCpp()` or the package-specific build steps used by this project.
- The included `renv/` directory provides the exact package versions used; use `renv::restore()` to reproduce the environment.

If you want, I can: list the files with sizes, scan `map.r` and `funcs.r` and produce a short function map, or add a more detailed README with usage examples.
