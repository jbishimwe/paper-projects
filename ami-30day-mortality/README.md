# Internal validation of penalised regression and machine-learning models for 30-day mortality after AMI

Paper: `main.tex` (sections in `sections/`, bibliography `references.bib`).
Built PDF: `main.pdf`.

## Data

Public GUSTO-I trial data (40,830 patients) from the R package `predtools`
(CRAN), dataset `gusto`. No other data are used.

## Running the analysis

From this folder:

    Rscript scripts/analysis.R            # about 45 minutes on 12 cores

(optional arguments: bootstrap samples [500], random splits [200], simulation
replicates per size [50], internal-validation replicates [100], bootstrap
samples per internal-validation replicate [50]).

The script writes `results/numbers.tex` (all numbers used in the text),
`results/tab_*.tex` (tables) and `figures/fig_*` (figures), then rebuild:

    pdflatex main; bibtex main; pdflatex main; pdflatex main

Every resample and simulated sample has its own fixed seed, so the results are
reproducible on any machine. If you rerun with other settings, comment out
`\claimsverifiedtrue` in `main.tex`, reread the text against the new results
and update it.

## Design

- Validation cohort: random half of the trial (20,416 patients), used only to
  measure the true performance of the models.
- Case study: one development cohort of 800 patients drawn from the other half.
- Simulation: 350 development samples of 200 to 6,400 patients (learning
  curves) and 100 samples of 800 patients (accuracy of internal validation).

## Older material

`source/course_material/` contains the earlier course-based version (course
report, course data, scripts, results and text). It is not used by the paper.
