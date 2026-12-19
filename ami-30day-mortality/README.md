# Reliability of Internal Validation for Clinical Prediction Models: A Comparative Study of Penalised Regression and Machine Learning

Paper: `main.tex` (sections in `sections/`, bibliography `references.bib`).
Built PDF: `Reliability_of_Internal_Validation_for_Clinical_Prediction_Models.pdf`.

## Data

Public GUSTO-I trial data (40,830 patients) from the R package `predtools`
(CRAN), dataset `gusto`. No other data are used.

## Running the analysis

From this folder:

    Rscript scripts/analysis.R            # about 2.5 hours of computing on 12 cores

(optional arguments: bootstrap samples [500], random splits [200], simulation
replicates per size [50], internal-validation replicates [100], bootstrap
samples per internal-validation replicate [50], plasmode replicates [30]).
The script ends by calling `scripts/postprocess.R`, which writes
`results/numbers_extra.tex` from the saved results.

The script writes `results/numbers.tex` (all numbers used in the text),
`results/tab_*.tex` (tables) and `figures/fig_*` (figures), then rebuild:

    pdflatex main; bibtex main; pdflatex main; pdflatex main
    mv main.pdf Reliability_of_Internal_Validation_for_Clinical_Prediction_Models.pdf

Every resample and simulated sample has its own fixed seed, so the results are
reproducible on any machine. If you rerun with other settings, comment out
`\claimsverifiedtrue` in `main.tex`, reread the text against the new results
and update it.

## Design

- Evaluation sample: random half of the trial (20,416 patients), used only to
  estimate the out-of-sample performance of the models.
- Case study: one development cohort of 800 patients drawn from the other half.
- Resampling simulation: 350 development samples of 200 to 6,400 patients
  (learning curves, tuning sensitivity) and 100 samples of 800 patients
  (accuracy of apparent, split, CV, repeated CV, bootstrap, .632 and .632+).
- Plasmode simulation: 450 development samples with outcomes generated from
  three known risk models (linear, estimated non-linear, amplified non-linear).

## Older material

`source/course_material/` contains the earlier course-based version (course
report, course data, scripts, results and text). It is not used by the paper.
