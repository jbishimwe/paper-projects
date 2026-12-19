# =============================================================================
# Reliability of Internal Validation for Clinical Prediction Models:
# A Comparative Study of Penalised Regression and Machine Learning.
# Case study: 30-day mortality after acute myocardial infarction.
# Public GUSTO-I trial data (R package predtools).
#
# Produces every number, table and figure used in the manuscript:
#   results/numbers.tex          LaTeX macros (\renewcommand) with all numbers
#   results/tab_*.tex            LaTeX tables
#   figures/fig_*.pdf / .png     figures
#   results/analysis_output.rds  raw results
#
# Usage (from the project folder):
#   Rscript scripts/analysis.R [B] [n_splits] [sim_reps] [iv_reps] [b_iv] [plasmode_reps]
# Defaults: 500 bootstrap samples, 200 splits, 50 replicates per sample size
# (learning curves and tuning sensitivity), 100 replicates in the
# internal-validation simulation with 50 bootstrap samples each, and 30
# replicates per size and scenario in the plasmode simulation.
# =============================================================================

suppressPackageStartupMessages({
  library(predtools); library(dplyr); library(tidyr)
  library(glmnet); library(gbm); library(ranger); library(MASS)
  library(e1071); library(kknn); library(pmsampsize)
  library(ggplot2); library(patchwork); library(parallel)
})

args      <- commandArgs(trailingOnly = TRUE)
B         <- if (length(args) >= 1) as.integer(args[1]) else 500L
N_SPLIT   <- if (length(args) >= 2) as.integer(args[2]) else 200L
SIM_REPS  <- if (length(args) >= 3) as.integer(args[3]) else 50L
IV_REPS   <- if (length(args) >= 4) as.integer(args[4]) else 100L
B_IV      <- if (length(args) >= 5) as.integer(args[5]) else 50L
PLAS_REPS <- if (length(args) >= 6) as.integer(args[6]) else 30L
N_REP_CV  <- 10L                          # repeats of 10-fold CV (case study)
N_REP_CV_IV <- 3L                         # repeats of 10-fold CV (internal-validation simulation)
N_DEV     <- 800L                         # size of the case-study development cohort
SIM_SIZES <- c(200L, 400L, 800L, 1600L, 3200L, 6400L)
TUNE_SIZES <- c(800L, 3200L)              # sizes for the tuning sensitivity analysis
PLAS_SIZES <- c(400L, 800L, 1600L, 3200L, 6400L)
IV_MODELS <- c("LR", "LASSO", "KNN", "RF", "GBM")
DELTA     <- 0.02                         # smallest practically meaningful AUC difference
B_HOLD    <- 1000L                        # bootstrap samples of the evaluation sample (CIs)
CORES     <- if (.Platform$OS.type == "unix") max(1L, min(12L, detectCores() - 1L)) else 1L
SEED      <- 20260105L

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
RNGkind("L'Ecuyer-CMRG")
t_start <- Sys.time()
cat("B =", B, "| splits =", N_SPLIT, "| sim reps =", SIM_REPS, "| IV reps =", IV_REPS,
    "| B_IV =", B_IV, "| plasmode reps =", PLAS_REPS, "| cores =", CORES, "\n")

# -----------------------------------------------------------------------------
# 1. Data: public GUSTO-I trial data
# -----------------------------------------------------------------------------
data(gusto, package = "predtools")
strip <- function(x) {
  attributes(x)[c("label", "units")] <- NULL
  if (inherits(x, "labelled")) class(x) <- setdiff(class(x), "labelled")
  x
}
g <- as.data.frame(lapply(gusto, strip))
trunc_to <- function(x, lo, hi) pmin(pmax(x, lo), hi)
yes2 <- function(x) factor(as.integer(x == 2), levels = c(0, 1))   # coding 1 = no, 2 = yes

dat_all <- data.frame(
  y            = as.integer(g$day30),
  Age          = as.numeric(g$age),
  Female       = factor(as.integer(g$sex == "female"), levels = c(0, 1)),
  Killip       = factor(ifelse(g$Killip %in% c("III", "IV"), "III-IV", as.character(g$Killip)),
                        levels = c("I", "II", "III-IV")),
  SBP          = trunc_to(as.numeric(g$sysbp), 60, 250),
  Pulse        = trunc_to(as.numeric(g$pulse), 30, 200),
  Anterior     = factor(as.integer(g$ant), levels = c(0, 1)),
  PrevMI       = factor(as.integer(g$pmi == "yes"), levels = c(0, 1)),
  Height       = as.numeric(g$height),
  Weight       = as.numeric(g$weight),
  Diabetes     = factor(as.integer(g$dia), levels = c(0, 1)),
  Hypertension = yes2(g$htn),
  Smoking      = factor(as.character(g$smk), levels = c("never", "quit", "current"),
                        labels = c("Never", "Former", "Current")),
  Angina       = yes2(g$pan),
  FamHistory   = yes2(g$fam),
  STLeads      = as.numeric(g$ste),
  TimeToRelief = factor(as.integer(g$ttr), levels = c(0, 1)),
  PrevCVD      = yes2(g$prevcvd),
  PrevCABG     = yes2(g$prevcabg))
stopifnot(!anyNA(dat_all))

predictors <- setdiff(names(dat_all), "y")
cont_vars  <- c("Age", "SBP", "Pulse", "Height", "Weight", "STLeads")
var_labels <- c(Age = "Age", Female = "Female sex", Killip = "Killip class",
  SBP = "Systolic blood pressure", Pulse = "Heart rate", Anterior = "Anterior infarct",
  PrevMI = "Previous MI", Height = "Height", Weight = "Weight", Diabetes = "Diabetes",
  Hypertension = "Hypertension", Smoking = "Smoking", Angina = "Previous angina",
  FamHistory = "Family history of MI", STLeads = "ST-elevation leads",
  TimeToRelief = "Time to relief > 1 h", PrevCVD = "Previous cerebrovascular disease",
  PrevCABG = "Previous CABG")
text_labels <- c(Age = "age", Female = "female sex", Killip = "Killip class",
  SBP = "systolic blood pressure", Pulse = "heart rate", Anterior = "anterior infarct location",
  PrevMI = "previous myocardial infarction", Height = "height", Weight = "weight",
  Diabetes = "diabetes", Hypertension = "hypertension", Smoking = "smoking status",
  Angina = "previous angina pectoris", FamHistory = "family history of myocardial infarction",
  STLeads = "the number of ST-elevation leads", TimeToRelief = "delayed relief of chest pain",
  PrevCVD = "previous cerebrovascular disease", PrevCABG = "previous coronary artery bypass grafting")

flow <- list(n_all = nrow(dat_all), ev_all = sum(dat_all$y),
             n_trunc_sbp = sum(g$sysbp < 60 | g$sysbp > 250),
             n_trunc_pulse = sum(g$pulse < 30 | g$pulse > 200),
             n_regions = length(unique(g$regl)))

# evaluation sample: stratified random half of the trial; development pool: the other half
set.seed(SEED)
val_idx <- unlist(lapply(split(seq_len(nrow(dat_all)), dat_all$y),
                         function(ix) sample(ix, round(length(ix) / 2))))
val  <- dat_all[val_idx, ];  rownames(val) <- NULL
pool <- dat_all[-val_idx, ]; rownames(pool) <- NULL
yv <- val$y
# case-study development cohort: simple random sample from the development pool
dat <- pool[sample(nrow(pool), N_DEV), ]; rownames(dat) <- NULL
n <- nrow(dat); y <- dat$y
flow$n_val <- nrow(val); flow$ev_val <- sum(yv)
flow$n_pool <- nrow(pool); flow$ev_pool <- sum(pool$y)
flow$n_dev <- n; flow$ev_dev <- sum(y)
cat("Trial:", flow$n_all, "patients,", flow$ev_all, "deaths | evaluation sample:", flow$n_val,
    "/", flow$ev_val, "| development cohort:", n, "/", sum(y), "\n")

# -----------------------------------------------------------------------------
# 2. Sample size (Riley et al. 2020) for the development cohort
# -----------------------------------------------------------------------------
form_all <- as.formula(paste("y ~", paste(predictors, collapse = " + ")))
n_par <- ncol(model.matrix(form_all, dat)) - 1
prev  <- mean(y)
pms <- pmsampsize(type = "b", cstatistic = 0.75, parameters = n_par, prevalence = prev)
r2cs <- pms$rsquared
exp_shrink <- uniroot(function(S) n_par / ((S - 1) * log(1 - r2cs / S)) - n,
                      c(r2cs + 1e-6, 0.999999))$root

# -----------------------------------------------------------------------------
# 3. Models: each returns a function giving P(death) for new data
# -----------------------------------------------------------------------------
xmat <- function(d) model.matrix(form_all, d)[, -1, drop = FALSE]

cv_glmnet_stable <- function(x, yy, alpha) {
  # lambda chosen by the mean of 5 repeats of 10-fold CV (deviance)
  lam <- glmnet(x, yy, family = "binomial", alpha = alpha)$lambda
  cvm <- sapply(1:5, function(r) {
    folds <- sample(rep(1:10, length.out = length(yy)))
    cv.glmnet(x, yy, family = "binomial", alpha = alpha, lambda = lam,
              foldid = folds, type.measure = "deviance")$cvm
  })
  fit <- glmnet(x, yy, family = "binomial", alpha = alpha, lambda = lam)
  list(fit = fit, lambda = lam[which.min(rowMeans(cvm))])
}
in_chunks <- function(nd, fun, size = 2000) {
  ch <- split(seq_len(nrow(nd)), ceiling(seq_len(nrow(nd)) / size))
  unlist(lapply(ch, function(ix) fun(nd[ix, , drop = FALSE])), use.names = FALSE)
}
fit_gbm <- function(d, depth, shrink, ntree) {
  invisible(capture.output(
    m <- gbm(form_all, data = d, distribution = "bernoulli", n.trees = ntree,
             interaction.depth = depth, shrinkage = shrink, bag.fraction = 0.5,
             n.minobsinnode = 10, cv.folds = 5, n.cores = 1, verbose = FALSE)))
  m
}

fitters <- list(
  LR = function(d) {
    m <- suppressWarnings(glm(form_all, data = d, family = binomial))
    function(nd) suppressWarnings(predict(m, nd, type = "response"))
  },
  Ridge = function(d) {
    g <- cv_glmnet_stable(xmat(d), d$y, 0)
    f <- function(nd) as.numeric(predict(g$fit, xmat(nd), s = g$lambda, type = "response"))
    attr(f, "tuned") <- c(lambda = g$lambda)
    f
  },
  LASSO = function(d) {
    g <- cv_glmnet_stable(xmat(d), d$y, 1)
    f <- function(nd) as.numeric(predict(g$fit, xmat(nd), s = g$lambda, type = "response"))
    attr(f, "coef") <- as.matrix(coef(g$fit, s = g$lambda))
    attr(f, "tuned") <- c(lambda = g$lambda)
    f
  },
  LDA = function(d) {
    m <- lda(xmat(d), grouping = d$y)
    function(nd) predict(m, xmat(nd))$posterior[, "1"]
  },
  NB = function(d) {
    m <- naiveBayes(form_all, data = transform(d, y = factor(y)))
    function(nd) predict(m, nd, type = "raw")[, "1"]
  },
  KNN = function(d) {
    tr <- train.kknn(form_all, data = transform(d, y = factor(y)), kmax = 50, kernel = "optimal")
    f <- function(nd) in_chunks(transform(nd, y = factor(y, levels = c(0, 1))),
                                function(z) predict(tr, z, type = "prob")[, "1"])
    attr(f, "tuned") <- c(k = tr$best.parameters$k)
    f
  },
  RF = function(d) {
    m <- ranger(form_all, data = transform(d, y = factor(y)), probability = TRUE,
                num.trees = 500, min.node.size = 10, num.threads = 1)
    function(nd) predict(m, nd, num.threads = 1)$predictions[, "1"]
  },
  GBM = function(d) {
    m <- fit_gbm(d, 2, 0.01, 1000)
    nt <- which.min(m$cv.error)
    f <- function(nd) predict(m, nd, n.trees = nt, type = "response")
    attr(f, "tuned") <- c(trees = nt)
    f
  }
)
# extensively tuned versions (sensitivity analysis); tuning uses development data only
RF_GRID  <- expand.grid(mtry = c(2, 4, 8), node = c(5, 10, 25, 50))
GBM_GRID <- expand.grid(depth = c(1, 2, 3), shrink = c(0.005, 0.01, 0.05))
fitters_tuned <- list(
  RFtuned = function(d) {
    dd <- transform(d, y = factor(y)); best <- NULL; err <- Inf; bi <- NA
    for (i in seq_len(nrow(RF_GRID))) {
      m <- ranger(form_all, data = dd, probability = TRUE, num.trees = 500,
                  mtry = RF_GRID$mtry[i], min.node.size = RF_GRID$node[i], num.threads = 1)
      if (m$prediction.error < err) { err <- m$prediction.error; best <- m; bi <- i }   # out-of-bag Brier score
    }
    f <- function(nd) predict(best, nd, num.threads = 1)$predictions[, "1"]
    attr(f, "tuned") <- c(mtry = RF_GRID$mtry[bi], node = RF_GRID$node[bi])
    f
  },
  GBMtuned = function(d) {
    best <- NULL; err <- Inf; bi <- NA; bnt <- NA
    for (i in seq_len(nrow(GBM_GRID))) {
      m <- fit_gbm(d, GBM_GRID$depth[i], GBM_GRID$shrink[i], 1500)
      nt <- which.min(m$cv.error)
      if (m$cv.error[nt] < err) { err <- m$cv.error[nt]; best <- m; bi <- i; bnt <- nt }  # CV deviance
    }
    f <- function(nd) predict(best, nd, n.trees = bnt, type = "response")
    attr(f, "tuned") <- c(depth = GBM_GRID$depth[bi], shrink = GBM_GRID$shrink[bi], trees = bnt)
    f
  }
)
model_names  <- names(fitters)
model_labels <- c(LR = "Logistic regression", Ridge = "Ridge", LASSO = "LASSO",
                  LDA = "LDA", NB = "Naive Bayes", KNN = "k-nearest neighbours",
                  RF = "Random forest", GBM = "Gradient boosting",
                  RFtuned = "Random forest (tuned)", GBMtuned = "Gradient boosting (tuned)")
model_text <- c(LR = "logistic regression", Ridge = "ridge regression", LASSO = "LASSO",
                LDA = "linear discriminant analysis", NB = "naive Bayes",
                KNN = "$k$-nearest neighbours", RF = "random forest", GBM = "gradient boosting")
all_fitters <- c(fitters, fitters_tuned)
safe_fit <- function(name, d) tryCatch(all_fitters[[name]](d), error = function(e) NULL)
safe_pred <- function(f, nd) if (is.null(f)) NULL else tryCatch(f(nd), error = function(e) NULL)

# -----------------------------------------------------------------------------
# 4. Performance measures
# -----------------------------------------------------------------------------
auc_fast <- function(yy, p) {
  r <- rank(p); n1 <- sum(yy == 1); n0 <- sum(yy == 0)
  (sum(r[yy == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
metrics <- c("AUC", "CITL", "Slope", "Brier", "sBrier")
perf <- function(yy, p) {
  if (is.null(p) || length(p) != length(yy) || any(!is.finite(p)))
    return(setNames(rep(NA_real_, 5), metrics))
  p  <- pmin(pmax(p, 0.001), 0.999); lp <- qlogis(p)
  citl  <- tryCatch(coef(glm(yy ~ offset(lp), family = binomial))[1], error = function(e) NA)
  slope <- tryCatch(suppressWarnings(coef(glm(yy ~ lp, family = binomial))[2]), error = function(e) NA)
  br <- mean((p - yy)^2)
  c(AUC = auc_fast(yy, p), CITL = unname(citl), Slope = unname(slope),
    Brier = br, sBrier = 1 - br / (mean(yy) * (1 - mean(yy))))
}
# .632 and .632+ bootstrap estimators for the AUC (Efron and Tibshirani 1997),
# with the AUC treated as 1 - loss and a no-information AUC of 0.5
boot632 <- function(app, oob, gamma = 0.5) {
  if (!is.finite(app) || !is.finite(oob)) return(c(p632 = NA, p632plus = NA))
  oob2 <- max(oob, gamma)
  R <- if (oob2 < app && app > gamma) (app - oob2) / (app - gamma) else 0
  R <- min(max(R, 0), 1)
  w <- 0.632 / (1 - 0.368 * R)
  c(p632 = 0.368 * app + 0.632 * oob, p632plus = (1 - w) * app + w * oob2)
}
strat_folds <- function(yy, k = 10) {
  f <- integer(length(yy))
  f[yy == 1] <- sample(rep(1:k, length.out = sum(yy == 1)))
  f[yy == 0] <- sample(rep(1:k, length.out = sum(yy == 0)))
  f
}

# -----------------------------------------------------------------------------
# 5. Case study: final models, apparent performance and performance in the evaluation sample
# -----------------------------------------------------------------------------
set.seed(SEED + 1)
final_fits <- lapply(setNames(model_names, model_names), safe_fit, d = dat)
p_orig   <- sapply(final_fits, function(f) f(dat))
apparent <- t(apply(p_orig, 2, function(p) perf(y, p)))
p_ext    <- sapply(final_fits, function(f) f(val))
external <- t(apply(p_ext, 2, function(p) perf(yv, p)))
# tuned machine-learning models (sensitivity analysis)
set.seed(SEED + 2)
tuned_fits <- lapply(setNames(names(fitters_tuned), names(fitters_tuned)), safe_fit, d = dat)
p_ext_t  <- sapply(tuned_fits, function(f) f(val))
external_t <- t(apply(p_ext_t, 2, function(p) perf(yv, p)))
apparent_t <- t(sapply(tuned_fits, function(f) perf(y, f(dat))))

# paired comparisons in the evaluation sample: bootstrap over its patients
set.seed(SEED + 3)
hb <- sapply(seq_len(B_HOLD), function(b) {
  ix <- sample.int(length(yv), replace = TRUE)
  sapply(model_names, function(m) auc_fast(yv[ix], p_ext[ix, m]))
})
auc_ci  <- t(apply(hb, 1, quantile, c(0.025, 0.975)))
diff_hb <- sweep(hb, 2, hb["LASSO", ])
diff_ci <- t(apply(diff_hb, 1, quantile, c(0.025, 0.975)))
diff_pt <- external[, "AUC"] - external["LASSO", "AUC"]

# -----------------------------------------------------------------------------
# 6. Case study: bootstrap (optimism, .632, .632+) and stability
# -----------------------------------------------------------------------------
cat("Bootstrap (case study)...\n")
boot_one <- function(b) {
  set.seed(SEED + 100000 + b)
  idx <- sample.int(n, n, replace = TRUE); db <- dat[idx, ]
  oob <- setdiff(seq_len(n), unique(idx))
  out <- list(opt = matrix(NA, length(model_names), length(metrics),
                           dimnames = list(model_names, metrics)),
              oob = setNames(rep(NA_real_, length(model_names)), model_names),
              pred = matrix(NA, n, length(model_names), dimnames = list(NULL, model_names)),
              lasso_coef = NULL)
  for (m in model_names) {
    f <- safe_fit(m, db); if (is.null(f)) next
    pb <- safe_pred(f, db); po <- safe_pred(f, dat)
    if (is.null(pb) || is.null(po)) next
    out$opt[m, ] <- perf(db$y, pb) - perf(y, po)
    if (length(unique(y[oob])) == 2) out$oob[m] <- auc_fast(y[oob], po[oob])
    out$pred[, m] <- po
    if (m == "LASSO") out$lasso_coef <- attr(f, "coef")[-1, 1]
  }
  out
}
boot_res <- mclapply(seq_len(B), boot_one, mc.cores = CORES)
opt_arr  <- simplify2array(lapply(boot_res, `[[`, "opt"))
optimism <- apply(opt_arr, c(1, 2), mean, na.rm = TRUE)
corrected <- apparent - optimism
oob_auc <- rowMeans(sapply(boot_res, `[[`, "oob"), na.rm = TRUE)
b632 <- t(sapply(model_names, function(m) boot632(apparent[m, "AUC"], oob_auc[[m]])))

coef_mat <- do.call(rbind, lapply(boot_res, `[[`, "lasso_coef"))
var_of_col <- sapply(colnames(coef_mat), function(cn) predictors[which(startsWith(cn, predictors))[1]])
sel_freq <- sapply(predictors, function(v)
  mean(rowSums(abs(coef_mat[, var_of_col == v, drop = FALSE])) > 0))
sel_by_boot <- lapply(seq_len(nrow(coef_mat)), function(i)
  sort(unique(unname(var_of_col[coef_mat[i, ] != 0]))))
sel_size <- sapply(sel_by_boot, length)

pred_arr <- simplify2array(lapply(boot_res, `[[`, "pred"))
mape <- sapply(model_names, function(m) mean(abs(pred_arr[, m, ] - p_orig[, m]), na.rm = TRUE))
mape_upper <- sapply(model_names, function(m)
  unname(quantile(rowMeans(abs(pred_arr[, m, ] - p_orig[, m]), na.rm = TRUE), 0.95)))

# -----------------------------------------------------------------------------
# 7. Case study: repeated 70/30 splits
# -----------------------------------------------------------------------------
cat("Repeated splits (case study)...\n")
split_one <- function(s) {
  set.seed(SEED + 200000 + s)
  tr <- sample.int(n, floor(0.7 * n)); te <- setdiff(seq_len(n), tr)
  t(sapply(model_names, function(m) perf(y[te], safe_pred(safe_fit(m, dat[tr, ]), dat[te, ]))))
}
split_arr <- simplify2array(mclapply(seq_len(N_SPLIT), split_one, mc.cores = CORES))
split_q <- function(metric, q) apply(split_arr[, metric, , drop = FALSE], 1, quantile, q, na.rm = TRUE)
split_events_test <- round((n - floor(0.7 * n)) * prev)
auc_split <- matrix(split_arr[, "AUC", ], nrow = dim(split_arr)[1],
                    dimnames = list(dimnames(split_arr)[[1]], NULL))
winners <- apply(auc_split, 2, function(v) names(which.max(v)))

# -----------------------------------------------------------------------------
# 8. Case study: repeated stratified 10-fold cross-validation (nested tuning)
# -----------------------------------------------------------------------------
cat("Repeated cross-validation (case study)...\n")
cv_rep <- function(r) {
  set.seed(SEED + 300000 + r)
  folds <- strat_folds(y)
  oof <- matrix(NA, n, length(model_names), dimnames = list(NULL, model_names))
  for (k in 1:10) for (m in model_names) {
    p <- safe_pred(safe_fit(m, dat[folds != k, ]), dat[folds == k, ])
    if (!is.null(p)) oof[folds == k, m] <- p
  }
  oof
}
oof_arr <- simplify2array(mclapply(seq_len(N_REP_CV), cv_rep, mc.cores = CORES))
cv_perf <- apply(sapply(seq_len(N_REP_CV), function(r)
  t(apply(oof_arr[, , r], 2, function(p) perf(y, p))), simplify = "array"),
  c(1, 2), mean, na.rm = TRUE)
p_oof <- apply(oof_arr, c(1, 2), mean, na.rm = TRUE)

# classification and decision curves in the evaluation sample
classif <- function(yy, p, thr) {
  pr <- as.integer(p >= thr)
  c(Sens = mean(pr[yy == 1] == 1), Spec = mean(pr[yy == 0] == 0),
    PPV = if (sum(pr) > 0) mean(yy[pr == 1] == 1) else NA,
    NPV = if (sum(pr == 0) > 0) mean(yy[pr == 0] == 0) else NA)
}
class_prev <- t(apply(p_ext, 2, function(p) classif(yv, p, prev)))
class_10   <- t(apply(p_ext, 2, function(p) classif(yv, p, 0.10)))
acc_null   <- 1 - prev
thr_grid <- seq(0.01, 0.30, by = 0.005)
nb <- function(p, t) mean(p >= t & yv == 1) - mean(p >= t & yv == 0) * t / (1 - t)
prev_v <- mean(yv)
dca <- bind_rows(
  lapply(model_names, function(m)
    data.frame(model = m, thr = thr_grid, nb = sapply(thr_grid, function(t) nb(p_ext[, m], t)))),
  data.frame(model = "Treat all", thr = thr_grid, nb = prev_v - (1 - prev_v) * thr_grid / (1 - thr_grid)),
  data.frame(model = "Treat none", thr = thr_grid, nb = 0))

# final LASSO model and logistic regression coefficients
lasso_final <- attr(final_fits$LASSO, "coef")
lr_full <- glm(form_all, data = dat, family = binomial)
lr_ci <- suppressMessages(confint.default(lr_full))
tuned <- lapply(final_fits, function(f) attr(f, "tuned"))
tuned_t <- lapply(tuned_fits, function(f) attr(f, "tuned"))

# -----------------------------------------------------------------------------
# 9. Simulation: learning curves, tuning sensitivity and internal validation
# -----------------------------------------------------------------------------
cat("Simulation (resampling)...\n")
IV_STRAT <- c("Apparent", "Split", "CV", "CVrep", "Bootstrap", "B632", "B632plus")
internal_estimates <- function(dd, fits) {
  yy <- dd$y; nn <- nrow(dd)
  est <- array(NA, c(length(IV_STRAT), length(IV_MODELS), 2),
               dimnames = list(IV_STRAT, IV_MODELS, c("AUC", "Slope")))
  app <- t(sapply(IV_MODELS, function(m) perf(yy, safe_pred(fits[[m]], dd))[c("AUC", "Slope")]))
  est["Apparent", , ] <- app
  # single 70/30 split
  tr <- sample.int(nn, floor(0.7 * nn)); te <- setdiff(seq_len(nn), tr)
  est["Split", , ] <- t(sapply(IV_MODELS, function(m)
    perf(yy[te], safe_pred(safe_fit(m, dd[tr, ]), dd[te, ]))[c("AUC", "Slope")]))
  # stratified 10-fold CV, repeated N_REP_CV_IV times (tuning nested within folds)
  cvr <- array(NA, c(N_REP_CV_IV, length(IV_MODELS), 2))
  for (r in seq_len(N_REP_CV_IV)) {
    folds <- strat_folds(yy)
    oof <- matrix(NA, nn, length(IV_MODELS), dimnames = list(NULL, IV_MODELS))
    for (k in 1:10) for (m in IV_MODELS) {
      p <- safe_pred(safe_fit(m, dd[folds != k, ]), dd[folds == k, ])
      if (!is.null(p)) oof[folds == k, m] <- p
    }
    cvr[r, , ] <- t(sapply(IV_MODELS, function(m) perf(yy, oof[, m])[c("AUC", "Slope")]))
  }
  est["CV", , ] <- cvr[1, , ]
  est["CVrep", , ] <- apply(cvr, c(2, 3), mean, na.rm = TRUE)
  # bootstrap: optimism correction, out-of-bag AUC for .632 and .632+
  opt <- array(NA, c(B_IV, length(IV_MODELS), 2)); oob_a <- matrix(NA, B_IV, length(IV_MODELS))
  for (b in seq_len(B_IV)) {
    idx <- sample.int(nn, nn, replace = TRUE); db <- dd[idx, ]
    oob <- setdiff(seq_len(nn), unique(idx))
    for (j in seq_along(IV_MODELS)) {
      f <- safe_fit(IV_MODELS[j], db); pf <- safe_pred(f, dd)
      opt[b, j, ] <- perf(db$y, safe_pred(f, db))[c("AUC", "Slope")] - perf(yy, pf)[c("AUC", "Slope")]
      if (!is.null(pf) && length(unique(yy[oob])) == 2) oob_a[b, j] <- auc_fast(yy[oob], pf[oob])
    }
  }
  est["Bootstrap", , ] <- est["Apparent", , ] - apply(opt, c(2, 3), mean, na.rm = TRUE)
  for (j in seq_along(IV_MODELS)) {
    bb <- boot632(est["Apparent", j, "AUC"], mean(oob_a[, j], na.rm = TRUE))
    est["B632", j, "AUC"] <- bb[["p632"]]; est["B632plus", j, "AUC"] <- bb[["p632plus"]]
  }
  est
}
lasso_sel <- function(f) {                   # selected predictors (grouped) of a LASSO fit
  if (is.null(f)) return(setNames(rep(NA, length(predictors)), predictors))
  cf <- attr(f, "coef")[-1, 1]
  vv <- sapply(names(cf), function(cn) predictors[which(startsWith(cn, predictors))[1]])
  sapply(predictors, function(v) any(cf[vv == v] != 0))
}
tasks <- do.call(rbind, lapply(SIM_SIZES, function(s)
  data.frame(n = s, rep = seq_len(if (s == N_DEV) max(SIM_REPS, IV_REPS) else SIM_REPS))))
tasks <- tasks[order(-tasks$n), ]
sim_one <- function(k) {
  nn <- tasks$n[k]; r <- tasks$rep[k]
  set.seed(SEED + 1000000 + nn * 1000 + r)
  dd <- pool[sample(nrow(pool), nn), ]
  fits <- lapply(setNames(model_names, model_names), safe_fit, d = dd)
  ext <- t(sapply(model_names, function(m) perf(yv, safe_pred(fits[[m]], val))))
  out <- list(n = nn, rep = r, events = sum(dd$y), ext = ext,
              nsel = if (!is.null(fits$LASSO)) sum(attr(fits$LASSO, "coef")[-1, 1] != 0) else NA,
              sel = lasso_sel(fits$LASSO), in_curve = r <= SIM_REPS)
  if (nn %in% TUNE_SIZES && r <= SIM_REPS) {
    ft <- lapply(setNames(names(fitters_tuned), names(fitters_tuned)), safe_fit, d = dd)
    out$ext_t <- t(sapply(names(ft), function(m) perf(yv, safe_pred(ft[[m]], val))))
    out$hyp_t <- lapply(ft, function(f) if (is.null(f)) NULL else attr(f, "tuned"))
  }
  if (nn == N_DEV && r <= IV_REPS) out$iv <- internal_estimates(dd, fits)
  out
}
sim_res <- mclapply(seq_len(nrow(tasks)), sim_one, mc.cores = CORES, mc.preschedule = FALSE)
sim_res <- sim_res[!sapply(sim_res, inherits, "try-error")]
cat("resampling tasks completed:", length(sim_res), "of", nrow(tasks), "\n")

lc <- bind_rows(lapply(sim_res, function(s) if (s$in_curve)
  data.frame(n = s$n, rep = s$rep, model = rownames(s$ext), s$ext, row.names = NULL)))
lc_sum <- lc %>% group_by(n, model) %>%
  summarise(AUC_med = median(AUC, na.rm = TRUE), AUC_lo = quantile(AUC, .25, na.rm = TRUE),
            AUC_hi = quantile(AUC, .75, na.rm = TRUE), Slope_med = median(Slope, na.rm = TRUE),
            Slope_lo = quantile(Slope, .25, na.rm = TRUE), Slope_hi = quantile(Slope, .75, na.rm = TRUE),
            sBrier_med = median(sBrier, na.rm = TRUE), .groups = "drop")
nsel_sum <- bind_rows(lapply(sim_res, function(s) if (s$in_curve) data.frame(n = s$n, nsel = s$nsel))) %>%
  group_by(n) %>% summarise(med = median(nsel, na.rm = TRUE), .groups = "drop")
# paired AUC differences with LASSO (same development sample), Monte Carlo SE
pdiff <- lc %>% group_by(n, rep) %>% mutate(diff = AUC - AUC[model == "LASSO"]) %>% ungroup() %>%
  filter(model != "LASSO") %>% group_by(n, model) %>%
  summarise(mean = mean(diff, na.rm = TRUE), mcse = sd(diff, na.rm = TRUE) / sqrt(sum(!is.na(diff))),
            lo = quantile(diff, .025, na.rm = TRUE), hi = quantile(diff, .975, na.rm = TRUE),
            p_better = mean(diff > DELTA, na.rm = TRUE), p_equiv = mean(abs(diff) < DELTA, na.rm = TRUE),
            .groups = "drop")
pen <- c("Ridge", "LASSO"); mlm <- c("KNN", "RF", "GBM")
cmp <- lc_sum %>% group_by(n) %>%
  summarise(pen_auc = max(AUC_med[model %in% pen]), ml_auc = max(AUC_med[model %in% mlm]),
            ml_best = model[model %in% mlm][which.max(AUC_med[model %in% mlm])], .groups = "drop") %>%
  mutate(diff = ml_auc - pen_auc)
# LASSO selection across development samples
sel_n <- bind_rows(lapply(sim_res, function(s) if (s$in_curve)
  data.frame(n = s$n, rep = s$rep, var = predictors, sel = as.numeric(s$sel))))
sel_n_sum <- sel_n %>% group_by(n, var) %>% summarise(freq = mean(sel, na.rm = TRUE), .groups = "drop")
sets_n <- sel_n %>% group_by(n, rep) %>% summarise(set = paste(var[sel == 1], collapse = "|"), .groups = "drop") %>%
  group_by(n) %>% summarise(distinct = n_distinct(set), reps = n(), .groups = "drop")
# tuning sensitivity
tune_lc <- bind_rows(lapply(sim_res, function(s) if (!is.null(s$ext_t))
  data.frame(n = s$n, rep = s$rep, model = rownames(s$ext_t), s$ext_t, row.names = NULL)))
tune_sum <- bind_rows(lc %>% filter(n %in% TUNE_SIZES, model %in% c("LASSO", "RF", "GBM")), tune_lc) %>%
  group_by(n, model) %>% summarise(AUC_med = median(AUC, na.rm = TRUE), Slope_med = median(Slope, na.rm = TRUE),
                                   .groups = "drop")
tune_diff <- bind_rows(tune_lc, lc %>% filter(n %in% TUNE_SIZES, model == "LASSO")) %>%
  group_by(n, rep) %>% mutate(diff = AUC - AUC[model == "LASSO"]) %>% ungroup() %>%
  filter(model != "LASSO") %>% group_by(n, model) %>%
  summarise(mean = mean(diff, na.rm = TRUE), mcse = sd(diff, na.rm = TRUE) / sqrt(sum(!is.na(diff))),
            p_better = mean(diff > DELTA, na.rm = TRUE), .groups = "drop")
# internal validation accuracy with Monte Carlo standard errors
ivs <- bind_rows(lapply(sim_res, function(s) if (!is.null(s$iv)) {
  e <- s$iv; truth <- s$ext[IV_MODELS, c("AUC", "Slope")]
  bind_rows(lapply(dimnames(e)[[1]], function(st) data.frame(rep = s$rep, strategy = st,
    model = IV_MODELS, AUC_est = e[st, , "AUC"], AUC_true = truth[, "AUC"],
    Slope_est = e[st, , "Slope"], Slope_true = truth[, "Slope"])))
}))
iv_sum <- ivs %>% mutate(eA = AUC_est - AUC_true, eS = Slope_est - Slope_true) %>%
  group_by(strategy, model) %>%
  summarise(R = sum(!is.na(eA)), biasA = mean(eA, na.rm = TRUE), mcse_biasA = sd(eA, na.rm = TRUE) / sqrt(R),
            rmseA = sqrt(mean(eA^2, na.rm = TRUE)),
            mcse_rmseA = sqrt(sum((eA^2 - mean(eA^2, na.rm = TRUE))^2, na.rm = TRUE) / (R * (R - 1))) /
                         (2 * sqrt(mean(eA^2, na.rm = TRUE))),
            biasS = median(eS, na.rm = TRUE), .groups = "drop")
ivv <- function(st, m, col) iv_sum[[col]][iv_sum$strategy == st & iv_sum$model == m]

# -----------------------------------------------------------------------------
# 10. Plasmode simulation: outcomes generated from known risk models
# -----------------------------------------------------------------------------
cat("Plasmode simulation...\n")
set.seed(SEED + 4)
true_lin <- suppressWarnings(glm(form_all, data = dat_all, family = binomial))
p_true <- list(Linear = as.numeric(predict(true_lin, dat_all, type = "response")))
gb_true <- fit_gbm(dat_all, 3, 0.02, 3000)
p_true$Nonlinear <- as.numeric(predict(gb_true, dat_all, n.trees = which.min(gb_true$cv.error), type = "response"))
# controlled scenario: non-linear and interaction component amplified threefold, event rate preserved
lp_lin <- qlogis(p_true$Linear); lp_nl <- qlogis(pmin(pmax(p_true$Nonlinear, 1e-6), 1 - 1e-6))
amp <- lp_lin + 3 * (lp_nl - lp_lin)
shift <- uniroot(function(a) mean(plogis(amp + a)) - mean(dat_all$y), c(-10, 10))$root
p_true$Strong <- plogis(amp + shift)
plas_hold <- lapply(p_true, function(p) { set.seed(SEED + 5); rbinom(length(val_idx), 1, p[val_idx]) })
pool_rows <- setdiff(seq_len(nrow(dat_all)), val_idx)          # rows of dat_all in the pool, in pool order
ptasks <- expand.grid(rep = seq_len(PLAS_REPS), n = PLAS_SIZES, dgm = names(p_true), stringsAsFactors = FALSE)
ptasks <- ptasks[order(-ptasks$n), ]
plas_one <- function(k) {
  nn <- ptasks$n[k]; r <- ptasks$rep[k]; dgm <- ptasks$dgm[k]
  set.seed(SEED + 2000000 + nn * 1000 + r + 500000 * match(dgm, names(p_true)))
  ix <- sample(length(pool_rows), nn)
  dd <- pool[ix, ]; dd$y <- rbinom(nn, 1, p_true[[dgm]][pool_rows[ix]])
  vv <- val; vv$y <- plas_hold[[dgm]]
  fits <- lapply(setNames(model_names, model_names), safe_fit, d = dd)
  ext <- t(sapply(model_names, function(m) perf(vv$y, safe_pred(fits[[m]], vv))))
  data.frame(dgm = dgm, n = nn, rep = r, model = model_names, ext, row.names = NULL)
}
plas <- bind_rows(mclapply(seq_len(nrow(ptasks)), plas_one, mc.cores = CORES, mc.preschedule = FALSE))
plas_true_auc <- sapply(names(p_true), function(dgm) auc_fast(plas_hold[[dgm]], p_true[[dgm]][val_idx]))
plas_sum <- plas %>% group_by(dgm, n, model) %>%
  summarise(AUC_med = median(AUC, na.rm = TRUE), Slope_med = median(Slope, na.rm = TRUE), .groups = "drop")
plas_diff <- plas %>% group_by(dgm, n, rep) %>% mutate(diff = AUC - AUC[model == "LASSO"]) %>% ungroup() %>%
  filter(model != "LASSO") %>% group_by(dgm, n, model) %>%
  summarise(mean = mean(diff, na.rm = TRUE), mcse = sd(diff, na.rm = TRUE) / sqrt(sum(!is.na(diff))),
            p_better = mean(diff > DELTA, na.rm = TRUE), .groups = "drop")

# -----------------------------------------------------------------------------
# 11. Figures
# -----------------------------------------------------------------------------
theme_set(theme_bw(base_size = 11))
lab <- function(m) factor(model_labels[m], levels = model_labels[model_names])

# (a) repeated split-sample AUC and slope, with CV and evaluation-sample values
sp <- bind_rows(lapply(seq_len(dim(split_arr)[3]), function(s)
  data.frame(model = model_names, AUC = split_arr[, "AUC", s], Slope = split_arr[, "Slope", s])))
ref <- data.frame(model = model_names, cvA = cv_perf[, "AUC"], exA = external[, "AUC"],
                  cvS = cv_perf[, "Slope"], exS = external[, "Slope"])
g1 <- ggplot(sp, aes(lab(model), AUC)) + geom_boxplot(outlier.size = 0.6) +
  geom_point(data = ref, aes(y = cvA), colour = "#c0392b", shape = 18, size = 3) +
  geom_point(data = ref, aes(y = exA), colour = "#1f4e79", shape = 124, size = 6) +
  labs(x = NULL, y = "AUC in the 30% test set") + coord_flip()
g2 <- ggplot(sp, aes(lab(model), Slope)) + geom_boxplot(outlier.size = 0.6) +
  geom_hline(yintercept = 1, linetype = 2) +
  geom_point(data = ref, aes(y = cvS), colour = "#c0392b", shape = 18, size = 3) +
  geom_point(data = ref, aes(y = exS), colour = "#1f4e79", shape = 124, size = 6) +
  scale_y_continuous(limits = c(0, 3), oob = scales::squish) +
  labs(x = NULL, y = "Calibration slope in the 30% test set") + coord_flip() +
  theme(axis.text.y = element_blank())
ggsave("figures/fig_split_variability.pdf", g1 + g2, width = 9, height = 4.2)

# (b) calibration curves: cross-validated (development) and evaluation sample
cal_curve <- function(yy, p, where) {
  grid <- seq(0.005, 0.5, length.out = 100)
  lo <- suppressWarnings(loess(yy ~ p, span = 0.75, degree = 1))
  gr <- grid[grid >= min(p) & grid <= max(p)]
  data.frame(p = gr, obs = pmin(pmax(predict(lo, newdata = data.frame(p = gr)), 0), 1), where = where)
}
cal <- bind_rows(lapply(model_names, function(m) bind_rows(
  cbind(model = m, cal_curve(y, p_oof[, m], "Development cohort (cross-validation)")),
  cbind(model = m, cal_curve(yv, p_ext[, m], "Evaluation sample")))))
g3 <- ggplot(cal, aes(p, obs, colour = where, linetype = where)) +
  geom_abline(linetype = 3, colour = "grey50") + geom_line(linewidth = 0.7) +
  facet_wrap(~ lab(model), nrow = 2) + coord_cartesian(xlim = c(0, 0.5), ylim = c(0, 0.5)) +
  scale_colour_manual(values = c("#c0392b", "#1f4e79")) +
  labs(x = "Predicted risk of 30-day death", y = "Observed proportion", colour = NULL, linetype = NULL) +
  theme(legend.position = "bottom")
ggsave("figures/fig_calibration.pdf", g3, width = 9, height = 5.4)

# (c) decision curves in the evaluation sample
dsel <- dca %>% filter(model %in% c("LR", "LASSO", "RF", "GBM", "Treat all", "Treat none")) %>%
  mutate(model = recode(model, !!!as.list(model_labels)))
g4 <- ggplot(dsel, aes(thr, nb, colour = model, linetype = model)) + geom_line(linewidth = 0.7) +
  coord_cartesian(ylim = c(-0.01, prev_v * 1.05)) +
  labs(x = "Threshold probability", y = "Net benefit", colour = NULL, linetype = NULL) +
  theme_bw(base_size = 9) + theme(legend.position = "bottom") +
  guides(colour = guide_legend(nrow = 3), linetype = guide_legend(nrow = 3))
ggsave("figures/fig_dca.pdf", g4, width = 3.6, height = 3.6)

# (d) ROC curves in the evaluation sample (1000 thresholds)
roc_df <- bind_rows(lapply(model_names, function(m) {
  th <- unique(quantile(p_ext[, m], seq(0, 1, length.out = 1000), names = FALSE))
  data.frame(model = m, fpr = c(1, sapply(th, function(t) mean(p_ext[yv == 0, m] >= t)), 0),
             tpr = c(1, sapply(th, function(t) mean(p_ext[yv == 1, m] >= t)), 0))
}))
g7 <- ggplot(roc_df, aes(fpr, tpr, colour = lab(model))) +
  geom_abline(linetype = 2, colour = "grey60") + geom_path(linewidth = 0.5) +
  coord_equal() + labs(x = "1 - specificity", y = "Sensitivity", colour = NULL) +
  theme_bw(base_size = 9) + theme(legend.position = "bottom") + guides(colour = guide_legend(nrow = 4))
ggsave("figures/fig_roc.pdf", g7, width = 3.6, height = 4.6)

# (e) prediction instability plots (PNG: many points)
inst <- bind_rows(lapply(c("LR", "LASSO", "RF", "GBM"), function(m) {
  bsel <- seq_len(min(200, dim(pred_arr)[3]))
  data.frame(model = m, orig = rep(p_orig[, m], length(bsel)), boot = as.vector(pred_arr[, m, bsel]))
}))
g5 <- ggplot(inst, aes(orig, boot)) + geom_point(alpha = 0.03, size = 0.3) +
  geom_abline(colour = "#c0392b") + facet_wrap(~ lab(model), nrow = 1) +
  coord_equal(xlim = c(0, 0.6), ylim = c(0, 0.6)) +
  labs(x = "Risk from the model developed on the full development cohort", y = "Risk from bootstrap models")
unlink("figures/fig_instability.pdf")
ggsave("figures/fig_instability.png", g5, width = 9, height = 3.2, dpi = 300)

# (f) LASSO selection frequency (case study) and across development sizes
sf <- data.frame(var = var_labels[predictors], freq = sel_freq) %>% mutate(var = reorder(var, freq))
g6 <- ggplot(sf, aes(freq, var)) + geom_col(fill = "#1f4e79") +
  scale_x_continuous(labels = scales::percent, limits = c(0, 1)) +
  labs(x = "Selected in bootstrap LASSO models", y = NULL) + theme_bw(base_size = 9)
ggsave("figures/fig_selection.pdf", g6, width = 3.6, height = 3.8)
ord_var <- levels(sf$var)
g6b <- ggplot(sel_n_sum %>% mutate(var = factor(var_labels[var], levels = ord_var), n = factor(n)),
              aes(n, var, fill = freq)) + geom_tile(colour = "white") +
  geom_text(aes(label = round(100 * freq)), size = 2.4) +
  scale_fill_gradient(low = "#f7fbff", high = "#1f4e79", labels = scales::percent, limits = c(0, 1)) +
  labs(x = "Size of the development sample", y = NULL, fill = "Selected") + theme_bw(base_size = 9) +
  theme(legend.position = "bottom")
ggsave("figures/fig_selection_n.pdf", g6b, width = 3.6, height = 4.6)

# (g) learning curves in the evaluation sample
lcp <- lc_sum %>% mutate(model = lab(model))
g8a <- ggplot(lcp, aes(n, AUC_med, colour = model, shape = model)) +
  geom_line() + geom_point(size = 1.6) +
  scale_x_continuous(trans = "log2", breaks = SIM_SIZES) + scale_shape_manual(values = 0:7) +
  labs(x = "Size of the development sample", y = "AUC (median)", colour = NULL, shape = NULL)
g8b <- ggplot(lcp, aes(n, Slope_med, colour = model, shape = model)) +
  geom_hline(yintercept = 1, linetype = 2) + geom_line() + geom_point(size = 1.6) +
  scale_x_continuous(trans = "log2", breaks = SIM_SIZES) + scale_shape_manual(values = 0:7) +
  coord_cartesian(ylim = c(0, 1.5)) +
  labs(x = "Size of the development sample", y = "Calibration slope (median)", colour = NULL, shape = NULL)
ggsave("figures/fig_learning.pdf", (g8a + g8b) + plot_layout(guides = "collect") &
         theme(legend.position = "bottom"), width = 9, height = 4.6)

# (h) accuracy of internal validation at n = N_DEV
st_labels <- c(Apparent = "Apparent", Split = "Single split", CV = "10-fold CV", CVrep = "Repeated CV",
               Bootstrap = "Bootstrap", B632 = ".632", B632plus = ".632+")
ivp <- ivs %>% mutate(strategy = factor(st_labels[strategy], levels = st_labels),
                      model = lab(model), eA = AUC_est - AUC_true, eS = Slope_est - Slope_true)
g9a <- ggplot(ivp, aes(strategy, eA)) + geom_hline(yintercept = 0, linetype = 2) +
  geom_boxplot(outlier.size = 0.4) + facet_wrap(~ model, nrow = 1) +
  labs(x = NULL, y = "Estimated minus reference AUC") + theme(axis.text.x = element_text(angle = 45, hjust = 1))
g9b <- ggplot(ivp %>% filter(strategy %in% st_labels[c("Split", "CV", "CVrep", "Bootstrap")]), aes(strategy, eS)) +
  geom_hline(yintercept = 0, linetype = 2) + geom_boxplot(outlier.size = 0.4) +
  facet_wrap(~ model, nrow = 1) + coord_cartesian(ylim = c(-1.5, 1.5)) +
  labs(x = NULL, y = "Estimated minus reference slope") + theme(axis.text.x = element_text(angle = 45, hjust = 1))
ggsave("figures/fig_internal_accuracy.pdf", g9a / g9b, width = 9, height = 6.8)

# (i) plasmode simulation: learning curves under the two data-generating mechanisms
dgm_lab <- c(Linear = "Linear main effects", Nonlinear = "Estimated non-linear effects",
             Strong = "Amplified non-linear effects")
psp <- plas_sum %>% mutate(model = lab(model), dgm = factor(dgm_lab[dgm], levels = dgm_lab))
truth_df <- data.frame(dgm = factor(dgm_lab, levels = dgm_lab), auc = unname(plas_true_auc[names(dgm_lab)]))
g10 <- ggplot(psp, aes(n, AUC_med, colour = model, shape = model)) +
  geom_hline(data = truth_df, aes(yintercept = auc), linetype = 2, colour = "grey40") +
  geom_line() + geom_point(size = 1.6) + facet_wrap(~ dgm) +
  scale_x_continuous(trans = "log2", breaks = PLAS_SIZES) + scale_shape_manual(values = 0:7) +
  labs(x = "Size of the development sample", y = "AUC (median)", colour = NULL, shape = NULL) +
  theme(legend.position = "bottom")
ggsave("figures/fig_plasmode.pdf", g10, width = 9, height = 4.2)

# -----------------------------------------------------------------------------
# 12. LaTeX output
# -----------------------------------------------------------------------------
f2 <- function(x) formatC(x, format = "f", digits = 2)
f3 <- function(x) formatC(x, format = "f", digits = 3)
f1 <- function(x) formatC(x, format = "f", digits = 1)
fg <- function(x) formatC(x, format = "g", digits = 3)
big <- function(x) format(x, big.mark = ",")
bigm <- function(x) gsub(",", "{,}", big(x), fixed = TRUE)   # for use inside $...$
pc <- function(x) paste0(f1(100 * x), "\\%")
pc0 <- function(x) paste0(formatC(100 * x, format = "f", digits = 0), "\\%")
minus <- function(x) gsub("(^|[ &({])-([0-9])", "\\1$-$\\2",
  gsub("(^|[ &({])-(0\\.0+)(?![0-9])", "\\1\\2", x, perl = TRUE))   # no sign on values that round to zero
minus_k <- function(x) gsub("k-nearest", "$k$-nearest", minus(x), fixed = TRUE)
and_join <- function(x) if (length(x) <= 1) x else paste(paste(x[-length(x)], collapse = ", "), "and", x[length(x)])
num_word <- function(k) c("no", "one", "two", "three", "four", "five", "six", "seven", "eight",
  "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen")[k + 1]
mac <- character()
def <- function(name, value) mac[[name]] <<- sprintf("\\renewcommand{\\%s}{%s}", name, value)
key <- c(LR = "LR", Ridge = "Ridge", LASSO = "Lasso", LDA = "LDA", NB = "NB", KNN = "KNN", RF = "RF", GBM = "GBM",
         RFtuned = "RFtuned", GBMtuned = "GBMtuned")

# data and design
def("NTrial", big(flow$n_all)); def("NTrialDeaths", big(flow$ev_all)); def("PctTrialEvents", pc(flow$ev_all / flow$n_all))
def("NRegions", flow$n_regions); def("NTruncSBP", flow$n_trunc_sbp); def("NTruncPulse", flow$n_trunc_pulse)
def("NVal", big(flow$n_val)); def("NValDeaths", big(flow$ev_val)); def("PctValEvents", pc(prev_v))
def("NPool", big(flow$n_pool)); def("NPoolDeaths", big(flow$ev_pool))
def("NDev", big(n)); def("NDevDeaths", sum(y)); def("PctDevEvents", pc(prev))
def("NParams", n_par); def("NPredictors", length(predictors)); def("EPP", f1(sum(y) / n_par))
def("PmssN", big(pms$sample_size)); def("PmssEvents", ceiling(pms$events)); def("ExpShrink", f2(exp_shrink))
def("AccNull", pc(acc_null)); def("NBoot", B); def("NSplit", N_SPLIT); def("NRepCV", N_REP_CV)
def("NRepCVIV", N_REP_CV_IV); def("BHold", big(B_HOLD)); def("DeltaAUC", f2(DELTA))
def("SplitTestEvents", split_events_test); def("SimReps", SIM_REPS); def("IVReps", IV_REPS); def("BIV", B_IV)
def("PlasReps", PLAS_REPS)
def("SimSizeMin", min(SIM_SIZES)); def("SimSizeMax", big(max(SIM_SIZES))); def("NSimSizes", num_word(length(SIM_SIZES)))
def("SimSizesList", and_join(big(SIM_SIZES))); def("TuneSizesList", and_join(big(TUNE_SIZES)))
def("PlasSizeMin", min(PLAS_SIZES)); def("PlasSizeMax", big(max(PLAS_SIZES)))
def("SimTasks", big(nrow(tasks))); def("PlasTasks", big(nrow(ptasks)))
def("ShrinkLR", f2(corrected["LR", "Slope"])); def("LassoNSelected", sum(lasso_final[-1, 1] != 0))
for (m in model_names) {
  k <- key[[m]]
  def(paste0("AUCapp", k), f3(apparent[m, "AUC"]))
  def(paste0("AUCcv", k), f3(cv_perf[m, "AUC"])); def(paste0("Slopecv", k), f2(cv_perf[m, "Slope"]))
  def(paste0("CITLcv", k), f2(cv_perf[m, "CITL"]))
  def(paste0("AUCext", k), f3(external[m, "AUC"])); def(paste0("Slopeext", k), f2(external[m, "Slope"]))
  def(paste0("CITLext", k), f2(external[m, "CITL"])); def(paste0("sBrierext", k), f3(external[m, "sBrier"]))
  def(paste0("AUCextLo", k), f3(auc_ci[m, 1])); def(paste0("AUCextHi", k), f3(auc_ci[m, 2]))
  def(paste0("DiffExt", k), f3(diff_pt[[m]])); def(paste0("DiffExtLo", k), f3(diff_ci[m, 1]))
  def(paste0("DiffExtHi", k), f3(diff_ci[m, 2]))
  def(paste0("AUCboot", k), f3(corrected[m, "AUC"])); def(paste0("Slopeboot", k), f2(corrected[m, "Slope"]))
  def(paste0("AUCbsix", k), f3(b632[m, "p632"])); def(paste0("AUCbsixplus", k), f3(b632[m, "p632plus"]))
  def(paste0("MAPE", k), f3(mape[[m]])); def(paste0("MAPEhi", k), f3(mape_upper[[m]]))
  def(paste0("SplitAUCLo", k), f3(split_q("AUC", 0.025)[[m]])); def(paste0("SplitAUCHi", k), f3(split_q("AUC", 0.975)[[m]]))
  def(paste0("SplitSlopeLo", k), f2(split_q("Slope", 0.025)[[m]])); def(paste0("SplitSlopeHi", k), f2(split_q("Slope", 0.975)[[m]]))
}
for (m in names(fitters_tuned)) {
  def(paste0("AUCext", key[[m]]), f3(external_t[m, "AUC"])); def(paste0("Slopeext", key[[m]]), f2(external_t[m, "Slope"]))
}
best_of <- function(v, set) set[which.max(v[set])]
def("AUCcvMin", f3(min(cv_perf[, "AUC"]))); def("AUCcvMax", f3(max(cv_perf[, "AUC"])))
def("AUCcvBest", model_text[[names(which.max(cv_perf[, "AUC"]))]])
def("AUCcvWorst", model_text[[names(which.min(cv_perf[, "AUC"]))]])
def("AUCextMin", f3(min(external[, "AUC"]))); def("AUCextMax", f3(max(external[, "AUC"])))
def("AUCextBest", model_text[[names(which.max(external[, "AUC"]))]])
def("AUCextWorst", model_text[[names(which.min(external[, "AUC"]))]])
def("SlopecvMin", f2(min(cv_perf[, "Slope"]))); def("SlopecvMax", f2(max(cv_perf[, "Slope"])))
def("SlopeextMin", f2(min(external[, "Slope"]))); def("SlopeextMax", f2(max(external[, "Slope"])))
def("AUCappMax", f3(max(apparent[, "AUC"]))); def("AUCappMaxModel", model_text[[names(which.max(apparent[, "AUC"]))]])
bp_ex <- best_of(external[, "AUC"], pen); bm_ex <- best_of(external[, "AUC"], mlm)
def("BestPenExt", model_text[[bp_ex]]); def("BestMLExt", model_text[[bm_ex]])
def("AUCdiffExt", f3(external[bm_ex, "AUC"] - external[bp_ex, "AUC"]))
def("CVErrMaxAUC", f3(max(abs(cv_perf[, "AUC"] - external[, "AUC"]))))
def("CVErrMaxAUCModel", model_text[[names(which.max(abs(cv_perf[, "AUC"] - external[, "AUC"])))]])
nonknn <- setdiff(model_names, c("KNN", "LASSO"))
def("DiffExtMaxAbs", f3(max(abs(diff_pt[nonknn]))))
best_cv <- names(which.max(cv_perf[, "AUC"])); worst_cv <- names(which.min(cv_perf[, "AUC"]))
def("SplitWinnersWord", num_word(length(unique(winners))))
def("SplitWinBestN", sum(winners == best_cv)); def("SplitWinBestPct", pc(mean(winners == best_cv)))
def("SplitWinWorstN", sum(winners == worst_cv))
core <- names(sort(sel_freq[sel_freq >= 0.95], decreasing = TRUE)); other <- sel_freq[sel_freq < 0.95]
def("SelAlwaysWord", num_word(length(core))); def("SelAlwaysNames", and_join(unname(text_labels[core])))
def("SelOtherMin", pc(min(other))); def("SelOtherMax", pc(max(other)))
def("SelSetsN", length(unique(sapply(sel_by_boot, paste, collapse = "|"))))
def("SelSizeMin", min(sel_size)); def("SelSizeMax", max(sel_size)); def("SelSizeMed", format(median(sel_size)))
def("MAPELassoRel", paste0(formatC(100 * mape[["LASSO"]] / prev, format = "f", digits = 0), "\\%"))
def("SensPrevLasso", pc(class_prev["LASSO", "Sens"])); def("SpecPrevLasso", pc(class_prev["LASSO", "Spec"]))
def("ThrPrev", pc(prev))
def("RidgeLambda", fg(tuned$Ridge[["lambda"]])); def("LassoLambda", fg(tuned$LASSO[["lambda"]]))
def("KNNk", tuned$KNN[["k"]]); def("GBMtrees", tuned$GBM[["trees"]])
# learning curves and paired differences
lcv <- function(nn, m, col) lc_sum[[col]][lc_sum$n == nn & lc_sum$model == m]
pdv <- function(nn, m, col) pdiff[[col]][pdiff$n == nn & pdiff$model == m]
for (m in model_names) {
  k <- key[[m]]
  def(paste0("LCAUCsmall", k), f3(lcv(min(SIM_SIZES), m, "AUC_med")))
  def(paste0("LCAUCdev", k), f3(lcv(N_DEV, m, "AUC_med")))
  def(paste0("LCAUClarge", k), f3(lcv(max(SIM_SIZES), m, "AUC_med")))
  def(paste0("LCSlopesmall", k), f2(lcv(min(SIM_SIZES), m, "Slope_med")))
  def(paste0("LCSlopedev", k), f2(lcv(N_DEV, m, "Slope_med")))
  def(paste0("LCSlopelarge", k), f2(lcv(max(SIM_SIZES), m, "Slope_med")))
}
mlpd <- pdiff %>% filter(model %in% mlm)
def("MLDiffMax", f3(max(mlpd$mean))); def("MLDiffMaxN", big(mlpd$n[which.max(mlpd$mean)]))
def("MLDiffMaxModel", model_text[[mlpd$model[which.max(mlpd$mean)]]])
def("MLDiffMaxMCSE", f3(mlpd$mcse[which.max(mlpd$mean)]))
def("MLBetterMax", pc0(max(mlpd$p_better)))
def("MLBetterMaxN", big(mlpd$n[which.max(mlpd$p_better)]))
def("MLBetterMaxModel", model_text[[mlpd$model[which.max(mlpd$p_better)]]])
def("DiffLarge", f3(cmp$diff[cmp$n == max(SIM_SIZES)]))
def("BestMLLarge", model_text[[cmp$ml_best[cmp$n == max(SIM_SIZES)]]])
def("NselSmall", format(nsel_sum$med[nsel_sum$n == min(SIM_SIZES)]))
def("NselLarge", format(nsel_sum$med[nsel_sum$n == max(SIM_SIZES)]))
def("SetsDev", sets_n$distinct[sets_n$n == N_DEV]); def("SetsDevReps", sets_n$reps[sets_n$n == N_DEV])
def("SetsLarge", sets_n$distinct[sets_n$n == max(SIM_SIZES)]); def("SetsLargeReps", sets_n$reps[sets_n$n == max(SIM_SIZES)])
# tuning sensitivity
tsv <- function(nn, m, col) tune_sum[[col]][tune_sum$n == nn & tune_sum$model == m]
tdv <- function(nn, m, col) tune_diff[[col]][tune_diff$n == nn & tune_diff$model == m]
for (s in TUNE_SIZES) for (m in c("RF", "GBM", "RFtuned", "GBMtuned", "LASSO")) {
  def(paste0("TuneAUC", key[[m]], ifelse(s == N_DEV, "dev", "large")), f3(tsv(s, m, "AUC_med")))
  def(paste0("TuneSlope", key[[m]], ifelse(s == N_DEV, "dev", "large")), f2(tsv(s, m, "Slope_med")))
}
for (s in TUNE_SIZES) for (m in c("RFtuned", "GBMtuned")) {
  def(paste0("TuneDiff", key[[m]], ifelse(s == N_DEV, "dev", "large")), f3(tdv(s, m, "mean")))
  def(paste0("TuneBetter", key[[m]], ifelse(s == N_DEV, "dev", "large")), pc0(tdv(s, m, "p_better")))
}
def("RFtunedMtry", tuned_t$RFtuned[["mtry"]]); def("RFtunedNode", tuned_t$RFtuned[["node"]])
def("GBMtunedDepth", tuned_t$GBMtuned[["depth"]]); def("GBMtunedShrink", tuned_t$GBMtuned[["shrink"]])
def("GBMtunedTrees", tuned_t$GBMtuned[["trees"]])
# internal validation accuracy (n = N_DEV)
ivk <- c(Apparent = "App", Split = "Split", CV = "CV", CVrep = "CVrep", Bootstrap = "Boot", B632 = "Bsix", B632plus = "Bsixplus")
for (st in names(ivk)) for (m in IV_MODELS) {
  def(paste0("IVbias", ivk[[st]], key[[m]]), f3(ivv(st, m, "biasA")))
  def(paste0("IVrmse", ivk[[st]], key[[m]]), f3(ivv(st, m, "rmseA")))
  def(paste0("IVmcse", ivk[[st]], key[[m]]), f3(ivv(st, m, "mcse_biasA")))
}
# plasmode
pls <- function(dgm, nn, m, col) plas_sum[[col]][plas_sum$dgm == dgm & plas_sum$n == nn & plas_sum$model == m]
pld <- function(dgm, nn, m, col) plas_diff[[col]][plas_diff$dgm == dgm & plas_diff$n == nn & plas_diff$model == m]
def("PlasTrueLin", f3(plas_true_auc[["Linear"]])); def("PlasTrueNL", f3(plas_true_auc[["Nonlinear"]]))
def("PlasTrueStr", f3(plas_true_auc[["Strong"]]))
for (dgm in c("Linear", "Nonlinear", "Strong")) {
  dk <- c(Linear = "Lin", Nonlinear = "NL", Strong = "Str")[[dgm]]
  for (m in c("LR", "LASSO", "RF", "GBM", "KNN")) {
    def(paste0("Plas", dk, key[[m]], "large"), f3(pls(dgm, max(PLAS_SIZES), m, "AUC_med")))
    def(paste0("Plas", dk, key[[m]], "dev"), f3(pls(dgm, N_DEV, m, "AUC_med")))
  }
  for (m in c("RF", "GBM")) {
    def(paste0("PlasDiff", dk, key[[m]], "large"), f3(pld(dgm, max(PLAS_SIZES), m, "mean")))
    def(paste0("PlasDiff", dk, key[[m]], "dev"), f3(pld(dgm, N_DEV, m, "mean")))
  }
}
for (dgm in c("Nonlinear", "Strong")) {
  pnl <- plas_diff %>% filter(dgm == !!dgm, model %in% c("RF", "GBM"), mean > DELTA)
  def(paste0("Plas", c(Nonlinear = "NL", Strong = "Str")[[dgm]], "AheadN"), if (nrow(pnl)) big(min(pnl$n)) else "none")
}
def("RunDate", format(Sys.Date(), "%d %B %Y"))
def("RVersion", paste(R.version$major, R.version$minor, sep = "."))
writeLines(c("% Generated by scripts/analysis.R -- do not edit by hand",
             "\\resultsavailabletrue", minus(unname(mac))), "results/numbers.tex")

# Table: candidate predictors
pred_rows <- list(
  c("Age", "Age at admission (years)", "Continuous"),
  c("Female", "Sex (female versus male)", "Binary"),
  c("Killip", "Clinical signs of heart failure at presentation", "Categorical (I, II, III--IV)"),
  c("SBP", "Systolic blood pressure at presentation (mmHg)", "Continuous"),
  c("Pulse", "Heart rate at presentation (beats per minute)", "Continuous"),
  c("Anterior", "Anterior location of the infarct", "Binary"),
  c("TimeToRelief", "Time to relief of chest pain longer than 1 hour", "Binary"),
  c("STLeads", "Number of ECG leads with ST elevation", "Count"),
  c("PrevMI", "History of myocardial infarction", "Binary"),
  c("Angina", "History of angina pectoris", "Binary"),
  c("PrevCVD", "History of cerebrovascular disease", "Binary"),
  c("PrevCABG", "History of coronary artery bypass grafting", "Binary"),
  c("FamHistory", "Family history of myocardial infarction", "Binary"),
  c("Hypertension", "History of hypertension", "Binary"),
  c("Diabetes", "Diabetes mellitus", "Binary"),
  c("Smoking", "Smoking status", "Categorical (never, former, current)"),
  c("Height", "Height (cm)", "Continuous"),
  c("Weight", "Weight (kg)", "Continuous"))
writeLines(c("\\begin{tabular}{lll}", "\\toprule", "Predictor & Definition & Type \\\\", "\\midrule",
  sapply(pred_rows, function(r) sprintf("%s & %s & %s \\\\", var_labels[[r[1]]], r[2], r[3])),
  "\\bottomrule", "\\end{tabular}"), "results/tab_predictors.tex")

# Table: characteristics of the development cohort and the evaluation sample
desc_row <- function(v) {
  s_cont <- function(z) sprintf("%s (%s--%s)", f1(median(z)), f1(quantile(z, .25)), f1(quantile(z, .75)))
  s_bin  <- function(z, l) sprintf("%s (%s)", big(sum(z == l)), f1(100 * mean(z == l)))
  if (v %in% cont_vars)
    return(sprintf("%s, median (IQR) & %s & %s \\\\", var_labels[[v]], s_cont(dat[[v]]), s_cont(val[[v]])))
  lev <- levels(dat[[v]])
  if (length(lev) == 2)
    return(sprintf("%s, n (\\%%) & %s & %s \\\\", var_labels[[v]], s_bin(dat[[v]], "1"), s_bin(val[[v]], "1")))
  c(sprintf("%s, n (\\%%) & & \\\\", var_labels[[v]]),
    sapply(lev, function(l) sprintf("\\quad %s & %s & %s \\\\", l, s_bin(dat[[v]], l), s_bin(val[[v]], l))))
}
tab1 <- c("\\begin{tabular}{lcc}", "\\toprule",
  sprintf("Characteristic & Development cohort ($n=%s$) & Evaluation sample ($n=%s$) \\\\", bigm(n), bigm(nrow(val))),
  "\\midrule",
  sprintf("30-day mortality, n (\\%%) & %s (%s) & %s (%s) \\\\", sum(y), f1(100 * prev), big(sum(yv)), f1(100 * prev_v)),
  unlist(lapply(predictors, desc_row)), "\\bottomrule", "\\end{tabular}")
writeLines(gsub("III-IV", "III--IV", tab1, fixed = TRUE), "results/tab_descriptives.tex")

# Table: internal and evaluation-sample performance (case study)
tab2 <- c("\\begin{tabular}{lccccccccc}", "\\toprule",
  "& \\multicolumn{3}{c}{AUC} & \\multicolumn{2}{c}{Calibration slope} & \\multicolumn{2}{c}{CITL} & \\multicolumn{2}{c}{Scaled Brier} \\\\",
  "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
  "Model & Apparent & CV & Evaluation & CV & Evaluation & CV & Evaluation & CV & Evaluation \\\\", "\\midrule",
  sapply(model_names, function(m) sprintf("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\",
    model_labels[[m]], f3(apparent[m, "AUC"]), f3(cv_perf[m, "AUC"]), f3(external[m, "AUC"]),
    f2(cv_perf[m, "Slope"]), f2(external[m, "Slope"]), f2(cv_perf[m, "CITL"]), f2(external[m, "CITL"]),
    f3(cv_perf[m, "sBrier"]), f3(external[m, "sBrier"]))),
  "\\bottomrule", "\\end{tabular}")
writeLines(minus_k(tab2), "results/tab_performance.tex")

# Table: AUC in the evaluation sample with 95% CI and paired differences with LASSO (case study)
tab11 <- c("\\begin{tabular}{lcc}", "\\toprule",
  "Model & AUC (95\\% CI) & Difference from LASSO (95\\% CI) \\\\", "\\midrule",
  sapply(model_names, function(m) sprintf("%s & %s (%s--%s) & %s \\\\", model_labels[[m]],
    f3(external[m, "AUC"]), f3(auc_ci[m, 1]), f3(auc_ci[m, 2]),
    if (m == "LASSO") "reference" else sprintf("%s (%s to %s)", f3(diff_pt[[m]]), f3(diff_ci[m, 1]), f3(diff_ci[m, 2])))),
  "\\bottomrule", "\\end{tabular}")
writeLines(minus_k(tab11), "results/tab_paired.tex")

# Table: split-sample variability and stability (case study)
writeLines(minus_k(c("\\begin{tabular}{lcccc}", "\\toprule",
  "& \\multicolumn{2}{c}{70/30 splits, 95\\% range} & & \\\\", "\\cmidrule(lr){2-3}",
  "Model & AUC & Calibration slope & MAPE & MAPE, 95th percentile \\\\", "\\midrule",
  sapply(model_names, function(m) sprintf("%s & %s--%s & %s--%s & %s & %s \\\\",
    model_labels[[m]], f3(split_q("AUC", .025)[[m]]), f3(split_q("AUC", .975)[[m]]),
    f2(split_q("Slope", .025)[[m]]), f2(split_q("Slope", .975)[[m]]), f3(mape[[m]]), f3(mape_upper[[m]]))),
  "\\bottomrule", "\\end{tabular}")), "results/tab_variability.tex")

# Table: final LASSO model and logistic regression odds ratios
pretty_term <- function(t) {
  if (t == "(Intercept)") return("Intercept")
  v <- predictors[which(startsWith(t, predictors))[1]]
  lvl <- sub(v, "", t, fixed = TRUE)
  if (lvl %in% c("", "1")) var_labels[[v]] else paste0(var_labels[[v]], ": ", lvl)
}
lr_coef <- coef(lr_full)
tab4 <- c("\\begin{tabular}{lccc}", "\\toprule",
  "Predictor & LASSO coefficient & LASSO OR & LR OR (95\\% CI) \\\\", "\\midrule",
  sapply(rownames(lasso_final), function(t) {
    lc <- lasso_final[t, 1]
    lr <- if (t != "(Intercept)" && t %in% names(lr_coef))
      sprintf("%s (%s--%s)", f2(exp(lr_coef[[t]])), f2(exp(lr_ci[t, 1])), f2(exp(lr_ci[t, 2]))) else "--"
    sprintf("%s & %s & %s & %s \\\\", pretty_term(t),
            if (lc == 0) "0 (not selected)" else formatC(lc, format = "f", digits = 3),
            if (lc == 0 || t == "(Intercept)") "--" else f2(exp(lc)), lr)
  }), "\\bottomrule", "\\end{tabular}")
writeLines(minus(gsub("III-IV", "III--IV", tab4, fixed = TRUE)), "results/tab_final_model.tex")

# Table: accuracy of internal validation (n = N_DEV), with Monte Carlo SEs
st_lab <- c(Apparent = "Apparent", Split = "Single 70/30 split", CV = "10-fold CV",
            CVrep = sprintf("%d $\\times$ 10-fold CV", N_REP_CV_IV), Bootstrap = "Bootstrap optimism correction",
            B632 = ".632 bootstrap", B632plus = ".632+ bootstrap")
cell <- function(st, m, a, b, fmt = f3) {
  v <- ivv(st, m, a); s <- ivv(st, m, b)
  if (!length(v) || !is.finite(v)) "--" else sprintf("%s (%s)", fmt(v), fmt(s))
}
tab9 <- c(sprintf("\\begin{tabular}{l%s}", paste(rep("c", length(IV_MODELS)), collapse = "")), "\\toprule",
  paste("Strategy &", paste(sapply(IV_MODELS, function(m) model_labels[[m]]), collapse = " & "), "\\\\"),
  "\\midrule", sprintf("\\multicolumn{%d}{l}{\\emph{Mean error (bias) of the estimated AUC (Monte Carlo SE)}} \\\\", length(IV_MODELS) + 1),
  sapply(names(st_lab), function(st) paste(st_lab[[st]], "&",
    paste(sapply(IV_MODELS, function(m) cell(st, m, "biasA", "mcse_biasA")), collapse = " & "), "\\\\")),
  "\\midrule", sprintf("\\multicolumn{%d}{l}{\\emph{Root mean squared error of the estimated AUC (Monte Carlo SE)}} \\\\", length(IV_MODELS) + 1),
  sapply(names(st_lab), function(st) paste(st_lab[[st]], "&",
    paste(sapply(IV_MODELS, function(m) cell(st, m, "rmseA", "mcse_rmseA")), collapse = " & "), "\\\\")),
  "\\midrule", sprintf("\\multicolumn{%d}{l}{\\emph{Median error of the estimated calibration slope}} \\\\", length(IV_MODELS) + 1),
  sapply(c("Split", "CV", "CVrep", "Bootstrap"), function(st) paste(st_lab[[st]], "&",
    paste(sapply(IV_MODELS, function(m) f2(ivv(st, m, "biasS"))), collapse = " & "), "\\\\")),
  "\\bottomrule", "\\end{tabular}")
writeLines(minus_k(tab9), "results/tab_internal_accuracy.tex")

# Table (appendix): learning curves
writeLines(minus_k(c("\\begin{tabular}{lcccccccc}", "\\toprule",
  paste("$n$ &", paste(sapply(model_names, function(m) model_labels[[m]]), collapse = " & "), "\\\\"), "\\midrule",
  "\\multicolumn{9}{l}{\\emph{Median AUC}} \\\\",
  sapply(SIM_SIZES, function(s) paste(big(s), "&", paste(sapply(model_names, function(m) f3(lcv(s, m, "AUC_med"))), collapse = " & "), "\\\\")),
  "\\midrule", "\\multicolumn{9}{l}{\\emph{Median calibration slope}} \\\\",
  sapply(SIM_SIZES, function(s) paste(big(s), "&", paste(sapply(model_names, function(m) f2(lcv(s, m, "Slope_med"))), collapse = " & "), "\\\\")),
  "\\bottomrule", "\\end{tabular}")), "results/tab_learning.tex")

# Table (appendix): paired AUC differences with LASSO across development sizes
pd_models <- c("LR", "Ridge", "LDA", "NB", "KNN", "RF", "GBM")
writeLines(minus_k(c("\\begin{tabular}{lccccccc}", "\\toprule",
  paste("$n$ &", paste(sapply(pd_models, function(m) model_labels[[m]]), collapse = " & "), "\\\\"), "\\midrule",
  sprintf("\\multicolumn{8}{l}{\\emph{Mean paired difference in AUC from LASSO (Monte Carlo SE)}} \\\\"),
  sapply(SIM_SIZES, function(s) paste(big(s), "&", paste(sapply(pd_models, function(m)
    sprintf("%s (%s)", f3(pdv(s, m, "mean")), f3(pdv(s, m, "mcse")))), collapse = " & "), "\\\\")),
  "\\midrule", sprintf("\\multicolumn{8}{l}{\\emph{Percentage of development samples in which the model exceeded LASSO by more than %s}} \\\\", f2(DELTA)),
  sapply(SIM_SIZES, function(s) paste(big(s), "&", paste(sapply(pd_models, function(m) pc0(pdv(s, m, "p_better"))), collapse = " & "), "\\\\")),
  "\\bottomrule", "\\end{tabular}")), "results/tab_paired_learning.tex")

# Table: tuning sensitivity
tm <- c("LASSO", "RF", "RFtuned", "GBM", "GBMtuned")
writeLines(minus(c("\\begin{tabular}{lcccc}", "\\toprule",
  paste("& \\multicolumn{2}{c}{$n=", bigm(TUNE_SIZES[1]), "$} & \\multicolumn{2}{c}{$n=", bigm(TUNE_SIZES[2]), "$} \\\\", sep = ""),
  "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
  "Model & AUC & Calibration slope & AUC & Calibration slope \\\\", "\\midrule",
  sapply(tm, function(m) sprintf("%s & %s & %s & %s & %s \\\\", model_labels[[m]],
    f3(tsv(TUNE_SIZES[1], m, "AUC_med")), f2(tsv(TUNE_SIZES[1], m, "Slope_med")),
    f3(tsv(TUNE_SIZES[2], m, "AUC_med")), f2(tsv(TUNE_SIZES[2], m, "Slope_med")))),
  "\\bottomrule", "\\end{tabular}")), "results/tab_tuning.tex")

# Table (appendix): plasmode simulation
pm <- c("LR", "Ridge", "LASSO", "KNN", "RF", "GBM")
writeLines(minus_k(c(sprintf("\\begin{tabular}{l%s}", paste(rep("c", length(PLAS_SIZES)), collapse = "")), "\\toprule",
  paste("Model &", paste(paste0("$n=", sapply(PLAS_SIZES, bigm), "$"), collapse = " & "), "\\\\"), "\\midrule",
  sprintf("\\multicolumn{%d}{l}{\\emph{Linear main effects (AUC of the true risk: %s)}} \\\\", length(PLAS_SIZES) + 1, f3(plas_true_auc[["Linear"]])),
  sapply(pm, function(m) paste(model_labels[[m]], "&", paste(sapply(PLAS_SIZES, function(s) f3(pls("Linear", s, m, "AUC_med"))), collapse = " & "), "\\\\")),
  "\\midrule",
  sprintf("\\multicolumn{%d}{l}{\\emph{Estimated non-linear effects (AUC of the true risk: %s)}} \\\\", length(PLAS_SIZES) + 1, f3(plas_true_auc[["Nonlinear"]])),
  sapply(pm, function(m) paste(model_labels[[m]], "&", paste(sapply(PLAS_SIZES, function(s) f3(pls("Nonlinear", s, m, "AUC_med"))), collapse = " & "), "\\\\")),
  "\\midrule",
  sprintf("\\multicolumn{%d}{l}{\\emph{Amplified non-linear effects (AUC of the true risk: %s)}} \\\\", length(PLAS_SIZES) + 1, f3(plas_true_auc[["Strong"]])),
  sapply(pm, function(m) paste(model_labels[[m]], "&", paste(sapply(PLAS_SIZES, function(s) f3(pls("Strong", s, m, "AUC_med"))), collapse = " & "), "\\\\")),
  "\\bottomrule", "\\end{tabular}")), "results/tab_plasmode.tex")

# Table (appendix): hyperparameters
writeLines(c("\\begin{tabular}{llll}", "\\toprule",
  "Model & Tuned parameter (method) & Final model & Fixed settings \\\\", "\\midrule",
  "Logistic regression & -- & -- & Maximum likelihood \\\\",
  sprintf("Ridge & $\\lambda$ (5 $\\times$ 10-fold CV, deviance) & $\\lambda = %s$ & $\\alpha = 0$, standardised predictors \\\\", fg(tuned$Ridge[["lambda"]])),
  sprintf("LASSO & $\\lambda$ (5 $\\times$ 10-fold CV, deviance) & $\\lambda = %s$ & $\\alpha = 1$, standardised predictors \\\\", fg(tuned$LASSO[["lambda"]])),
  "LDA & -- & -- & Common covariance matrix \\\\",
  "Naive Bayes & -- & -- & Gaussian densities for continuous predictors \\\\",
  sprintf("$k$-nearest neighbours & $k$ (leave-one-out CV, $k \\le 50$) & $k = %d$ & Optimal kernel, standardised predictors \\\\", as.integer(tuned$KNN[["k"]])),
  sprintf("Random forest & -- & -- & 500 trees, minimum node size 10, $m_{\\mathrm{try}} = %d$ \\\\", floor(sqrt(length(predictors)))),
  sprintf("Gradient boosting & Number of trees (5-fold CV, $\\le 1000$) & %d trees & Depth 2, learning rate 0.01, subsampling 0.5 \\\\", as.integer(tuned$GBM[["trees"]])),
  sprintf("Random forest (tuned) & $m_{\\mathrm{try}} \\in \\{2,4,8\\}$, node size $\\in \\{5,10,25,50\\}$ (out-of-bag Brier) & $m_{\\mathrm{try}}=%s$, node size %s & 500 trees \\\\",
          tuned_t$RFtuned[["mtry"]], tuned_t$RFtuned[["node"]]),
  sprintf("Gradient boosting (tuned) & Depth $\\in \\{1,2,3\\}$, learning rate $\\in \\{0.005,0.01,0.05\\}$, trees (5-fold CV) & depth %s, rate %s, %s trees & Subsampling 0.5, $\\le 1500$ trees \\\\",
          tuned_t$GBMtuned[["depth"]], tuned_t$GBMtuned[["shrink"]], tuned_t$GBMtuned[["trees"]]),
  "\\bottomrule", "\\end{tabular}"), "results/tab_hyperparameters.tex")

# Table (appendix): bootstrap estimators versus CV and evaluation-sample performance (case study)
writeLines(minus_k(c("\\begin{tabular}{lcccccccc}", "\\toprule",
  "& \\multicolumn{7}{c}{AUC} & \\\\", "\\cmidrule(lr){2-8}",
  "Model & Apparent & Optimism & Bootstrap & .632 & .632+ & CV & Evaluation \\\\", "\\midrule",
  sapply(model_names, function(m) sprintf("%s & %s & %s & %s & %s & %s & %s & %s \\\\",
    model_labels[[m]], f3(apparent[m, "AUC"]), f3(optimism[m, "AUC"]), f3(corrected[m, "AUC"]),
    f3(b632[m, "p632"]), f3(b632[m, "p632plus"]), f3(cv_perf[m, "AUC"]), f3(external[m, "AUC"]))),
  "\\bottomrule", "\\end{tabular}")), "results/tab_bootstrap.tex")

# Table (appendix): classification in the evaluation sample
writeLines(minus_k(c("\\begin{tabular}{lcccccccc}", "\\toprule",
  sprintf("& \\multicolumn{4}{c}{Threshold %s (event rate)} & \\multicolumn{4}{c}{Threshold 10\\%%} \\\\", pc(prev)),
  "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
  "Model & Sens. & Spec. & PPV & NPV & Sens. & Spec. & PPV & NPV \\\\", "\\midrule",
  sapply(model_names, function(m) sprintf("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\",
    model_labels[[m]], f2(class_prev[m, "Sens"]), f2(class_prev[m, "Spec"]), f2(class_prev[m, "PPV"]),
    f2(class_prev[m, "NPV"]), f2(class_10[m, "Sens"]), f2(class_10[m, "Spec"]), f2(class_10[m, "PPV"]),
    f2(class_10[m, "NPV"]))),
  "\\bottomrule", "\\end{tabular}")), "results/tab_classification.tex")

saveRDS(list(flow = flow, pms = pms, exp_shrink = exp_shrink, apparent = apparent, external = external,
             external_t = external_t, apparent_t = apparent_t, tuned_t = tuned_t, auc_ci = auc_ci,
             diff_pt = diff_pt, diff_ci = diff_ci, optimism = optimism, corrected = corrected,
             oob_auc = oob_auc, b632 = b632, cv_perf = cv_perf, sel_freq = sel_freq, sel_size = sel_size,
             mape = mape, mape_upper = mape_upper, split_arr = split_arr, winners = winners,
             class_prev = class_prev, class_10 = class_10, dca = dca, lasso_final = lasso_final,
             lr_full = summary(lr_full)$coefficients, tuned = tuned, lc = lc, lc_sum = lc_sum, cmp = cmp,
             pdiff = pdiff, nsel_sum = nsel_sum, sel_n_sum = sel_n_sum, sets_n = sets_n,
             tune_lc = tune_lc, tune_sum = tune_sum, tune_diff = tune_diff,
             hyp_sim = lapply(sim_res, `[[`, "hyp_t"), ivs = ivs, iv_sum = iv_sum,
             plas = plas, plas_sum = plas_sum, plas_diff = plas_diff, plas_true_auc = plas_true_auc,
             session = sessionInfo(), seed = SEED,
             settings = list(B = B, N_SPLIT = N_SPLIT, SIM_REPS = SIM_REPS, IV_REPS = IV_REPS, B_IV = B_IV,
                             PLAS_REPS = PLAS_REPS, N_DEV = N_DEV, SIM_SIZES = SIM_SIZES, DELTA = DELTA)),
        "results/analysis_output.rds")
source("scripts/postprocess.R")   # additional summaries from the saved results
cat("Done in", format(round(difftime(Sys.time(), t_start, units = "mins"), 1)), "\n")
