# How much does the order of the serial interval weights (reversed = old bug)
# change R_t in long, slowly varying series similar to the Infectieradar data?
# Simulated data only. Run from the article folder.
suppressPackageStartupMessages(library(EpiLPS))
make_si <- function(m, s, K) { p <- dgamma(1:K, shape = (m/s)^2, scale = s^2/m); p / sum(p) }
em <- function(W, v, n_iter = 200) {          # v: weights, oldest day first
  K <- length(v); n <- 7 * length(W); wk <- rep(seq_along(W), each = 7); I <- W[wk] / 7
  for (i in seq_len(n_iter)) {
    mu <- rep(0, n); for (t in (K + 1):n) mu[t] <- sum(I[(t - K):(t - 1)] * v)
    mu <- pmax(mu, 1e-8); I <- W[wk] * mu / ave(mu, wk, FUN = sum)
  }
  I
}
# estimR (Laplace approximation): MCMC takes too long on these series
rt <- function(I, si) estimR(incidence = I, si = si)$RLPS$R
one <- function(i, si, n, level) {
  set.seed(5000 + i); t <- seq_len(n + 60); ph <- runif(2, 0, 2 * pi)
  m <- level * exp(0.5 * sin(2 * pi * t / 365 + ph[1]) + 0.35 * sin(2 * pi * t / 170 + ph[2]))
  K <- length(si); R <- sapply(61:(n + 60), function(u) m[u] / sum(m[(u - 1):(u - K)] * si))
  y <- rpois(n, m[61:(n + 60)]); W <- as.numeric(tapply(y, rep(seq_len(n / 7), each = 7), sum))
  cor <- rt(em(W, rev(si)), si); bug <- rt(em(W, si), si); day <- rt(y, si)
  k <- (K + 8):n
  c(bug_vs_correct = mean(abs(bug - cor)[k]), max_bug_vs_correct = max(abs(bug - cor)[k]),
    correct_vs_truth = mean(abs(cor - R)[k]), bug_vs_truth = mean(abs(bug - R)[k]),
    daily_vs_truth = mean(abs(day - R)[k]), corr = cor(bug[k], cor[k]),
    range_lo = min(R), range_hi = max(R))
}
cores <- max(1, parallel::detectCores() - 4)
for (s in list(list("COVID-19-like, 749 days, about 10 cases/day", make_si(5, 3.2, 20), 749, 10),
               list("COVID-19-like, 301 days, about 10 cases/day", make_si(5, 3.2, 20), 301, 10),
               list("ILI-like, 714 days, about 1 case/day", make_si(2.8, 1.3, 15), 714, 1),
               list("ILI-like, 294 days, about 1 case/day", make_si(2.8, 1.3, 15), 294, 1))) {
  r <- parallel::mclapply(1:24, one, si = s[[2]], n = s[[3]], level = s[[4]], mc.cores = cores)
  ok <- !sapply(r, inherits, "try-error"); cat("\n", s[[1]], " (", sum(ok), " series)\n", sep = "")
  print(round(colMeans(do.call(rbind, r[ok])), 4))
}
