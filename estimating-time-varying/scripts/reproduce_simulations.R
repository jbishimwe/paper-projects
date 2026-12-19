# Reproduce all simulation figures and both error tables from ONE run,
# using the settings written in the article:
#   COVID-19:    serial interval mean 5.0, SD 3.2 days, K = 20
#   Influenza A: serial interval mean 2.8, SD 1.3 days, K = 15
#   60 days, 50 replicates per scenario, 200 EM iterations,
#   first K + 7 days excluded from the errors.
#
# No Infectieradar data are needed: every epidemic is simulated.
#
# Install once:
#   install.packages(c("EpiLPS", "EpiEstim", "ggplot2", "patchwork"))
# Run from the article folder:
#   Rscript scripts/reproduce_simulations.R        full run
#   Rscript scripts/reproduce_simulations.R test   2 replicates, quick check
#
# Results go to figures_new/. Nothing in figures/ is overwritten.

suppressPackageStartupMessages({
  library(EpiLPS); library(EpiEstim); library(ggplot2); library(patchwork)
})

# ---- Settings ---------------------------------------------------------------
TEST      <- "test" %in% commandArgs(trailingOnly = TRUE)
RT_METHOD <- "mcmc"      # "mcmc" = estimRmcmc (as in the article),
                         # "laplace" = estimR (much faster)
N_SIM     <- if (TEST) 2 else 50
T_DAYS    <- 60
N_ITER    <- 200
SEED0     <- 1000
SEED_ONE  <- 123       # seed of the single-run illustration (the original figures)
CORES     <- if (.Platform$OS.type == "windows") 1 else
  max(1, parallel::detectCores() - 4)
OUT       <- if (TEST) "figures_new/test" else "figures_new"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

PATHOGENS <- list(
  covid     = list(label = "COVID-19",    mean = 5.0, sd = 3.2, K = 20),
  influenza = list(label = "Influenza A", mean = 2.8, sd = 1.3, K = 15)
)
# Rpattern numbers of EpiLPS::episim
SCENARIOS <- c("Scenario 1: Step-down" = 2, "Scenario 2: Second wave" = 3,
               "Scenario 3: Decline" = 4)
COLS <- c("True incidence" = "#0072B2", "Reconstructed incidence" = "#D55E00")

# ---- Model functions --------------------------------------------------------
make_si <- function(mean, sd, K) {
  p <- dgamma(1:K, shape = (mean / sd)^2, scale = sd^2 / mean)
  p / sum(p)
}

to_weekly <- function(I) as.numeric(tapply(I, ceiling(seq_along(I) / 7), sum))

em_reconstruct <- function(weekly, si, n_iter = N_ITER, eps = 1e-8) {
  K <- length(si); n <- 7 * length(weekly)
  week <- rep(seq_along(weekly), each = 7)
  I <- weekly[week] / 7
  for (iter in seq_len(n_iter)) {
    mu <- rep(0, n)
    # rev(si): lag 1 is the most recent day
    for (t in (K + 1):n) mu[t] <- sum(I[(t - K):(t - 1)] * rev(si))
    mu <- pmax(mu, eps)
    I <- weekly[week] * mu / ave(mu, week, FUN = sum)
  }
  I
}

rt_epilps <- function(I, si) {
  fit <- if (RT_METHOD == "mcmc") {
    estimRmcmc(incidence = I, si = si, progressbar = FALSE)
  } else {
    estimR(incidence = I, si = si)
  }
  data.frame(day = seq_along(I), R = fit$RLPS$R,
             lo = fit$RLPS$Rq0.025, hi = fit$RLPS$Rq0.975)
}

rt_epiestim <- function(I, si) {
  n <- length(I)
  cfg <- make_config(list(si_distr = c(0, si), t_start = 2:(n - 6), t_end = 8:n))
  fit <- suppressWarnings(
    estimate_R(incid = I, method = "non_parametric_si", config = cfg))
  data.frame(day = fit$R$t_end, R = fit$R$`Mean(R)`,
             lo = fit$R$`Quantile.0.025(R)`, hi = fit$R$`Quantile.0.975(R)`)
}

true_rt <- function(sim, pattern) {
  if (pattern == 2) return(ifelse(seq_len(T_DAYS) < 20, 2.0, 0.9))
  r <- sim$Rtrue
  if (is.function(r)) return(sapply(seq_len(T_DAYS), r))
  if (is.numeric(r) && length(r) == T_DAYS) return(as.numeric(r))
  rep(NA_real_, T_DAYS)
}

run_one <- function(si, pattern, i, seed = SEED0 + 100 * pattern + i) {
  set.seed(seed)
  sim <- episim(si = si, endepi = T_DAYS, Rpattern = pattern, dist = "poiss",
                verbose = FALSE, plotsim = FALSE)
  I   <- as.numeric(sim$y)
  rec <- em_reconstruct(to_weekly(I), si)[seq_along(I)]
  series <- list("True incidence" = I, "Reconstructed incidence" = rec)
  est <- function(f) do.call(rbind, lapply(names(series), function(s)
    cbind(sim = i, input = s, f(series[[s]], si))))
  list(inc = data.frame(sim = i, day = seq_along(I), true = I, rec = rec),
       lps = est(rt_epilps), ee = est(rt_epiestim), target = true_rt(sim, pattern))
}

mae_rt <- function(d, burn) {
  a <- d[d$input == "True incidence", c("day", "R")]
  b <- d[d$input == "Reconstructed incidence", c("day", "R")]
  m <- merge(a, b, by = "day"); m <- m[m$day > burn, ]
  mean(abs(m$R.x - m$R.y))
}

# ---- Plot functions ---------------------------------------------------------
theme_set(theme_minimal(base_size = 13) + theme(legend.position = "bottom"))
save_fig <- function(name, p, w, h)
  ggsave(file.path(OUT, paste0(name, ".pdf")), p, width = w, height = h)
rt_axis <- ylab(expression(R[t]))

plot_rt_single <- function(d, title) {
  ggplot(d[d$day > 7, ], aes(day, R, colour = input, fill = input)) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, colour = NA) +
    geom_line(linewidth = 0.9) + geom_hline(yintercept = 1, colour = "grey40") +
    scale_colour_manual(values = COLS, name = NULL) +
    scale_fill_manual(values = COLS, name = NULL) +
    labs(title = title, x = "Day") + rt_axis
}

plot_rt_mc <- function(d, target, title) {
  d   <- d[d$day > 7, ]
  med <- aggregate(R ~ day + input, d, median)
  tg  <- data.frame(day = seq_along(target), R = target)
  tg  <- tg[tg$day > 7 & !is.na(tg$R), ]
  ggplot(d, aes(day, R, colour = input)) +
    geom_line(aes(group = interaction(sim, input)), alpha = 0.15) +
    geom_hline(yintercept = 1, colour = "grey40") +
    geom_line(data = med, linewidth = 1.1) +
    geom_line(data = tg, aes(day, R), inherit.aes = FALSE, linetype = "dashed") +
    scale_colour_manual(values = COLS, name = NULL) +
    labs(title = title, x = "Day") + rt_axis
}

# ---- Run --------------------------------------------------------------------
errors <- list(); numbers <- character()
for (key in names(PATHOGENS)) {
  P <- PATHOGENS[[key]]; si <- make_si(P$mean, P$sd, P$K); burn <- P$K + 7
  rows <- list()
  for (sc in names(SCENARIOS)) {
    message(P$label, " - ", sc)
    runs <- parallel::mclapply(seq_len(N_SIM), function(i)
      run_one(si, SCENARIOS[[sc]], i), mc.cores = CORES)
    if (any(sapply(runs, inherits, "try-error"))) stop("A replicate failed")
    saveRDS(runs, file.path(OUT, sprintf("results_%s_%d.rds", key, SCENARIOS[[sc]])))
    inc  <- do.call(rbind, lapply(runs, `[[`, "inc"))
    lps  <- do.call(rbind, lapply(runs, `[[`, "lps"))
    ee   <- do.call(rbind, lapply(runs, `[[`, "ee"))

    errors[[length(errors) + 1]] <- do.call(rbind, lapply(runs, function(r) {
      k <- r$inc$day > burn
      data.frame(pathogen = P$label, scenario = sc, sim = r$inc$sim[1],
                 MAE_I = mean(abs(r$inc$true - r$inc$rec)[k]),
                 MAE_EpiLPS = mae_rt(r$lps, burn), MAE_EpiEstim = mae_rt(r$ee, burn))
    }))

    med <- aggregate(true ~ day, inc, median)
    p_inc <- ggplot(inc, aes(day, true)) +
      geom_line(aes(group = sim), alpha = 0.15, colour = COLS[[1]]) +
      geom_line(data = med, linewidth = 1.1, colour = COLS[[1]]) +
      labs(title = sub(":.*", ": incidence", sc), x = "Day", y = "Daily cases")
    rows[[sc]] <- p_inc | plot_rt_mc(lps, runs[[1]]$target, "EpiLPS") |
      plot_rt_mc(ee, runs[[1]]$target, "EpiEstim (7-day)")

    if (SCENARIOS[[sc]] == 2) {
      # Single-run illustration
      peaks <- sapply(runs, function(r) max(r$inc$true))
      r <- run_one(si, 2, 1, seed = SEED_ONE)
      saveRDS(r, file.path(OUT, sprintf("results_%s_single.rds", key)))
      d <- r$inc; wk <- data.frame(week = seq_along(to_weekly(d$true)),
                                   cases = to_weekly(d$true))
      save_fig(paste0("sim_", key, "_daily"),
        ggplot(d, aes(day, true)) + geom_col(fill = COLS[[1]]) +
          labs(x = "Day", y = "Daily cases"), 9, 3.6)
      save_fig(paste0("sim_", key, "_weekly"),
        ggplot(wk, aes(factor(week), cases)) + geom_col(fill = COLS[[1]]) +
          labs(x = "Week", y = "Weekly cases"), 9, 3.6)
      long <- rbind(data.frame(day = d$day, cases = d$true, input = names(COLS)[1]),
                    data.frame(day = d$day, cases = d$rec,  input = names(COLS)[2]))
      save_fig(paste0("sim_", key, "_reconstruction"),
        ggplot(long, aes(day, cases, fill = input)) + geom_col(position = "dodge") +
          scale_fill_manual(values = COLS, name = NULL) +
          labs(x = "Day", y = "Daily cases"), 9, 4)
      save_fig(paste0("sim_", key, "_rt"),
        plot_rt_single(r$lps, "EpiLPS") / plot_rt_single(r$ee, "EpiEstim (7-day)") +
          plot_layout(guides = "collect") & theme(legend.position = "bottom"), 9, 6.5)
      numbers <- c(numbers, sprintf(
        paste("%s step-down, single run: peak %.0f cases on day %d; reconstructed",
              "peak %.0f on day %d; peak week %d with %.0f cases.",
              "Median peak over replicates: %.0f."),
        P$label, max(d$true), which.max(d$true), max(d$rec), which.max(d$rec),
        which.max(wk$cases), max(wk$cases), median(peaks)))
    }
  }
  save_fig(paste0("sim_", key, "_montecarlo"),
    wrap_plots(rows, ncol = 1) + plot_layout(guides = "collect") &
      theme(legend.position = "bottom"), 11, 11.5)
}

# ---- Tables and log ---------------------------------------------------------
errors <- do.call(rbind, errors)
write.csv(errors, file.path(OUT, "errors_all_replicates.csv"), row.names = FALSE)
fmt <- function(x, k) sprintf("$%.*f\\pm%.*f$", k, mean(x), k, sd(x))
tab <- character()
for (p in unique(errors$pathogen)) {
  tab <- c(tab, paste0("% ", p))
  for (s in names(SCENARIOS)) {
    e <- errors[errors$pathogen == p & errors$scenario == s, ]
    tab <- c(tab, paste0(s, " & ", fmt(e$MAE_I, 2), " & ", fmt(e$MAE_EpiLPS, 3),
                         " & ", fmt(e$MAE_EpiEstim, 3), "\\\\"))
  }
}
writeLines(tab, file.path(OUT, "table_rows.tex"))
writeLines(c(paste("EpiLPS method:", RT_METHOD), paste("Replicates:", N_SIM), "",
             numbers, "", tab, "", capture.output(sessionInfo())),
           file.path(OUT, "run_log.txt"))
message("Done. Results are in ", OUT)
