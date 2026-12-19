#' Full Influenza Analysis: Simulation, Reconstruction, Rt Estimation and Plots
#'
#' @description
#' Based on a serial interval distribution, this function runs a complete
#' epidemic analysis pipeline. It simulates daily incidence data using the
#' renewal equation, aggregates it to weekly counts, reconstructs daily
#' incidence from the weekly data using an EM algorithm inspired by Nash et al.,
#' estimates the time-varying reproduction number Rt using both EpiLPS and
#' EpiEstim (7-day sliding windows), and produces Monte Carlo plots and a
#' Mean Absolute Error (MAE) summary table across all selected scenarios.
#'
#' @usage
#' run_influenza_analysis(si, endepi = 60, n_sim = 50,
#'                        scenarios = 2:4, R_const = 1.3, seed0 = 1000)
#'
#' @param si A numeric vector giving the discrete serial interval distribution.
#'   Must sum to 1.
#' @param endepi A positive integer giving the total number of days of the
#'   epidemic. Default is 60.
#' @param n_sim A positive integer giving the number of Monte Carlo simulations
#'   to run per scenario. Default is 50.
#' @param scenarios An integer vector specifying which Rpattern scenarios to
#'   run. Possible values are 1 to 6, corresponding to the six Rt patterns
#'   available in \code{EpiLPS::episim}:
#'   \itemize{
#'     \item 1 — Constant Rt
#'     \item 2 — Step function Rt (intervention mimick)
#'     \item 3 — Wiggly Rt
#'     \item 4 — Decaying Rt
#'     \item 5 — Wiggly then stable Rt
#'     \item 6 — Increasing Rt
#'   }
#'   Default is \code{2:4}.
#' @param R_const The constant value of Rt used if scenario 1 is selected.
#'   Default is 1.3.
#' @param seed0 A positive integer used as the base random seed. Each scenario
#'   and simulation uses a deterministic offset from this value to ensure
#'   reproducibility. Default is 1000.
#'
#' @return A named list with the following elements:
#'   \describe{
#'     \item{\code{plot}}{A \code{patchwork} plot object combining the
#'       incidence, EpiLPS Rt, and EpiEstim Rt panels for all scenarios.
#'       Use \code{print(results$plot)} to display it.}
#'     \item{\code{mae_table}}{A data frame with one row per scenario,
#'       reporting the mean MAE for daily incidence reconstruction,
#'       EpiLPS Rt estimation, and EpiEstim Rt estimation across all
#'       \code{n_sim} simulations.}
#'     \item{\code{rt_data}}{A list of length \code{length(scenarios)}.
#'       Each element contains four data frames:
#'       \code{ep_true}, \code{ep_rec}, \code{ee_true}, \code{ee_rec},
#'       giving the Rt estimates from true and reconstructed incidence
#'       for EpiLPS and EpiEstim respectively, across all simulations.}
#'     \item{\code{mc_data}}{A list of length \code{length(scenarios)}.
#'       Each element is the full Monte Carlo output for that scenario,
#'       including \code{incidence}, \code{ep_true}, \code{ep_rec},
#'       \code{ee_true}, \code{ee_rec}, and \code{R_target}.}
#'   }
#'
#' @details
#' The function performs the following steps for each scenario:
#' \enumerate{
#'   \item Simulates \code{n_sim} daily epidemic curves using
#'     \code{EpiLPS::episim} with the specified Rt pattern.
#'   \item Aggregates each daily curve to weekly totals.
#'   \item Reconstructs daily incidence from weekly totals using an
#'     Expectation-Maximisation (EM) algorithm based on the renewal equation,
#'     inspired by Nash et al.
#'   \item Estimates Rt from both true and reconstructed daily incidence
#'     using \code{EpiLPS::estimR} (with 95\% credible intervals) and
#'     \code{EpiEstim::estimate_R} with 7-day sliding windows
#'     (with 95\% credible intervals).
#'   \item Computes MAE between true and reconstructed Rt estimates.
#'   \item Produces a three-panel plot per scenario: incidence trajectories,
#'     EpiLPS Rt, and EpiEstim Rt, with the true Rt curve overlaid as a
#'     black dashed line.
#' }
#'
#' The first 7 days of Rt estimates are discarded to avoid boundary effects.
#' Credible intervals are shown as shaded ribbons on the single-run plots
#' and the true Rt trajectory is labelled directly on the graph.
#'
#' @note
#' This function requires the following packages to be installed and loaded:
#' \code{EpiLPS}, \code{EpiEstim}, \code{ggplot2}, \code{dplyr},
#' \code{patchwork}.
#'
#' @author Jean Bosco Ishimwe
#'
#' @references
#' Azmon, A., Faes, C., Hens, N. (2014). On the estimation of the reproduction
#' number based on misreported epidemic data. \emph{Statistics in Medicine},
#' \strong{33}(7):1176--1192.
#'
#' Gressani, O., Wallinga, J., Althaus, C. L., Hens, N., Faes, C. (2022).
#' EpiLPS: A fast and flexible Bayesian tool for estimation of the
#' time-varying reproduction number. \emph{PLOS Computational Biology},
#' \strong{18}(10): e1010618.
#'
#' Cori, A., Ferguson, N. M., Fraser, C., Cauchemez, S. (2013). A new
#' framework and software to estimate time-varying reproduction numbers during
#' epidemics. \emph{American Journal of Epidemiology}, \strong{178}(9):1505--1512.
#'
#' @examples
#' # Define a serial interval for Influenza A (Gamma distribution)
#' make_si_gamma <- function(K = 15, shape, scale){
#'   si <- dgamma(1:K, shape = shape, scale = scale)
#'   si / sum(si)
#' }
#' si_fluA <- make_si_gamma(K = 15, shape = 4.639053, scale = 0.603571)
#'
#' # Run the full analysis for Scenarios 2, 3 and 4 with 50 simulations
#' results <- run_influenza_analysis(
#'   si        = si_fluA,
#'   endepi    = 60,
#'   n_sim     = 50,
#'   scenarios = 2:4
#' )
#'
#' # Display the combined Monte Carlo plot
#' print(results$plot)
#'
#' # View the MAE summary table
#' knitr::kable(results$mae_table,
#'   caption = "MAE for incidence reconstruction and Rt estimation")
#'
#' # Access Rt estimates for Scenario 1 (EpiLPS, true incidence)
#' head(results$rt_data[[1]]$ep_true)
#'
#' # Access Rt estimates for Scenario 1 (EpiEstim, reconstructed incidence)
#' head(results$rt_data[[1]]$ee_rec)
#'
#' @export

run_influenza_analysis <- function(
    si,
    endepi    = 60,
    n_sim     = 50,
    scenarios = 2:4,
    R_const   = 1.3,
    seed0     = 1000
){

  # ── Internal helpers ────────────────────────────────────────────────────────

  .aggregate_weekly <- function(I_daily, days_per_week = 7){
    week_id <- ceiling(seq_along(I_daily) / days_per_week)
    as.numeric(tapply(I_daily, week_id, sum))
  }

  .em_reconstruct <- function(I_weekly, si, days_per_week = 7,
                               niter = 200, eps = 1e-8){
    T_full <- length(I_weekly) * days_per_week
    I_hat  <- rep(I_weekly / days_per_week, each = days_per_week)
    K      <- length(si)
    for(iter in seq_len(niter)){
      mu <- rep(0, T_full)
      if(T_full >= (K + 1))
        for(t in (K + 1):T_full)
          mu[t] <- sum(I_hat[(t - K):(t - 1)] * rev(si))
      mu <- pmax(mu, eps)
      for(w in seq_along(I_weekly)){
        idx   <- ((w - 1) * days_per_week + 1):(w * days_per_week)
        denom <- sum(mu[idx])
        I_hat[idx] <- if(denom > 0) I_weekly[w] * mu[idx] / denom
                      else          I_weekly[w] / length(idx)
      }
    }
    I_hat
  }

  .rt_epilps <- function(I, si){
    out <- EpiLPS::estimR(incidence = I, si = si)
    df  <- data.frame(
      time   = out$RLPS$Time,
      R      = out$RLPS$R,
      R_low  = out$RLPS$Rq0.025,
      R_high = out$RLPS$Rq0.975
    )
    df[df$time > 7, ]
  }

  .rt_epiestim <- function(I, si){
    si_epi <- c(0, si)
    cfg <- EpiEstim::make_config(list(
      si_distr = si_epi,
      t_start  = 2:(length(I) - 6),
      t_end    = 8:length(I)
    ))
    est <- EpiEstim::estimate_R(incid  = I,
                                method = "non_parametric_si",
                                config = cfg)
    df  <- data.frame(
      time   = est$R$t_end,
      R      = est$R$`Mean(R)`,
      R_low  = est$R$`Quantile.0.025(R)`,
      R_high = est$R$`Quantile.0.975(R)`
    )
    df[df$time > 7, ]
  }

  .get_target_R <- function(sim_obj){
    tt <- 1:length(sim_obj$y)
    if(!is.null(sim_obj$Rtrue)){
      if(is.numeric(sim_obj$Rtrue) && length(sim_obj$Rtrue) >= 2)
        return(as.numeric(sim_obj$Rtrue))
      if(is.function(sim_obj$Rtrue)){
        out <- try(sapply(tt, sim_obj$Rtrue), silent = TRUE)
        if(!inherits(out, "try-error") && is.numeric(out))
          return(as.numeric(out))
      }
    }
    return(NULL)
  }

  .simulate <- function(si, endepi, Rpattern, seed = NULL){
    if(!is.null(seed)) set.seed(seed)
    sim <- EpiLPS::episim(si = si, endepi = endepi, Rpattern = Rpattern,
                          dist = "poiss", verbose = FALSE, plotsim = FALSE)
    list(I_daily  = as.numeric(sim$y),
         R_target = .get_target_R(sim))
  }

  .median_by_time <- function(df){
    df %>%
      dplyr::group_by(time) %>%
      dplyr::summarise(R = median(R, na.rm = TRUE), .groups = "drop")
  }

  .compute_mae <- function(x, y) mean(abs(x - y), na.rm = TRUE)

  # ── Monte Carlo per scenario ─────────────────────────────────────────────────

  .run_mc <- function(Rpattern, seed0){
    inc_all <- ep_true_all <- ep_rec_all <- ee_true_all <- ee_rec_all <- list()
    R_target <- NULL
    for(i in 1:n_sim){
      simi <- .simulate(si, endepi, Rpattern, seed = seed0 + i)
      I    <- simi$I_daily
      if(is.null(R_target)) R_target <- simi$R_target
      Iw   <- .aggregate_weekly(I)
      Irec <- .em_reconstruct(Iw, si)[1:length(I)]
      inc_all[[i]]     <- data.frame(sim = i, time = 1:length(I), I = I)
      ep_true_all[[i]] <- data.frame(sim = i, .rt_epilps(I,    si))
      ep_rec_all[[i]]  <- data.frame(sim = i, .rt_epilps(Irec, si))
      ee_true_all[[i]] <- data.frame(sim = i, .rt_epiestim(I,    si))
      ee_rec_all[[i]]  <- data.frame(sim = i, .rt_epiestim(Irec, si))
    }
    list(incidence = dplyr::bind_rows(inc_all),
         ep_true   = dplyr::bind_rows(ep_true_all),
         ep_rec    = dplyr::bind_rows(ep_rec_all),
         ee_true   = dplyr::bind_rows(ee_true_all),
         ee_rec    = dplyr::bind_rows(ee_rec_all),
         R_target  = R_target)
  }

  # ── Plot per scenario ────────────────────────────────────────────────────────

  .plot_scenario <- function(mc, label){
    epT_med <- .median_by_time(mc$ep_true)
    epR_med <- .median_by_time(mc$ep_rec)
    eeT_med <- .median_by_time(mc$ee_true)
    eeR_med <- .median_by_time(mc$ee_rec)
    inc_df  <- mc$incidence %>%
      dplyr::group_by(time) %>%
      dplyr::summarise(I_med = median(I, na.rm = TRUE), .groups = "drop")
    target_df <- if(!is.null(mc$R_target)){
      tmp <- data.frame(time = 1:length(mc$R_target), R = mc$R_target)
      tmp[tmp$time > 7, ]
    } else NULL

    p_inc <- ggplot2::ggplot(mc$incidence, ggplot2::aes(x = time, y = I)) +
      ggplot2::geom_line(ggplot2::aes(group = sim),
                         alpha = 0.15, color = "#0072B2") +
      ggplot2::geom_line(data = inc_df,
                         ggplot2::aes(time, I_med),
                         color = "#0072B2", linewidth = 1.2) +
      ggplot2::labs(title = paste0(label, " \u2014 Incidence"),
                    x = "Day", y = "Incidence") +
      ggplot2::theme_minimal(base_size = 11)

    p_epilps <- ggplot2::ggplot() +
      ggplot2::geom_line(data = mc$ep_true,
                         ggplot2::aes(time, R, group = sim, color = "True"),
                         alpha = 0.18) +
      ggplot2::geom_line(data = mc$ep_rec,
                         ggplot2::aes(time, R, group = sim,
                                      color = "Reconstructed"), alpha = 0.18) +
      ggplot2::geom_line(data = epT_med,
                         ggplot2::aes(time, R, color = "True"),
                         linewidth = 1.2) +
      ggplot2::geom_line(data = epR_med,
                         ggplot2::aes(time, R, color = "Reconstructed"),
                         linewidth = 1.2) +
      ggplot2::geom_hline(yintercept = 1, color = "grey40", linewidth = 0.7) +
      ggplot2::scale_color_manual(
        values = c("True" = "#0072B2", "Reconstructed" = "#D55E00"),
        name   = "Rt from:") +
      ggplot2::labs(title = "EpiLPS Rt",
                    x = "Day", y = expression(R[t])) +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::theme(legend.position = "bottom")

    p_ee <- ggplot2::ggplot() +
      ggplot2::geom_line(data = mc$ee_true,
                         ggplot2::aes(time, R, group = sim, color = "True"),
                         alpha = 0.18) +
      ggplot2::geom_line(data = mc$ee_rec,
                         ggplot2::aes(time, R, group = sim,
                                      color = "Reconstructed"), alpha = 0.18) +
      ggplot2::geom_line(data = eeT_med,
                         ggplot2::aes(time, R, color = "True"),
                         linewidth = 1.2) +
      ggplot2::geom_line(data = eeR_med,
                         ggplot2::aes(time, R, color = "Reconstructed"),
                         linewidth = 1.2) +
      ggplot2::geom_hline(yintercept = 1, color = "grey40", linewidth = 0.7) +
      ggplot2::scale_color_manual(
        values = c("True" = "#0072B2", "Reconstructed" = "#D55E00"),
        name   = "Rt from:") +
      ggplot2::labs(title = "EpiEstim (7-day) Rt",
                    x = "Day", y = expression(R[t])) +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::theme(legend.position = "bottom")

    if(!is.null(target_df)){
      p_epilps <- p_epilps +
        ggplot2::geom_line(data = target_df,
                           ggplot2::aes(time, R), color = "black",
                           linewidth = 1.1, linetype = "dashed",
                           show.legend = FALSE) +
        ggplot2::annotate("text",
                          x     = max(target_df$time),
                          y     = target_df$R[which.max(target_df$time)],
                          label = "True Rt",
                          hjust = 1, vjust = -0.5, size = 3, color = "black")
      p_ee <- p_ee +
        ggplot2::geom_line(data = target_df,
                           ggplot2::aes(time, R), color = "black",
                           linewidth = 1.1, linetype = "dashed",
                           show.legend = FALSE) +
        ggplot2::annotate("text",
                          x     = max(target_df$time),
                          y     = target_df$R[which.max(target_df$time)],
                          label = "True Rt",
                          hjust = 1, vjust = -0.5, size = 3, color = "black")
    }

    p_inc + p_epilps + p_ee
  }

  # ── MAE per scenario ─────────────────────────────────────────────────────────

  .compute_scenario_mae <- function(idx, rp){
    metrics <- lapply(1:n_sim, function(i){
      simi    <- .simulate(si, endepi, rp, seed = seed0 + 100 * rp + i)
      I_true  <- simi$I_daily
      I_week  <- .aggregate_weekly(I_true)
      I_recon <- .em_reconstruct(I_week, si)[1:length(I_true)]
      ep_cmp  <- dplyr::inner_join(
        .rt_epilps(I_true, si), .rt_epilps(I_recon, si),
        by = "time", suffix = c("_true", "_recon"))
      ee_cmp  <- dplyr::inner_join(
        .rt_epiestim(I_true, si), .rt_epiestim(I_recon, si),
        by = "time", suffix = c("_true", "_recon"))
      data.frame(
        Daily_Incidence_MAE = .compute_mae(I_true, I_recon),
        Rt_MAE_EpiLPS       = .compute_mae(ep_cmp$R_true, ep_cmp$R_recon),
        Rt_MAE_EpiEstim     = .compute_mae(ee_cmp$R_true, ee_cmp$R_recon)
      )
    })
    dplyr::bind_rows(metrics) %>%
      dplyr::summarise(dplyr::across(dplyr::everything(), mean, na.rm = TRUE)) %>%
      dplyr::mutate(Scenario = idx, .before = 1)
  }

  # ── Run everything ───────────────────────────────────────────────────────────

  all_plots <- vector("list", length(scenarios))
  all_mc    <- vector("list", length(scenarios))
  all_rt    <- vector("list", length(scenarios))

  for(idx in seq_along(scenarios)){
    rp <- scenarios[idx]
    cat("Running Scenario", idx, "(Rpattern =", rp, ") ...\n")
    mc               <- .run_mc(rp, seed0 = seed0 + 100 * rp)
    all_mc[[idx]]    <- mc
    all_plots[[idx]] <- .plot_scenario(mc, paste0("Scenario ", idx))
    all_rt[[idx]]    <- list(ep_true = mc$ep_true, ep_rec = mc$ep_rec,
                             ee_true = mc$ee_true, ee_rec = mc$ee_rec)
  }

  # Combined plot
  final_plot <- patchwork::wrap_plots(plotlist = all_plots, ncol = 1) +
    patchwork::plot_annotation(
      title    = paste0("Analysis: ", length(scenarios),
                        " Scenarios \u2014 True vs Reconstructed Rt"),
      subtitle = paste0("Blue = true incidence | Orange = reconstructed ",
                        "incidence | Black dashed = true Rt | Grey = Rt = 1"),
      theme    = ggplot2::theme(
        plot.title    = ggplot2::element_text(size = 14, face = "bold"),
        plot.subtitle = ggplot2::element_text(size = 11)
      )
    )

  # MAE table
  mae_table <- dplyr::bind_rows(
    lapply(seq_along(scenarios),
           function(idx) .compute_scenario_mae(idx, scenarios[idx]))
  ) %>%
    dplyr::mutate(dplyr::across(where(is.numeric), ~ round(., 3)))

  # ── Return ───────────────────────────────────────────────────────────────────
  invisible(list(
    plot      = final_plot,
    mae_table = mae_table,
    rt_data   = all_rt,
    mc_data   = all_mc
  ))
}
