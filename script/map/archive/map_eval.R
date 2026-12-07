############################################################
# map_eval.R  — LOG-SCALE W1 + FOLD/% INTERPRETATION
#
# Changes vs prior:
#   • Outcome W1 computed on log scale: W1(log(Y_obs), log(Y_sim))
#   • Report fold mismatch = exp(W1_log), percent mismatch = 100*(fold-1)
#   • Keep raw W1 for reference (optional)
#   • For log(dmax): exp(W1) is fold mismatch (OK)
#   • For logit(wOR): do NOT exp(W1); instead report prob-point mismatch at p0
############################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(here)
  library(mrgsolve)
  library(MASS)
})

`%||%` <- function(x, y) if (is.null(x)) y else x

# ----------------------------------------------------------
# Config
# ----------------------------------------------------------
data_dir    <- here("data", "derived")
mod_dir     <- here("script", "map")
mod_file    <- "mapk-bayes-02"

test_file   <- here(data_dir, "sims-test.rds")
dosing_file <- here(data_dir, "dosing-evs.rds")

artifact_dense_path  <- here("script", "map", "artifacts", "map_dense",  "map_artifact.rds")
artifact_sparse_path <- here("script", "map", "artifacts", "map_sparse", "map_artifact.rds")

artifact_paths <- list(
  dense  = artifact_dense_path,
  sparse = artifact_sparse_path
)

out_base <- here("script", "map", "results", "map_eval")

arm_keep <- c("pbo", "cobi", "cetu+erki", "cobi+erki")
tp_end   <- c(28, 56)

n_per_arm <- 1000
seed_eval <- 999
sim_col   <- "TUMOR"  ## use IPRED

n_boot <- 1000

truth <- list(
  mu_log_dmax     = -3.1602,
  sigma_log_dmax  =  0.1025,
  mu_logit_wOR    =  4.1147,
  sigma_logit_wOR =  4.1923
)

# Reference probability for interpreting logit-distance as "probability points"
wOR_ref_p0 <- 0.5

# ----------------------------------------------------------
# Helpers
# ----------------------------------------------------------
clamp01 <- function(x, eps = 1e-6) pmin(pmax(x, eps), 1 - eps)
logit   <- function(p, eps = 1e-6) qlogis(clamp01(p, eps))
ilogit  <- function(x) plogis(x)

safe_log <- function(x) log(pmax(x, .Machine$double.eps))

# Benchmark W1 (project notes) — equal length, matched quantiles
get_w1 <- function(y_obs, y_sim) {
  stopifnot(length(y_obs) == length(y_sim))
  mean(abs(sort(y_obs) - sort(y_sim)))
}

fold_from_w1log <- function(w1log) exp(w1log)
pct_from_fold   <- function(fold) 100 * (fold - 1)

pct_bias <- function(xhat, xtrue) 100 * (xhat - xtrue) / xtrue

bootstrap_mu_sigma <- function(x, n_boot = 1000, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  x <- as.numeric(x)
  x <- x[is.finite(x)]
  n <- length(x)
  mu <- numeric(n_boot)
  sig <- numeric(n_boot)
  for (b in seq_len(n_boot)) {
    xb <- sample(x, size = n, replace = TRUE)
    mu[b] <- mean(xb)
    sig[b] <- sd(xb)
  }
  list(
    mu_ci  = quantile(mu,  c(0.025, 0.975), names = FALSE),
    sig_ci = quantile(sig, c(0.025, 0.975), names = FALSE)
  )
}

# Approx “probability-point mismatch” for a logit distance δ around p0:
# p1 = logistic(logit(p0) + δ); report 100*(p1 - p0)
probpoint_from_logitdist <- function(delta, p0 = 0.5) {
  l0 <- qlogis(p0)
  p1 <- plogis(l0 + delta)
  100 * (p1 - p0)
}

extract_train_seconds <- function(art, artifact_path) {

  if (!is.null(art$train_seconds) && is.finite(art$train_seconds)) return(as.numeric(art$train_seconds))
  if (!is.null(art$train_elapsed_sec) && is.finite(art$train_elapsed_sec)) return(as.numeric(art$train_elapsed_sec))

  adir <- dirname(artifact_path)
  candidates <- c(
    file.path(adir, "t_run_map_train.rds"),
    file.path(adir, "t_run-map-train.rds"),
    file.path(adir, "t_run_map_train.RDS"),
    file.path(adir, "t_run-map-train.RDS")
  )
  dyn <- list.files(adir, pattern = "^t_run.*\\.rds$", full.names = TRUE)
  candidates <- unique(c(candidates, dyn))

  f <- candidates[file.exists(candidates)][1]
  if (is.na(f)) return(NA_real_)

  t_run <- readRDS(f)

  if (is.numeric(t_run) && !is.null(names(t_run)) && "elapsed" %in% names(t_run)) {
    return(as.numeric(t_run[["elapsed"]]))
  }
  if (inherits(t_run, "proc_time") && "elapsed" %in% names(t_run)) {
    return(as.numeric(t_run[["elapsed"]]))
  }
  if (is.list(t_run) && !is.null(t_run$elapsed)) {
    return(as.numeric(t_run$elapsed))
  }
  if (is.numeric(t_run) && length(t_run) == 1) {
    return(as.numeric(t_run))
  }
  NA_real_
}

build_dose_for_ids <- function(regimens, ids_by_arm) {
  regimens %>%
    mutate(events_df = purrr::map(events, ~ as.data.frame(.x))) %>%
    dplyr::select(-events) %>%
    tidyr::unnest(events_df) %>%
    left_join(ids_by_arm, by = "arm") %>%
    dplyr::select(-arm) %>%
    mutate(DV = NA_real_) %>%
    arrange(ID, time)
}

simulate_endpoints <- function(mod_fit, dose_df, idata_df, tp_end, sim_col) {
  sim <- mod_fit %>%
    zero_re(omega) %>%
    mrgsim(
      data = dose_df,
      idata = idata_df,
      end = max(tp_end),
      carry_out = "ID,time"
    ) %>%
    as_tibble()

  sim %>%
    filter(time %in% tp_end) %>%
    transmute(ID, time, Y = .data[[sim_col]])
}

extract_obs_paired <- function(test_df, arm_keep, tp_end) {
  wide <- test_df %>%
    filter(arm %in% arm_keep, time %in% tp_end) %>%
    dplyr::select(arm, ID, time, TUMOR) %>%
    mutate(time = as.character(time)) %>%
    pivot_wider(names_from = time, values_from = TUMOR)

  if (!all(c("28", "56") %in% names(wide))) stop("Could not find time columns 28 and 56 after pivot_wider().")

  wide %>%
    rename(Y28 = `28`, Y56 = `56`) %>%
    filter(is.finite(Y28), is.finite(Y56), Y28 > 0, Y56 > 0)
}

# helper to enforce equal-length W1 as-defined
match_lengths <- function(a, b) {
  n <- min(length(a), length(b))
  list(a = a[seq_len(n)], b = b[seq_len(n)], n = n)
}

# ----------------------------------------------------------
# Load model + data
# ----------------------------------------------------------
set.seed(seed_eval)

mod <- mread(mod_file, project = mod_dir, quiet = TRUE)

test_data <- readRDS(test_file) %>% filter(arm %in% arm_keep)
regimens  <- readRDS(dosing_file) %>% filter(arm %in% arm_keep)

obs_wide <- extract_obs_paired(test_data, arm_keep, tp_end)
obs_arm  <- obs_wide$arm
obs_Y28  <- obs_wide$Y28
obs_Y56  <- obs_wide$Y56

dir.create(out_base, recursive = TRUE, showWarnings = FALSE)

# ----------------------------------------------------------
# Load artifacts
# ----------------------------------------------------------
artifact_dense  <- readRDS(artifact_dense_path)
artifact_sparse <- readRDS(artifact_sparse_path)

artifacts <- list(
  dense  = artifact_dense,
  sparse = artifact_sparse
)

all_summary   <- list()
all_samples   <- list()
all_w1_by_arm <- list()

# ----------------------------------------------------------
# Evaluate dense + sparse
# ----------------------------------------------------------
for (scenario in names(artifacts)) {

  message("\n=== MAP EVAL scenario: ", scenario, " ===")

  scen_out <- file.path(out_base, scenario)
  dir.create(scen_out, recursive = TRUE, showWarnings = FALSE)

  art <- artifacts[[scenario]]

  fixed_params   <- art$fixed_params
  sigma_var      <- art$sigma_var
  eps            <- art$eps %||% 1e-6
  use_eta_joint  <- isTRUE(art$use_eta_joint)
  mu_hat         <- art$mu_hat
  Sigma_hat      <- art$Sigma_hat

  train_seconds <- extract_train_seconds(art, artifact_paths[[scenario]])

  mod_fit <- mod %>%
    param(fixed_params) %>%
    smat(dmat(sigma_var, 0.0))

  # -----------------------
  # (1) Draw parameters from fitted MVN in the artifact space
  # -----------------------
  Z <- MASS::mvrnorm(n_per_arm, mu = mu_hat, Sigma = Sigma_hat)

  TVdmax <- fixed_params$TVdmax
  TVwOR  <- fixed_params$TVwOR

  if (use_eta_joint) {

    draws_base <- tibble(
      draw = seq_len(n_per_arm),
      ETA1 = Z[, 1],
      ETA2 = Z[, 2]
    ) %>%
      mutate(
        dmax = TVdmax * exp(ETA1),
        wOR  = plogis(TVwOR + ETA2),
        log_dmax  = log(dmax),
        logit_wOR = qlogis(wOR)
      )

  } else {

    draws_base <- tibble(
      draw = seq_len(n_per_arm),
      log_dmax  = Z[, 1],
      logit_wOR = Z[, 2],
      dmax = exp(Z[, 1]),
      wOR  = plogis(Z[, 2])
    )
  }

  # Expand to n_per_arm per arm (shared draws across arms)
  samples <- map_dfr(arm_keep, \(a) draws_base %>% mutate(arm = a)) %>%
    mutate(
      sample_id = row_number(),
      method = "MAP",
      scenario = scenario
    )

  # idata to drive mrgsim
  if (use_eta_joint) {
    idata <- samples %>% transmute(ID = sample_id, ETA1 = ETA1, ETA2 = ETA2)
  } else {
    idata <- samples %>% transmute(ID = sample_id, dmax = dmax, wOR = wOR)
  }

  ids_by_arm <- samples %>% transmute(arm = arm, ID = sample_id) %>% distinct()
  dose_df <- build_dose_for_ids(regimens, ids_by_arm)

  # -----------------------
  # (2) Simulate endpoints on TRUE model (mrgsolve)
  # -----------------------
  sim_end <- simulate_endpoints(mod_fit, dose_df, idata, tp_end, sim_col) %>%
    left_join(samples %>% dplyr::select(sample_id, arm), by = c("ID" = "sample_id")) %>%
    rename(Y_sim = Y)

  sim_wide <- sim_end %>%
    dplyr::select(ID, arm, time, Y_sim) %>%
    mutate(time = as.character(time),
           time = paste0("Y", time)) %>%
    pivot_wider(names_from = time, values_from = Y_sim)

  if (!all(c("Y28", "Y56") %in% names(sim_wide))) {
    stop("Simulation did not produce both Y28 and Y56 columns. Check tp_end and sim output.")
  }

  sim_wide <- sim_wide %>%
    transmute(ID, arm, Y28 = Y28, Y56 = Y56) %>%
    filter(is.finite(Y28), is.finite(Y56), Y28 > 0, Y56 > 0)

  samples_out <- samples %>%
    left_join(sim_wide %>% transmute(sample_id = ID, arm, Y28, Y56), by = c("sample_id", "arm")) %>%
    dplyr::select(sample_id, method, scenario, arm,
                  any_of(c("ETA1","ETA2")),
                  dmax, wOR, log_dmax, logit_wOR, Y28, Y56) %>%
    filter(is.finite(Y28), is.finite(Y56), Y28 > 0, Y56 > 0) %>%
    mutate(
      logY28 = safe_log(Y28),
      logY56 = safe_log(Y56)
    )

  n_ok <- nrow(samples_out)

  # -----------------------
  # (3) Parameter metrics in transformed parameter space
  # -----------------------
  log_dmax_vec  <- samples_out$log_dmax
  logit_wOR_vec <- samples_out$logit_wOR

  mu_logd_hat <- mean(log_dmax_vec)
  sd_logd_hat <- sd(log_dmax_vec)

  mu_logit_hat <- mean(logit_wOR_vec)
  sd_logit_hat <- sd(logit_wOR_vec)

  ci_logd   <- bootstrap_mu_sigma(log_dmax_vec,  n_boot = n_boot, seed = seed_eval)
  ci_logitw <- bootstrap_mu_sigma(logit_wOR_vec, n_boot = n_boot, seed = seed_eval)

  bias_mu_logd  <- pct_bias(mu_logd_hat, truth$mu_log_dmax)
  bias_sd_logd  <- pct_bias(sd_logd_hat, truth$sigma_log_dmax)

  bias_mu_logit <- pct_bias(mu_logit_hat, truth$mu_logit_wOR)
  bias_sd_logit <- pct_bias(sd_logit_hat, truth$sigma_logit_wOR)

  truth_logd   <- rnorm(n_ok, mean = truth$mu_log_dmax,  sd = truth$sigma_log_dmax)
  truth_logitw <- rnorm(n_ok, mean = truth$mu_logit_wOR, sd = truth$sigma_logit_wOR)

  w1_logd   <- get_w1(truth_logd,   log_dmax_vec)
  fold_logd <- fold_from_w1log(w1_logd)
  pct_logd  <- pct_from_fold(fold_logd)

  w1_logitw <- get_w1(truth_logitw, logit_wOR_vec)
  wor_pp_at_p0 <- probpoint_from_logitdist(w1_logitw, wOR_ref_p0)

  # -----------------------
  # (4) Outcome W1 vs observed test set — RAW + LOG + fold/% (pooled + per arm)
  # IMPORTANT: W1 requires matched lengths by definition here.
  # -----------------------
  m28 <- match_lengths(obs_Y28, samples_out$Y28)
  m56 <- match_lengths(obs_Y56, samples_out$Y56)

  w1_Y28_raw_all  <- get_w1(m28$a, m28$b)
  w1_Y56_raw_all  <- get_w1(m56$a, m56$b)

  w1_logY28_all <- get_w1(safe_log(m28$a), safe_log(m28$b))
  w1_logY56_all <- get_w1(safe_log(m56$a), safe_log(m56$b))

  fold_Y28_all <- exp(w1_logY28_all); pct_Y28_all <- 100 * (fold_Y28_all - 1)
  fold_Y56_all <- exp(w1_logY56_all); pct_Y56_all <- 100 * (fold_Y56_all - 1)

  w1_by_arm <- map_dfr(arm_keep, function(a) {
    obs_idx <- which(obs_arm == a)
    sim_idx <- which(samples_out$arm == a)

    n_obs <- length(obs_idx)
    n_gen <- length(sim_idx)

    if (!n_obs || !n_gen) {
      return(tibble(
        method="MAP", scenario=scenario, arm=a,
        metric=c("Y28","Y56"),
        w1_log=NA_real_, fold=NA_real_, pct=NA_real_,
        w1_raw=NA_real_,
        n_obs=n_obs, n_gen=n_gen
      ))
    }

    # enforce matched length within arm
    n <- min(n_obs, n_gen)

    obs28 <- obs_Y28[obs_idx][seq_len(n)]
    sim28 <- samples_out$Y28[sim_idx][seq_len(n)]
    obs56 <- obs_Y56[obs_idx][seq_len(n)]
    sim56 <- samples_out$Y56[sim_idx][seq_len(n)]

    w1_raw_28 <- get_w1(obs28, sim28)
    w1_raw_56 <- get_w1(obs56, sim56)

    w1_log_28 <- get_w1(safe_log(obs28), safe_log(sim28))
    w1_log_56 <- get_w1(safe_log(obs56), safe_log(sim56))

    fold28 <- exp(w1_log_28); pct28 <- 100 * (fold28 - 1)
    fold56 <- exp(w1_log_56); pct56 <- 100 * (fold56 - 1)

    bind_rows(
      tibble(method="MAP", scenario=scenario, arm=a, metric="Y28",
             w1_log=w1_log_28, fold=fold28, pct=pct28, w1_raw=w1_raw_28,
             n_obs=n_obs, n_gen=n_gen),
      tibble(method="MAP", scenario=scenario, arm=a, metric="Y56",
             w1_log=w1_log_56, fold=fold56, pct=pct56, w1_raw=w1_raw_56,
             n_obs=n_obs, n_gen=n_gen)
    )
  })

  # -----------------------
  # (5) Summary row (expanded)
  # -----------------------
  summary_row <- tibble(
    method = "MAP",
    scenario = scenario,
    train_seconds = train_seconds,
    n_per_arm = n_per_arm,
    n_gen_ok = n_ok,

    mu_log_dmax_hat = mu_logd_hat,
    mu_log_dmax_ci_lo = ci_logd$mu_ci[1],
    mu_log_dmax_ci_hi = ci_logd$mu_ci[2],
    sigma_log_dmax_hat = sd_logd_hat,
    sigma_log_dmax_ci_lo = ci_logd$sig_ci[1],
    sigma_log_dmax_ci_hi = ci_logd$sig_ci[2],
    mu_log_dmax_truth = truth$mu_log_dmax,
    sigma_log_dmax_truth = truth$sigma_log_dmax,
    pct_bias_mu_log_dmax = bias_mu_logd,
    pct_bias_sigma_log_dmax = bias_sd_logd,
    w1_log_dmax = w1_logd,
    fold_w1_log_dmax = fold_logd,
    pct_w1_log_dmax = pct_logd,

    mu_logit_wOR_hat = mu_logit_hat,
    mu_logit_wOR_ci_lo = ci_logitw$mu_ci[1],
    mu_logit_wOR_ci_hi = ci_logitw$mu_ci[2],
    sigma_logit_wOR_hat = sd_logit_hat,
    sigma_logit_wOR_ci_lo = ci_logitw$sig_ci[1],
    sigma_logit_wOR_ci_hi = ci_logitw$sig_ci[2],
    mu_logit_wOR_truth = truth$mu_logit_wOR,
    sigma_logit_wOR_truth = truth$sigma_logit_wOR,
    pct_bias_mu_logit_wOR = bias_mu_logit,
    pct_bias_sigma_logit_wOR = bias_sd_logit,
    w1_logit_wOR = w1_logitw,
    wOR_ref_p0 = wOR_ref_p0,
    w1_logit_wOR_probpoint_at_p0 = wor_pp_at_p0,

    # outcomes — pooled
    w1_Y28_raw_all = w1_Y28_raw_all,
    w1_Y56_raw_all = w1_Y56_raw_all,

    w1_logY28_all = w1_logY28_all,
    w1_logY56_all = w1_logY56_all,
    fold_Y28_all = fold_Y28_all,
    fold_Y56_all = fold_Y56_all,
    pct_Y28_all = pct_Y28_all,
    pct_Y56_all = pct_Y56_all,

    use_eta_joint = use_eta_joint
  )

  # -----------------------
  # (6) Write per-scenario outputs
  # -----------------------
  readr::write_csv(summary_row, file.path(scen_out, "map_eval_summary.csv"))
  readr::write_csv(w1_by_arm,   file.path(scen_out, "map_eval_w1_by_arm.csv"))
  readr::write_csv(samples_out, file.path(scen_out, "map_eval_samples.csv"))

  message("Wrote scenario outputs to: ", scen_out)
  message("train_seconds = ", train_seconds)

  all_summary[[scenario]]   <- summary_row
  all_samples[[scenario]]   <- samples_out
  all_w1_by_arm[[scenario]] <- w1_by_arm
}

# ----------------------------------------------------------
# Combined outputs (all scenarios)
# ----------------------------------------------------------
summary_all <- bind_rows(all_summary)
samples_all <- bind_rows(all_samples)
w1_all      <- bind_rows(all_w1_by_arm)

readr::write_csv(summary_all, file.path(out_base, "map_eval_summary_all.csv"))
readr::write_csv(samples_all, file.path(out_base, "map_eval_samples_all.csv"))
readr::write_csv(w1_all,      file.path(out_base, "map_eval_w1_by_arm_all.csv"))

cat("\nWrote combined outputs:\n")
cat("  ", file.path(out_base, "map_eval_summary_all.csv"), "\n", sep="")
cat("  ", file.path(out_base, "map_eval_samples_all.csv"), "\n", sep="")
cat("  ", file.path(out_base, "map_eval_w1_by_arm_all.csv"), "\n", sep="")
