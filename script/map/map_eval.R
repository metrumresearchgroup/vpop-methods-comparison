# ____________________________________________________________________________ #
# MAP EVALUATION
# Outputs: 
#   1. Parameters and TUMOR 28/56 distributions (samples)
#   2. W1 scores vs TEST dataset
#   3. Compute time (core-minutes)
# ____________________________________________________________________________ #




# Load libraries ----------------------------------------------------------

library(tidyverse)
library(here)
library(mrgsolve)
library(MASS)



# Set directories and config ----------------------------------------------

data_dir  <- here("data", "derived")
mod_dir   <- here("script", "map")
mod_file  <- "mapk-bayes-02"
out_dir   <- here("script", "map", "results")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

arm_keep <- c("pbo", "cobi", "cetu+erki", "cobi+erki")
tp_end   <- c(28, 56)

art_paths <- list(
  dense  = here(
    "script", "map", "artifacts", "map_dense", "map_artifact.rds"
  ),
  sparse = here(
    "script", "map", "artifacts", "map_sparse", "map_artifact.rds"
  )
)

# Helper to grab core-minutes from artifact or runtime file
get_core_mins <- function(art, path) {
  if (!is.null(art$train_seconds)) return(art$train_seconds / 60)
  if (!is.null(art$train_elapsed_sec)) return(art$train_elapsed_sec / 60)
  
  f <- file.path(dirname(path), "t_run_map_train.rds")
  if (file.exists(f)) {
    t_run <- readRDS(f)
    if (is.numeric(t_run) && "elapsed" %in% names(t_run)) {
      return(as.numeric(t_run["elapsed"]) / 60)
    }
  }
  return(NA_real_)
}

# Load Data & Models ------------------------------------------------------

train_data <- readRDS(here(data_dir, "sims-train.rds")) %>% 
  filter(arm %in% arm_keep)

all_regimens <- readRDS(here(data_dir, "dosing-evs.rds")) %>% 
  filter(arm %in% arm_keep)

mod <- mread(mod_file, project = mod_dir, quiet = TRUE)

ids_in_train <- train_data %>% distinct(ID, arm)



# Make Vpops (Draw from MAP MVN) ------------------------------------------

set.seed(999)

vpop_params <- map_dfr(names(art_paths), function(scen) {
  art <- readRDS(art_paths[[scen]])
  
  Z <- MASS::mvrnorm(
    nrow(ids_in_train), 
    mu = art$mu_hat, 
    Sigma = art$Sigma_hat
  )
  df <- ids_in_train %>% mutate(scenario = scen)
  
  # Extract ETAs so mrgsolve catches them for the [MAIN] block math
  if (isTRUE(art$use_eta_joint)) {
    df <- df %>% mutate(
      ETA1 = Z[, 1],
      ETA2 = Z[, 2],
      dmax = art$fixed_params$TVdmax * exp(ETA1),
      wOR  = plogis(art$fixed_params$TVwOR + ETA2)
    )
  } else {
    df <- df %>% mutate(
      ETA1 = Z[, 1],
      ETA2 = Z[, 2],
      dmax = exp(Z[, 1]),
      wOR  = plogis(Z[, 2])
    )
  }
  
  df %>% mutate(core_minutes = get_core_mins(art, art_paths[[scen]]))
})



# Simulate Vpops ----------------------------------------------------------

dosing <- all_regimens %>%
  mutate(events_df = purrr::map(events, as.data.frame)) %>%
  dplyr::select(-events) %>%
  unnest(events_df)

dose_df <- dosing %>%
  left_join(
    ids_in_train, 
    by = "arm", 
    relationship = "many-to-many"
  ) %>%
  arrange(ID, time) %>%
  mutate(DV = NA_real_)

vpop_sims <- map_dfr(names(art_paths), function(scen) {
  art <- readRDS(art_paths[[scen]])
  
  # Filter idata to just this scenario
  idata_scen <- vpop_params %>% 
    filter(scenario == scen) %>% 
    dplyr::select(-dmax, -wOR) 
  
  mod %>%
    param(art$fixed_params) %>%
    smat(dmat(art$sigma_var, 0.0)) %>%
    zero_re(omega) %>%
    obsonly() %>%
    mrgsim(
      data = dose_df,
      idata = idata_scen,
      start = 0,
      end = max(tp_end),
      delta = 28,
    ) %>%
    as_tibble() %>%
    left_join(
      idata_scen %>% dplyr::select(ID, arm), 
      by = "ID"
    ) %>%
    filter(time %in% tp_end) %>%
    dplyr::select(ID, arm, time, TUMOR) %>%
    pivot_wider(
      names_from = time, 
      values_from = TUMOR, 
      names_prefix = "Y"
    ) %>%
    mutate(scenario = scen)
})

# Save out the vpops and simulations
samples_out <- vpop_params %>%
  left_join(vpop_sims, by = join_by(scenario, ID, arm)) %>%
  mutate(method = "MAP") %>%
  dplyr::select(method, scenario, core_minutes, arm, dmax, wOR, Y28, Y56)

write_csv(
  samples_out %>% dplyr::select(-core_minutes), 
  here(out_dir, "map-eval-samples.csv")
)



# Calculate W1 vs training data -------------------------------------------

safe_log <- function(x) log(pmax(x, .Machine$double.eps))

calc_w1_matched <- function(sim, obs) {
  n <- min(length(sim), length(obs))
  mean(abs(sort(sim[1:n]) - sort(obs[1:n])))
}

test_data   <- readRDS(here(data_dir, "sims-test.rds")) %>% filter(arm %in% arm_keep)

obs_wide <- test_data %>%
  filter(time %in% tp_end) %>%
  dplyr::select(arm, ID, time, TUMOR) %>%
  pivot_wider(names_from = time, values_from = TUMOR, names_prefix = "Y")

summary_out <- samples_out %>%
  group_by(scenario) %>%
  summarise(
    core_minutes = first(core_minutes),
    w1_raw_Y28 = calc_w1_matched(Y28, obs_wide$Y28),
    w1_raw_Y56 = calc_w1_matched(Y56, obs_wide$Y56),
    w1_log_Y28 = calc_w1_matched(safe_log(Y28), safe_log(obs_wide$Y28)),
    w1_log_Y56 = calc_w1_matched(safe_log(Y56), safe_log(obs_wide$Y56)),
    .groups = "drop"
  ) %>%
  mutate(
    method = "MAP",
    fold_Y28 = exp(w1_log_Y28),
    fold_Y56 = exp(w1_log_Y56),
    pct_err_Y28 = 100 * (fold_Y28 - 1),
    pct_err_Y56 = 100 * (fold_Y56 - 1)
  ) %>%
  dplyr::select(method, scenario, core_minutes, everything())

write_csv(summary_out, here(out_dir, "map-eval-summary.csv"))