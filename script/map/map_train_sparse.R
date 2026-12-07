############################################################
# map_train_sparse.R
#
# MAP Bayes Virtual Population (MAPK QSP) — TRAINING ONLY
#
# Training scenario: Sparse information (Nobs = 10 per arm)
# Dataset: data/derived/sims-qsp.rds
#
# This script:
#   1) Builds NMTRAN dataset (doses + observations) for sparse training data
#   2) Runs mapbayest (individual MAP / EBEs)
#   3) Estimates joint population distribution in transformed space:
#        z1 = log(dmax) or ETA1
#        z2 = logit(wOR) or ETA2
#   4) Saves trained MAP artifact + runtime
#
# IMPORTANT:
#   - No benchmark evaluation here (no sims-test.rds).
#     That belongs in map_eval.R.
############################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(here)
  library(mrgsolve)
  library(mapbayr)
  library(MASS)
})

source(here("script/map/funcs.R"))
set.seed(123)

# -------------------------
# Config
# -------------------------
data_dir    <- here("data", "derived")
mod_dir     <- here("script", "map")
mod_file    <- "mapk-bayes-02"

train_file  <- here(data_dir, "sims-qsp.rds")        # <-- sparse dataset
param_file  <- here(data_dir, "params-train.rds")
dosing_file <- here(data_dir, "dosing-evs.rds")

arm_keep    <- c("pbo", "cobi", "cetu+erki", "cobi+erki")
tp_end      <- c(28, 56)

sigma_var   <- sqrt(0.01)
eps         <- 1e-6

out_dir     <- here("script", "map", "artifacts", "map_sparse")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

clamp01 <- function(x, eps = 1e-6) pmin(pmax(x, eps), 1 - eps)

# -------------------------
# Load inputs
# -------------------------
mod          <- mread(mod_file, project = mod_dir, quiet = TRUE)
regimens     <- readRDS(dosing_file) %>% filter(arm %in% arm_keep)
train_data   <- readRDS(train_file)
train_params <- readRDS(param_file)

obs_nm <- train_data %>%
  dplyr::select(arm, ID, time, Y) %>%
  rename(DV = Y)

ids_by_arm <- obs_nm %>% distinct(arm, ID)

dose_long <- regimens %>%
  mutate(events_df = map(events, ~ as.data.frame(.x))) %>%
  dplyr::select(-events) %>%
  unnest(events_df) %>%
  left_join(ids_by_arm, by = "arm") %>%
  mutate(DV = NA_real_)

nmtran <- bind_rows(
  dose_long %>% mutate(src = "dose"),
  obs_nm    %>% mutate(src = "obs")
) %>%
  mutate(evid_sort = if_else(evid == 1, 0L, 1L)) %>%
  arrange(arm, ID, time, evid_sort) %>%
  dplyr::select(-evid_sort)

nmtran_fit <- nmtran %>%
  mutate(cmt = if_else(is.na(cmt), 1, cmt)) %>%
  dplyr::select(-arm, -src)

# -------------------------
# Configure fixed effects + residual var
# -------------------------
fixed_params <- train_params %>%
  mutate(
    TVdmax = mean(dmax),
    TVwOR  = median(qlogis(clamp01(wOR, eps)))
  ) %>%
  slice(1) %>%
  dplyr::select(any_of(names(param(mod)))) %>%
  as.list()

mod_fit <- mod %>%
  param(fixed_params) %>%
  smat(dmat(sigma_var, 0.0))

# -------------------------
# Run MAP Bayes (training cost)
# -------------------------
t_run <- system.time({
  est <- mapbayest(mod_fit, data = nmtran_fit)
})

# Robust-ish extraction of mapbay_tab
mapbay_tab <- NULL
if (!is.null(est$mapbay_tab)) {
  mapbay_tab <- est$mapbay_tab
} else if (length(est) >= 8 && !is.null(est[[8]]$mapbay_tab)) {
  mapbay_tab <- est[[8]]$mapbay_tab
} else {
  stop("Could not find mapbay_tab in mapbayest output. Inspect `str(est)`.")
}

res <- as_tibble(mapbay_tab) %>%
  left_join(nmtran %>% dplyr::select(ID, arm) %>% distinct(), by = "ID")

param_hat <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  dplyr::select(ID, arm, any_of(c("dmax","wOR")))

eta_hat <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  dplyr::select(any_of(c("ID","arm","ETA1","ETA2")))

use_eta_joint <- all(c("ETA1","ETA2") %in% names(eta_hat))

if (use_eta_joint) {
  joint <- eta_hat %>%
    filter(is.finite(ETA1), is.finite(ETA2)) %>%
    transmute(z1 = ETA1, z2 = ETA2)
} else {
  joint <- param_hat %>%
    transmute(
      z1 = log(dmax),
      z2 = qlogis(clamp01(wOR, eps))
    ) %>%
    filter(is.finite(z1), is.finite(z2))
}

mu_hat    <- colMeans(joint)
Sigma_hat <- cov(joint)

artifact <- list(
  scenario       = "sparse",
  train_file     = train_file,
  mod_file       = mod_file,
  arm_keep       = arm_keep,
  tp_end         = tp_end,
  sigma_var      = sigma_var,
  eps            = eps,
  fixed_params   = fixed_params,
  use_eta_joint  = use_eta_joint,
  mu_hat         = mu_hat,
  Sigma_hat      = Sigma_hat,
  n_ids_fit      = n_distinct(res$ID),
  joint_summary  = summary(joint)
)

saveRDS(artifact, file = file.path(out_dir, "map_artifact.rds"))
saveRDS(t_run,     file = file.path(out_dir, "t_run_map_train.rds"))

# Optional: save the joint points (useful for debugging / plotting later)
write_csv(
  joint %>% mutate(source = if (use_eta_joint) "ETA" else "transformed_params"),
  file.path(out_dir, "joint_training_points.csv")
)

cat("\nSaved MAP training artifact:\n  ", file.path(out_dir, "map_artifact.rds"), "\n", sep="")
cat("Saved training runtime:\n  ", file.path(out_dir, "t_run_map_train.rds"), "\n", sep="")
cat("Saved joint points:\n  ", file.path(out_dir, "joint_training_points.csv"), "\n", sep="")
