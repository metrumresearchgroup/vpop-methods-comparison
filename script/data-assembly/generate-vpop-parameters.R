# ____________________________________________________________________________ #
# This script characterizes a source Virtual Patient Population (VPOP) and 
# generates synthetic cohorts for model benchmarking. It employs multivariate 
# normal sampling in transformed space (log for positive-only, logit for 
# bounded 0-1 parameters) to preserve correlation structures while ensuring 
# physiological constraints. It outputs distinct "Fit", "Test", and "QSP-style" 
# idata sets where only specified parameters (dmax, wOR) vary, holding 
# all other parameters at their population medians.
# ____________________________________________________________________________ #



# Load libraries ----------------------------------------------------------

library(here)
library(tidyverse)
library(mvtnorm)



# Simulation settings -----------------------------------------------------

set.seed(20250829)
params_to_vary <- c("dmax", "wOR")
data_dir       <- here("data", "derived")
n_arms         <- 11 # pbo + 4 mono + 6 combo



# Helper functions --------------------------------------------------------

# scaling to avoid logit(0) or logit(1)
eps        <- 1e-6 
scale_to   <- function(x) (x * (1 - 2 * eps)) + eps
scale_from <- function(x) (x - eps) / (1 - 2 * eps)
logit      <- function(p) log(scale_to(p) / (1 - scale_to(p)))
inv_logit  <- function(x) scale_from(1 / (1 + exp(-x)))



# Load and profile VPOP ---------------------------------------------------
vpop_pool <- readRDS(here(data_dir, "s10vpop_pk.RDS")) %>%
  dplyr::select(-any_of(c("VPOP", "VPOP2")))

# identify transformation types
vars          <- apply(vpop_pool, 2, var)
active_cols   <- names(vars[vars > 0])
constant_cols <- names(vars[vars == 0])

# bounded (0,1) parameters (like wOR)
logit_cols <- "wOR"

# positive-only parameters (like dmax)
remaining  <- setdiff(active_cols, logit_cols)
log_cols   <- names(which(apply(vpop_pool[, remaining], 2, 
                                function(x) all(x > 0))))



# Transform and characterize ----------------------------------------------

vpop_trans <- vpop_pool %>%
  mutate(across(all_of(logit_cols), logit)) %>%
  mutate(across(all_of(log_cols), log))

mu    <- colMeans(vpop_trans)
sigma <- cov(vpop_trans)




# Make cohorts ------------------------------------------------------------

generate_cohort <- function(n_per_arm, label) {
  n_total <- n_per_arm * n_arms
  
  # sample in transformed space
  samples <- rmvnorm(n = n_total, mean = mu, sigma = sigma)
  colnames(samples) <- names(mu)
  
  # hold non-varying parameters at population median
  cols_to_fix <- setdiff(colnames(samples), params_to_vary)
  for(col in cols_to_fix) {
    samples[, col] <- mu[col]
  }
  
  # back-transform samples
  sampled_df <- as_tibble(samples) %>%
    mutate(across(all_of(logit_cols), inv_logit)) %>%
    mutate(across(all_of(logit_cols), ~pmin(pmax(.x, 0), 1))) %>%
    mutate(across(all_of(log_cols), exp))
  
  # get constants, but exclude anything already in sampled_df
  clean_constants <- vpop_pool[1, constant_cols] %>%
    dplyr::select(-any_of(colnames(sampled_df))) 
  
  # combine and finalize
  sampled_df %>%
    bind_cols(clean_constants %>% slice(rep(1, n_total))) %>%
    mutate(ID = row_number(), set = label) %>%
    dplyr::select(ID, set, all_of(params_to_vary), everything())
}



# Generate and save -------------------------------------------------------

list(train = 1000, test = 1000, qsp = 10) %>%
  iwalk(~{
    pop <- generate_cohort(.x, .y)
    saveRDS(pop, file.path(data_dir, paste0("params-", .y, ".rds")))
  })

# Quick check of wOR boundary safety
# summary(readRDS(file.path(data_dir, "params-fit.rds"))$wOR)