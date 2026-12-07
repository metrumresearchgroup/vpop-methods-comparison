# ____________________________________________________________________________ #
# SMC-ABC EVALUATION
# Outputs: 
#   1. Parameters and TUMOR 28/56 distributions (samples)
#   2. W1 scores vs TRAIN dataset
#   3. Compute time (core-minutes)
# ____________________________________________________________________________ #




# Load libraries ----------------------------------------------------------

library(tidyverse)
library(here)
library(mrgsolve)



# Set directories and options ---------------------------------------------

res_dir  <- here("script", "smc-abc", "output")
data_dir <- here("data", "derived")
mod_dir  <- here("model", "mrgsolve")
out_dir  <- here("script", "smc-abc", "results")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

arm_keep <- c("pbo", "cobi", "cetu+erki", "cobi+erki")
tp_end   <- c(28, 56)



# Load model results ------------------------------------------------------

train_data   <- readRDS(here(data_dir, "sims-train.rds")) %>% filter(arm %in% arm_keep)
train_params <- readRDS(here(data_dir, "params-train.rds"))
all_regimens <- readRDS(here(data_dir, "dosing-evs.rds")) %>% filter(arm %in% arm_keep)
mod          <- mread("mapkQSP", project = mod_dir, quiet = TRUE)

abc_res <- readRDS(here(res_dir, "smc-abc-out-qsp.rds")) %>% 
  mutate(scenario = "sparse") %>%
  bind_rows(readRDS(here(res_dir, "smc-abc-out-train.rds")) %>% 
              mutate(scenario = "dense")) %>%
  dplyr::select(-dist) 

runtime_sparse <- readRDS(here(res_dir, "runtime-qsp.rds"))$total_core_mins
runtime_dense  <- readRDS(here(res_dir, "runtime-train.rds"))$total_core_mins



# Make Vpops --------------------------------------------------------------

set.seed(20260226)

ids_in_train <- train_data %>% distinct(ID, arm)

vpop_params <- abc_res %>%
  unnest(cols = everything()) %>%
  group_by(scenario) %>%
  slice_sample(n = nrow(ids_in_train), weight_by = weight, replace = TRUE) %>%
  ungroup() %>%
  arrange(scenario) %>%
  bind_cols(
    crossing(tibble(scenario = c("sparse", "dense")), ids_in_train) %>% 
      arrange(scenario, arm) %>% 
      dplyr::select(-scenario)
  ) %>%
  mutate(
    dmax = exp(rnorm(n(), mean = mu_log_dmax, sd = exp(lsd_log_dmax))),
    wOR  = rbeta(n(), shape1 = exp(log_beta_a), shape2 = exp(log_beta_b))
  ) %>%
  dplyr::select(scenario, ID, arm, dmax, wOR)




# Simulate Vpops ----------------------------------------------------------

dosing <- all_regimens %>%
  mutate(events_realized = map(events, ~as.data.frame(realize_addl(.x)))) %>%
  dplyr::select(arm, events_realized) %>%
  unnest(cols = everything())

fixed_params <- as.list(train_params %>% slice(1) %>% dplyr::select(-any_of(c("dmax", "wOR"))))

vpop_sims <- vpop_params %>%
  left_join(dosing, by = "arm", relationship = "many-to-many") %>%
  mutate(arm_num = as.numeric(as.factor(arm))) %>%
  nest(data = -scenario) %>%
  mutate(sims = map(data, function(df) {
    mod %>%
      param(fixed_params) %>%  
      data_set(df) %>%      
      obsonly() %>%
      mrgsim(start = 0, end = max(tp_end), delta = 28, carry_out = "arm_num") %>%
      as_tibble() %>%
      left_join(df %>% distinct(arm, arm_num), by = "arm_num") %>%
      filter(time %in% tp_end) %>%
      dplyr::select(ID, arm, time, TUMOR) %>%
      pivot_wider(names_from = time, values_from = TUMOR, names_prefix = "Y")
  })) %>%
  dplyr::select(scenario, sims) %>%
  unnest(cols = everything())

# save out the vpops and simulations
samples_out <- vpop_params %>%
  left_join(vpop_sims, by = join_by(scenario, ID, arm)) %>%
  mutate(method = "SMC-ABC") %>%
  dplyr::select(method, scenario, arm, dmax, wOR, Y28, Y56)

write_csv(samples_out, here(out_dir, "smcabc-eval-samples.csv"))



# Calculate W1 vs training data -------------------------------------------

safe_log <- function(x) log(pmax(x, .Machine$double.eps))

# truncate to shortest vector, sort, and calculate W1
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
    w1_raw_Y28 = calc_w1_matched(Y28, obs_wide$Y28),
    w1_raw_Y56 = calc_w1_matched(Y56, obs_wide$Y56),
    w1_log_Y28 = calc_w1_matched(safe_log(Y28), safe_log(obs_wide$Y28)),
    w1_log_Y56 = calc_w1_matched(safe_log(Y56), safe_log(obs_wide$Y56)),
    .groups = "drop"
  ) %>%
  mutate(
    method = "SMC-ABC",
    core_minutes = if_else(scenario == "dense", runtime_dense, runtime_sparse),
    fold_Y28 = exp(w1_log_Y28),
    fold_Y56 = exp(w1_log_Y56),
    pct_err_Y28 = 100 * (fold_Y28 - 1),
    pct_err_Y56 = 100 * (fold_Y56 - 1)
  ) %>%
  dplyr::select(method, scenario, core_minutes, everything())

write_csv(summary_out, here(out_dir, "smcabc-eval-summary.csv"))
