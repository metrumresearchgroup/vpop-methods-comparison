# ____________________________________________________________________________ #
# This script runs the SMC-ABC routine for fitting population parameters for
# dmax and wOR from the mapkQSP model. The model simulation function assumes
# that parameters are estimated on the log scale, requiring appropriate
# exponentiation. Further, because wOR is bounded between 0 and 1, the
# parameters estimated are the Beta distribution population parameters. 
# Individual parameters are sampled from the population distributions with
# the to-be-estimated (proposed) parameters.
#
# Computing resources:
#   Head node: Any
#   Cluster nodes: 16x Intel 3.40GHz 32GB
#
# This script is run on the SGE cluster, submitted by
# script/smc-abc/sge-submit-train-abc.sh
# ____________________________________________________________________________ #



# Load libraries ----------------------------------------------------------

library(here)
library(tidyverse)
library(mrgsolve)
library(glue)
source(here("script", "smc-abc", "smc-abc-fxn.R"))



# Load models and parameters ----------------------------------------------

data_type <- Sys.getenv("DATA_TYPE")  # from sge sub script
if (data_type == "") {
  # fallback for local testing
  data_type <- "train" 
}

data_file     <- glue("sims-{data_type}.rds")
param_file    <- glue("params-{data_type}.rds")
mod           <- mread("mapkQSP", project = here("model", "mrgsolve"), quiet = TRUE)
all_regimens  <- readRDS(here("data", "derived", "dosing-evs.rds"))
train_data    <- readRDS(here("data", "derived", data_file))
train_params  <- readRDS(here("data", "derived", param_file)) %>% head(1)
fixed_params  <- train_params %>% 
  dplyr::select(any_of(names(param(mod)))) %>%
  dplyr::select(-dmax, -wOR) %>%
  as.list()



# Define the statistical summary target -----------------------------------

target_arms <- unique(train_data$arm)

global_target <- train_data %>% 
  filter(evid == 0) %>% 
  mutate(arm = factor(arm, levels = target_arms)) %>%
  group_by(arm, time) %>%
  reframe(q = quantile(Y, probs = c(0.1, 0.5, 0.9))) %>% 
  arrange(arm, time) %>% 
  pull(q) %>%
  unname()

arm_map <- train_data %>%
  distinct(arm) %>%
  mutate(arm = factor(arm, levels = target_arms)) %>%
  mutate(arm_num = as.numeric(arm))



# Define the simulation population ----------------------------------------

n_mini_pop <- 50  # number of individuals per treatment arm in sim set

id_map <- tibble(arm = target_arms) %>%
  mutate(arm_num = row_number()) %>%
  uncount(n_mini_pop) %>%
  mutate(ID = row_number())

dosing <- id_map %>%
  left_join(all_regimens %>% select(arm, events), by = "arm") %>%
  mutate(ev_data = map2(events, ID, ~ev_rep(.x, ID = .y))) %>%
  pull(ev_data) %>%
  bind_rows() %>%
  realize_addl() %>%
  left_join(id_map %>% select(ID, arm_num), by = "ID") %>%
  as_tibble()



# Define the simulation function ------------------------------------------

sim_fxn <- function(params) {
  x <- as.numeric(params)
  
  nids <- max(dosing$ID)
  current_idata <- data.frame(
    ID   = 1:nids,
    dmax = exp(rnorm(nids, mean = x[1], sd = exp(x[2]))),
    wOR  = rbeta(nids, shape1 = exp(x[3]), shape2 = exp(x[4]))
  )
  
  # Run mrgsolve
  res <- mod %>%
    param(fixed_params) %>%
    idata_set(current_idata) %>%
    data_set(dosing) %>%
    mrgsim_df(end = 56, delta = 28, obsonly = TRUE, carry_out = "arm_num") %>%
    as_tibble() %>%
    dplyr::select(ID, time, arm_num, Y) %>%
    left_join(arm_map, by = join_by(arm_num)) %>%
    group_by(arm, time) %>%
    reframe(q = quantile(Y, probs = c(0.1, 0.5, 0.9))) %>% 
    arrange(arm, time) %>% 
    pull(q) %>%
    unname()
  
  return(res)
}




# Set priors and run ------------------------------------------------------

priors <- list(
  mu_log_dmax  = c("unif", -6.0, 0.0), 
  lsd_log_dmax = c("unif", -3.0, 1.0), 
  log_beta_a   = c("unif", -3.0, 3.0),
  log_beta_b   = c("unif", -3.0, 3.0)   
)

tic <- Sys.time()

out <- run_abc_engine(
  sim_func     = sim_fxn, 
  target_stats = global_target,
  prior_list   = priors, 
  n_particles  = 1000, 
  n_gen        = 50, 
  n_cores      = 16, 
  alpha        = 0.3, 
  cov_scale    = 1.5
)

toc <- Sys.time()
runtime_val <- as.numeric(difftime(toc, tic, units = "mins"))
runtime <- list(
  total_wall_time_mins = round(runtime_val, 2),
  total_core_mins      = round(runtime_val * 16, 2),
  n_cores              = 16,
  dataset              = data_type,
  timestamp            = Sys.time()
)


# Save results ------------------------------------------------------------

rtime_file <- glue("runtime-{data_type}.rds")
out_file   <- glue("smc-abc-out-{data_type}.rds")
saveRDS(runtime, here("script", "smc-abc", "output", rtime_file))
saveRDS(out, here("script", "smc-abc", "output", out_file))
