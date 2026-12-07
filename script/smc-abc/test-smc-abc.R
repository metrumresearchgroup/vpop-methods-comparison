

# Load libraries ----------------------------------------------------------

library(tidyverse)
library(patchwork)
library(ggsci)
library(here)
library(mrgsolve)



# Set constants and functions ---------------------------------------------

eps <- 1e-6
scale_from <- function(x) (x - eps) / (1 - 2 * eps)
inv_logit_gen <- function(x) scale_from(1 / (1 + exp(-x)))
data_dir <- here("data", "derived")
mod_dir <- here("model", "mrgsolve") 


# Load data ---------------------------------------------------------------

abc_res      <- readRDS(here("script", "smc-abc", "output", "smc-abc-out-train.rds"))
train_params <- readRDS(here(data_dir, "params-train.rds"))
all_regimens <- readRDS(here(data_dir, "dosing-evs.rds"))
train_data   <- readRDS(here(data_dir, "sims-train.rds"))
mod          <- mread("mapkQSP", project = mod_dir, quiet = TRUE)

ids_in_train <- train_data %>%
  distinct(ID, arm)



# Read and format population posteriors -----------------------------------

posts <- abc_res %>%
  dplyr::select(-dist)



# Generate virtual population ---------------------------------------------

# each individual is a realization from the population distribution, where
# population parameters are resampled from the posterior distribution. this
# way uncertainty (posteriors of population parameters) and variability 
# (variation of individuals given a population distribution) is accounted for.
# mu = pop mean; sd = IIV

set.seed(20260226)

posts_resampled <- posts %>%
  slice_sample(n = nrow(ids_in_train), weight_by = weight, replace = TRUE) %>%
  mutate(
    dmax = exp(rnorm(n(),mean = mu_log_dmax, sd = exp(lsd_log_dmax))),
    wOR = rbeta(n(), shape1 = exp(log_beta_a), shape2 = exp(log_beta_b))
  ) %>%
  bind_cols(ids_in_train) %>%
  select(ID, arm, dmax, wOR) %>%
  pivot_longer(dmax:wOR, names_to = "name", values_to = "value") %>%
  mutate(type = "Virtual population")



# Reconfigure true population to match virtual population -----------------

train_post <- train_params %>%
  distinct(ID, dmax, wOR) %>%
  filter(ID %in% ids_in_train$ID) %>% 
  select(dmax, wOR) %>%
  pivot_longer(everything(), names_to = "name", values_to = "value") %>%
  mutate(type = "True population") %>%
  bind_rows(posts_resampled %>% dplyr::select(-ID, -arm))



# Plot true population and virtual population -----------------------------

ggplot(train_post, aes(x = value, fill = type)) +
  geom_histogram(alpha = 0.5, position = "identity", bins = 50, color = "grey35") +
  facet_wrap(~name, scales = "free") +
  labs(x = "Parameter value", y = "Count", fill = NULL) +
  theme_bw() +
  theme(legend.position = "top") +
  scale_fill_nejm()




# Simulate with virtual population ----------------------------------------

dosing <- all_regimens %>%
  filter(arm %in% posts_resampled$arm) %>%
  mutate(events_realized = map(events, ~as.data.frame(realize_addl(.x)))) %>%
  dplyr::select(arm, events_realized) %>%
  unnest(cols = everything())

vpop_ds <- posts_resampled %>%
  pivot_wider(names_from = name, values_from = value) %>%
  dplyr::select(ID, arm, dmax, wOR) %>%
  left_join(dosing, by = "arm", relationship = "many-to-many") %>%
  mutate(arm_num = as.numeric(as.factor(arm)))

fixed_params <- train_params %>%
  slice(1) %>%
  dplyr::select(any_of(names(param(mod)))) %>%
  dplyr::select(-any_of(c("dmax", "wOR"))) %>%
  as.list()

out <- mod %>%
  param(fixed_params) %>%  
  data_set(vpop_ds) %>%     
  obsonly() %>%
  mrgsim(start = 0, end = 56, delta = 28, carry_out = "arm_num") %>%
  dplyr::select(ID, time, arm_num, TUMOR, Y) %>%
  left_join(vpop_ds %>% distinct(arm, arm_num))

sim <- out %>%
  group_by(arm, time) %>%
  summarise(mid = mean(Y), lo = quantile(Y, 0.025), hi = quantile(Y, 0.975)) %>%
  ungroup()

obs <- train_data %>%
  group_by(arm, full, time) %>%
  summarise(mid = mean(Y), lo = quantile(Y, 0.025), hi = quantile(Y, 0.975)) %>%
  ungroup()

ggplot(out, aes(x = time, y = Y)) +
  geom_line(aes(group = ID), alpha = 0.01) +
  geom_point(alpha = 0.5, color = "midnightblue") +
  geom_pointrange(data = obs, aes(x = time, y = mid, ymin = lo, ymax = hi),
                  color = "red") +
  geom_hline(aes(yintercept = 1), linetype = 2, color = "black") +
  facet_wrap(~arm) +
  theme_bw()


sim %>% 
  mutate(type = "sim") %>%
  bind_rows(obs %>% mutate(type = "obs")) %>%
  ggplot(aes(x = time, color = type)) +
  geom_pointrange(aes(y = mid, ymin = lo, ymax = hi), position = position_dodge(2)) +
  facet_wrap(~arm)

out %>%
  ggplot(aes(x = arm, y = Y)) +
  geom_violin() +
  # geom_violin(position = position_dodge(2)) +
  facet_wrap(~time)


# 
# 
# library(ggplot2)
# library(patchwork)
# 
# abc_res <- readRDS("data/derived/smc-abc-results.rds")
# 
# posts <- abc_res$param %>%
#   bind_cols(abc_res$weights %>%
#               enframe(value = "weight") %>%
#               dplyr::select(-name)) %>%
#   as_tibble() %>%
#   set_names(c("mu_log_dmax", "sd_log_dmax", "mu_logit_wOR", "sd_logit_wOR", "weight")) %>%
#   arrange(-weight)
# 
# eps        <- 1e-6 
# scale_from <- function(x) (x - eps) / (1 - 2 * eps)
# inv_logit_gen  <- function(x) scale_from(1 / (1 + exp(-x)))
# 
# set.seed(20260226)
# posts_resampled <- posts %>%
#   slice_sample(n = 11000, weight_by = weight, replace = TRUE) %>%
#   rowwise() %>%
#   mutate(dmax = exp(rnorm(1, mu_log_dmax, sd_log_dmax)),
#          wOR = inv_logit_gen(rnorm(1, mu_logit_wOR, sd_logit_wOR))) %>%
#   ungroup() %>%
#   mutate(wOR = if_else(wOR < 0, 0, wOR),
#          wOR = if_else(wOR > 1, 1, wOR)) %>%
#   dplyr::select(dmax, wOR) %>%
#   pivot_longer(dmax:wOR) %>%
#   mutate(type = "Virtual population") 
# 
# 
# train_params  <- readRDS(here(data_dir, "params-train.rds")) %>%
#   distinct(ID, dmax, wOR) %>%
#   dplyr::select(dmax, wOR) 
# 
# train_post <- train_params %>%
#   pivot_longer(dmax:wOR) %>%
#   mutate(type = "True population") %>%
#   bind_rows(posts_resampled)
# 
# 
# ggplot(train_post, aes(x = value, fill = type)) +
#   geom_histogram(alpha = 0.5, position = "identity", bins = 50, color = "grey35") +
#   facet_wrap(~name, scales = "free") +
#   labs(x = "Parameter value", y = "Count") +
#   theme_bw() +
#   ggsci::scale_fill_nejm(name = NULL)
# 
# 
# 
# 
# 
# 
# 
# 
# 
# # 1. Extract final particles
# posterior <- as.data.frame(abc_res$param)
# colnames(posterior) <- c("mu_log_dmax", "sd_log_dmax", "mu_logit_wOR", "sd_logit_wOR")
# 
# # 2. Check for "Clones" (Diversity check)
# n_unique <- nrow(unique(posterior))
# message(paste("Unique particles found:", n_unique, "out of", nrow(posterior)))
# 
# # 3. Visualize the "Discovery"
# p1 <- ggplot(posterior, aes(x = mu_log_dmax)) + 
#   geom_density(fill = "steelblue", alpha = 0.5) + 
#   theme_minimal() + labs(title = "Posterior: Mean Log(dmax)")
# 
# p2 <- ggplot(posterior, aes(x = mu_logit_wOR)) + 
#   geom_density(fill = "firebrick", alpha = 0.5) + 
#   theme_minimal() + labs(title = "Posterior: Mean Logit(wOR)")
# 
# # 4. Check for Parameter Coupling
# p3 <- ggplot(posterior, aes(x = mu_log_dmax, y = mu_logit_wOR)) + 
#   geom_point(alpha = 0.3) + 
#   geom_density_2d() + 
#   theme_minimal() + labs(title = "Parameter Identifiability")
# 
# (p1 | p2) / p3
# 
# 
# hist(plogis(posterior$mu_logit_wOR))
# 
# 
# 
# 
# 
# # Posterior Predictive Check Script
# library(mrgsolve)
# library(tidyverse)
# 
# # 1. Exact Math Alignment with your Generative Script
# eps        <- 1e-6 
# scale_from <- function(x) (x - eps) / (1 - 2 * eps)
# inv_logit_gen  <- function(x) scale_from(1 / (1 + exp(-x)))
# 
# # 2. Extract Best Parameters
# best_params <- abc_res$param[which.max(abc_res$weights), ]
# 
# # 3. Simulate with EXACT same logic as the VPop was created
# n_ppc <- 1000
# ppc_idata <- data.frame(
#   ID = 1:n_ppc,
#   dmax = exp(rnorm(n_ppc, best_params[1], best_params[2])),
#   wOR  = inv_logit_gen(rnorm(n_ppc, best_params[3], best_params[4]))
# ) %>% mutate(wOR = pmin(pmax(wOR, 0), 1))
# 
# # 4. Simulation with Fixed Params Check
# ppc_sims <- mod %>%
#   param(fixed_params) %>% # Ensure these are the SAME used in sims-train.rds
#   idata_set(ppc_idata) %>%
#   data_set(dosing) %>% 
#   mrgsim_df(end = 56, delta = 1, carry_out = "arm_num") %>%
#   group_by(arm_num, time) %>%
#   summarise(
#     low = quantile(Y, 0.025),
#     med = quantile(Y, 0.5),
#     hi  = quantile(Y, 0.975),
#     .groups = "drop"
#   )
# 
# arm_mapping <- regimens %>% 
#   mutate(arm_num = row_number()) %>% 
#   dplyr::select(arm, arm_num)
# 
# # 2. Add arm_num to your training data
# train_data_to_plot <- train_data %>%
#   inner_join(arm_mapping, by = "arm") %>%
#   group_by(arm_num, time) %>%
#   summarise(mid = median(Y),
#             lo = quantile(Y, 0.025),
#             hi = quantile(Y, 0.975))
# 
# # 3. Plot again using the shared arm_num
# ggplot() +
#   geom_pointrange(data = train_data_to_plot,
#                   aes(x = time, y = mid, ymin = lo, ymax = hi)) +
#   geom_ribbon(data = ppc_sims, aes(x = time, ymin = low, ymax = hi), 
#               alpha = 0.3, fill = "dodgerblue") +
#   geom_line(data = ppc_sims, aes(x = time, y = med), 
#             color = "dodgerblue", size = 1) +
#   facet_wrap(~arm_num) + 
#   theme_bw() 
