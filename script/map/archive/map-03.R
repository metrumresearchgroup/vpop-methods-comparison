############################################################
# MAP Bayes Virtual Population (MAPK QSP)
# ----------------------------------------------------------
# Purpose
#   1) Build an NM-TRAN style dataset (dose + observations)
#   2) Fit individual MAP Bayes (EBEs) with mapbayr + mrgsolve
#   3) Compare true vs MAP-estimated parameters (dmax, wOR)
#   4) Compare endpoint distributions at t = 28 and 56 (DV vs IPRED)
#   5) Create a VPop by JOINTLY sampling (dmax, wOR) in transformed space:
#        - log(dmax) ~ Normal
#        - logit(wOR) ~ Normal
#      with correlation preserved via a bivariate Normal.
#   6) Forward-simulate the VPop and overlay endpoint distributions
#   7) Save a standardized results CSV for downstream evaluation
#
# Key design choices
#   - Sampling is done on (log(dmax), logit(wOR)) to respect constraints:
#       dmax > 0, 0 < wOR < 1
#   - Joint sampling uses MVN to preserve the estimated correlation
#   - Timepoints of interest: baseline (0), endpoints (28, 56)
############################################################

############################
# 0) Setup
############################
suppressPackageStartupMessages({
  library(tidyverse)
  library(here)
  library(mrgsolve)
  library(mapbayr)
  library(MASS)   # mvrnorm for joint sampling
})

# Any project-specific helpers you already had
source(here("script/map/funcs.R"))

set.seed(123)

# -------------------------
# User options
# -------------------------
data_dir   <- here("data", "derived")
mod_dir    <- here("script", "map")
mod_file   <- "mapk-bayes-02"

tp_end     <- c(28, 56)         # endpoints used for evaluation
n_vpop     <- 1000              # size of generated virtual population
n_id_plot  <- 5                 # number of example subjects per arm to plot

# Which arms to include (must exist in dosing-evs.rds)
arm_keep <- c("pbo", "cobi", "cetu+erki", "cobi+erki")

# Residual variance used in mapbayr likelihood (mrgsolve uses variance)
sigma_var <- 0.005

# Numerical clamp for logit transform
eps <- 1e-6


############################
# 1) Load inputs
############################
# Model
mod <- mread(mod_file, project = mod_dir, quiet = TRUE)

# Synthetic datasets
regimens     <- readRDS(here(data_dir, "dosing-evs.rds"))
train_data   <- readRDS(here(data_dir, "sims-train.rds"))
train_params <- readRDS(here(data_dir, "params-train.rds"))

# Keep only requested arms
regimens <- regimens %>% filter(arm %in% arm_keep)

# Observations (NM-TRAN style needs DV column)
# Assumes train_data has columns: arm, ID, time, Y (and maybe TUMOR)
obs_nm <- train_data %>%
  dplyr::select(arm, ID, time, Y) %>%
  rename(DV = Y)


############################
# 2) Helper transforms for wOR (logit scale)
############################
# We clamp wOR to (eps, 1-eps) to avoid Inf from qlogis()
clamp01 <- function(x, eps = 1e-6) pmin(pmax(x, eps), 1 - eps)


############################
# 3) Build NM-TRAN dataset: doses + observations
############################
# Goal: expand each regimen's mrgsolve ev object into a long data.frame,
# then replicate it across all IDs observed for that arm.

# IDs available per arm (from observed data)
ids_by_arm <- obs_nm %>% distinct(arm, ID)

# Expand regimen events and replicate per ID within arm
dose_long <- regimens %>%
  mutate(events_df = map(events, ~ as.data.frame(.x))) %>%
  dplyr::select(-events) %>%
  unnest(events_df) %>%
  left_join(ids_by_arm, by = "arm") %>%
  mutate(DV = NA_real_)  # doses have no DV

# Bind doses and observations, and order dose records before obs at same time
nmtran <- bind_rows(
  dose_long %>% mutate(src = "dose"),
  obs_nm    %>% mutate(src = "obs")
) %>%
  mutate(evid_sort = if_else(evid == 1, 0L, 1L)) %>%
  arrange(arm, ID, time, evid_sort) %>%
  dplyr::select(-evid_sort)

# mapbayr wants NM-TRAN-ish numeric columns; drop non-numeric fields
nmtran_fit <- nmtran %>%
  mutate(cmt = if_else(is.na(cmt), 1, cmt)) %>%   # defensive: ensure cmt not 0
  dplyr::select(-arm, -src)


############################
# 4) Configure model parameters for MAP
############################
# We set "typical values" (TV*) based on one row of train_params.
# Note: your compiled model likely uses TVwOR on logit scale.
fixed_params <- train_params %>%
  mutate(TVdmax = mean(dmax), TVwOR = median(qlogis(clamp01(wOR, eps)))) %>%
  slice(1) %>%
  #rename(TVdmax = dmax, TVwOR = wOR) %>%
  #mutate(TVwOR = qlogis(clamp01(TVwOR, eps))) %>%
  dplyr::select(any_of(names(param(mod)))) %>%
  as.list()

mod_fit <- mod %>%
  param(fixed_params) %>%
  smat(dmat(sigma_var, 0.0))  # residual variance (diagonal)


############################
# 5) MAP Bayes estimation (individual fits)
############################
# mapbayest will perform individual MAP for each ID given the fixed effects.
# Output object contains per-observation table with DV, PRED, IPRED, ETAs, etc.
t_run <- system.time({
  est <- mapbayest(mod_fit, data = nmtran_fit)
})

# Extract mapbayr table (keep your existing extraction style)
# NOTE: est[8]$mapbay_tab is specific to your object; adjust if needed.
res <- est[8]$mapbay_tab %>%
  as_tibble() %>%
  left_join(nmtran %>% dplyr::select(ID, arm) %>% distinct(), by = "ID")

# Per-ID parameter estimates (assumes mapbay_tab includes columns dmax, wOR)
param_hat <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  dplyr::select(ID, arm, dmax, wOR)

# Per-ID ETAs (assumes your model uses ETA1 for log(dmax) and ETA2 for logit(wOR))
# If ETA2 is not present in your run, skip the ETA2 parts below and sample from
# transformed (log(dmax), logit(wOR)) using dmax and wOR directly.
eta_hat <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  dplyr::select(any_of(c("ID", "arm", "ETA1", "ETA2")))


############################
# 6) Quick fit diagnostics (PRED/IPRED vs DV for a handful of IDs per arm)
############################
ids_keep <- res %>%
  distinct(arm, ID) %>%
  arrange(arm, ID) %>%
  group_by(arm) %>%
  slice_head(n = n_id_plot) %>%
  ungroup()

res %>%
  filter(ID %in% ids_keep$ID) %>%
  ggplot(aes(x = time)) +
  geom_point(aes(y = DV,   color = "DV")) +
  geom_line(aes(y = PRED,  color = "PRED"),  linewidth = 0.8) +
  geom_line(aes(y = IPRED, color = "IPRED"), linewidth = 0.8) +
  scale_color_manual(
    name = "",
    values = c("DV" = "black", "PRED" = "blue", "IPRED" = "red")
  ) +
  theme_minimal() +
  theme(legend.position = "top") +
  facet_wrap(~ID) +
  labs(title = "MAP Bayes fits (example subjects)",
       y = "Tumor response")


############################
# 7) Parameter comparison: true vs MAP-estimated (dmax, wOR)
############################
# True parameters: join in arm from train_data
true_params <- train_params %>%
  dplyr::select(ID, dmax, wOR) %>%
  left_join(train_data %>% dplyr::select(ID, arm) %>% distinct(), by = "ID") %>%
  distinct(ID, .keep_all = TRUE)

df_params <- bind_rows(
  true_params %>% mutate(source = "True"),
  param_hat   %>% mutate(source = "MAP-estimated")
) %>%
  pivot_longer(cols = c(dmax, wOR), names_to = "parameter", values_to = "value")

ggplot(df_params, aes(x = source, y = value)) +
  geom_violin(trim = FALSE, alpha = 0.6) +
  geom_boxplot(width = 0.15) +
  facet_wrap(~parameter, scales = "free") +
  theme_minimal() +
  labs(title = "Parameter distributions: True vs MAP-estimated",
       x = "", y = "Value")


############################
# 8) Endpoint comparisons: time = 28 and 56 (DV vs IPRED)
############################
res_end <- res %>%
  filter(time %in% tp_end) %>%
  dplyr::select(ID, arm, time, DV, IPRED) %>%
  pivot_longer(cols = c(DV, IPRED), names_to = "name", values_to = "value")

ggplot(res_end, aes(x = name, y = value)) +
  geom_violin(trim = FALSE, alpha = 0.6) +
  geom_boxplot(width = 0.15) +
  facet_wrap(~time, scales = "free_y") +
  theme_minimal() +
  labs(title = "Endpoint distributions by timepoint (DV vs IPRED)",
       x = "", y = "Tumor size")


############################
# 9) VPop generation: JOINT sampling of dmax and wOR
############################
# Recommended approach:
#   Sample in transformed space to respect constraints and preserve correlation:
#     z1 = log(dmax)
#     z2 = logit(wOR)
#
# Two equivalent ways to build (z1, z2) from the MAP fits:
#   A) from estimated parameters: log(dmax_hat), qlogis(wOR_hat)
#   B) from estimated ETAs directly IF your model defines:
#        ETA1 = log-scale random effect for dmax
#        ETA2 = logit-scale random effect for wOR
#
# We'll try ETA-based first if both ETA1 and ETA2 exist; otherwise we fallback
# to parameter-based transforms.

use_eta_joint <- all(c("ETA1", "ETA2") %in% names(eta_hat))

if (use_eta_joint) {
  message("VPop sampling: using joint MVN on (ETA1, ETA2).")

  df_joint <- eta_hat %>%
    filter(is.finite(ETA1), is.finite(ETA2)) %>%
    transmute(z1 = ETA1, z2 = ETA2)

  mu_hat    <- colMeans(df_joint)
  Sigma_hat <- cov(df_joint)

  set.seed(1)
  Z <- MASS::mvrnorm(n_vpop, mu = mu_hat, Sigma = Sigma_hat)

  idata_vpop <- tibble(
    ID   = seq_len(n_vpop),
    ETA1 = Z[, 1],
    ETA2 = Z[, 2]
  )

} else {
  message("VPop sampling: using joint MVN on (log(dmax_hat), logit(wOR_hat)).")

  df_joint <- param_hat %>%
    transmute(
      z1 = log(dmax),
      z2 = qlogis(clamp01(wOR, eps))
    ) %>%
    filter(is.finite(z1), is.finite(z2))

  mu_hat    <- colMeans(df_joint)
  Sigma_hat <- cov(df_joint)

  set.seed(1)
  Z <- MASS::mvrnorm(n_vpop, mu = mu_hat, Sigma = Sigma_hat)

  # If your mrgsolve model expects per-ID parameters rather than ETAs,
  # you can pass dmax/wOR directly. Otherwise, you need ETAs.
  # Here we pass parameter values directly by default.
  idata_vpop <- tibble(
    ID   = seq_len(n_vpop),
    dmax = exp(Z[, 1]),
    wOR  = plogis(Z[, 2])
  )
}

# Diagnostic: compare transformed marginals (MAP vs sampled)
df_joint_samp <- as_tibble(Z) %>% setNames(c("z1", "z2"))

p1 <- ggplot() +
  geom_density(data = df_joint,      aes(x = z1), alpha = 0.4, fill = "red") +
  geom_density(data = df_joint_samp, aes(x = z1), alpha = 0.4, fill = "blue") +
  theme_minimal() +
  labs(title = "Transformed dmax: MAP vs VPop samples",
       x = if (use_eta_joint) "ETA1 (log-scale effect)" else "log(dmax)",
       y = "Density")

p2 <- ggplot() +
  geom_density(data = df_joint,      aes(x = z2), alpha = 0.4, fill = "red") +
  geom_density(data = df_joint_samp, aes(x = z2), alpha = 0.4, fill = "blue") +
  theme_minimal() +
  labs(title = "Transformed wOR: MAP vs VPop samples",
       x = if (use_eta_joint) "ETA2 (logit-scale effect)" else "logit(wOR)",
       y = "Density")

print(p1)
print(p2)


############################
# 10) Forward simulate the VPop
############################
tend <- max(tp_end)

sim_vpop <- mod_fit %>%
  zero_re(omega) %>%
  mrgsim_i(idata = idata_vpop, end = tend) %>%
  as_tibble()

# Extract generated parameters from the simulation output (if present)
gen_params <- sim_vpop %>%
  distinct(ID, .keep_all = TRUE) %>%
  dplyr::select(any_of(c("ID", "dmax", "wOR")))

# For overlay plots, we need MAP-fit params too
fit_params <- param_hat %>%
  distinct(ID, .keep_all = TRUE) %>%
  dplyr::select(ID, dmax, wOR)


############################
# 11) Overlay plots: parameters (True vs MAP-fit vs VPop)
############################
# dmax overlay
df_dmax_overlay <- bind_rows(
  true_params %>% transmute(source = "True dmax",    value = dmax),
  fit_params  %>% transmute(source = "MAP-fit dmax", value = dmax),
  gen_params  %>% transmute(source = "VPop dmax",    value = dmax)
) %>% filter(is.finite(value))

ggplot(df_dmax_overlay, aes(x = value, fill = source)) +
  geom_density(alpha = 0.35) +
  theme_minimal() +
  theme(legend.title = element_blank(), legend.position = "top") +
  labs(title = "Overlay: True vs MAP-fit vs VPop dmax",
       x = "dmax", y = "Density")

# wOR overlay (if available in outputs)
if ("wOR" %in% names(gen_params) && "wOR" %in% names(true_params)) {
  df_wor_overlay <- bind_rows(
    true_params %>% transmute(source = "True wOR",    value = wOR),
    fit_params  %>% transmute(source = "MAP-fit wOR", value = wOR),
    gen_params  %>% transmute(source = "VPop wOR",    value = wOR)
  ) %>% filter(is.finite(value))

  ggplot(df_wor_overlay, aes(x = value, fill = source)) +
    geom_density(alpha = 0.35) +
    theme_minimal() +
    theme(legend.title = element_blank(), legend.position = "top") +
    labs(title = "Overlay: True vs MAP-fit vs VPop wOR",
         x = "wOR", y = "Density")
}


############################
# 12) Overlay plots: Observed DV vs VPop generated Y at endpoints
############################
# Choose which simulation column corresponds to DV
# (you used Y before; keep consistent, but allow easy switch)
sim_col <- "Y"  # change to "TUMOR" if DV aligns with latent tumor state

y_obs <- obs_nm %>%
  filter(time %in% tp_end) %>%
  transmute(time, DV, source = "Observed")

y_gen <- sim_vpop %>%
  filter(time %in% tp_end) %>%
  transmute(time, DV = .data[[sim_col]], source = paste0("VPop Generated ", sim_col))

df_y_overlay <- bind_rows(y_obs, y_gen) %>%
  mutate(time = factor(time, levels = tp_end))

ggplot(df_y_overlay, aes(x = DV, fill = source)) +
  geom_density(alpha = 0.35) +
  facet_wrap(~time, scales = "free") +
  theme_minimal() +
  theme(legend.title = element_blank(), legend.position = "top") +
  labs(title = paste0("Overlay: Observed vs VPop Generated ", sim_col, " at days 28 & 56"),
       x = "Tumor size", y = "Density")


# 13) Save standardized results CSV for evaluation (WITH arm)
# ----------------------------------------------------------

sim_col <- "Y"  # or "TUMOR"

# Observed endpoints by arm
obs_end <- obs_nm %>%
  filter(time %in% tp_end) %>%
  mutate(metric = paste0("Y(", time, ")"),
         group  = "Observed",
         method = "MAP") %>%
  transmute(method, arm, metric, group, ID, value = DV)

# Generated endpoints by arm (VPop)
gen_end <- sim_vpop %>%
  filter(time %in% tp_end) %>%
  left_join(regimens %>% distinct(arm, ID), by = "ID") %>%  # if sim_vpop doesn't already have arm
  mutate(metric = paste0("Y(", time, ")"),
         group  = "Generated",
         method = "MAP") %>%
  transmute(method, arm, metric, group, ID, value = .data[[sim_col]])

# True params by arm
true_par <- true_params %>%
  mutate(method = "MAP",
         group  = "True") %>%
  pivot_longer(cols = c(dmax, wOR), names_to = "metric", values_to = "value") %>%
  mutate(metric = if_else(metric == "dmax", "dmax", "wOR")) %>%
  transmute(method, arm, metric, group, ID, value)

# Generated params by arm (VPop)
gen_par <- gen_params %>%
  left_join(regimens %>% distinct(arm, ID), by = "ID") %>%  # if needed
  mutate(method = "MAP",
         group  = "Generated") %>%
  pivot_longer(cols = any_of(c("dmax","wOR")), names_to = "metric", values_to = "value") %>%
  transmute(method, arm, metric, group, ID, value)

res_map_arm <- bind_rows(obs_end, gen_end, true_par, gen_par) %>%
  filter(is.finite(value)) %>%
  arrange(method, arm, metric, group, ID)

write_csv(res_map_arm, here("script/map/res-map-train.csv"))
saveRDS(t_run, here("script/map/t_run-map-train.rds"))

