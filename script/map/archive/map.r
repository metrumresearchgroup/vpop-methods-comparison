############################################################
# MAP Bayes Virtual Population (MAPK QSP)
# ----------------------------------------------------------
# Goal:
#   1) Use MAP Bayesian estimation (mapbayr) to estimate individual
#      parameters (here: dmax) for a synthetic cohort.
#   2) Diagnose MAP fits + compare true vs estimated parameters/endpoints.
#   3) Build a virtual population (VPOP) at the END by sampling the
#      estimated ETA distribution and simulating forward.
#
# Inputs:
#   - data/derived/synthetic-data.rds (list-like object)
#       • $observations
#       • $true_parameters  (population/typical values)
#       • [[4]]             (individual "true" params; ID + dmax)
#   - mrgsolve model: script/map/mapk-bayes (.cpp/.mod compiled via mread)
#
# Outputs:
#   - Diagnostic plots (simulation, fits, distributions)
#   - script/map/res-map.csv (endpoint table with truth + generated)
#
# QC notes (functionality preserved):
#   - Keeps your `est[8]$mapbay_tab` extraction (fragile but unchanged).
#   - Keeps sigma_var hard-coded at 0.005.
#   - Keeps filtering obs to time %in% c(0, 56) and evid==0.
#   - Plot choices preserved; organization + comments improved.
############################################################

############################
# 0) Setup
############################
suppressPackageStartupMessages({
  library(tidyverse)
  library(here)
  library(mrgsolve)
  library(mapbayr)
})

# Project helper functions (assumed required elsewhere)
source(here("script/map/funcs.R"))

set.seed(123) # global reproducibility

############################
# 1) Read synthetic data + format for mapbayr
############################
synth_data  <- read_rds(here("data/derived/synthetic-data.rds"))
observations <- synth_data$observations
true_means   <- synth_data$true_parameters

# Individual-level "true" parameters (evaluation only)
true_params <- synth_data[[4]] %>%
  select(ID, dmax)

# mapbayr expects DV and typically a compartment column (cmt).
# Here we treat Y as DV and assign cmt = 1.
obs <- observations %>%
  select(-name, -full, -TUMOR) %>%
  rename(DV = Y) %>%
  mutate(cmt = 1) %>%
  # Restrict to baseline and endpoint observations for MAP fitting
  filter(time %in% c(0, 56), evid == 0)

# Align naming: typical values for mrgsolve are often prefixed with TV
names(true_means)[names(true_means) == "dmax"] <- "TVdmax"

# Residual error variance (mrgsolve smat uses variance, not SD)
sigma_var <- 0.005

############################
# 2) Read model + set typical parameters + residual error model
############################
mod <- mread(here("script/map/mapk-bayes")) %>%
  param(true_means) %>%
  smat(dmat(sigma_var, 0.0))

############################
# 3) Quick forward simulation (sanity check)
############################
sim <- mod %>%
  mrgsim(nid = 100) %>%
  as_tibble()

ggplot(sim, aes(x = time, y = TUMOR, group = ID)) +
  geom_line(alpha = 0.5) +
  theme_minimal() +
  labs(
    title = "Forward simulation (typical values)",
    y = "TUMOR"
  )

############################
# 4) MAP Bayes estimation (individual fits)
############################
est <- mapbayest(mod, data = obs)

# QC NOTE: keeping your original extraction for compatibility.
res <- est[8]$mapbay_tab %>%
  as_tibble()

# Estimated individual parameters from MAP output (one row per ID)
generated_params <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  select(ID, dmax)

############################
# 5) Fit diagnostics plots (MAP fits)
############################
# Busy plot: all individuals, DV points + IPRED lines
ggplot(res, aes(x = time, color = factor(ID))) +
  geom_point(aes(y = DV), alpha = 0.7) +
  geom_line(aes(y = IPRED), linewidth = 0.7) +
  theme_minimal() +
  labs(
    title = "MAP Bayes fits by individual",
    y = "DV / IPRED",
    color = "ID"
  )

# Subset IDs 1–5: DV vs PRED vs IPRED
res %>%
  filter(ID <= 5) %>%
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
  labs(
    title = "Fits (IDs 1–5)",
    y = "Response"
  )

############################
# 6) Parameter comparison: true vs MAP-estimated
############################
df_params <- bind_rows(
  true_params      %>% mutate(source = "true"),
  generated_params %>% mutate(source = "estimated")
) %>%
  pivot_longer(
    cols      = c(dmax),
    names_to  = "parameter",
    values_to = "value"
  )

ggplot(df_params, aes(x = source, y = value)) +
  geom_boxplot() +
  facet_wrap(~parameter, scales = "free") +
  theme_minimal() +
  labs(title = "Parameter comparison: true vs MAP Bayes estimated")

ggplot(df_params, aes(x = source, y = value)) +
  geom_violin(trim = FALSE, alpha = 0.6) +
  geom_boxplot(width = 0.15) +
  facet_wrap(~parameter, scales = "free") +
  theme_minimal() +
  labs(title = "Parameter comparison (violin + box)")

############################
# 7) Endpoint (time=56) comparison: DV vs IPRED + joins for histograms
############################
true_params2 <- true_params %>%
  mutate(ID = factor(ID)) %>%
  rename(dmax_true = dmax)

res56 <- res %>%
  filter(time == 56) %>%
  select(ID, time, DV, IPRED) %>%
  mutate(ID = factor(ID)) %>%
  pivot_longer(DV:IPRED, names_to = "name", values_to = "value") %>%
  left_join(true_params2, by = "ID") %>%
  left_join(generated_params %>% mutate(ID = factor(ID)), by = "ID")

# Distinct per ID to avoid DV/IPRED duplication for parameter histograms
res56_unique <- res56 %>%
  distinct(ID, .keep_all = TRUE)

ggplot(res56_unique) +
  geom_histogram(aes(x = dmax_true), alpha = 0.5, fill = "blue", bins = 30) +
  geom_histogram(aes(x = dmax),      alpha = 0.5, fill = "red",  bins = 30) +
  theme_minimal() +
  labs(
    title = "dmax: true (blue) vs estimated (red)",
    x = "dmax"
  )

ggplot(res56, aes(x = name, y = value)) +
  geom_boxplot() +
  theme_minimal() +
  labs(
    title = "Endpoint distributions (time=56)",
    x = "",
    y = "Value"
  )

ggplot(res56, aes(x = name, y = value)) +
  geom_violin(trim = FALSE, alpha = 0.6) +
  geom_boxplot(width = 0.15) +
  theme_minimal() +
  labs(
    title = "Endpoint distributions (violin + box)",
    x = "",
    y = "Value"
  )

############################
# 8) Simple param uncertainty summary (normal approximation)
############################
# Not full posterior uncertainty—just an empirical summary of MAP estimates.
dmax_stats <- res56_unique %>%
  summarise(
    m = mean(dmax, na.rm = TRUE),
    s = sd(dmax, na.rm = TRUE)
  )

set.seed(1) # keep your sampling seed local to this step
dmax_sampl <- rnorm(1e3, mean = dmax_stats$m, sd = dmax_stats$s)
df_sampl <- tibble(dmax_sampl = dmax_sampl)

ggplot() +
  geom_histogram(
    data = res56_unique,
    aes(x = dmax, y = after_stat(density)),
    alpha = 0.5, fill = "red", bins = 30
  ) +
  geom_density(
    data = df_sampl,
    aes(x = dmax_sampl),
    alpha = 0.5, fill = "blue"
  ) +
  theme_minimal() +
  labs(
    title = "Estimated dmax distribution vs normal approximation",
    x = "dmax",
    y = "Density"
  )

############################################################
# 9) VPOP generation (moved to the end)
############################################################

# --- 9a) Fit a normal distribution to the estimated ETA1 values ---
df_eta <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  filter(is.finite(ETA1)) # drop failed/NA fits

mean_dmax_eta <- mean(df_eta$ETA1, na.rm = TRUE)
sd_dmax_eta   <- sd(df_eta$ETA1, na.rm = TRUE)

n_vpop <- 1000
set.seed(1) # keep VPOP sampling reproducible (your original intent)

# Option 1 (current): Normal approximation
sampl_etas <- rnorm(n_vpop, mean = mean_dmax_eta, sd = sd_dmax_eta)

# Option 2 (commented): Empirical resampling
# sampl_etas <- sample(df_eta$ETA1, n_vpop, replace = TRUE)

idata <- tibble(
  ID   = seq_along(sampl_etas),
  ETA1 = sampl_etas
)

# --- 9b) Simulate virtual population forward to endpoint ---
tend <- 56

# IMPORTANT: do NOT zero out omega; we WANT ETA variability to propagate
sim_vpop <- mod %>%
  mrgsim_i(idata = idata, end = tend) %>%
  as_tibble()

# Generated dmax (one per simulated VPOP ID)
gen_dmax <- sim_vpop %>%
  distinct(ID, .keep_all = TRUE) %>%
  pull(dmax)

# MAP-fitted dmax for the original cohort (one per ID)
fit_dmax <- generated_params %>%
  distinct(ID, .keep_all = TRUE) %>%
  pull(dmax)

############################
# 9c) TEST FIGURES: overlay distributions
############################

# (A) True dmax vs MAP-fit dmax vs VPOP dmax
df_dmax_overlay <- bind_rows(
  tibble(source = "True dmax",     value = true_params$dmax),
  tibble(source = "MAP-fit dmax",  value = fit_dmax),
  tibble(source = "VPOP dmax",     value = gen_dmax)
)

ggplot(df_dmax_overlay, aes(x = value, fill = source)) +
  geom_density(alpha = 0.4) +
  theme_minimal() +
  theme(legend.title = element_blank(), legend.position = "top") +
  labs(
    title = "Overlay: True vs MAP-fit vs VPOP dmax",
    x = "dmax",
    y = "Density"
  )

# (B) Observed Y(56) vs VPOP Generated Y(56)
# Choose the simulated endpoint variable to match DV.
# If your model's "Y" is the observation with sigma applied, keep sim_col = "Y".
# If DV corresponds to the latent state, switch to "TUMOR".
sim_col <- "Y"

y_obs_56 <- obs %>% filter(time == 56) %>% pull(DV)
y_gen_56 <- sim_vpop %>% filter(time == 56) %>% pull(.data[[sim_col]])

df_y_overlay <- bind_rows(
  tibble(source = "Observed Y(56)",       value = y_obs_56),
  tibble(source = "VPOP Generated Y(56)", value = y_gen_56)
)

ggplot(df_y_overlay, aes(x = value, fill = source)) +
  geom_density(alpha = 0.4) +
  theme_minimal() +
  theme(legend.title = element_blank(), legend.position = "top") +
  labs(
    title = paste0("Overlay: Observed Y(56) vs VPOP Generated ", sim_col, "(56)"),
    x = "Y(56)",
    y = "Density"
  )

############################
# 9d) Save endpoint comparison table (for downstream analysis)
############################
# NOTE:
#   - Observed Y(56) comes from obs$DV at time==56
#   - Generated Y(56) comes from sim_vpop$Y at time==56
#   - True dmax comes from true_params$dmax
#   - Generated dmax comes from simulated VPOP (gen_dmax)
res_map <- bind_rows(
  tibble(metric = "Y(56)", group = "Observed Y(56)",
         value  = obs %>% filter(time == 56) %>% pull(DV)),
  tibble(metric = "Y(56)", group = "Generated Y(56)",
         value  = sim_vpop %>% filter(time == 56) %>% pull(Y)),
  tibble(metric = "dmax",  group = "True dmax",
         value  = true_params$dmax),
  tibble(metric = "dmax",  group = "Generated dmax",
         value  = gen_dmax)
)

write_csv(res_map, here("script/map/res-map.csv"))
