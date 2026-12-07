############################################################
# MAP Bayes Virtual Population (MAPK QSP) — timepoints 0, 28, 56
# ----------------------------------------------------------
# Change requested:
#   - Use timepoints 28 and 56 (0 stays as baseline) everywhere:
#       • MAP fitting data filter
#       • Endpoint comparisons (now includes 28 + 56)
#       • VPOP overlay plots (Y(28) and Y(56))
#       • Saved res-map.csv now includes Y(28) and Y(56)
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

source(here("script/map/funcs.R"))
set.seed(123)

tp_fit <- c(0, 28, 56)     # baseline + 2 endpoints
tp_end <- c(28, 56)        # endpoints for comparison

############################
# 1) Read synthetic data + format for mapbayr
############################
synth_data   <- read_rds(here("data/derived/synthetic-data.rds"))
observations <- synth_data$observations
true_means   <- synth_data$true_parameters

true_params <- synth_data[[4]] %>%
  select(ID, dmax)

obs <- observations %>%
  select(-name, -full, -TUMOR) %>%
  rename(DV = Y) %>%
  mutate(cmt = 1) %>%
  # Fit on baseline + both endpoints
  filter(time %in% tp_fit, evid == 0)

names(true_means)[names(true_means) == "dmax"] <- "TVdmax"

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
  labs(title = "Forward simulation (typical values)", y = "TUMOR")

############################
# 4) MAP Bayes estimation (individual fits)
############################
est <- mapbayest(mod, data = obs)

# QC NOTE: keep your original extraction
res <- est[8]$mapbay_tab %>%
  as_tibble()

generated_params <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  select(ID, dmax)

############################
# 5) Fit diagnostics plots (MAP fits)
############################
ggplot(res, aes(x = time, color = factor(ID))) +
  geom_point(aes(y = DV), alpha = 0.7) +
  geom_line(aes(y = IPRED), linewidth = 0.7) +
  theme_minimal() +
  labs(title = "MAP Bayes fits by individual", y = "DV / IPRED", color = "ID")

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
  labs(title = "Fits (IDs 1–5)", y = "Response")

############################
# 6) Parameter comparison: true vs MAP-estimated
############################
df_params <- bind_rows(
  true_params      %>% mutate(source = "true"),
  generated_params %>% mutate(source = "estimated")
) %>%
  pivot_longer(cols = c(dmax), names_to = "parameter", values_to = "value")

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
# 7) Endpoint comparisons: time=28 and time=56
############################
true_params2 <- true_params %>%
  mutate(ID = factor(ID)) %>%
  rename(dmax_true = dmax)

res_end <- res %>%
  filter(time %in% tp_end) %>%
  select(ID, time, DV, IPRED) %>%
  mutate(ID = factor(ID)) %>%
  pivot_longer(DV:IPRED, names_to = "name", values_to = "value") %>%
  left_join(true_params2, by = "ID") %>%
  left_join(generated_params %>% mutate(ID = factor(ID)), by = "ID")

# For parameter histograms: one row per ID (take first endpoint row; params are per-ID anyway)
res_unique <- res_end %>%
  arrange(ID, time) %>%
  group_by(ID) %>%
  slice(1) %>%
  ungroup()

ggplot(res_unique) +
  geom_histogram(aes(x = dmax_true), alpha = 0.5, fill = "blue", bins = 30) +
  geom_histogram(aes(x = dmax),      alpha = 0.5, fill = "red",  bins = 30) +
  theme_minimal() +
  labs(title = "dmax: true (blue) vs estimated (red)", x = "dmax")

ggplot(res_end, aes(x = name, y = value)) +
  geom_boxplot() +
  facet_wrap(~time, scales = "free_y") +
  theme_minimal() +
  labs(title = "Endpoint distributions by timepoint (DV vs IPRED)", x = "", y = "Value")

ggplot(res_end, aes(x = name, y = value)) +
  geom_violin(trim = FALSE, alpha = 0.6) +
  geom_boxplot(width = 0.15) +
  facet_wrap(~time, scales = "free_y") +
  theme_minimal() +
  labs(title = "Endpoint distributions (violin + box) by timepoint", x = "", y = "Value")

############################
# 8) Simple param uncertainty summary (normal approximation)
############################
dmax_stats <- res_unique %>%
  summarise(m = mean(dmax, na.rm = TRUE),
            s = sd(dmax, na.rm = TRUE))

set.seed(1)
dmax_sampl <- rnorm(1e3, mean = dmax_stats$m, sd = dmax_stats$s)
df_sampl <- tibble(dmax_sampl = dmax_sampl)

ggplot() +
  geom_histogram(
    data = res_unique,
    aes(x = dmax, y = after_stat(density)),
    alpha = 0.5, fill = "red", bins = 30
  ) +
  geom_density(
    data = df_sampl,
    aes(x = dmax_sampl),
    alpha = 0.5, fill = "blue"
  ) +
  theme_minimal() +
  labs(title = "Estimated dmax distribution vs normal approximation",
       x = "dmax", y = "Density")

############################################################
# 9) VPOP generation (end)
############################################################

# --- 9a) Fit a normal distribution to estimated ETA1 values ---
df_eta <- res %>%
  distinct(ID, .keep_all = TRUE) %>%
  filter(is.finite(ETA1))

mean_dmax_eta <- mean(df_eta$ETA1, na.rm = TRUE)
sd_dmax_eta   <- sd(df_eta$ETA1, na.rm = TRUE)

n_vpop <- 1000
set.seed(1)
sampl_etas <- rnorm(n_vpop, mean = mean_dmax_eta, sd = sd_dmax_eta)

# (optional alternative)
# sampl_etas <- sample(df_eta$ETA1, n_vpop, replace = TRUE)

idata <- tibble(
  ID   = seq_along(sampl_etas),
  ETA1 = sampl_etas
)

# --- 9b) Simulate virtual population forward (need to cover 56 so we can read 28 & 56) ---
tend <- max(tp_end)

sim_vpop <- mod %>%
  mrgsim_i(idata = idata, end = tend) %>%
  as_tibble()

gen_dmax <- sim_vpop %>%
  distinct(ID, .keep_all = TRUE) %>%
  pull(dmax)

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
  labs(title = "Overlay: True vs MAP-fit vs VPOP dmax",
       x = "dmax", y = "Density")

# (B) Observed Y(t) vs VPOP Generated Y(t), for t in {28, 56}
sim_col <- "Y"  # switch to "TUMOR" if DV corresponds to latent state

y_obs <- obs %>%
  filter(time %in% tp_end) %>%
  select(time, DV) %>%
  mutate(source = "Observed")

y_gen <- sim_vpop %>%
  filter(time %in% tp_end) %>%
  transmute(time, value = .data[[sim_col]]) %>%
  mutate(source = paste0("VPOP Generated ", sim_col)) %>%
  rename(DV = value)

df_y_overlay <- bind_rows(y_obs, y_gen) %>%
  mutate(time = factor(time, levels = tp_end))

ggplot(df_y_overlay, aes(x = DV, fill = source)) +
  geom_density(alpha = 0.4) +
  facet_wrap(~time, scales = "free") +
  theme_minimal() +
  theme(legend.title = element_blank(), legend.position = "top") +
  labs(
    title = paste0("Overlay: Observed vs VPOP Generated ", sim_col, " at days 28 & 56"),
    x = "Y", y = "Density"
  )

############################
# 9d) Save endpoint comparison table (Y(28) and Y(56))
############################
res_map <- bind_rows(
  tibble(metric = "Y(28)", group = "Observed Y(28)",
         value  = obs %>% filter(time == 28) %>% pull(DV)),
  tibble(metric = "Y(28)", group = "Generated Y(28)",
         value  = sim_vpop %>% filter(time == 28) %>% pull(.data[[sim_col]])),

  tibble(metric = "Y(56)", group = "Observed Y(56)",
         value  = obs %>% filter(time == 56) %>% pull(DV)),
  tibble(metric = "Y(56)", group = "Generated Y(56)",
         value  = sim_vpop %>% filter(time == 56) %>% pull(.data[[sim_col]])),

  tibble(metric = "dmax",  group = "True dmax",
         value  = true_params$dmax),
  tibble(metric = "dmax",  group = "Generated dmax",
         value  = gen_dmax)
)

write_csv(res_map, here("script/map/res-map-multi-ep.csv"))
