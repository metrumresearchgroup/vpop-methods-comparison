# ____________________________________________________________________________ #
# This script compares the Vpop parameter distributions, simulated outcomes,
# and computation time (core-minutes).
# ____________________________________________________________________________ #



# Load libraries ----------------------------------------------------------

library(here)
library(tidyverse)
library(patchwork)
library(pmtables)
library(mrggsave)
library(mrgmisc)
library(glue)



# Set directories and options ---------------------------------------------

test_path <- here("data", "derived")
fig_path <- here("deliv", "figure")
tab_path <- here("deliv", "table")

tables_to(tab_path)
figures_to(fig_path)



# Set levels for plots and tables -----------------------------------------

method_levels <- c("map", "smc-abc", "gan", "allen")
method_map <- tibble(
  method = method_levels,
  method_lab = factor(method_levels,
                      levels = method_levels,
                      labels = c("MAP", "SMC-ABC", "GAN", "Allen"))
)

arm_levels  <- c("pbo", "cobi", "cetu+erki", "cobi+erki")
arm_labels <- c("Placebo", "Cobimetinib (MEKi)", "Cetu + ERKi", "Cobi + ERKi")
arm_map <- tibble(
  arm = arm_levels,
  arm_lab = factor(arm_levels,
                   levels = arm_levels,
                   labels = arm_labels)
)

scen_levels <- c("dense", "sparse")
scen_map <- tibble(
  scenario = scen_levels, 
  scen_lab = factor(scen_levels,
                    levels = scen_levels, 
                    labels = c("Dense data", "Sparse data"))
)



# Load test data and parameters -------------------------------------------

test_data <- read_rds(here(test_path, "sims-test.rds")) %>%
  filter(arm %in% arm_levels, time > 0) %>% 
  dplyr::select(ID, time, y = TUMOR, arm) %>%
  pivot_wider(names_from = time, values_from = y, names_prefix = "Y")

# just need a random sample of the test data parameters, which were 
# randomly generated from the true parameter values and are arm-agnostic
withr::with_seed(1234, {
  test_params <- read_rds(here(test_path, "params-test.rds")) %>%
    dplyr::select(dmax, wOR) %>%
    slice_sample(n = nrow(test_data))
})



# Load results ------------------------------------------------------------

load_results <- function(.method) {
  .dir <- here("script", .method, "results")
  .files <- list.files(.dir, full.names = TRUE, pattern = "summary|samples")
  
  .res <- tibble(file = .files) %>%
    mutate(
      type = str_extract(basename(file), "summary|samples"),
      data = purrr::map(file, read_csv, show_col_types = FALSE)
    ) %>%
    dplyr::select(-file) %>%
    pivot_wider(names_from = type, values_from = data) %>%
    mutate(method = .method) %>%
    relocate(method, .before = everything())
  
  return(.res)
}

results <- purrr::map_dfr(method_levels, load_results)


# some extra work to match up GAN
target_summary_cols <- colnames(results$summary[[1]])
target_samples_cols <- colnames(results$samples[[1]])

# 2. Harmonize both list-columns
results <- results %>%
  mutate(
    summary = map2(method, summary, \(m, df) {
      if (m == "gan") {
        df <- df %>%
          rename(
            core_minutes = train_seconds, 
            w1_raw_Y28   = w1_Y28_raw_all,
            w1_raw_Y56   = w1_Y56_raw_all,
            w1_log_Y28   = w1_logY28_all,
            w1_log_Y56   = w1_logY56_all,
            fold_Y28     = fold_Y28_all,
            fold_Y56     = fold_Y56_all,
            pct_err_Y28  = pct_Y28_all,
            pct_err_Y56  = pct_Y56_all
          ) %>%
          mutate(core_minutes = core_minutes / 60)
      }
      df %>% select(all_of(target_summary_cols))
    }),
    samples = map(samples, ~ select(.x, all_of(target_samples_cols)))
  )



# Compare parameter distributions -----------------------------------------

samples <- results %>%
  dplyr::select(-summary) %>%
  mutate(samples = purrr::map(samples, ~ dplyr::select(.x, -method))) %>%
  unnest(cols = everything()) %>%
  dplyr::select(method, scenario, dmax, wOR)

truth_df <- purrr::map_dfr(
  unique(samples$scenario), 
  ~ test_params %>% mutate(method = "Truth", scenario = .x)
)

full_method_map <- method_map %>%
  bind_rows(tibble(method = "Truth", method_lab = factor("Truth"))) %>%
  mutate(
    method_lab = fct_relevel(method_lab, "Truth")
  )

plot_data <- bind_rows(samples, truth_df) %>%
  left_join(full_method_map, by = "method") %>%
  left_join(scen_map, by = "scenario") %>%
  pivot_longer(
    cols = c(dmax, wOR), 
    names_to = "parameter", 
    values_to = "value"
  ) %>%
  mutate(is_truth = method_lab == "Truth")

param_names <- c(
  "dmax" = "d[max]",
  "wOR"  = "w[OR]"
)

p <- ggplot(plot_data, aes(x = method_lab, y = value, fill = is_truth)) +
  geom_violin(alpha = 0.7, color = "grey45", trim = TRUE, scale = "width") +
  facet_grid(parameter ~ scen_lab, scales = "free_y",
    labeller = labeller(parameter = as_labeller(param_names, label_parsed))) +
  scale_fill_manual(values = c("TRUE"  = "#fe7c76", "FALSE" = "#4f6469")) +
  theme_bw() +
  guides(fill = "none") +
  labs(x = NULL, y = "Parameter value", fill = NULL)

mrggsave(p, stem = "param-dist-comps", width = 6.5)
ggsave(plot = p + pmplots::rot_x(), 
       filename = here(fig_path, "param-dist-comps-poster.pdf"), 
       width = 4.5, height = 3.5)



# Compare relative tumor size ---------------------------------------------

tumors <- results %>%
  dplyr::select(-summary) %>%
  mutate(samples = purrr::map(samples, ~ dplyr::select(.x, -method))) %>%
  unnest(cols = everything()) %>%
  dplyr::select(method, scenario, arm, starts_with("y"))

truth_tumors <- purrr::map_dfr(
  unique(tumors$scenario), 
  ~ test_data %>% mutate(method = "Truth", scenario = .x) %>% dplyr::select(-ID)
)

plot_tumors <- bind_rows(tumors, truth_tumors) %>%
  left_join(full_method_map, by = "method") %>%
  left_join(scen_map, by = "scenario") %>%
  left_join(arm_map, by = "arm") %>%
  pivot_longer(
    cols = c(Y28, Y56), 
    names_to = "response", 
    values_to = "value"
  ) %>%
  mutate(is_truth = method_lab == "Truth") 

y_names <- c(
  "Y28" = "Day 28",
  "Y56" = "Day 56"
)

p_tumor_dense <- ggplot(plot_tumors %>% filter(scenario == "dense"), 
                        aes(x = method_lab, y = value, fill = is_truth)) +
  geom_violin(alpha = 0.7, color = "grey45", trim = TRUE, scale = "width") +
  facet_grid(response ~ arm_lab, scales = "free_y",
             labeller = labeller(response = as_labeller(y_names))) +
  scale_fill_manual(values = c("TRUE"  = "#fe7c76", "FALSE" = "#4f6469")) +
  theme_bw() +
  guides(fill = "none") +
  labs(subtitle = "Dense data", x = NULL, y = "Relative tumor size", fill = NULL)+
  pmplots::rot_x()

p_tumor_sparse <- ggplot(plot_tumors %>% filter(scenario == "sparse"), 
                        aes(x = method_lab, y = value, fill = is_truth)) +
  geom_violin(alpha = 0.7, color = "grey45", trim = TRUE, scale = "width") +
  facet_grid(response ~ arm_lab, scales = "free_y",
             labeller = labeller(response = as_labeller(y_names))) +
  scale_fill_manual(values = c("TRUE"  = "#fe7c76", "FALSE" = "#4f6469")) +
  theme_bw() +
  guides(fill = "none") +
  labs(subtitle = "Sparse data", x = NULL, y = "Relative tumor size", fill = NULL)+
  pmplots::rot_x()

p_combined <- (p_tumor_dense / p_tumor_sparse) + 
  plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")") & 
  theme(
    plot.tag = element_text(
      size = 12, 
      face = "bold", 
      family = "sans", 
      color = "#222222"
    )
  )

mrggsave(p_combined, stem = "tumor-comps", height = 6, width = 6)
ggsave(plot = p_combined, 
       filename = here(fig_path, "tumor-comps-poster.pdf"), 
       width = 10, height = 7)



# Table of comparison metrics ---------------------------------------------

summs <- results %>%
  dplyr::select(method, summary) %>%
  mutate(summary = purrr::map(summary, ~ dplyr::select(.x, -method))) %>%
  unnest(cols = everything()) %>%
  dplyr::select(method, scenario, 
                w1_raw_Y28, w1_raw_Y56, 
                pct_err_Y28, pct_err_Y56,
                core_minutes) %>%
  mutate_if(is.numeric, pmtables::sig) %>%
  mutate(d28 = glue("{w1_raw_Y28} ({pct_err_Y28}\\%)"),
         d56 = glue("{w1_raw_Y56} ({pct_err_Y56}\\%)")) %>%
  left_join(method_map, by = "method") %>%
  left_join(scen_map, by = "scenario") %>%
  dplyr:::select(scen_lab, method_lab, d28, d56, core_minutes) %>%
  arrange(scen_lab, method_lab)

renames <- list(
  "method_lab" = "Method",
  "d28" = "Day 28",
  "d56" = "Day 56",
  "core_minutes" = "Compute Time...(core-min)"
)

abbvs <- str_c(
  "\\textit{Abbreviations}: MAP = maximum \\textit{a posteriori}; ",
  "SMC-ABC = sequential Monte Carlo approximate Bayesian computation; ",
  "GAN = generative adversarial network; ",
  "$W_1$, first Wasserstein distance."
)

notes <- str_c(
  "\\textit{Notes}: $W_1$ distances are reported on the raw tumor size scale (outside parentheses) ", 
  "alongside the corresponding relative error (inside parentheses), calculated ", 
  "on the log-scale as $100 \\times (\\exp(W_{1,\\log}) - 1)\\%$. ", 
  "Residual unexplained variability was excluded from all forward simulations ", 
  "to isolate the performance of the underlying parameter estimation methods. ",
  "Compute time represents total CPU execution time in core-minutes."
)

summs %>%
  st_new() %>%
  st_rename(.list = renames) %>%
  st_span("$W_1$ [Raw (Relative Error \\%)]", d28:d56) %>%
  st_panel("scen_lab") %>%
  st_center(method_lab = "l") %>%
  st_notes(abbvs) %>%
  st_notes(notes) %>%
  st_notes_conf(type = "minipage", width = 0.8) %>%
  st_files(output = "comp-table.tex") %>%
  stable() %>% 
  stable_save()

summs %>%
  st_new() %>%
  st_rename(.list = renames) %>%
  st_span("$W_1$ [Raw (Relative Error \\%)]", d28:d56) %>%
  st_panel("scen_lab") %>%
  st_center(method_lab = "l") %>%
  st_notes_conf(type = "minipage", width = 0.8) %>%
  st_files(output = NULL, r = NULL) %>%
  stable() %>% 
  stable_save(file = here(tab_path, "comp-table-poster.tex"))
