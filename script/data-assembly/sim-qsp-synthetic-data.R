# ____________________________________________________________________________ #
# This script simulates three synthetic datasets based on the generated
# parameter sets from `generate-vpop-parameters.R`:
#  1. Training set with N = 1000/arm
#  2. Training set with N = 10/arm (QSP-style)
#  3. Test set with N = 1000/arm
#
# The test set includes all monotherapies defined and all possible
# combination therapies; the training sets include a subset of those.
#
# Computing resources: Any
# ____________________________________________________________________________ #



# Load libraries ----------------------------------------------------------

library(here)
library(tidyverse)
library(mrgsolve)
library(mrggsave)



# Directories and options -------------------------------------------------

data_dir  <- here("data", "derived")
model_dir <- here("model", "mrgsolve")
fig_dir <- here("deliv", "figure")
options(mrgsolve.project = model_dir)
mrgmisc::figures_to(fig_dir)



# Simulation settings -----------------------------------------------------

set.seed(20250829)
end_day        <- 56  # 8 weeks
lab_times      <- seq(from = 0, to = end_day, by = 28)



# Set up dosing regimens --------------------------------------------------

make_evs <- function(.df) {
  # make a mrgsolve event object from inputs 
  ev(amt = .df$amt, cmt = .df$cmt, ii = .df$ii, addl = .df$addl)
}

arm_labels <- tibble(
  arm  = c("pbo", "vemu", "cetu", "cobi", "erki", 
           "vemu+cetu", "vemu+cobi", "vemu+erki", 
           "cetu+cobi", "cetu+erki", "cobi+erki"),
  full = c("Placebo", 
           "Vemurafenib (BRAFi)", "Cetuximab (EGFRi)", 
           "Cobimetinib (MEKi)", "GDC-0994 (ERKi)",
           "Vemu + Cetu", "Vemu + Cobi", "Vemu + ERKi",
           "Cetu + Cobi", "Cetu + ERKi", "Cobi + ERKi")
) %>%
  mutate(full = fct_inorder(full))

dosing <- tribble(
    ~arm, ~amt, ~cmt, ~ii, ~addl,
   "pbo",    0,    8,   0,     0,
  "vemu",  960,    8, 0.5,   120,
  "cetu",  450,    7,   7,     7,
  "cobi",   60,   10,   1,    20,
  "erki",  400,   12,   1,    20
)

monotherapies <- dosing %>%
  nest(data = -arm) %>%
  mutate(events = map(.x = data, .f = ~make_evs(.df = .x))) %>%
  dplyr::select(arm, events)


combo_names <- dosing$arm[dosing$arm != "pbo"]
pairs <- combn(combo_names, 2, simplify = FALSE)

combotherapies <- map_df(pairs, function(p) {
  ev1 <- monotherapies %>% filter(arm == p[1]) %>% pull(events) %>% .[[1]]
  ev2 <- monotherapies %>% filter(arm == p[2]) %>% pull(events) %>% .[[1]]
  tibble(
    arm = paste(p[1], p[2], sep = "+"),
    events = list(ev1 + ev2)
  )
})

regimens <- bind_rows(monotherapies, combotherapies)
saveRDS(regimens, here(data_dir, "dosing-evs.rds"))



# Read in parameter sets and assign regimens ------------------------------

param_files <- list.files(
  path = data_dir, 
  pattern = "params-.*\\.rds", 
  full.names = TRUE
)

iparams <- map_dfr(.x = param_files, .f = ~ read_rds(.x)) %>%
  group_by(set) %>%
  mutate(arm = rep(regimens$arm, each = n() / nrow(regimens))) %>%
  ungroup() %>% 
  nest(idata = -c(set, arm)) %>%
  left_join(regimens, by = join_by(arm))




# Load model and simulate -------------------------------------------------

sim_it <- function(.mod, .idata, .ev) {
  .mod %>%
    ev(.ev) %>%
    carry_out(ID, evid, amt, cmt) %>%
    obsonly() %>%
    mrgsim_df(idata = .idata, start = 0, end = end_day, delta = 28) %>%
    as_tibble() %>%
    dplyr::select(ID, time, evid, cmt, amt, TUMOR, Y)
}

mod <- mread("mapkQSP")

sims <- iparams %>%
  mutate(mod = list(mod)) %>%
  mutate(res = pmap(
    .l = list(.mod = mod, .idata = idata, .ev = events),
    .f = sim_it
  )) %>%
  dplyr::select(set, arm, res) %>%
  unnest(cols = everything()) %>%
  left_join(arm_labels, by = join_by(arm))

# keep all arms for test set; use pbo, cobi, cobi+erki, 
# and cetu+erki for training set
sims %>%
  filter(!(set %in% c("qsp", "train") & 
             arm %in% c("vemu", "cetu", "erki", "vemu+cetu", 
                        "vemu+cobi", "vemu+erki", "cetu+cobi"))) %>%
  group_by(set) %>%
  group_walk(~ {
    file_name <- paste0("sims-", .y$set, ".rds")
    saveRDS(.x, file.path(data_dir, file_name))
  }, .keep = TRUE)



# Plot results ------------------------------------------------------------

simplot <- sims %>% 
  filter(set %in% c("qsp", "train")) %>%
  filter(arm %in% c("pbo", "cobi", "cobi+erki", "cetu+erki")) %>%
  mutate(set = if_else(set == "qsp", "Sparse data\n(N per arm = 10)", "Dense data\n(N per arm = 1000)"))

p <- ggplot(data = simplot, aes(x = time, y = TUMOR)) +
  geom_line(aes(group = ID, alpha = set), color = "#4f6469") +
  facet_grid(set~full) +
  scale_y_continuous(breaks = scales::breaks_width(0.5)) +
  scale_alpha_manual(values = c(0.05, 0.25)) +
  labs(x = "Time (days)", y = "Relative tumor size") +
  guides(color = "none", fill = "none", alpha = "none") +
  theme_bw()
mrggsave(p, stem = "sim-trajectories", width = 6)
ggsave(plot = p, 
       filename = here(fig_dir, "sim-trajectories-poster.pdf"), 
       height = 4, width = 6)
