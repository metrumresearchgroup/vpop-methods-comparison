# ____________________________________________________________________________ #
# Script to generate LaTeX table of methods descriptions using pmtables
# ____________________________________________________________________________ #



# Load libraries ----------------------------------------------------------

library(tidyverse)
library(pmtables)



# Set directory -----------------------------------------------------------

tab_dir <- here("deliv", "table")
mrgmisc::tables_to(tab_dir)



# Make tibble -------------------------------------------------------------

tbl <- tribble(
  ~Method,     ~Description, ~Outputs, ~`Main strengths`, ~`Main watch-outs`,
  
  "Allen",     
  "Generate many plausible VPops, then select an unweighted subset that matches target population stats", 
  "Unweighted set of VPops (parameter sets)", 
  "Avoids weight degeneracy; interpretable; flexible distribution matching; easy to enforce plausibility", 
  "Needs a big plausible-patient pool; selection can be heuristic/tuning-heavy; may struggle if pool lacks coverage",
  
  "MAP Bayes", 
  "For each individual, estimate random effects ($\\eta_i$) via MAP using population prior ($\\Omega$)", 
  "Individual ETAs (and individualized parameters); optionally a VPop library", 
  "Efficient individualization; stable with sparse data (shrinkage); integrates naturally with pop modeling", 
  "Etas can be biased under high shrinkage/non-identifiability; gives point estimates unless you add sampling; per-VPop optimization cost",
  
  "SMC-ABC",       
  "Likelihood-free Bayesian: simulate and accept/reweight parameter samples whose outputs are close to observed summaries", 
  "Approximate posterior samples of parameters", 
  "Uncertainty-aware; works without explicit likelihood; flexible summaries", 
  "Can be computationally expensive (many sims); sensitive to choice of summaries/distance/$\\epsilon$; acceptance can be low",
  
  "GAN",       
  "Train a generator NN so simulated outputs/features from generated VPops are indistinguishable from real/target distribution", 
  "Fast sampler for parameters/features; many new VPops on demand", 
  "Highly scalable after training; can learn complex/multimodal distributions. No need to specify residual error likelihood", 
  "Training stability/mode collapse; needs diagnostics/constraints for plausibility; can match outputs while hiding unphysical parameters if not constrained"
)



# Make table --------------------------------------------------------------

tbl %>%
  st_new() %>%
  st_panel("Method") %>%
  st_left(Description = col_ragged(5), 
          Outputs = col_ragged(4),
          `Main strengths` = col_ragged(5),
          `Main watch-outs` = col_ragged(6)) %>%
  st_files(output = "method-descriptions.tex") %>%
  stable() %>%
  stable_save()
