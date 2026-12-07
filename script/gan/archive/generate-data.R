library(tidyverse)

synth_data <- readRDS("data/derived/synthetic-data.rds")

observations <- synth_data$observations
true_params  <- synth_data$true_parameters
