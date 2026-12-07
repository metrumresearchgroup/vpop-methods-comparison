simulate_fn <- function(.theta, .mod = sim_mod, .ds = observations) {
  .mod %>%
    data_set(.ds) %>%
    param(.theta) %>%
    carry_out(evid, TRT) %>%
    obsonly() %>%
    mrgsim_df() %>%
    as_tibble() %>%
    filter(evid == 0) %>%
    dplyr::select(ID, time, CELLS, Y) 
}