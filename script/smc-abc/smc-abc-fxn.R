#' Adaptive SMC-ABC Engine
#' Optimized for QSP manifolds with identifiable and non-identifiable parameters.
run_abc_engine <- function(sim_func, target_stats, prior_list,
                           n_particles = 300, n_gen = 15, n_cores = 3, 
                           alpha = 0.3, cov_scale = 1.5) {
  
  require(parallel); require(mvtnorm); require(dplyr)
  
  # --- Helpers ---
  eval_log_prior <- function(p_vec) {
    l_dens <- sapply(seq_along(prior_list), function(i) {
      def <- prior_list[[i]]
      if (def[1] == "norm") return(dnorm(p_vec[i], as.numeric(def[2]), as.numeric(def[3]), log = TRUE))
      if (def[1] == "unif") return(dunif(p_vec[i], as.numeric(def[2]), as.numeric(def[3]), log = TRUE))
      return(-Inf)
    })
    if (any(is.infinite(l_dens) | is.na(l_dens))) return(-Inf)
    return(sum(l_dens))
  }
  
  log_sum_exp <- function(x) {
    max_x <- max(x, na.rm = TRUE)
    if (is.infinite(max_x)) return(max_x)
    return(max_x + log(sum(exp(x - max_x), na.rm = TRUE)))
  }
  
  draw_initial <- function(n) {
    as.data.frame(sapply(prior_list, function(def) {
      if (def[1] == "norm") return(rnorm(n, as.numeric(def[2]), as.numeric(def[3])))
      if (def[1] == "unif") return(runif(n, as.numeric(def[2]), as.numeric(def[3])))
    }))
  }
  
  param_cols <- names(prior_list)
  prev_elite <- NULL; prev_epsilon <- Inf; plateau_counter <- 0
  
  for (gen in 1:n_gen) {
    message(sprintf("\n--- Starting Generation %d ---", gen))
    
    # 1. Proposal
    if (gen == 1) {
      particles <- draw_initial(n_particles)
      acc_rate <- 1.0
    } else {
      sigma_kernel <- cov(prev_elite[, param_cols]) * cov_scale
      diag(sigma_kernel) <- diag(sigma_kernel) + 1e-6
      
      new_p <- matrix(NA, nrow = 0, ncol = length(param_cols))
      total_proposals <- 0
      while (nrow(new_p) < n_particles) {
        n_needed <- n_particles - nrow(new_p)
        parent_idx <- sample(1:nrow(prev_elite), n_needed, replace = TRUE, prob = prev_elite$weight)
        draws <- as.matrix(prev_elite[parent_idx, param_cols]) + rmvnorm(n_needed, sigma = sigma_kernel)
        valid <- apply(draws, 1, function(p) eval_log_prior(p) > -Inf)
        new_p <- rbind(new_p, draws[valid, , drop = FALSE])
        total_proposals <- total_proposals + n_needed
      }
      particles <- as.data.frame(new_p[1:n_particles, ])
      acc_rate <- n_particles / total_proposals
    }
    rownames(particles) <- NULL
    
    # 2. Parallel Sim
    particles$dist <- unlist(mclapply(1:n_particles, function(i) {
      sim_out <- sim_func(as.numeric(particles[i, param_cols]))
      if (any(is.na(sim_out))) return(Inf)
      sqrt(sum((sim_out - target_stats)^2))
    }, mc.cores = n_cores))
    
    # 3. Selection
    current_epsilon <- quantile(particles$dist, alpha, na.rm = TRUE)
    if (gen > 1 && current_epsilon > prev_epsilon) current_epsilon <- prev_epsilon
    elite <- particles %>% filter(dist <= current_epsilon) %>% arrange(dist)
    
    # 4. Weights (Log-Space)
    if (gen == 1) {
      elite$weight <- 1 / nrow(elite)
    } else {
      log_weights <- sapply(1:nrow(elite), function(i) {
        theta <- as.numeric(elite[i, param_cols])
        log_k_dens <- dmvnorm(as.matrix(prev_elite[, param_cols]), mean = theta, sigma = sigma_kernel, log = TRUE)
        eval_log_prior(theta) - log_sum_exp(log(prev_elite$weight) + log_k_dens)
      })
      w <- exp(log_weights - max(log_weights))
      elite$weight <- w / sum(w)
    }
    
    # 5. Convergence Diagnostics
    if (gen > 1) {
      eps_change <- (prev_epsilon - current_epsilon) / prev_epsilon
      ESS <- 1 / sum(elite$weight^2)
      message(sprintf("  -> ESS: %.1f | Eps Change: %.4f | Acc Rate: %.3f", ESS, eps_change, acc_rate))
      
      # Persistence check: Must be at least Gen 8 and change < 0.1% for 3 generations
      if (gen >= 8 && eps_change < 0.001) {
        plateau_counter <- plateau_counter + 1
        message(sprintf("  -> Plateauing... (%d/3)", plateau_counter))
      } else {
        plateau_counter <- 0
      }
      
      if (plateau_counter >= 3) {
        message("\n+++ Final Convergence Reached +++")
        break
      }
    } else {
      message(sprintf("  -> Epsilon: %.4f", current_epsilon))
    }
    prev_elite <- elite; prev_epsilon <- current_epsilon
  }
  return(as.data.frame(prev_elite))
}