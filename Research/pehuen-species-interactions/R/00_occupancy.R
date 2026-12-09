# 00_occupancy.R
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE
#   Owns ONE decision: how a single-season occupancy model is specified from
#   station covariates -- which covariates enter psi and which enter p, how a
#   covariate is standardised and read back in its own units, which models are
#   compared, and when a fit is too thin to read. Built on unmarked::occu()
#   (MacKenzie et al. 2002; Fiske & Chandler 2011). The occasion grid is NOT decided
#   here: it comes from detection_history() (R/00_detection_history.R).
#
# THE MODEL SET
#   p is always p(effort): `effort` is the share of the occasion that was surveyed
#   (surveyed days / occasion_days), so a season's partial last occasion and a
#   camera that died mid-occasion get a lower p instead of a false 0.
#   psi gets every subset of `psi_covs`, from psi(.) up to all of them additive.
#   With one covariate that is two models, psi(.) and psi(cov), compared by AIC.
#   27 stations carry at most two psi covariates; more is not refused, but the
#   subsets grow as 2^k and the table will say how thin each fit is.
#
# STANDARDISATION
#   A covariate is z-scored over EVERY station in `stations` (the registry), not
#   over the stations surveyed in the season, so a coefficient means the same thing
#   in every season and the seasons can be compared. `estimate_native` is the
#   coefficient per one unit of the covariate (per metre for altitude_m).
#
# WHEN A FIT IS NOT READ (`usable` = FALSE)
#   fewer than OCC_MIN_DETECTING stations with a detection; psi-hat at or above
#   OCC_BOUNDARY_PSI (too few detections to tell absent from missed, §B0.1); or a
#   non-finite standard error (singular Hessian); or a psi coefficient beyond
#   OCC_SEPARATION_LOGIT. The last is SEPARATION: every detecting station lies on one
#   side of a covariate cut, the likelihood keeps rising as psi becomes a step, and
#   the estimate runs off to +-20..60 with a large but finite SE that no other check
#   catches. Measured 2026-12-09 in tests/test_occupancy.R: ~6% of simulated fits at
#   27 stations, beta = -0.8 per SD. 10 on the logit per SD is already a step (odds x
#   e^10 per SD); no real gradient across 550 m of altitude is that sharp. The fit is
#   still returned, so the reason is visible rather than the row missing.
#
# REQUIRES    unmarked (conda-forge r-unmarked). Sources R/00_detection_history.R.
# SOURCED BY  R/10_occupancy_altitude.R, tests/test_occupancy.R. OCC_BOUNDARY_PSI
#             repeats occasion_length_scan.R's BOUNDARY_PSI until the scan is moved
#             onto this module (planned once the anchor test passes: it does).
# ─────────────────────────────────────────────────────────────────────────────

source(here::here("R", "00_detection_history.R"))
suppressPackageStartupMessages(library(unmarked))

OCC_BOUNDARY_PSI  <- 0.95
OCC_MIN_DETECTING <- 3L
OCC_SEPARATION_LOGIT <- 10


# One species, one season -> list(
#   table    one row per model x term: model, p_model, k, aic, delta_aic, submodel
#            ("psi" | "p"), term, estimate (logit, z-scaled covariate), se,
#            estimate_native (per covariate unit; NA for intercepts and effort),
#            psi_hat, p_hat, stations, stations_detected, usable, warning
#   fits     named list of unmarkedFitOccu, one per model
#   scaling  data.frame(covariate, center, scale)
#   history  the detection_history() list the fits were built on)
# `stations` is the station table (stations_sf.rds or its data.frame): an `id`
# column plus every covariate in `psi_covs`.
occupancy_models <- function(records, deployments, stations, species, season,
                             psi_covs = "altitude_m", p_covs = "effort",
                             occasion_days = OCCASION_DAYS) {
  h <- detection_history(records, deployments, species, season,
                         occasion_days = occasion_days, quiet = TRUE)
  sc <- .site_covariates(stations, rownames(h$y), psi_covs)
  res <- .fit_occupancy_set(h$y, h$effort / occasion_days, sc$covs, psi_covs, p_covs,
                            sc$scaling)
  res$history <- h
  res
}


# psi along one covariate, in its own units, from the model that contains it
# (the other psi covariates, if any, held at their registry mean). ->
#   data.frame(value, psi, lower, upper)   95% interval, delta method on the logit
psi_along <- function(result, covariate = "altitude_m", values) {
  holders <- names(result$fits)[vapply(result$fits, function(f)
    covariate %in% all.vars(f@formula[[3]]), logical(1))]
  if (!length(holders)) {
    stop(sprintf("No model in this result has `%s` on psi.", covariate), call. = FALSE)
  }
  # The model with the fewest psi terms that still holds the covariate.
  fit <- result$fits[[holders[which.min(lengths(lapply(holders, function(m)
    all.vars(result$fits[[m]]@formula[[3]]))))]]]
  s  <- result$scaling
  nd <- as.data.frame(setNames(lapply(s$covariate, function(cv) rep(0, length(values))),
                               s$covariate))
  i  <- match(covariate, s$covariate)
  nd[[covariate]] <- (values - s$center[i]) / s$scale[i]
  pr <- predict(fit, type = "state", newdata = nd, appendData = FALSE)
  data.frame(value = values, psi = pr$Predicted, lower = pr$lower, upper = pr$upper)
}


# ── internals ────────────────────────────────────────────────────────────────

# Station table -> z-scored covariates for `site_ids`, in that order. Validated here,
# once: a surveyed station with no covariate value would silently drop out of the fit.
.site_covariates <- function(stations, site_ids, psi_covs) {
  if (inherits(stations, "sf")) stations <- sf::st_drop_geometry(stations)
  stations <- as.data.frame(stations)
  missing_cols <- setdiff(c("id", psi_covs), names(stations))
  if (length(missing_cols)) {
    stop(sprintf("`stations` lacks column(s): %s.", paste(missing_cols, collapse = ", ")),
         call. = FALSE)
  }
  scaling <- data.frame(
    covariate = psi_covs,
    center    = vapply(psi_covs, function(cv) mean(stations[[cv]], na.rm = TRUE), numeric(1)),
    scale     = vapply(psi_covs, function(cv) sd(stations[[cv]], na.rm = TRUE), numeric(1)),
    row.names = NULL
  )
  rows <- match(site_ids, stations$id)
  covs <- as.data.frame(setNames(lapply(seq_along(psi_covs), function(i)
    (stations[[psi_covs[i]]][rows] - scaling$center[i]) / scaling$scale[i]), psi_covs))
  bad <- site_ids[is.na(rows) | !stats::complete.cases(covs)]
  if (length(bad)) {
    stop(sprintf("Surveyed station(s) with no value for %s: %s.",
                 paste(psi_covs, collapse = "/"), paste(bad, collapse = ", ")), call. = FALSE)
  }
  list(covs = covs, scaling = scaling)
}


# The fitting core, on matrices. Exposed (with a dot) so the simulation-recovery
# test can drive the same code with a known truth.
.fit_occupancy_set <- function(y, effort, site_covs, psi_covs, p_covs = "effort",
                               scaling = data.frame(covariate = psi_covs, center = 0,
                                                    scale = 1)) {
  if (length(psi_covs) == 0L) site_covs <- NULL
  umf <- unmarkedFrameOccu(y = y, siteCovs = site_covs,
                           obsCovs = if ("effort" %in% p_covs) list(effort = effort))

  subsets <- c(list(character(0)),
               unlist(lapply(seq_along(psi_covs), function(k)
                 combn(psi_covs, k, simplify = FALSE)), recursive = FALSE))
  rhs     <- function(v) if (length(v)) paste(v, collapse = " + ") else "1"
  p_rhs   <- rhs(p_covs)
  names(subsets) <- vapply(subsets, function(v)
    sprintf("psi(%s)", if (length(v)) paste(v, collapse = "+") else "."), character(1))

  warned <- character(0)
  fits <- lapply(names(subsets), function(m) {
    f <- as.formula(sprintf("~ %s ~ %s", p_rhs, rhs(subsets[[m]])))
    withCallingHandlers(occu(f, umf, se = TRUE), warning = function(w) {
      warned[m] <<- paste(c(warned[m][!is.na(warned[m])], conditionMessage(w)),
                          collapse = "; ")
      invokeRestart("muffleWarning")
    })
  })
  names(fits) <- names(subsets)

  detecting <- sum(rowSums(y, na.rm = TRUE) > 0)
  aics      <- vapply(fits, function(f) f@AIC, numeric(1))
  table <- do.call(rbind, lapply(names(fits), function(m) {
    f   <- fits[[m]]
    est <- coef(f)
    se  <- suppressWarnings(sqrt(diag(vcov(f))))
    psi_hat <- mean(predict(f, type = "state")$Predicted)
    p_hat   <- mean(getP(f), na.rm = TRUE)
    submodel <- ifelse(startsWith(names(est), "psi("), "psi", "p")
    term     <- sub("^(psi|p)\\((.*)\\)$", "\\2", names(est))
    native   <- est / scaling$scale[match(term, scaling$covariate)]
    native[submodel == "p"] <- NA_real_
    data.frame(
      model = m, p_model = sprintf("p(%s)", if (length(p_covs)) p_rhs else "."),
      k = length(est), aic = aics[[m]], delta_aic = aics[[m]] - min(aics),
      submodel = submodel, term = term,
      estimate = unname(est), se = unname(se), estimate_native = unname(native),
      psi_hat = psi_hat, p_hat = p_hat,
      stations = nrow(y), stations_detected = detecting,
      usable = detecting >= OCC_MIN_DETECTING && psi_hat < OCC_BOUNDARY_PSI &&
        all(is.finite(se)) && all(abs(est[submodel == "psi"]) < OCC_SEPARATION_LOGIT),
      warning = if (is.na(warned[m])) "" else unname(warned[m]),
      row.names = NULL, stringsAsFactors = FALSE
    )
  }))
  list(table = table, fits = fits, scaling = scaling)
}
