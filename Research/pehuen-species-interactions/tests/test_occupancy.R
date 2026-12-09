# tests/test_occupancy.R
# ─────────────────────────────────────────────────────────────────────────────
# Tests for R/00_occupancy.R. Run:
#
#     conda run -n pehuen-analysis Rscript tests/test_occupancy.R
#
# Three things are worth asserting:
#   1. ANCHOR -- unmarked's psi(.)p(.) reproduces data/occasion_length_scan.csv, the
#      hand-written likelihood behind §B0.1, on the same grids. Two independent
#      implementations agreeing is what lets the §B0.1 numbers be cited. A failure
#      here after a data change means the scan CSV is stale: re-run the scan.
#   2. RECOVERY -- data simulated on the real station altitudes, with a known
#      altitude effect and the real share of unsurveyed cells, gives that effect
#      back: small median bias and ~95% interval coverage. It also prints how wide
#      the interval is at 27 stations, i.e. what effect size this design can see.
#   3. CONTRACT -- the model set, the standardisation and the refusals.
# ─────────────────────────────────────────────────────────────────────────────

library(here)
here::i_am("tests/test_occupancy.R")
source(here::here("R", "00_occupancy.R"))

.failures <- 0L
check <- function(label, ok) {
  if (isTRUE(ok)) {
    cat(sprintf("  ok   %s\n", label))
  } else {
    .failures <<- .failures + 1L
    cat(sprintf("  FAIL %s\n", label))
  }
}
refusal <- function(expr) tryCatch({ expr; "no error" }, error = function(e) conditionMessage(e))

records     <- readRDS(here("data", "records_all.rds"))
deployments <- readRDS(here("data", "deployments.rds"))
stations    <- readRDS(here("data", "stations_sf.rds"))
WINTER      <- as.Date("2025-06-01")


# ── 1. Anchor: unmarked psi(.)p(.) == the hand-written scan ─────────────────
cat("\n1. Anchor against data/occasion_length_scan.csv (non-boundary fits, 7 and 14 d)\n")
scan <- read.csv(here("data", "occasion_length_scan.csv"), fileEncoding = "UTF-8")
scan <- scan[!scan$boundary & !is.na(scan$psi) & scan$occasion_days %in% c(7, 14), ]
TOL  <- 0.005   # the CSV is rounded to 3 decimals
worst <- 0
for (i in seq_len(nrow(scan))) {
  r <- scan[i, ]
  t <- occupancy_models(records, deployments, stations, r$species, as.Date(r$season_start),
                        psi_covs = character(0), p_covs = character(0),
                        occasion_days = r$occasion_days)$table[1, ]
  d <- max(abs(t$psi_hat - r$psi), abs(t$p_hat - r$p))
  worst <- max(worst, d)
  if (d > TOL || t$stations != r$stations) {
    check(sprintf("%s %s %dd: psi %.3f vs %.3f, p %.3f vs %.3f, stations %d vs %d",
                  r$species, r$season, r$occasion_days, t$psi_hat, r$psi, t$p_hat, r$p,
                  t$stations, r$stations), FALSE)
  }
}
check(sprintf("%d scan fits reproduced within %.3f (worst %.4f)", nrow(scan), TOL, worst),
      worst <= TOL)


# ── 2. Simulation recovery on the real altitudes ────────────────────────────
cat("\n2. Simulation recovery (real altitudes, known effect)\n")
set.seed(20261209)
alt   <- sf::st_drop_geometry(stations)$altitude_m
z     <- (alt - mean(alt)) / sd(alt)
N     <- length(z); K <- 7L
B0    <- 0; B1 <- -0.8; P <- 0.25
NA_SHARE <- mean(is.na(detection_history(records, deployments, "Zorro culpeo", WINTER)$y))
REPS  <- 300L
est <- se <- rep(NA_real_, REPS); usable <- logical(REPS)
for (rep in seq_len(REPS)) {
  occ <- rbinom(N, 1, plogis(B0 + B1 * z))
  y   <- matrix(rbinom(N * K, 1, P), N, K) * occ
  gone <- matrix(runif(N * K) < NA_SHARE, N, K)
  gone[, 1] <- FALSE                                # every station surveyed at least once
  y[gone] <- NA
  fit <- .fit_occupancy_set(y, NULL, data.frame(altitude_m = z), "altitude_m",
                            p_covs = character(0))
  row <- fit$table[fit$table$model == "psi(altitude_m)" & fit$table$term == "altitude_m", ]
  est[rep] <- row$estimate; se[rep] <- row$se; usable[rep] <- row$usable
}
runaway <- !(is.finite(est) & is.finite(se) & abs(est) < OCC_SEPARATION_LOGIT)
ok      <- usable
bias    <- median(est[ok]) - B1
covered <- mean(est[ok] - 1.96 * se[ok] <= B1 & B1 <= est[ok] + 1.96 * se[ok])
cat(sprintf("  %d/%d usable fits (%d separated); median estimate %.2f (truth %.2f); median SE %.2f;",
            sum(ok), REPS, sum(runaway), median(est[ok]), B1, median(se[ok])),
    sprintf("95%% CI coverage %.2f; NA share %.2f\n", covered, NA_SHARE))
check("every runaway (separated) fit is flagged not usable", !any(runaway & usable))
check("at least 85% of simulated fits are usable", mean(ok) >= 0.85)
check("median bias of the altitude coefficient below 0.2 (logit per SD)", abs(bias) < 0.2)
check("95% Wald interval covers the truth 88-99% of the time", covered >= 0.88 && covered <= 0.99)


# ── 3. Contract ─────────────────────────────────────────────────────────────
cat("\n3. Contract\n")
x <- occupancy_models(records, deployments, stations, "Zorro culpeo", WINTER)
tb <- x$table
check("one covariate -> two models, psi(.) and psi(altitude_m)",
      identical(sort(unique(tb$model)), c("psi(.)", "psi(altitude_m)")))
check("p is p(effort) in every model", all(tb$p_model == "p(effort)"))
check("delta_aic is 0 for exactly one model", sum(tapply(tb$delta_aic, tb$model, `[`, 1) == 0) == 1)
alt_row <- tb[tb$term == "altitude_m", ]
check("estimate_native is the z-scale estimate per metre",
      isTRUE(all.equal(alt_row$estimate_native, alt_row$estimate / sd(alt))))
check("scaling is over the whole registry, not the season's stations",
      isTRUE(all.equal(x$scaling$center, mean(alt))) && isTRUE(all.equal(x$scaling$scale, sd(alt))))
pa <- psi_along(x, "altitude_m", mean(alt))
int <- tb$estimate[tb$model == "psi(altitude_m)" & tb$submodel == "psi" & tb$term == "Int"]
check("psi_along at the registry mean is plogis(intercept)",
      isTRUE(all.equal(pa$psi, plogis(int), tolerance = 1e-6)))
check("psi_along gives an interval around psi", pa$lower < pa$psi && pa$psi < pa$upper)
check("psi_along refuses a covariate no model holds",
      grepl("No model", refusal(psi_along(x, "slope", 1))))

two <- transform(sf::st_drop_geometry(stations), noise = seq_along(id))
x2 <- occupancy_models(records, deployments, two, "Zorro culpeo", WINTER,
                       psi_covs = c("altitude_m", "noise"))
check("two covariates -> four models (all subsets)", length(x2$fits) == 4L)

gap <- sf::st_drop_geometry(stations)
gap$altitude_m[gap$id == rownames(x$history$y)[1]] <- NA
check("a surveyed station with no altitude is refused by name",
      grepl(rownames(x$history$y)[1], refusal(
        occupancy_models(records, deployments, gap, "Zorro culpeo", WINTER))))
check("a missing covariate column is refused",
      grepl("lacks column", refusal(
        occupancy_models(records, deployments, stations, "Zorro culpeo", WINTER,
                         psi_covs = "slope"))))

thin <- occupancy_models(records, deployments, stations, "Liebre", as.Date("2025-12-01"))
check("a 1-station season is flagged not usable", !any(thin$table$usable))


cat(sprintf("\n%s\n", if (.failures == 0L) "All checks passed." else
  sprintf("%d check(s) FAILED.", .failures)))
quit(status = if (.failures == 0L) 0L else 1L)
