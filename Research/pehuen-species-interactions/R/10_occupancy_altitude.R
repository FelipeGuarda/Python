# 10_occupancy_altitude.R
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE
#   B1, altitude alone (methods menu §B1; decision 2026-12-09): does the share of
#   stations a species uses change with altitude? psi(.) vs psi(altitude_m), p(effort),
#   per species x season, at 14-day occasions with 7 days as the sensitivity run.
#   The model rules live in R/00_occupancy.R; this script applies and reports them.
#
# SCOPE (§B0.1): Zorro culpeo, Liebre, Perro (low p: read with care). Puma, Guina
# and Jabali are excluded: 0-4 detecting stations per season. Every season is fitted;
# `usable` says which fits can be read.
#
# READ ALTITUDE AS POSSIBLY CONFOUNDED WITH PEOPLE. The lowest stations include
# CT09 and CT19, next to the park rangers' houses (the ranger dogs, team visits, and
# CT09's camera raised in May 2025). Until the human-activity index enters psi, an
# altitude effect may be a people effect. The `no_rangers` rows refit without those
# two stations: an effect that survives them is not carried by them.
#
# INPUT   data/records_all.rds, data/deployments.rds, data/stations_sf.rds  (01)
# OUTPUT  data/occupancy_altitude.csv   one row per species x season x occasion
#         length x station set x model; altitude coefficient per 100 m.
#         figures/10_occupancy_altitude.png   psi along altitude, usable 14 d fits.
# ─────────────────────────────────────────────────────────────────────────────

library(here)
library(ggplot2)

here::i_am("R/10_occupancy_altitude.R")
source(here::here("R", "00_contract.R"))
source(here::here("R", "00_occupancy.R"))

contract_assert_current()

SPECIES   <- c("Zorro culpeo", "Liebre", "Perro")
LENGTHS   <- c(14L, 7L)
# Same two stations as 08_sensitivity.R's RANGER_STATIONS (restated, see README).
RANGER_STATIONS <- c("CT09", "CT19")

records     <- readRDS(here("data", "records_all.rds"))
deployments <- readRDS(here("data", "deployments.rds"))
stations    <- readRDS(here("data", "stations_sf.rds"))
seasons     <- sort(unique(season_effort(deployments)$season_start))

station_sets <- list(
  all        = list(records = records, deployments = deployments),
  no_rangers = list(records = records[!records$station_id %in% RANGER_STATIONS, ],
                    deployments = deployments[!deployments$station_id %in% RANGER_STATIONS, ])
)

rows <- list(); curves <- list()
for (set in names(station_sets)) {
  ss <- station_sets[[set]]
  for (L in LENGTHS) for (s in as.list(seasons)) for (sp in SPECIES) {
    res <- occupancy_models(ss$records, ss$deployments, stations, sp, s, occasion_days = L)
    t   <- res$table
    for (m in unique(t$model)) {
      tm  <- t[t$model == m, ]
      alt <- tm[tm$term == "altitude_m", ]
      rows[[length(rows) + 1L]] <- data.frame(
        species = sp, season_start = s, season = season_label(s), occasion_days = L,
        station_set = set, model = m, k = tm$k[1],
        aic = round(tm$aic[1], 2), delta_aic = round(tm$delta_aic[1], 2),
        psi_hat = round(tm$psi_hat[1], 3), p_hat = round(tm$p_hat[1], 3),
        stations = tm$stations[1], stations_detected = tm$stations_detected[1],
        beta_alt_sd = if (nrow(alt)) round(alt$estimate, 3) else NA_real_,
        se_alt_sd   = if (nrow(alt)) round(alt$se, 3) else NA_real_,
        beta_alt_per_100m = if (nrow(alt)) round(100 * alt$estimate_native, 3) else NA_real_,
        usable = tm$usable[1], warning = tm$warning[1], stringsAsFactors = FALSE)
    }
    if (set == "all" && L == 14L && all(t$usable)) {
      grid <- seq(min(stations$altitude_m), max(stations$altitude_m), length.out = 60)
      curves[[length(curves) + 1L]] <- cbind(species = sp, season = season_label(s),
                                             psi_along(res, "altitude_m", grid))
    }
  }
}
out <- do.call(rbind, rows)
write.csv(out, here("data", "occupancy_altitude.csv"), row.names = FALSE,
          fileEncoding = "UTF-8")
message(sprintf("Saved data/occupancy_altitude.csv: %d rows, %d usable species x season fits.",
                nrow(out), sum(out$usable & out$model == "psi(.)")))

# ── Console summary: the altitude model, usable fits ─────────────────────────
alt_rows <- out[out$model == "psi(altitude_m)" & out$usable, ]
alt_rows$ci95_per_100m <- sprintf("[%.2f, %.2f]",
  100 * (alt_rows$beta_alt_sd - 1.96 * alt_rows$se_alt_sd) / sd(stations$altitude_m),
  100 * (alt_rows$beta_alt_sd + 1.96 * alt_rows$se_alt_sd) / sd(stations$altitude_m))
cat("\nAltitude on psi (logit per 100 m, 95% CI), usable fits; delta_aic vs psi(.)\n")
print(alt_rows[order(alt_rows$station_set, alt_rows$occasion_days, alt_rows$species,
                     alt_rows$season_start),
               c("station_set", "occasion_days", "species", "season", "stations",
                 "stations_detected", "beta_alt_per_100m", "ci95_per_100m", "delta_aic")],
      row.names = FALSE)
unusable <- unique(out[!out$usable, c("species", "season", "occasion_days", "station_set",
                                       "stations_detected", "psi_hat")])
cat(sprintf("\nNot usable (%d species x season x length x set): too few detecting stations, ",
            nrow(unusable)), "psi at the boundary, singular fit or separation.\n", sep = "")

# ── Figure: psi along altitude, 14 d, all stations ───────────────────────────
if (length(curves)) {
  cv <- do.call(rbind, curves)
  cv$season <- factor(cv$season, levels = unique(season_label(seasons)))
  rug <- sf::st_drop_geometry(stations)
  fig <- ggplot(cv, aes(value, psi, colour = season, fill = season)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.12, colour = NA) +
    geom_line(linewidth = 0.8) +
    geom_rug(data = rug, aes(x = altitude_m), inherit.aes = FALSE, sides = "b",
             colour = "grey40") +
    facet_wrap(~ species) +
    scale_y_continuous(limits = c(0, 1)) +
    labs(title = "Ocupación (ψ) según altitud",
         subtitle = paste("ψ(altitud) p(esfuerzo), ocasiones de 14 días; banda = IC 95%;",
                          "marcas = altitud de cada estación"),
         x = "Altitud (m)", y = "ψ", colour = "Temporada", fill = "Temporada") +
    theme_minimal(base_size = 12)
  ggsave(here("figures", "10_occupancy_altitude.png"), fig, width = 13, height = 5.5, dpi = 300)
  message("Saved figures/10_occupancy_altitude.png")
}
