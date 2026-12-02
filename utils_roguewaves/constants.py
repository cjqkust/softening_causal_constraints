VALIDATION_STATIONS = [
    "fowd_cdip_163p1",
    "fowd_cdip_168p1",
    "fowd_cdip_181p1",
    "fowd_cdip_185p1",
    "fowd_cdip_187p1",
    "fowd_cdip_188p1",
    "fowd_cdip_189p1",
    "fowd_cdip_194p1",
    "fowd_cdip_196p1",
    "fowd_cdip_197p1",
    "fowd_cdip_198p1",
    "fowd_cdip_200p1",
    "fowd_cdip_201p1",
    "fowd_cdip_203p1",
    "fowd_cdip_204p1",
    "fowd_cdip_209p1",
    "fowd_cdip_213p1",
    "fowd_cdip_214p1",
    "fowd_cdip_215p1",
    "fowd_cdip_217p1",
    "fowd_cdip_220p1",
    "fowd_cdip_222p1",
    "fowd_cdip_225p1",
    "fowd_cdip_226p1",
    "fowd_cdip_233p1",
    "fowd_cdip_433p1",
]


# Subsets used to evaluate causal-invariance: each entry defines a slice of
# the data over which a model is fit and on whose complement it is tested.
DATA_SUBSETS = {
    "socal": dict(
        constraints={
            "meta_deploy_longitude": (-123.5, -117),
            "meta_deploy_latitude": (32, 38),
        }
    ),
    "deep-stations": dict(
        constraints={
            "meta_water_depth": (1000, None),
        }
    ),
    "shallow-stations": dict(
        constraints={
            "meta_water_depth": (None, 100),
        }
    ),
    "summer": dict(
        constraints={
            "day_of_year": (160, 220),
        }
    ),
    "winter": dict(
        constraints={
            "day_of_year": (0, 60),
        }
    ),
    "Hs > 3m": dict(
        constraints={
            "sea_state_dynamic_significant_wave_height_spectral": (3, None),
        },
    ),
    "high-frequency": dict(
        constraints={
            "sea_state_dynamic_rel_energy_in_frequency_interval_2": (None, 0.15),
        }
    ),
    "low-frequency": dict(
        constraints={
            "sea_state_dynamic_rel_energy_in_frequency_interval_2": (0.7, None),
        }
    ),
    "low-period": dict(
        constraints={
            "sea_state_dynamic_mean_period_direct": (None, 6.0),
        }
    ),
    "high-period": dict(
        constraints={
            "sea_state_dynamic_mean_period_direct": (9.0, None),
        }
    ),
    "cnoidal": dict(
        constraints={
            "sea_state_dynamic_peak_ursell_number": (8, None),
        }
    ),
    "weakly-nonlinear": dict(
        constraints={
            "sea_state_dynamic_steepness": (0.04, None),
        }
    ),
    "narrow": dict(
        constraints={
            "direction_dominant_spread": (None, 20),
        }
    ),
    "wide": dict(
        constraints={
            "direction_dominant_spread": (40, None),
        }
    ),
}

# Drop all rows that fall outside these ranges.
BASE_CONSTRAINTS = (
    ("sea_state_dynamic_skewness", -0.5, 0.5),
    ("sea_state_dynamic_rel_energy_in_frequency_interval_1", 0, 0.1),
    ("sea_state_dynamic_kurtosis", -1, 1),
    ("sea_state_dynamic_valid_data_ratio", 0.95, 1.0),
)


LABEL_FEATURE = "aggregate_100_max_rel_wave_height"
ROGUE_WAVE_THRESHOLD = 2.0

RANDOM_SEED = 17

LEARNING_RATE = 1e-4
MLP_LAYERS = (32, 16, 8)

TRAIN_SIZE = 0.6

EPOCHS = 50
