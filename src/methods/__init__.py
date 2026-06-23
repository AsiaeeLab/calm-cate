"""CATE estimators used in simulation experiments."""

from .naive import estimate as estimate_naive
from .racer import estimate as estimate_racer
from .sr_oscar import estimate as estimate_sr_oscar
from .mr_oscar import estimate as estimate_mr_oscar
from .mosaic_linear import estimate as estimate_mosaic_linear
from .mosaic_nn import estimate as estimate_mosaic_nn
from .htce import estimate_htce_dr, estimate_htce_t

METHODS = {
    "Naive": estimate_naive,
    "RACER": estimate_racer,
    "SR-OSCAR": estimate_sr_oscar,
    "MR-OSCAR": estimate_mr_oscar,
    "CALM-Lin": estimate_mosaic_linear,
    "CALM-NN": estimate_mosaic_nn,
    "HTCE-T": estimate_htce_t,
    "HTCE-DR": estimate_htce_dr,
}

__all__ = ["METHODS"]
