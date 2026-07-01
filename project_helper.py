import os

import numpy as np

from zipline.assets._assets import Equity  # Required for USEquityPricing
from zipline.pipeline.data import USEquityPricing
from zipline.pipeline.classifiers import Classifier
from zipline.pipeline.engine import SimplePipelineEngine
from zipline.pipeline.loaders import USEquityPricingLoader
from zipline.pipeline.domain import US_EQUITIES
from zipline.utils.numpy_utils import int64_dtype


EOD_BUNDLE_NAME = 'eod-quotemedia'


class PricingLoader(object):
    def __init__(self, bundle_data):
        # zipline 1.4.x requires an fx_reader; US equities need no currency
        # conversion, so build the loader without fx support.
        self.loader = USEquityPricingLoader.without_fx(
            bundle_data.equity_daily_bar_reader,
            bundle_data.adjustment_reader)

    def get_loader(self, column):
        if column not in USEquityPricing.columns:
            raise Exception('Column not in USEquityPricing')
        return self.loader


class Sector(Classifier):
    dtype = int64_dtype
    window_length = 0
    inputs = ()
    missing_value = -1

    def __init__(self):
        sector_path = os.path.join(
            os.path.dirname(__file__), 'data', 'sector', 'data.npy')
        self.data = np.load(sector_path)

    def _compute(self, arrays, dates, assets, mask):
        return np.where(
            mask,
            self.data[assets],
            self.missing_value,
        )


def build_pipeline_engine(bundle_data, trading_calendar):
    pricing_loader = PricingLoader(bundle_data)

    # zipline 1.4.x replaced the ``calendar`` argument with a pipeline domain;
    # US_EQUITIES carries the NYSE (XNYS) calendar and the US country code.
    engine = SimplePipelineEngine(
        get_loader=pricing_loader.get_loader,
        asset_finder=bundle_data.asset_finder,
        default_domain=US_EQUITIES)

    return engine


def get_factor_exposures(factor_betas, weights):
    return factor_betas.loc[weights.index].T.dot(weights)
