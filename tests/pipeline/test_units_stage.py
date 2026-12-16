# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

import xarray as xr

from senselib.pipeline import StageContext
from senselib.pipeline.units import UnitHandlingStage


def test_unit_handling_stage_normalizes_units():
    stage = UnitHandlingStage()
    ds = xr.Dataset({"temperature": (["time"], [10, 11, 12])})
    ds["temperature"].attrs["units"] = "degC"

    result = stage.process(StageContext(ds, {}))
    assert result.dataset["temperature"].attrs["units"] == "degC"
