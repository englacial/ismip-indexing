"""Synthetic source files in the layout of the source bucket, for tests that run the
build's reader and the retrofit script without the network."""

import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
from virtualizarr.registry import ObjectStoreRegistry

import ismip6_helper


class SourceFiles:
    """Writes NetCDF files under ``<root>/Projection-AIS/{institution}/{model}/{experiment}/``."""

    def __init__(self, root):
        self.root = root
        self.bucket = f"file://{root}"
        self.urls = []
        # what virtualize_and_combine_batch needs to open file:// URLs
        self.registry = ObjectStoreRegistry({"file://": obstore.store.LocalStore()})

    def write(self, institution, model, experiment, variable, attrs, netcdf3=False):
        directory = self.root / "Projection-AIS" / institution / model / experiment
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{variable}_AIS_{institution}_{model}_{experiment}.nc"
        ds = xr.Dataset(
            {variable: (("time", "y", "x"), np.random.rand(2, 4, 4).astype("f4"))},
            coords={
                "time": ("time", [0.0, 365.0], {"units": "days since 2015-01-01", "calendar": "noleap"}),
                "x": np.arange(4.0),
                "y": np.arange(4.0),
            },
            attrs=attrs,
        )
        if netcdf3:
            ds.to_netcdf(path, engine="scipy", format="NETCDF3_CLASSIC")
        else:
            ds.to_netcdf(path, engine="h5netcdf")
        url = f"file://{path}"
        self.urls.append(url)
        return url

    def files_df(self):
        """The file index of these files, with their local URLs."""
        records = [dict(ismip6_helper.parse_ismip6_path(url), url=url) for url in self.urls]
        return pd.DataFrame(records)


@pytest.fixture
def source_files(tmp_path, monkeypatch):
    from virtualize_ismip6 import virtualize_with_lithops_combine_variables as virt

    root = tmp_path / "englacial" / "ismip6"
    root.mkdir(parents=True)
    source = SourceFiles(root)
    # the NetCDF3 fallback downloads from SOURCE_BUCKET through obstore
    monkeypatch.setattr(virt, "SOURCE_BUCKET", source.bucket)
    monkeypatch.setattr(obstore.store, "from_url", lambda *args, **kwargs: obstore.store.LocalStore(prefix=str(root)))
    return source
