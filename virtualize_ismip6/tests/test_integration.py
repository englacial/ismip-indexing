"""Integration tests that exercise real cloud storage and Lithops Lambda invocations.

These require AWS credentials in the environment and a deployed Lithops runtime.
Run with: uv run python -m pytest tests/test_integration.py -v -m integration

To skip in CI unit-test jobs: uv run python -m pytest -m "not integration"
"""

import os
import uuid

import pytest
import icechunk
import zarr

# Skip entire module if AWS creds are not available
pytestmark = pytest.mark.integration

# Use a unique test prefix per run to avoid collisions and ease cleanup
TEST_PREFIX = f"test-integration-{uuid.uuid4().hex[:8]}"
BUCKET = "ismip6-icechunk"
REGION = "us-west-2"


def _print_lambda_cost(futures, test_name: str):
    """Print Lambda cost estimate to test output for monitoring."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from virtualize_with_lithops_combine_variables import compute_lambda_cost
    stats = compute_lambda_cost(futures)
    print(f"\n--- Lambda cost for {test_name} ---")
    print(f"  Invocations: {stats['num_invocations']}")
    print(f"  Total duration: {stats['total_duration_s']}s")
    print(f"  GB-seconds: {stats['total_gb_seconds']}")
    print(f"  Estimated cost: ${stats['lambda_cost_usd']:.4f}")


def _has_aws_credentials():
    """Check if AWS credentials are available via env or default chain."""
    try:
        import boto3
        sts = boto3.client("sts", region_name=REGION)
        sts.get_caller_identity()
        return True
    except Exception:
        return False


def _make_repo_kwargs(prefix: str) -> dict:
    """Create icechunk repo kwargs pointing at a test S3 prefix."""
    storage = icechunk.s3_storage(
        bucket=BUCKET,
        prefix=prefix,
        region=REGION,
        from_env=True,
    )
    config = icechunk.RepositoryConfig.default()
    source_bucket = "s3://us-west-2.opendata.source.coop/englacial/ismip6"
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(
            source_bucket + "/",
            store=icechunk.s3_store(region=REGION, anonymous=True)
        )
    )
    config.max_concurrent_requests = 10
    credentials = icechunk.containers_credentials({source_bucket + "/": None})
    return {
        "storage": storage,
        "config": config,
        "authorize_virtual_chunk_access": credentials,
    }


def _cleanup_prefix(prefix: str):
    """Delete all objects under a test prefix in S3."""
    import boto3
    s3 = boto3.client("s3", region_name=REGION)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        objects = page.get("Contents", [])
        if objects:
            s3.delete_objects(
                Bucket=BUCKET,
                Delete={"Objects": [{"Key": obj["Key"]} for obj in objects]},
            )


@pytest.fixture(scope="module", autouse=True)
def check_credentials():
    if not _has_aws_credentials():
        pytest.skip("AWS credentials not available")


@pytest.fixture(scope="module")
def test_prefix():
    """Provide a unique S3 prefix and clean up after the test module."""
    yield TEST_PREFIX
    _cleanup_prefix(TEST_PREFIX)


class TestIcechunkS3:
    """Test that we can create, write to, and read from an Icechunk repo on S3."""

    def test_create_repo(self, test_prefix):
        repo_kwargs = _make_repo_kwargs(test_prefix)
        repo = icechunk.Repository.open_or_create(**repo_kwargs)
        assert repo is not None

    def test_write_and_read_group(self, test_prefix):
        import numpy as np

        repo_kwargs = _make_repo_kwargs(test_prefix + "/write-read")
        repo = icechunk.Repository.open_or_create(**repo_kwargs)

        # Write a simple dataset
        session = repo.writable_session("main")
        store = session.store
        root = zarr.open(store, mode="w")
        root.create_group("test_group")
        root["test_group"].create_array("data", data=np.arange(10))
        session.commit("test write")

        # Read it back
        session2 = repo.readonly_session(branch="main")
        root2 = zarr.open(session2.store, mode="r")
        assert "test_group" in root2
        assert list(root2["test_group"]["data"][:]) == list(range(10))

    def test_parallel_writes_grouped_by_model(self, test_prefix):
        """Test the production write strategy: models in parallel, experiments sequential.

        This mirrors the actual pipeline where e.g. AWI_PISM1 and NCAR_CISM
        write concurrently, but experiments within each model (exp01, exp02, ...)
        are written sequentially to avoid icechunk rebase conflicts on shared
        parent group nodes.
        """
        import numpy as np
        from collections import defaultdict
        from concurrent.futures import ThreadPoolExecutor, as_completed

        repo_kwargs = _make_repo_kwargs(test_prefix + "/parallel-by-model")
        repo = icechunk.Repository.open_or_create(**repo_kwargs)

        # Simulate two models, each with multiple experiments
        batches = [
            {"model": "AWI_PISM1", "experiment": "exp01"},
            {"model": "AWI_PISM1", "experiment": "exp02"},
            {"model": "AWI_PISM1", "experiment": "exp03"},
            {"model": "NCAR_CISM", "experiment": "exp01"},
            {"model": "NCAR_CISM", "experiment": "exp02"},
            {"model": "NCAR_CISM", "experiment": "exp03"},
        ]

        # Group by model
        by_model = defaultdict(list)
        for b in batches:
            by_model[b["model"]].append(b)

        # Pre-create all model groups in one commit to avoid root conflicts
        session = repo.writable_session("main")
        store = session.store
        root = zarr.open(store, mode="a")
        for model_name in by_model:
            root.require_group(model_name)
        session.commit("Pre-create model groups")

        def write_model_group(model_batches):
            """Write all experiments for one model sequentially."""
            results = []
            for b in model_batches:
                path = f"{b['model']}/{b['experiment']}"
                session = repo.writable_session("main")
                store = session.store
                root = zarr.open(store, mode="a")
                grp = root.require_group(b["model"])
                grp.create_group(b["experiment"])
                grp[b["experiment"]].create_array("values", data=np.ones(5))
                commit_id = session.commit(
                    f"Added {path}",
                    rebase_with=icechunk.BasicConflictSolver(),
                    rebase_tries=20,
                )
                results.append({"path": path, "commit_id": commit_id})
            return results

        # Run models in parallel
        all_results = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                pool.submit(write_model_group, model_batches): model
                for model, model_batches in by_model.items()
            }
            for future in as_completed(futures):
                all_results.extend(future.result())

        assert len(all_results) == 6

        # Verify all groups exist
        session = repo.readonly_session(branch="main")
        root = zarr.open(session.store, mode="r")
        assert "AWI_PISM1" in root
        assert "NCAR_CISM" in root
        for exp in ["exp01", "exp02", "exp03"]:
            assert exp in root["AWI_PISM1"], f"Missing AWI_PISM1/{exp}"
            assert exp in root["NCAR_CISM"], f"Missing NCAR_CISM/{exp}"


class TestLithopsLambda:
    """Test that Lithops can invoke a function on AWS Lambda.

    NOTE: These tests require a deployed Lithops Lambda runtime built from the code
    under test. CI rebuilds and redeploys it before running them
    (.github/workflows/test.yml); to run them yourself, build, delete and deploy the
    runtime under your own AWS identity first (virtualize_ismip6/README.md,
    "Build and deploy the Lambda runtime"). Against a missing or stale runtime
    these tests fail.
    """

    def test_hello_function(self, test_prefix):
        """Verify Lithops can run a trivial function on Lambda."""
        import lithops

        def hello(x):
            return x * 2

        fexec = lithops.FunctionExecutor(config_file="virtualize_ismip6/lithops_aws.yaml")
        futures = fexec.map(hello, [21])
        result = fexec.get_result(futures)
        _print_lambda_cost(futures, "test_hello_function")
        fexec.clean()
        assert result == [42]

    def test_virtualize_single_batch(self, test_prefix):
        """Run the actual virtualization function on Lambda for one small batch."""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import virtualize_with_lithops_combine_variables as virt
        import lithops

        # A small batch: one model, one experiment, a few files
        batch = {
            "path": "AWI_PISM1/ctrl_proj_std",
            "experiment_id": "ctrl_proj_std",
            "institution_id": "AWI",
            "source_id": "PISM1",
            "urls": [
                "s3://us-west-2.opendata.source.coop/englacial/ismip6/Projection-AIS/AWI/PISM1/ctrl_proj_std/acabf_AIS_AWI_PISM1_ctrl_proj_std.nc",
                "s3://us-west-2.opendata.source.coop/englacial/ismip6/Projection-AIS/AWI/PISM1/ctrl_proj_std/lithk_AIS_AWI_PISM1_ctrl_proj_std.nc",
            ],
        }

        fexec = lithops.FunctionExecutor(config_file="virtualize_ismip6/lithops_aws.yaml")
        futures = fexec.map(virt.batch_virt_func, [{"batch": batch}])
        results = fexec.get_result(futures)
        _print_lambda_cost(futures, "test_virtualize_single_batch")
        fexec.clean()

        assert len(results) == 1
        r = results[0]
        assert r["success"] is True, f"Virtualization failed: {r.get('error', 'unknown')}"
        assert r["batch"]["path"] == "AWI_PISM1/ctrl_proj_std"
        vds = r["virtual_dataset"]
        # Should have the variables we requested
        assert "acabf" in vds or "lithk" in vds

    def test_virtualize_and_write_to_icechunk(self, test_prefix):
        """End-to-end: virtualize on Lambda, write to S3 Icechunk, read back."""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import virtualize_with_lithops_combine_variables as virt
        import lithops

        batch = {
            "path": "AWI_PISM1/ctrl_proj_std",
            "experiment_id": "ctrl_proj_std",
            "institution_id": "AWI",
            "source_id": "PISM1",
            "urls": [
                "s3://us-west-2.opendata.source.coop/englacial/ismip6/Projection-AIS/AWI/PISM1/ctrl_proj_std/acabf_AIS_AWI_PISM1_ctrl_proj_std.nc",
            ],
        }

        # Virtualize on Lambda
        fexec = lithops.FunctionExecutor(config_file="virtualize_ismip6/lithops_aws.yaml")
        futures = fexec.map(virt.batch_virt_func, [{"batch": batch}])
        results = fexec.get_result(futures)
        _print_lambda_cost(futures, "test_virtualize_and_write_to_icechunk")
        fexec.clean()

        assert results[0]["success"], f"Virtualization failed: {results[0].get('error', 'unknown')}"
        vds = results[0]["virtual_dataset"]

        # Write to Icechunk on S3
        write_prefix = test_prefix + "/e2e-write"
        repo_kwargs = _make_repo_kwargs(write_prefix)
        repo = icechunk.Repository.open_or_create(**repo_kwargs)
        write_result = virt.batch_write_func(batch, vds, repo)
        assert write_result["success"], f"Write failed: {write_result.get('error')}"

        # Read back
        session = repo.readonly_session(branch="main")
        root = zarr.open(session.store, mode="r")
        assert "AWI_PISM1" in root
        assert "ctrl_proj_std" in root["AWI_PISM1"]

        # Verify time encoding was normalized
        time_arr = root["AWI_PISM1/ctrl_proj_std/time"]
        assert time_arr.attrs["units"] == "days since 2000-01-01", \
            f"Expected normalized time units, got: {time_arr.attrs.get('units')}"
        assert time_arr.attrs["calendar"] == "proleptic_gregorian", \
            f"Expected proleptic_gregorian calendar, got: {time_arr.attrs.get('calendar')}"

    def test_virtualize_netcdf3_on_lambda(self, test_prefix):
        """Virtualize a real NetCDF3 file (SICOPOLIS1) on Lambda via the kerchunk bypass.

        This catches obstore/LocalStore failures that only manifest in Lambda's
        async runtime. Uses two files from ILTS_PIK_SICOPOLIS1/hist_std which
        are known NetCDF3 format.
        """
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import virtualize_with_lithops_combine_variables as virt
        from virtualizarr.manifests import ManifestArray
        import lithops

        batch = {
            "path": "ILTS_PIK_SICOPOLIS1/hist_std",
            "experiment_id": "hist_std",
            "institution_id": "ILTS_PIK",
            "source_id": "SICOPOLIS1",
            "urls": [
                "s3://us-west-2.opendata.source.coop/englacial/ismip6/Projection-AIS/ILTS_PIK/SICOPOLIS1/hist_std/acabf_AIS_ILTS_PIK_SICOPOLIS_hist_std.nc",
                "s3://us-west-2.opendata.source.coop/englacial/ismip6/Projection-AIS/ILTS_PIK/SICOPOLIS1/hist_std/lithk_AIS_ILTS_PIK_SICOPOLIS_hist_std.nc",
            ],
            "bin_time": True,
        }

        fexec = lithops.FunctionExecutor(config_file="virtualize_ismip6/lithops_aws.yaml")
        futures = fexec.map(virt.batch_virt_func, [{"batch": batch}])
        results = fexec.get_result(futures)
        _print_lambda_cost(futures, "test_virtualize_netcdf3_on_lambda")
        fexec.clean()

        assert len(results) == 1
        r = results[0]
        assert r["success"] is True, f"NetCDF3 virtualization failed: {r.get('error', 'unknown')}"

        vds = r["virtual_dataset"]
        # Should have the data variables we requested
        assert "acabf" in vds or "lithk" in vds, f"Missing data vars, got: {list(vds.data_vars)}"

        # Data vars should be virtual (ManifestArray), not loaded
        for var_name in ["acabf", "lithk"]:
            if var_name in vds.data_vars:
                assert isinstance(vds[var_name].data, ManifestArray), \
                    f"{var_name} should be ManifestArray, got {type(vds[var_name].data)}"

        # Manifest paths should point to S3, not file:///tmp
        for var_name in vds.data_vars:
            if not isinstance(vds[var_name].data, ManifestArray):
                continue
            entry = list(vds[var_name].data.manifest.values())[0]
            assert entry["path"].startswith("s3://"), \
                f"Manifest path not rewritten to S3: {entry['path']}"
            assert "/tmp/" not in entry["path"], \
                f"Manifest path still references /tmp: {entry['path']}"

        # Coords should be real numpy arrays (loaded via scipy), not virtual
        for coord in ["time", "x", "y"]:
            if coord in vds.coords:
                assert not isinstance(vds[coord].data, ManifestArray), \
                    f"Coord {coord} should be loaded, not ManifestArray"
