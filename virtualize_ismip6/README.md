# ISMIP6 virtualization pipeline

This directory builds and maintains the virtual [Icechunk](https://icechunk.io/) store of
the ISMIP6 Antarctic model outputs. The store holds references to byte ranges in the
source NetCDF files on source.coop; the model output itself is not copied.

## The store

### Locations

| What | Where |
|---|---|
| Source NetCDF files | `s3://us-west-2.opendata.source.coop/englacial/ismip6/` |
| Store (current), Icechunk format v2 | `s3://us-west-2.opendata.source.coop/englacial/ismip6/icechunk-ais-v2/` |
| Store, Icechunk format v1 (deprecated) | `s3://us-west-2.opendata.source.coop/englacial/ismip6/icechunk-ais/` |

All are publicly readable with anonymous S3 access in region `us-west-2`.

The v1 store was written with icechunk 1.x. The pipeline now pins icechunk 2.3, which
writes format v2. A v2 repository cannot be read by icechunk 1.x or by older JavaScript
readers, so the v1 store was not upgraded in place: the v2 store was built beside it.

The v2 store is the one the pipeline writes by default and the one the notebooks and
examples read. The v1 store is no longer updated (it lacks the source-file attributes,
for instance); it stays in place because the
[ismip-viewer](https://github.com/englacial/ismip-viewer) still reads it.

### Layout

One Icechunk repository with three top-level groups:

```
combined/{institution}_{model_name}/{experiment}/   # all variables, time binned to years
state/{institution}_{model_name}/{experiment}/      # state variables only, native time
flux/{institution}_{model_name}/{experiment}/       # flux variables only, native time
```

| Store type | Time handling | Variables |
|---|---|---|
| `combined` | Binned to Jan 1 of each year | All |
| `state` | As in the source files | State variables: `lithk`, `orog`, `base`, ... |
| `flux` | As in the source files | Flux variables: `acabf`, `dlithkdt`, ... |

State variables are sampled on Jan 1 and flux variables on Jul 1. `combined` bins both
to the year so they share one time axis; `state` and `flux` keep the original times.

Each experiment group holds its variables as Zarr arrays plus the coordinate arrays
(`time`, `x`, `y`). Data variables are virtual references into the source files;
coordinate arrays are stored in the repository itself.

### Attributes the pipeline adds

- **CRS pointers:** `grid_mapping` on every (y, x) variable and on the group, and the
  projection variable listed in the group's `coordinates`
  (`ismip6_helper.grid_utils.ensure_grid_mapping`).
- **`omitted_variables`** (group): variables whose files were read but left out of the
  merge because their time axis could not be reconciled with the group's.
- **`ignore_value`, `valid_min`, `valid_max`** (variables): written by the annotation
  pass, see [step 5](#how-the-pipeline-works).
- **Source-file attributes** (group): the global attributes of the NetCDF files the
  group is built from, such as `institution`, `contact`, `references`, `source`,
  `comment` and `Conventions` (`ismip6_helper.dataset_attrs.combine_source_attrs`).
  - A key is kept when every file that carries it has the same value. A key whose
    values differ between the files is dropped; this happens for per-file keys such as
    `Variable` in some ISSM files and `history` in the SICOPOLIS files. A key present in
    only some files is kept if those agree.
  - Keys starting with `_` (`_NCProperties`) are left out, and the attributes above are
    never taken from a file.
  - Nothing is filled in: a group whose files lack `institution` or `contact`
    (CPOM/BISICLES, for example) has none.
  - `state` and `flux` groups are built from fewer files than `combined`, so a key can
    survive there and be dropped in `combined`.
- **`title`** (group): written by the pipeline, e.g.
  `ISMIP6 Antarctic ice sheet projections: JPL1 ISSM exp05`. The ISMIP6 template title
  in the Antarctic files reads "ISMIP6 Projections Greenland model output", so the
  source title is kept under `source_title` instead.

### Reading the store

```python
import icechunk
import xarray as xr

SOURCE_BUCKET = "s3://us-west-2.opendata.source.coop/englacial/ismip6"

storage = icechunk.s3_storage(
    bucket="us-west-2.opendata.source.coop",
    prefix="englacial/ismip6/icechunk-ais-v2",
    region="us-west-2",
    anonymous=True,
)
config = icechunk.RepositoryConfig.default()
config.set_virtual_chunk_container(
    icechunk.VirtualChunkContainer(
        SOURCE_BUCKET + "/",
        store=icechunk.s3_store(region="us-west-2", anonymous=True),
    )
)
credentials = icechunk.containers_credentials(
    {SOURCE_BUCKET + "/": icechunk.s3_anonymous_credentials()}
)
repo = icechunk.Repository.open(
    storage=storage, config=config, authorize_virtual_chunk_access=credentials
)
session = repo.readonly_session(branch="main")
ds = xr.open_zarr(session.store, group="combined/AWI_PISM1/exp05", consolidated=False)
```

See also [`notebooks/`](../notebooks/).

## How the pipeline works

The work is split between two places:

- **Workers on AWS Lambda**, started through [Lithops](https://lithops-cloud.github.io/).
  Each invocation reads the headers of one group's source files and returns a virtual
  dataset. The Lambda image contains no icechunk.
- **A driver on your machine** (`virtualize_with_lithops_combine_variables.py`). It
  starts the workers, collects their results and writes every commit to the store.

Steps:

1. **Index.** List the source bucket to find all NetCDF files. The index is cached
   locally as a Parquet file.
2. **Group and filter.** Files are grouped by (institution, model, experiment); each
   group is one batch. For `state` and `flux`, only variables of that type are kept.
   Files matching `skip_list.txt` are dropped.
3. **Virtualize (on Lambda).** For each batch:
   - Open each file with VirtualiZarr (`HDFParser`); NetCDF3 files fall back to a
     download and kerchunk.
   - Load the small coordinate variables; keep data variables as references.
   - Fix and normalize the time encoding; for `combined`, bin time to the year.
   - Correct the grid coordinates.
   - Merge the batch: rechunk to one chunk per time step, compute the union time axis,
     and pad each variable to it (missing steps read as NaN).
   - Add the CRS pointers and the source files' global attributes.
4. **Write.** The driver writes each batch to its group and commits. Models are written
   in parallel; experiments within a model are written one after another. Conflicting
   commits are rebased automatically.
5. **Annotate.** A separate pass reads the corner pixels of each spatial array (ocean on
   the Antarctic grid). If they share one value, it is recorded as `ignore_value`, with
   `valid_min`/`valid_max` when that value lies outside the data range. Models fill the
   area outside the ice sheet with literal zeros, which this marks.

### Reruns and incremental updates

A rerun only processes groups that are missing variables, so an interrupted build can
simply be started again, and a rerun of a complete store does nothing.

- A group with missing variables is rebuilt whole from its full file list and replaces
  the old group in a single commit.
- Variables listed in `omitted_variables` and files on the skip list do not count as
  missing.
- A rebuilt group loses its `ignore_value` annotations; run `--annotate-only` afterwards.

### Version coupling

The Lambda workers send virtual datasets back to the driver by pickle. The image
(`requirements-lithops.txt`) must therefore carry the same VirtualiZarr, zarr and xarray
versions as the driver environment (`pyproject.toml` / `uv.lock`), and both must run
Python 3.12. After changing any of these, or anything in `ismip6_helper/`, rebuild the
Lambda runtime ([below](#5-build-and-deploy-the-lambda-runtime)).

## Running the pipeline

### Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/). `pyproject.toml` pins
  `requires-python = "==3.12.*"` because Lithops requires the local Python to match the
  Lambda image.
  ```bash
  uv python install 3.12
  uv sync --extra dev
  ```
- AWS credentials for the account that hosts the Lambda runtime
  (`aws sts get-caller-identity` should work).
- The Lambda runtime deployed in that account (see [One-time AWS setup](#one-time-aws-setup)).
- Write credentials for source.coop in `sc_creds.json` (next section).

### source.coop write credentials

The store lives in the `englacial` account on source.coop, not in the AWS account that
runs Lambda. Writing to it needs temporary keys copied from source.coop into a JSON file
(`sc_creds.json` is in `.gitignore`; never commit it):

```json
{
  "aws_access_key_id": "...",
  "aws_secret_access_key": "...",
  "aws_session_token": "...",
  "endpoint_url": "https://data.source.coop",
  "region_name": "us-east-1"
}
```

- With `endpoint_url` present, the pipeline writes through the source.coop proxy, where
  the bucket is the account name (`englacial`) and the key starts with the repository
  name. Without it, the keys are used directly against the S3 bucket.
- The keys are short-lived (about an hour) and the script reads the file once per store
  type. If they expire mid-run, writes start failing: put fresh keys in the file and
  start the same command again; it picks up where it stopped.

### Commands

```bash
# Build all three store types (combined, state, flux), one after another
uv run python virtualize_ismip6/virtualize_with_lithops_combine_variables.py \
    --config virtualize_ismip6/lithops_aws.yaml \
    --write-creds sc_creds.json \
    --store-prefix englacial/ismip6/icechunk-ais-v2

# One store type only
uv run python virtualize_ismip6/virtualize_with_lithops_combine_variables.py \
    --config virtualize_ismip6/lithops_aws.yaml \
    --write-creds sc_creds.json \
    --store-prefix englacial/ismip6/icechunk-ais-v2 \
    --store-type flux

# Annotation pass only (after a build, with fresh credentials)
uv run python virtualize_ismip6/virtualize_with_lithops_combine_variables.py \
    --config virtualize_ismip6/lithops_aws.yaml \
    --write-creds sc_creds.json \
    --store-prefix englacial/ismip6/icechunk-ais-v2 \
    --annotate-only
```

`--store-prefix` selects the repository. It is spelled out above so the target is
visible; without it the script uses the same v2 prefix. A prefix that does not exist yet
is created as a new repository.

Other options (`--help` lists all):

| Option | Effect |
|---|---|
| `--test-model NAME`, `--test-experiment NAME` | Restrict the run to one model and/or experiment |
| `--sequential-writes` | Write batches one at a time instead of in parallel |
| `--local-storage` | Write to `test-output/test_icechunk` on disk instead of source.coop |
| `--local-execution` | Run the workers on this machine instead of Lambda |

At the end of a run the script prints the number of Lambda invocations, their total
duration and an estimated cost.

### Trying it locally first

No AWS account, Lambda runtime or write credentials needed; the source files are read
anonymously:

```bash
uv run python virtualize_ismip6/virtualize_with_lithops_combine_variables.py \
    --config virtualize_ismip6/lithops_local.yaml \
    --local-storage --local-execution \
    --test-model PISM1 --test-experiment ctrl_proj_std
```

The result is a local Icechunk repository in `test-output/test_icechunk`.
`compare_local_remote_store.py` compares such a store with the public one.

### Tests

```bash
# Unit tests (no cloud access)
uv run python -m pytest ismip6_helper/tests/ virtualize_ismip6/tests/ -v -m "not integration"

# Build local stores and compare them with the public store (about 20 minutes)
uv run python -m pytest virtualize_ismip6/tests/test_build_and_compare.py -v -m integration

# Lambda and S3 integration tests (needs AWS credentials and the deployed runtime)
uv run python -m pytest virtualize_ismip6/tests/test_integration.py -v -s -m integration
```

## One-time AWS setup

These steps create what the Lambda workers need in an AWS account. They are done once
per account; the existing deployment is in the `us-west-2` region.

You also need Podman or Docker on the machine that builds the image (Lithops detects
either).

### 1. Execution role for the Lambda function

```bash
export AWS_REGION=us-west-2

aws iam create-role \
    --role-name lithops-ismip6-executor \
    --assume-role-policy-document '{
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole"
        }]
    }' \
    --tags Key=project,Value=ismip6-indexing

# CloudWatch logging
aws iam attach-role-policy \
    --role-name lithops-ismip6-executor \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
```

### 2. Bucket for Lithops job data

Lithops passes function payloads and results through an S3 bucket. `lithops_aws.yaml`
names it `ismip6-icechunk`. The integration tests also create their throwaway
repositories there. The public store is not in this bucket, but stores from earlier
builds (before the move to source.coop) were written there.

```bash
aws s3api create-bucket \
    --bucket ismip6-icechunk \
    --region $AWS_REGION \
    --create-bucket-configuration LocationConstraint=$AWS_REGION

aws s3api put-bucket-tagging \
    --bucket ismip6-icechunk \
    --tagging 'TagSet=[{Key=project,Value=ismip6-indexing}]'
```

### 3. Give the execution role access to the bucket

```bash
aws iam put-role-policy \
    --role-name lithops-ismip6-executor \
    --policy-name ismip6-s3-access \
    --policy-document '{
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Action": ["s3:*"],
            "Resource": [
                "arn:aws:s3:::ismip6-icechunk",
                "arn:aws:s3:::ismip6-icechunk/*"
            ]
        }]
    }'
```

### 4. Lithops configuration

`virtualize_ismip6/lithops_aws.yaml` is committed with the existing account's role ARN:

```yaml
lithops:
    backend: aws_lambda
    storage: aws_s3
    data_limit: False

aws:
    region: us-west-2

aws_lambda:
    execution_role: arn:aws:iam::429435741471:role/lithops-ismip6-executor
    runtime_memory: 2048
    runtime_timeout: 500
    runtime: ismip6-icechunk
    architecture: x86_64

aws_s3:
    storage_bucket: ismip6-icechunk
    region: us-west-2
```

- For a different account, copy it to `virtualize_ismip6/lithops_aws.local.yaml` (in
  `.gitignore`), change the account ID, and pass that file to `--config` / `-c`.
- No access keys go in this file. Lithops uses the normal AWS credential chain
  (environment variables, `~/.aws/credentials`, or an assumed role).
- 2048 MB gives the function a full vCPU (Lambda allocates CPU in proportion to memory;
  one full vCPU starts at 1769 MB).

### 5. Build and deploy the Lambda runtime

```bash
# Build the image from Dockerfile.lithops and push it to the account's registry (ECR)
uv run lithops runtime build -f Dockerfile.lithops ismip6-icechunk -c virtualize_ismip6/lithops_aws.yaml

# Create the Lambda function from that image
uv run lithops runtime deploy ismip6-icechunk -c virtualize_ismip6/lithops_aws.yaml

# Check that it runs
uv run lithops hello -c virtualize_ismip6/lithops_aws.yaml
```

Expected output of the last command: `Hello <username>! Lithops is working as expected :)`

Whenever `ismip6_helper/`, `requirements-lithops.txt` or `Dockerfile.lithops` changes,
rebuild, **delete the existing function**, then deploy. Deploying over an existing
function does nothing: Lithops reports success and the function keeps its old image.

```bash
uv run lithops runtime build -f Dockerfile.lithops ismip6-icechunk -c virtualize_ismip6/lithops_aws.yaml
uv run lithops runtime delete ismip6-icechunk -c virtualize_ismip6/lithops_aws.yaml
uv run lithops runtime deploy ismip6-icechunk -c virtualize_ismip6/lithops_aws.yaml
```

What the build does:

1. Writes `lithops_lambda.zip` (the Lithops worker code and `entry_point.py`) into the
   working directory.
2. Builds `Dockerfile.lithops` with Podman or Docker. The Dockerfile starts from
   `public.ecr.aws/lambda/python:3.12`, installs `requirements-lithops.txt` and
   `ismip6_helper`, then copies and unpacks the zip and sets
   `CMD ["entry_point.lambda_handler"]`.
3. Creates the ECR repository if needed (`lithops_v<version>_<suffix>/ismip6-icechunk`)
   and pushes the image. Lithops always calls `ecr:CreateRepository`, even when the
   repository exists.

The `<suffix>` in the ECR repository and in the function name
(`lithops-worker-<suffix>-...`) is the last four characters of the caller's AWS user or
role ID. Each identity therefore gets its own image and function: the runtime CI builds
under its role is not the one you use when running the pipeline under your own user, so
build and deploy under the identity that will run the pipeline.

A container image is used because the scientific Python stack is too large for a zipped
Lambda function (250 MB limit).

The identity that builds and deploys needs permission to push to the `lithops_*` ECR
repositories, manage the `lithops-worker-*` functions, pass `lithops-ismip6-executor`
to Lambda, and use the `ismip6-icechunk` bucket. `github-oidc.yaml` lists the exact
actions.

### 6. Optional: billing alarm

Billing metrics exist only in `us-east-1` and require "Receive Billing Alerts" to be
enabled in the account's billing preferences. Replace the SNS topic with one you have
created and subscribed to.

```bash
aws cloudwatch put-metric-alarm \
    --region us-east-1 \
    --alarm-name ismip6-cost-alarm \
    --alarm-description 'Alert when estimated charges exceed 50 USD' \
    --namespace AWS/Billing \
    --metric-name EstimatedCharges \
    --dimensions Name=Currency,Value=USD \
    --statistic Maximum \
    --period 21600 \
    --threshold 50 \
    --comparison-operator GreaterThanThreshold \
    --evaluation-periods 1 \
    --alarm-actions <your-sns-topic-arn>
```

## Continuous integration

`.github/workflows/test.yml` runs on every push to `main` and every pull request:

- **`unit-tests`:** no cloud access.
- **`integration-tests`:**
  1. Builds and pushes the Lambda image, so it contains the current `ismip6_helper`.
  2. Deletes and redeploys the Lambda function.
  3. Runs `tests/test_integration.py`: invokes the function on a few source files and
     writes small repositories under `test-integration-<random>/` in the
     `ismip6-icechunk` bucket, deleting them afterwards.

CI never writes to source.coop.

### AWS access for CI

The integration job gets AWS access in one of two ways:

- **OIDC role (preferred).** If the repository variable `ISMIP6_TESTS_ROLE_ARN` is set,
  the job assumes that role using GitHub's identity token. No keys are stored.
- **Encrypted user keys (fallback).** Otherwise it decrypts
  `.github/encrypted/aws-credentials.enc.env` with the `SOPS_AGE_KEY` secret. That
  user needs the same permissions as the role.

To set up the role (once, by an administrator of the AWS account):

```bash
# 1. Create the role
aws cloudformation deploy --region us-west-2 \
    --stack-name ismip6-virtualize-github \
    --template-file virtualize_ismip6/github-oidc.yaml \
    --capabilities CAPABILITY_NAMED_IAM

# 2. Read its ARN
aws cloudformation describe-stacks --region us-west-2 \
    --stack-name ismip6-virtualize-github \
    --query "Stacks[0].Outputs[?OutputKey=='RoleArn'].OutputValue" --output text

# 3. Store it as a repository variable
gh variable set ISMIP6_TESTS_ROLE_ARN --repo englacial/ismip-indexing --body "<the ARN>"
```

- The template assumes the account already has the
  `token.actions.githubusercontent.com` identity provider. In an account without it,
  add `--parameter-overrides CreateProvider=true` to step 1.
- The role (`ismip6-virtualize-github-tests`) can be assumed only by workflows of this
  repository. It can push to the `lithops_*` ECR repositories, manage and invoke the
  `lithops-worker-*` functions, pass `lithops-ismip6-executor` to Lambda, and read and
  write the `ismip6-icechunk` bucket.

## Maintenance scripts

One-off fixes applied to a store that is already built. Each has a `--dry-run`. The
last three predate the v2 store, so read the script's docstring and check which store
it points at before use.

| Script | What it did |
|---|---|
| `add_source_attrs_existing_store.py` | Adds the source files' global attributes and the `title` to every group of the v2 store ([usage](#adding-source-attributes-to-a-built-store)). A fresh build writes them itself. |
| `fix_crs_existing_store.py` | Added the CRS pointers to the v1 store on source.coop (2026-11-20). A fresh build writes them itself. |
| `normalize_time_existing_store.py` | Re-encoded every group's time axis to one epoch and calendar, in a single commit. Points at an earlier store in the `ismip6-icechunk` bucket. |
| `rechunk_existing_store.py` | Split contiguous uncompressed arrays into one virtual chunk per time step, in a single commit. Points at an earlier store in the `ismip6-icechunk` bucket. |

### Adding source attributes to a built store

`add_source_attrs_existing_store.py` gives a store built before the pipeline passed the
source attributes through the same group attributes a fresh build writes. It only adds
group attributes: attributes a group already has, array metadata and chunk references
are not changed. It works on a side branch, and `main` moves in a separate step:

```bash
# 1. Read-only report; anonymous access, nothing is written
uv run python -m virtualize_ismip6.add_source_attrs_existing_store --dry-run

# 2. One commit on a side branch (created from main if it does not exist)
uv run python -m virtualize_ismip6.add_source_attrs_existing_store --apply \
    --branch retrofit-source-attrs --write-creds sc_creds.json

# 3. After checking the branch: move main to it and delete the branch
uv run python -m virtualize_ismip6.add_source_attrs_existing_store --promote \
    --branch retrofit-source-attrs --write-creds sc_creds.json
```

- For each group it takes the files the build would open (file index, skip list,
  state/flux variable filter) and reads only their global attributes: about 10,000
  files, which took 20 minutes. The values are cached in `.cache/ismip6_source_attrs.json`
  (`--attrs-cache`), so `--apply` reuses what the dry run read. Delete the file to read
  the source again.
- The report gives, per store type, the number of groups that get new attributes, the
  groups left without `institution` or `contact`, and the keys dropped because the
  files of a group disagree. `--report FILE` also writes every group's attributes as
  JSON.
- `--apply` refuses `--branch main`, and writes nothing if a source file could not be
  read. Run it again: a second run finds nothing to add and makes no commit.
- `--promote` moves `main` only if every commit the branch has ahead of `main` was made
  by this script, that is, if `main` is still at the snapshot the branch was created
  from. To undo a promotion, reset `main` to the snapshot it prints.
- The commit carries the metadata `script`, `ismip_indexing_git_sha`, `groups_changed`
  and `date`.
- `--store-prefix` selects another repository (default
  `englacial/ismip6/icechunk-ais-v2`); `--local-storage PATH` runs against a local
  repository, such as `test-output/test_icechunk` from a
  [local build](#trying-it-locally-first).

## Store changelog

Changes to the public v2 store (`englacial/ismip6/icechunk-ais-v2`), oldest first. The
last column says whether a store built from scratch with the current code already
includes the change.

| Date | `main` snapshot after | What | Script | PR | In a fresh build |
|---|---|---|---|---|---|
| 2026-12-01 | `9X199Q75BMHC8RXZ50XG` | Initial build: `combined`, `state` and `flux`, with the annotation pass | `virtualize_with_lithops_combine_variables.py` | | yes |
| 2026-12-04 | `J7ZPDPKCCV0N61XVQHRG` | Source-file global attributes and `title` added to every group (1,317 groups, one commit) | `add_source_attrs_existing_store.py` | #17 | yes |

## Troubleshooting

**`AccessDeniedException ... not authorized to perform: ecr:CreateRepository`** during
`lithops runtime build`: the identity lacks the build permissions, even if the
repository already exists. In CI, set up the OIDC role
([above](#aws-access-for-ci)). The workflow builds before it deletes the old runtime, so
a refused push leaves the deployed function in place.

**Lambda runs old code after a rebuild** (for example `module 'ismip6_helper' has no
attribute ...`): the function was not replaced. `lithops runtime deploy` treats a
function that already exists as success and keeps its old image, so the old function has
to be deleted first with `lithops runtime delete`. That command needs `lambda:ListTags`
(it finds the runtime by the function's tags); check that it did not fail.

**`exit status 142` on deploy:** the function cannot import its entry point. Check that
`Dockerfile.lithops` copies and unpacks `lithops_lambda.zip` and sets
`CMD ["entry_point.lambda_handler"]`.

**`403 Forbidden` / `HeadBucket` errors in the Lambda logs:** the execution role lacks
access to the bucket Lithops is using. Find the bucket and the function's logs with:

```bash
aws s3api list-buckets --query 'Buckets[?contains(Name, `lithops`) || contains(Name, `ismip6`)].Name'
aws lambda list-functions --region us-west-2 --query 'Functions[?starts_with(FunctionName, `lithops-worker`)].FunctionName'
aws logs tail /aws/lambda/<function-name> --region us-west-2
```

**`... is running Python 3.12 and it is not compatible with the local Python version`:**
recreate the environment with Python 3.12 (`uv python install 3.12 && uv sync --extra dev`).

**`docker: command not found` during the build:** install Podman or Docker. With Podman,
Lithops adds `--format docker --remove-signatures` to the push itself.

**Lambda rejects the image built in GitHub Actions:** Docker buildx attaches provenance
data that turns the image into a manifest list, which Lambda does not accept. The
workflow sets `BUILDX_NO_DEFAULT_ATTESTATIONS=1` to prevent this.

## Legacy: Google Cloud

The pipeline first ran on Google Cloud Functions with the store in a GCS bucket. It
moved to AWS because GCS rate-limits repeated updates of a single object, and every
Icechunk commit updates the same branch pointer; that forced the writes to run one at a
time and made a full build take about six hours.

`lithops_gcp.yaml` and the `gcp` code paths in the script remain but are not maintained.
The old setup notes are in the git history: `virtualize_ismip6/CLOUD_SETUP.md` before
this file replaced it.
