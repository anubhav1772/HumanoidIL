# HumanoidIL — BC dataset preparation

Requires the v2 dataset analysis modules (`humanoid_il/dataset/statistics.py` and `diagnostics.py`), NumPy, Matplotlib and PyTorch. Copy the supplied Python files into the corresponding repository paths. No simulator is launched. From repository root:

```bash
python -m unittest discover -s tests -p 'test_dataset_preprocessing.py' -v
df -h datasets
python -m humanoid_il.scripts.prepare_dataset \
    --dataset-root datasets/expert \
    --manifest outputs/dataset_analysis/g1_expert_v2/review_manifest.json \
    --output datasets/processed/g1_expert_v1 \
    --approve-train-episode 3774 \
    --reason 'Progressive raw expert action divergence; eight actions exceed 100; non-timeout termination after 12 steps.'
```

If v2 has not been run, generate its report first. Approve only an episode that was reviewed. The manifest must describe all three splits and match their run IDs, expert checkpoint identities and scanned episode/action audit. No validation/test exclusions, no silent clipping. The program stops if retained raw actions exceed the manifest threshold. The raw input directory is never written to; a new output directory is required. The manifest is copied with the explicit approval and reason. Exact retained/raw moments are computed in a second pass. Source metadata hashes plus shard sizes and modification timestamps record provenance; these are not cryptographic hashes of all data bytes. Run against immutable source shards. A failed export cleans its temporary directory except in cases such as forced process kill or power loss; inspect any hidden `.g1_expert_v1.*` directory before deleting it.

The three splits require about 19.9 GiB additional disk space, plus a small margin. The program checks free space, not remote storage quotas. The largest NPZ observation array for the current train split is about 414 MiB; the full dataset is not loaded at once. Mapped writes use OS page cache. The NumPy loader maps read-only files per worker and copies rows into tensors. Random access throughput depends on storage and RAM. The loader supports reproducible uniformly sampled nested subsets, not episode-level stratification.

## Expected output

`datasets/processed/g1_expert_v1/` contains `metadata.json`, `exclusion_manifest.json`, `normalization.npz`, `report.html`, and each split folder with `observations.npy`, `expert_actions.npy`, trajectory fields, `source_row.npy`, `metadata.json` and `statistics.json`. `source_row` is the zero-based row in the concatenation of numerically ordered raw shards; it is not a processed-row index. Excluded rows make the processed dataset no longer a rectangular time-by-environment array. For temporal processing group by episode ID and step. Run IDs namespace episodes across splits. Validation and test arrays are copied exactly. The `normalization.npz` population mean/variance use retained training rows only; apply at model input, not in the dataset loader.

Expected counts: train 4,095,988, validation 512,000, test 256,000. The actual counts are verified by the program, not assumed. Review `report.html` (exact raw vs retained extrema, standard deviations and count comparisons) before BC. This is an audit, not a full repeat of the raw diagnostic report; no recomputed percentiles, coverage, temporal spectra or physical tracking metrics.

## Loader smoke test

```python
from torch.utils.data import DataLoader
from humanoid_il.dataset.expert_dataset import ExpertDataset

train = ExpertDataset('datasets/processed/g1_expert_v1/train', max_samples=102400, seed=42)
loader = DataLoader(train, batch_size=4096, shuffle=True, num_workers=0)
obs, action = next(iter(loader))
print(obs.shape, action.shape, obs.dtype, action.dtype)
```

Start with `num_workers=0`, benchmark 2 and 4 later; use the same subset seed across size ablations. The loader returns raw stored observations and expert actions, without normalization or device transfer. Hold out test data from model selection.
