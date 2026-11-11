# Runtime support

The root `Test1_SynData.py`, `Test2_RealData.py`, and `Test3_AS_Warm.py`
files are the only public entrypoints. Modules are grouped by owner:

- `common/`: result writing, numeric thread setup, and ALM parameter selection.
- `synthetic/`: Test1 synthetic-data runner.
- `real/`: Test2 runner.
- `as_path/`: Test3 synthetic/real controllers and path adapters.

These modules are runtime support, not separate experiments.

The package intentionally does not ship development probes, old data-design
variants, plotting/LaTeX generators, or experiment results.
