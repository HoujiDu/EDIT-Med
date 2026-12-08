# Data directory

This directory holds the locally prepared benchmark data. Obtain MIMIC-III and MIMIC-IV through PhysioNet credentialed access under their data use agreements, create `configs/preprocessing.json`, and generate the benchmark files with:

```bash
python preprocessing/run_pipeline.py all --config configs/preprocessing.json
```

Git ignores everything in this directory except this README.
