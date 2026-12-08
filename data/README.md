# Data directory

This repository does not distribute MIMIC-III, MIMIC-IV, source data, mapped patient records, prescription data, processed caches, or trained checkpoints. Access the datasets under their applicable credentialing and data use agreements. Derived outputs are ignored by Git.

After creating `configs/preprocessing.json`, generate the benchmark files using `python preprocessing/run_pipeline.py all --config configs/preprocessing.json`.
