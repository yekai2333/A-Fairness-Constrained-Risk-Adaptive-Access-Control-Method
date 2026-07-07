# Dataset placement

Datasets are intentionally not included in this repository.

Place the required files in the following paths, or update `config.yaml` if you use different paths.

## CASAS Smart Home

Expected directory:

```text
data/CASAS Smart Home/labeled/
```

Expected files:

```text
hh101.csv
tm001.csv
rw101.csv
mva001.csv
```

## UNSW-NB15

Expected directory:

```text
data/UNSW_NB15_CSV/
```

Expected files:

```text
UNSW_NB15_training-set.csv
UNSW_NB15_testing-set.csv
```

## LANL

Expected directory:

```text
data/LANL/
```

Expected files:

```text
auth_sample_2gb.txt
redteam.txt
```

If starting from the complete LANL `auth.txt`, use:

```bash
python experiments/revision/data_setup/sample_lanl_event_aware.py
```

The generated sample should be saved as:

```text
data/LANL/auth_sample_2gb.txt
```
