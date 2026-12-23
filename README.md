# Round robin for explanation methods

The round robin estimates the effect of every input of a data set on an outcome. Reference materials with known effect curves are generated from the data, and the errors of 17 explanation methods on the materials determine a combined curve and its uncertainty band.

The repository contains the code of the experiments. The data sets are downloaded from OpenML when they are first used, and the results are written to the folder `results/`.

## Requirements

- Linux, Python 3.13, and the GCC compiler (version 13.3 was used)
- Python packages in the versions listed in `requirements.txt`
- One processor core and about 2 GB of memory

## Installation

```bash
pip install -r requirements.txt
```

The two C files are compiled when they are first used.

## Example

```python
import numpy as np
from round_robin import RoundRobin

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 4))                                # inputs
y = np.sin(X[:, 0]) + X[:, 1] ** 2 + rng.normal(size=300)    # outcome

model = RoundRobin(X, y, W=40)                               # 40 reference materials
result = model.run()

model.b.grid             # 15 values of each input
result["curve"]          # certified curves, in standard deviations of the outcome
result["half"][0.95]     # half width of the 95% band for single points
result["weights"]        # weights of the laboratories in model.names
result["material_error"] # errors of the laboratories on the reference materials
```

The example takes less than one minute.

## Files

| File | Contents |
|---|---|
| `round_robin.py` | Similarity and evidence weights, laboratory weights, shrinkage, and calibration of the band |
| `reference_materials.py` | The six producers and the generation of the reference materials |
| `laboratories.py` | The 17 explanation methods |
| `comparators.py` | The 12 other methods and the eight other bands |
| `tree_models.py`, `tree_models.c` | Gradient boosting and random forests |
| `neural_network.py`, `neural_network.c` | Neural networks |
| `datasets.py` | Public data sets from OpenML |
| `partly_simulated.py`, `known_laws.py`, `real_outcomes.py` | Cases of the three evaluations |
| `run_evaluation.py` | Evaluations, and analyses of noise and sample size |
| `run_additional.py`, `component_analysis.py` | Bands for whole curves and further analyses |
| `case_study.py` | Temperature and the use of shared bicycles |
| `analysis.py`, `summarize.py`, `summarize_additional.py` | Evaluation measures, statistical tests, and summaries |

## Experiments

```bash
python run_evaluation.py partly_simulated 2     # real inputs with simulated outcomes, 192 cases
python run_evaluation.py known_laws 6           # ten known laws, 60 cases
python run_evaluation.py real_outcomes 3        # 16 data sets, 48 cases
python run_evaluation.py noise 1                # four noise levels, 96 cases
python run_evaluation.py sample_size 1          # four numbers of samples, 96 cases
python summarize.py
python run_additional.py
python component_analysis.py models
python component_analysis.py summary
python summarize_additional.py
for sample in 100 101 102; do python case_study.py $sample; done
```

The command `python run_evaluation.py known_laws 1` computes ten cases in a few minutes without a download. The complete evaluation takes several hours on two processor cores.

| Environment variable | Meaning |
|---|---|
| `ROUND_ROBIN_DATA` | Folder of the data sets (default `data/`) |
| `ROUND_ROBIN_RAW` | Folder of the computed cases (default `results/raw/`) |
| `ROUND_ROBIN_PROCESSES` | Number of parallel processes (default 2) |
