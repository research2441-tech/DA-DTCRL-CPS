# DA-DTCRL-CPS

Code and data for the article

> **Energy-Efficient Difficulty-Aware Distributional Deep Reinforcement Learning for Renewable-Integrated Power-Quality Control**
> T. Jain, K. Srikanth, S. Arumugam, K. N. Murtyr, S. Renuka, J. S. Babu, A. Rajaram, Manikandan Ravibabu.
> Submitted to the *International Journal of Ambient Energy*.

DA-DTCRL-CPS regulates power quality in a PV-rich low-voltage feeder. A temporal convolutional network (TCN)
encodes a 20-sample window of grid, load, PV, dc-link and switching measurements; a difficulty index built
from six normalised electrical indicators rates the severity of the operating state; a distributional
twin-critic policy turns the index into priorities for five objectives (harmonics, reactive power, dc link,
transient recovery, switching energy); and a finite-control-set predictive layer converts the priorities
into feasible switching states.

## What is in this deposit

All files sit in one folder.

| File | Content | Paper reference |
|---|---|---|
| `config.json` | System, predictive, learning, difficulty, reward and metric parameters | Table 2 |
| `pq_env.py` | Discrete-time PV / dc-link / VSC / filter / load / grid model | Section 3.1, Eqs. 1, 3, 24 |
| `scenarios.py` | Generator for the four scenario classes (normal, transition, composite, unseen) | Sections 3.2, 6.1 |
| `difficulty.py` | Six indicators, normalisation and difficulty index | Eqs. 4-5 |
| `predictive_switching.py` | Reference generation, candidate prediction, feasibility screening, adaptive-weight selection | Eqs. 6-9, 24-26 |
| `nets.py` | Causal dilated TCN, MLPs and Adam optimiser (built on `autograd`) | Eq. 15 |
| `dtcrl_agent.py` | Softmax priority actor, twin quantile critics, quantile Huber loss, replay buffer | Eqs. 16-23 |
| `controllers.py` | DA-DTCRL-CPS controller, ablation switches, fixed-weight FCS-MPC and PI baselines | Sections 5.2, 6 |
| `simulate.py`, `metrics.py` | Closed-loop simulation and metrics (THD, true PF, compensation accuracy, ripple, recovery time, switching) | Eqs. 2, 10-13 |
| `train.py` | Offline training (full controller and the four ablations) | Section 4.3 |
| `evaluate.py` | Evaluation of all controllers on identical scenario realisations | Section 6 |
| `make_figures.py` | Redraws Fig. 10 and a Fig. 12-style chart from the table source data | Figs. 10, 12 |
| `table2_parameters.csv` ... `table7_controller_classes.csv` | Source data of the reported results | Tables 2-7 |
| `scenario_classes.csv` | Definition of the four operating-condition classes | Section 6.1 |
| `fig10_ablation_unseen.jpg` | Fig. 10 as printed in the article | Fig. 10 |
| `DATA_DICTIONARY.md` | Column definitions and units of every CSV file | - |

## Installation

```bash
python -m pip install -r requirements.txt     # numpy, autograd, matplotlib (CPU only)
```

## Quick start

```bash
python train.py --episodes 5 --quick        # smoke test, about one minute on a laptop
python evaluate.py --reps 1 --untrained     # pipeline check with untrained policies
python make_figures.py                      # Fig. 10 from table5_ablation_unseen.csv
```

## Full reproduction of the learning experiments

```bash
python train.py                               # 1,500 episodes, settings of Table 2
python train.py --variant no_difficulty       # ablation 1
python train.py --variant no_distributional   # ablation 2
python train.py --variant single_critic       # ablation 3
python train.py --variant no_constraints      # ablation 4
python evaluate.py                            # 30 repetitions x 4 scenario classes
```

`evaluate.py` writes `python_eval_runs.csv` and `python_eval_summary.csv` (mean and standard deviation per
controller and scenario class).

## Relation to the published numbers

The values in Tables 3-6 of the article come from the MATLAB/Simulink plant and the OPAL-RT hardware-in-the-loop
platform described in the paper; they are provided here as CSV source data. The Python plant in `pq_env.py`
is a discrete-time model of the same system built for transparency and re-use of the control algorithm, so
absolute numbers produced by `evaluate.py` will differ from the article, while the controller structure,
equations and parameters are identical. Python reference versions of the PI and fixed-weight FCS-MPC
baselines are included; the fuzzy, ANN and conventional deep-RL baselines are represented by their
reported results in `table3_power_quality.csv` and `table4_energy_switching.csv`.

## Citation

See `CITATION.cff`. Please cite the article and this deposit.

## License

MIT (see `LICENSE`).
