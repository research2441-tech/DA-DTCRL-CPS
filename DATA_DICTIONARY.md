# Data dictionary

All CSV files are comma separated with a header row. Decimal separator is the point.

## table2_parameters.csv  (Table 2)
| Column | Meaning |
|---|---|
| parameter | System, learning, predictive-control or implementation parameter |
| value | Numerical value |
| unit | Unit (`-` for dimensionless) |

## table3_power_quality.csv  (Table 3)
| Column | Unit | Meaning |
|---|---|---|
| controller | - | Controller class |
| source_current_thd_percent | % | Source-current THD, Eq. 2 |
| power_factor | - | True power factor, Eq. 10 |
| reactive_power_compensation_accuracy_percent | % | Eq. 11 |
| dc_link_ripple_percent | % | Eq. 12 |

## table4_energy_switching.csv  (Table 4)
| Column | Unit | Meaning |
|---|---|---|
| switching_energy_change_percent_vs_predictive | % | Change of total switching energy relative to the predictive-control reference (negative = saving) |
| switching_events | count | Number of leg transitions over the evaluation sequence |
| peak_current_stress_A | A | Peak converter current |
| recovery_time_ms | ms | Recovery after the principal composite disturbance, Eq. 13 (simulation) |
| inference_control_latency_us | μs | Complete control-cycle latency |

## table5_ablation_unseen.csv  (Table 5, Fig. 10)
Rows: four ablated configurations, the complete controller and the complete controller on unseen conditions.
Columns as in Tables 3 and 4 (`switching_energy_change_percent` relative to predictive control).

## table6_simulation_vs_hil.csv  (Table 6, Fig. 12)
| Column | Meaning |
|---|---|
| metric | Performance metric with unit |
| simulation | MATLAB/Simulink value |
| opal_rt_hil | OPAL-RT hardware-in-the-loop value |
| deviation | Absolute difference |

## table7_controller_classes.csv  (Table 7)
Qualitative comparison of controller classes against nine evaluation criteria.

## scenario_classes.csv
Definition of the four operating-condition classes used for training and evaluation, matching `scenarios.py`.

## Files written by the scripts
`python_eval_runs.csv`: one row per controller, scenario class and repetition, with the metrics of `simulate.summarize`.
`python_eval_summary.csv`: mean and standard deviation of the same metrics per controller and scenario class.
`policy_<variant>.npz`: trained network parameters; `policy_<variant>_log.json`: training curve.
