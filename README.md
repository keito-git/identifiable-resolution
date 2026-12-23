# The Identifiable Resolution of Transition Structure from Multi-Annotator Label Distributions

Code and derived results for the paper of the same title (Keito Inoshita).

## Requirements
Python 3.10 or later with `numpy`, `scipy`, `pandas`, `pyarrow`, and `matplotlib`. All analyses run on a laptop CPU.

## Data
Only annotation labels are used. Place the data as follows (the paths are relative to the repository root).

| Data set | Source | Expected location |
|---|---|---|
| EmotionLines | EmotionLines (Hsu et al., 2018), Friends and EmotionPush, five crowd votes per utterance | `data/emotionlines_softlabels_v2_bsetd.parquet` (columns `dialog_id`, `turn_id`, `speaker_id`, `dataset_source`, `vote_counts`) |
| M3ED | M3ED (Zhao et al., 2022), three annotators per utterance | `data/m3ed_softlabels.parquet` (columns `dialog_id`, `turn_id`, `speaker_id`, `p_dist`, `n_raters`) |
| DailyDialog-LLM | Five samples of a large language model per utterance of DailyDialog (Li et al., 2017), from our earlier work | included: `data/dailydialog_softlabels_llm.parquet` (labels only, no text) |
| IEMOCAP | Available on application from USC SAIL | `data_iemocap_raw/view_all/` (the per-evaluator files of the release) |
| Dreem Open Datasets | Scorer labels of DOD-H and DOD-O | `data_dreem_scorers_raw/repo/scorers/` |
| Helsinki neonatal EEG | Seizure annotations of three experts | `data_helsinki_neonatal_raw/` |

The EmotionLines, M3ED, and IEMOCAP labels are not redistributed here; obtain them from their providers. The emotion category order is neutral, joy, sadness, fear, anger, surprise, disgust. Another location for the two emotion files can be set with the environment variable `EMO_DATA`.

## Scripts and the results they produce
All scripts are in `src/` and write JSON files to `results/`. The JSON files used in the paper are included.

| Paper | Script |
|---|---|
| Examples and checks of Section 3 | `check_E_theory_examples.py` |
| Theorem 1 construction, clique bound, split-sample check | `pilot_E_R3_revision.py` |
| Exact resolution and partitions (Table 3) | `pilot_E_partition_resolution.py`, `pilot_E_partition_algo.py` |
| Stable resolution (Table 3) | `pilot_E_R_stable_resolution.py` |
| Merges that lose the guarantee | `pilot_E_R3_merge_violations.py` |
| Largest guaranteed share per number of groups (Figure 3) | `pilot_E_R3_tradeoff_exact.py` |
| Cell decomposition (Table 2) | `pilot_E_R_cell_decomp.py` |
| Votes per utterance and temperature (Table 4) | `pilot_E_R_annotator_count.py`, `pilot_E_R_temperature.py` |
| Resolution under bounded dependence (Figure 4) | `pilot_E_R_eps_resolution.py` |
| Exact chance-corrected mutual information, AUROC (Table 5), temperature breakdown | `pilot_E_R3_dependence.py` |
| Comparison with IEMOCAP evaluators and Dreem technicians | `pilot_E_R_dependence.py`, `pilot_E_R_dreem_resolution.py` |
| Persistence bias, the learned tilt, and coupling families (Figures 5 and 6, Table 6) | `pilot_E_dependence.py`, `pilot_E_lambda_unified_grid20.py`, `pilot_E_sleep.py`, `pilot_E_neonatal.py`, `pilot_iemocap_E_prereg.py` |
| Figures 3 to 6 | `make_figs_paperE_v2.py` |
| Theorem 1 construction in exact arithmetic, K = 4 to 101 | `check_theorem1_floor.py` |
| Corollary 1 (off-diagonal non-identifiability) construction, odd K = 5 to 101 | `check_corollary_ceil.py` |
| Resolution of the binary neonatal annotations | `check_neonatal_resolution.py` |
| All transfers of the persistence tilt (Appendix, Table 7) | `make_table_transfer_all.py` |
| Cancelling cost at the ends of the interval (Appendix A); comparison with the earlier convention | `pilot_E_R4_endpoint_fix.py`, `check_endpoint_tables.py` |
| AUROC intervals with sessions as the resampling unit (Section 5.6) | `pilot_E_R4_session_auroc.py` |

Example:
```
cd src
python3 pilot_E_R3_merge_violations.py
python3 make_figs_paperE_v2.py
```

Random seeds are fixed in each script. The IEMOCAP analysis of Session 1 was exploratory; Sessions 2 to 5 were analysed with the settings fixed in advance (`pilot_iemocap_E_prereg.py`).

## License
Code: MIT License. The included DailyDialog-LLM labels follow the license of DailyDialog (CC BY-NC-SA 4.0).
