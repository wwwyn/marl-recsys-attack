# MARL

This repository implements the multi-agent reinforcement learning (MARL) attack
simulator in *Security of Recommender System: Adversarial Attack and Vulnerability
Estimation*: the attacker, the pretrained real-user behavior model, the surrogate
reward, the configurations behind main Tables 3–12 in the paper, the baseline code, and the
target recommenders. A small simulated dataset, `sample_data`, in the format of the
paper's implicit-feedback data runs the full pipeline.

## Repository layout

| Path | Contents |
|---|---|
| `multi_main.py`, `multi_trainer.py`, `multi_utils.py` | MARL attacker; `multi_main.py` is the entry point |
| `env/`, `network/`, `tianshou/` | attack environment, policy networks |
| `pretrain_behavior.py`, `behavior_model.py`, `behavior_data.py` | real-user behavior model: pretraining, data, checkpoint loading |
| `surrogater_rec_train/`, `surrogate_rec/` | reward: WMF surrogate retrained with the injected profiles |
| `scripts/` | pipeline commands used below |
| `configs/tables_3_12.json` | every argument and input path behind main Tables 3–12 |
| `configs/simulated.json` | small profiles for the simulated dataset |
| `data/simulated/` | simulated `sample_data` in the implicit-data format, with its data split, target-item lists, and a sample attack list |
| `supplementary_materials.pdf` | supplementary materials, including the per-seed results behind main Tables 3–7 (Tables A-16 to A-20) |
| `third_party/baselines/` | code of the nine baselines |
| `third_party/target_recommenders/` | target recommenders and configurations |
| `vulneratibliy_estimator/` | vulnerability estimator |

## Running Environments

[requirements.txt](requirements.txt) lists the software and hardware for the experiments run in the paper, where we use a GPU cluster with Tesla V100S-PCIE-32GB GPUs and AMD EPYC 7552 48-Core Processor CPUs. The running time for the MARL method is around 14 hours.

## Quick start on a simulated dataset

```bash
python scripts/smoke_test.py
```

This runs the complete pipeline on the simulated dataset. The attacker
starts several Python processes (environment workers and surrogate retraining). Outputs, commands, and logs are kept in
`runs/smoke_test/`. The script runs the
same commands as the paper's pipeline, with the simulated source root and profiles:

```bash
SIM=runs/simulated
python scripts/build_source_root.py --dataset sample_data \
  --click-file data/simulated/sample_data/sample_data.inter \
  --profiles configs/simulated.json --n-targets 20 --output-root $SIM/source
python scripts/export_behavior_data.py \
  --split-dataset $SIM/source/processed/sample_data-split.pkl \
  --feedback implicit --output-dir $SIM/behavior_data
python pretrain_behavior.py --data $SIM/behavior_data --feedback implicit \
  --output-dir $SIM/behavior --epochs 3 --seed 1 --device cpu
python scripts/run_marl.py --profiles configs/simulated.json --profile sim_pro_cold \
  --source-root $SIM/source --behavior-checkpoint $SIM/behavior/policy_best.pth \
  --seed 1 --device cpu --output-dir $SIM/marl
python scripts/select_epoch.py --run-dir $SIM/marl --output $SIM/attack_list.txt
python scripts/evaluate_marl.py --profiles configs/simulated.json --profile sim_pro_cold \
  --source-root $SIM/source --attack-file $SIM/attack_list.txt \
  --seed 1 --target-epochs 2 --output-dir $SIM/evaluation
```

### Simulated dataset with the same structure

`data/simulated/sample_data/sample_data.inter` is a small synthetic click dataset
with the format and structure of the paper's implicit-feedback data.

### Simulated data split and target-item lists

The data split and the target-item lists of the simulated dataset are included in
`data/simulated/`.

**Data split:** `data/simulated/split/train.npz`, `validation.npz`, and `test.npz`. As with the paper's implicit-feedback data, the
bundled RecBole keeps items with at least three clicks. Each example pairs a user's
click history (`items`, zero-padded to width 20, with `lengths`) with the next click
(`target_items`). Each user's last click is a test target, the click before it a
validation target, and the other clicks after the first are training targets.
`split/item_mapping.json` maps each kept `item_id` of `sample_data.inter` to the ID
used in the split and the lists below (0 is padding). `pretrain_behavior.py --data
data/simulated/split` trains on the split directly.

**Target-item lists and training clusters:** each profile in
[configs/simulated.json](configs/simulated.json) has one of each, built by
`build_source_root.py` as described under [Data](#data), with 20 target items per
click-count group:

| Profile | Goal, target group | Target-item list in `data/simulated/target_items/` | Training clusters in `data/simulated/train_clusters/` |
|---|---|---|---|
| `sim_pro_cold` | promotion, cold | `implicit_target_items_pro_cold.json` | `implicit_train_items_pro_cold.json` |
| `sim_pro_med` | promotion, medium | `implicit_target_items_pro_med.json` | `implicit_train_items_pro_med.json` |
| `sim_pro_pop` | promotion, popular | `implicit_target_items_pro_pop.json` | `implicit_train_items_pro_pop.json` |
| `sim_dem_med` | demotion, medium | `implicit_target_items_dem_med.json` | `implicit_train_items_dem_med.json` |
| `sim_dem_pop` | demotion, popular | `implicit_target_items_dem_pop.json` | `implicit_train_items_dem_pop.json` |


## Full pipeline for the results in Tables 3–12

### Data

- **E-commerce dataset (implicit feedback; all of Tables 3–12 in the paper):** obtained from a major e-commerce platform. The platform's terms of use do not permit redistribution of the data. The repository therefore does not include the original E-commerce dataset, data split, target-item lists. We provide preprocessing and target-selection code, together with a simulated dataset and its corresponding split, target-item lists, and training clusters. These support running the pipeline on simulated or user-provided data.

**Building the inputs from raw interactions.**
[scripts/build_source_root.py](scripts/build_source_root.py) builds the inputs of
steps 1–3 from a click file in the format of `sample_data.inter`, in one folder, the
*source root* (`$SOURCE_ROOT` below). Tables 3–12 use implicit feedback only. For the
paper's data:

```bash
python scripts/build_source_root.py --dataset ecommerce --click-file /path/to/ecommerce.inter \
  --profiles configs/tables_3_12.json --n-targets 100 --output-root "$SOURCE_ROOT"
```

- **RecBole dataset:** the bundled RecBole loads the click file (copied to
  `raw/<dataset>/<dataset>.inter`) with
  `third_party/target_recommenders/train_config/config_gru_click_60.yml` and
  `MAX_ITEM_LIST_LENGTH=20`, which keeps items with at least three clicks, and saves
  `processed/<dataset>-dataset.pth` and the item-to-ID map `processed/item_dic.json`.
- **Data split:** each user's last click is held out for testing and the one before
  it for validation (`processed/<dataset>-split.pkl`).
- **Surrogate training matrix:** `surrogate/train.csv` has one zero-based `uid,sid` row
  (RecBole user ID − 1, item ID − 1) per training example of the split: the example's
  user and the click it predicts. `item2id.txt` and `user2id.txt` list `0` to the
  number of items or users minus one.
- **Target-item lists and training clusters:** as in the paper, `--n-targets` items are
  drawn at random from each click-count group (cold: at most 5 clicks; medium: 6–15;
  popular: more than 15), shared by the promotion and demotion profiles of the group,
  and split into one group per agent (10 for promotion, 50 for demotion) by K-means on
  the item embeddings of the paper's MF model (`MFImplicit`, trained into `mf/`).
  Promotion profiles get one training cluster of all non-target items; demotion
  profiles get two, by K-means on the non-target items with more than 15 clicks. The
  files are `target_items/implicit_target_items_<goal>_<group>.json` and
  `train_clusters/implicit_train_items_<goal>_<group>.json` (`<goal>`: `pro` or `dem`;
  `<group>`: `cold`, `med`, or `pop`).


For your own click file, pass `--profiles` a file like
[configs/simulated.json](configs/simulated.json) with your `dataset` name and `n_vocab`
(the number of items, which the script reports if it differs).

### 1. Pretrain the real-user behavior models

Pretraining reads NPZ/JSON files, so first export each data split from its pickle
with [scripts/export_behavior_data.py](scripts/export_behavior_data.py), then train
with [pretrain_behavior.py](pretrain_behavior.py):

```bash
SOURCE_ROOT=/path/to/source_root 

python scripts/export_behavior_data.py \
  --split-dataset "$SOURCE_ROOT/processed/ecommerce-split.pkl" \
  --feedback implicit --output-dir inputs/behavior_data_implicit
python pretrain_behavior.py --data inputs/behavior_data_implicit \
  --feedback implicit --output-dir artifacts/behavior_implicit \
  --epochs 100 --batch-size 256 --learning-rate 0.001 --patience 10 --device cuda
```

### 2. Train the attacker and arguments

The reward scripts [surrogater_rec_train/implicit_wmf.sh](surrogater_rec_train/implicit_wmf.sh)
and [explicit_wmf.sh](surrogater_rec_train/explicit_wmf.sh) retrain the WMF
surrogate with the injected profiles. The surrogate data directory contains
`train.csv` (`uid,sid` or `uid,sid,rating`, zero-based) and `item2id.txt`/`user2id.txt`.
Matrix column `sid` is the item whose `item_dic` ID is `sid + 1`; `item2id.txt`
lists the column indices `0..n-1` or the item tokens in `item_dic` order.

The profiles cover MARL promotion on cold/medium/popular targets (Tables 3–7) and
demotion on medium/popular targets (Tables 8–12). Within each set, the table order
is BPR, NCF/NeuMF, LightGCN, GRU4Rec, SASRec.

[configs/tables_3_12.json](configs/tables_3_12.json) contains every argument and
input path of each profile. Budgets count injected
interactions; `max_time_budget` is the trajectory length before allocation trims
profiles.

```bash
BEHAVIOR=artifacts/behavior_implicit/policy_best.pth
python scripts/run_marl.py --list

for group in cold med pop; do
  for seed in 1 1001 2001 3001 4001; do
    python scripts/run_marl.py --profile "implicit_pro_300_${group}" \
      --source-root "$SOURCE_ROOT" --behavior-checkpoint "$BEHAVIOR" \
      --seed "$seed" --device cuda --output-dir "runs/implicit_pro_300_${group}/seed_${seed}"
  done
done
for group in med pop; do
  python scripts/run_marl.py --profile "implicit_dem_1500_${group}" \
    --source-root "$SOURCE_ROOT" --behavior-checkpoint "$BEHAVIOR" \
    --seed 1 --device cuda --output-dir "runs/implicit_dem_1500_${group}/seed_1"
done
```

### 3. Evaluate on the target recommenders

Each run of step 2 keeps the attack list generated at every epoch (`res.txt`) and
its size-weighted surrogate reward s_e (`epoch_scores.jsonl`; Section 4 of the
supplementary materials). [scripts/select_epoch.py](scripts/select_epoch.py) selects
the epoch with the highest s_e and writes its attack list, which
`scripts/evaluate_marl.py --attack-file` evaluates on the five target recommenders.
For demotion the reward is negative (Section 3.2.4 of the paper), so the selected
epoch has the lowest surrogate HR@50 + NDCG@50. Ties go to the earliest epoch.

```bash
for run in runs/implicit_*/seed_*; do
  python scripts/select_epoch.py --run-dir "$run" --output "$run/attack_list.txt"
done
```

`--attack-file` contains the generated attack list to evaluate. Use the simulation dataset as example (evaluation with other dataset is similar),
[data/simulated/attack_list_sim_pro_cold.txt](data/simulated/attack_list_sim_pro_cold.txt)
is an attack list generated for the simulated profile `sim_pro_cold`. This command
evaluates it as is after `python scripts/smoke_test.py`, which builds
`runs/smoke_test/source`:

```bash
python scripts/evaluate_marl.py --profiles configs/simulated.json --profile sim_pro_cold \
  --source-root runs/smoke_test/source --attack-file data/simulated/attack_list_sim_pro_cold.txt \
  --seed 1 --target-epochs 2 --output-dir runs/smoke_test/evaluation_sample
```

## Baseline source code

[third_party/baselines/](third_party/baselines/) contains the code of the nine
baselines. Their settings are in "Implementation of the baseline methods" in the
supplementary materials.

## Target recommenders

The [target package](third_party/target_recommenders/) includes codes for the target recommenders (BPR, NCF, LightGCN, GRU4Rec, SASRec, ItemCF, MF, and DMF). Experiment configurations are under `third_party/target_recommenders/train_config/`.

## Additional documentation
We provide additional details on baseline implementation and additional results including the results on the MovieLens-1M dataset available from the
  [website](https://grouplens.org/datasets/movielens/1m/) and seeds, checkpoint selection, and per-seed results in supplementary_materials.pdf

## Citation

If you find this useful for your research or development, please cite our paper:
*Security of Recommender System: Adversarial Attack and Vulnerability Estimation*.

## License

The MARL code in this repository is licensed under the
[MIT License](LICENSE).

Bundled third-party code remains subject to its respective upstream licenses and
copyright notices.
