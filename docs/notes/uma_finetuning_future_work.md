# UMA-S fine-tuning: what we tested, what failed, and what future work needs

Status: closed for this project (DECISIONS_LOG rows 14–17). UMA-S (`uma-s-1p2p1`, fairchem-core 2.26.0)
is used only as a **zero-shot** comparison. This note records what we found so a later study can pick it up.
All numbers come from a timing pilot with 99 stand-in structures (Project 1 GFN2-xTB labels), batch 4, one
epoch; they describe cost and behaviour, not accuracy.

## 1. Cost

| Machine | s per structure | 999-structure epoch | Peak memory | Outcome |
|---|---|---|---|---|
| Laptop CPU (i5-1235U, WSL2 7.6 GB) | — | — | > 6 GB at the first step, any batch size (1, 2, 4) | killed by the 6 GB limit, 0 steps (row 15) |
| Laptop CPU, WSL2 raised to 11 GB (diagnostic) | 6.26 | ≈ 1.8 h | 10.1 GB RAM | finished, fails time and memory gate (row 15) |
| Kaggle, 1 × NVIDIA T4 | 0.56 | ≈ 0.16 h | 9.65 GB GPU; 12.4 GB host RAM | passes time and memory gate (row 17) |

- Memory jumps from ~1.8 GB (model loaded) to ~10 GB within 2 s of the first training step, independent of
  batch size. Even on a GPU the host process needs ~12 GB, so a training machine needs **≥ 16 GB system RAM**.
- One fine-tuning run writes **~10 GB of checkpoints** (filled Kaggle's 20 GB disk). Keep only the final
  inference checkpoint.
- The torch 2.13 build that fairchem-core 2.26.0 installs (cu130) supports compute capability ≥ 7.5:
  a T4 works, a P100 does not.

## 2. Why the fine-tuned model lost its charge/spin dependence

After one epoch the fine-tuned model gave almost the same energy for singlet, cation and triplet:

| Model | cation − singlet | triplet − singlet | cation − triplet |
|---|---|---|---|
| Base `uma-s-1p2p1` | 8.260 eV | 3.714 eV | 4.546 eV |
| Fine-tuned on xTB stand-in labels | 0.072 eV | 0.039 eV | 0.033 eV |
| Fine-tuned on the base model's own predictions (control) | 0.095 eV | 0.102 eV | −0.007 eV |

(Test geometry: frame 0 of `data/selection/test.extxyz`.) On training geometries the three fine-tuned state
energies agreed within 0.09 eV while the labels differed by 9–13 eV, and force errors on the model's own
training labels rose from 0.3–0.6 to 1.0–1.5 eV/Å. The control rules out the labels as the cause.

**Cause, from the fairchem-core 2.26.0 source.** The fine-tuning template
(`configs/uma/finetune/uma_sm_finetune_template.yaml`) passes `heads: ${data.heads}` to
`initialize_finetuning_model` (`src/fairchem/core/units/mlip_unit/mlip_unit.py`). When heads are given, that
function discards UMA's trained, dataset-specific head (`DatasetSpecificSingleHeadWrapper` around
`MLP_EFS_Head`) and builds a **new, randomly initialised `MLP_EFS_Head`**. `create_uma_finetune_dataset.py`
also refits per-element energy references from the new data, which cannot depend on charge or spin. The
charge/spin embedding still reaches the backbone (the states differ by ~0.1 eV), but 25 optimiser steps do
not teach the new head to use it.

## 3. What future work would need

1. **Train long enough or keep the head.** Either run many epochs with early stopping, which costs about
   0.16 T4-hours per epoch at 1,000 structures (× seeds × learning-curve sizes; Kaggle gives ~30 GPU-h per
   week), or keep the pretrained head (`heads: null`, so the checkpoint's heads are reused). Keeping the head
   also requires the base model's own energy references and normaliser instead of refitted ones; this is a
   non-standard configuration and must be verified first.
2. **Verify on a control before any real run.** Fine-tune on the base model's own predictions: a correct
   setup must keep the state gaps close to the base model's (above, within ~0.05 eV) and must not raise force
   errors.
3. **Use a stronger state check.** "States differ by > 10 meV" passed a model whose gaps had collapsed 100×.
   Compare the fine-tuned gaps with the labels' (or the base model's) gaps, not only with zero.
4. **Hardware.** One GPU with compute capability ≥ 7.5 and ≥ 12 GB memory, ≥ 16 GB host RAM, ~10 GB free
   disk per run during training.
5. **Report it as a separate arm.** It runs on different hardware from the CPU arms, so compare optimiser-step
   budgets, not wall-clock times, and state "1 NVIDIA T4" in every claim. Acknowledge UMA (Meta FAIR) and
   fairchem.

## Records

`runs/ft_timing/uma_s_b1_diag10/` (laptop diagnostic), `runs/ft_timing/uma_s_b4_gpu/` (Kaggle timing,
`nvidia_smi.txt`, pip freeze), `runs/state_checks/state_check_uma_uma-s-1p2p1_cuda.json`,
`runs/ft_timing/kaggle_extra/` (control check, log, data configs), `kaggle/uma_gpu_pilot.ipynb` (as run).
