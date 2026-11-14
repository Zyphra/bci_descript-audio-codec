# START HERE

Command-line cheat sheet for training, restarting, and evaluating EEG DAC runs.

```bash
cd /data/groups/bci/$USER/workspace/bci_descript-audio-codec
PY=/data/groups/bci/$USER/workspace/venv_dac/bin/python      # no bare `python` on PATH
CKPT=/data/groups/bci/checkpoints/DAC_CNN_tokenizer/runs     # checkpoints, sweep configs, eval logs

# ---------- 1. TRAIN: submit_cw_sweep.py -> train_cw_slurm.sh -> train_cw.py ----------
# Edit the sweep lists at the top of scripts/submit_cw_sweep.py first
# (run_name_base, loss_combinations, codebook_shapes, hop_lengths, dataset_names, seed_list, jobs_per_GPU).

$PY scripts/submit_cw_sweep.py --dry-run     # preview run names and GPU grouping; writes nothing
$PY scripts/submit_cw_sweep.py               # submit

# What happens:
#   - loads conf/base_cw_eeg.yml (override with --config OTHER.yml)
#   - applies the sweep overrides on top (losses, codebooks, hop, dataset, seed, WandB.name, save_path)
#   - writes one YAML per run to $CKPT/sweeps/<timestamp>/<run_name>.yml
#   - calls: sbatch scripts/train_cw_slurm.sh <yml> [<yml> ...]   (jobs_per_GPU runs share one GPU)
#   - the slurm script runs: $PY scripts/train_cw.py --args.load <yml>   for each config
# The sweep overrides win over base_cw_eeg.yml; what a run actually used is in
#   $CKPT/<run_name>/config_resolved.yml

squeue -u $USER                                          # is it running?
tail -f $CKPT/slurm_logs/<run_name>_<jobid>.log          # training log
ls $CKPT/<run_name>                                      # checkpoints: 2k, 4k, ..., latest, best

# ---------- 2. RESTART a crashed or preempted run ----------
# Pass the run's generated YAML. It has resume: true and the right save_path,
# so training continues from $CKPT/<run_name>/latest.
sbatch scripts/train_cw_slurm.sh $CKPT/sweeps/<timestamp>/<run_name>.yml

sacct -D -j <jobid> --format=JobID,State,Elapsed,Start,End,ExitCode   # why it stopped (-D shows every requeue attempt)


# ---------- 3. EVALUATE: evaluate_eeg_slurm.sh -> evaluate_eeg.py ----------
# First checkpoint is the paired baseline. --output must be a new or empty directory.
# runs/<name> is looked up in $CKPT automatically.
sbatch scripts/evaluate_eeg_slurm.sh \
  runs/<run_A>/latest runs/<run_B>/latest \
  --labels A B \
  --windows 2500 \
  --output analysis/<new_dir>
# The slurm script adds --device cuda:0 --batch-size 8 and runs scripts/evaluate_eeg.py with the same arguments.

# Reuse the exact same frozen evaluation windows for a later comparison:
sbatch scripts/evaluate_eeg_slurm.sh runs/<run_C>/latest --labels C \
  --inputs analysis/<new_dir>/inputs.npz \
  --output analysis/<another_new_dir>

tail -f $CKPT/slurm_logs/eeg_eval_<jobid>.log            # eval log
$PY scripts/evaluate_eeg.py --help                       # all options


# ---------- 4. ANALYSIS SCRIPTS behind analysis/cw_labnotebook.md ----------
# Co-written with Claude/Codex. Each notebook section has a matching analysis/<topic>_<date>/ folder
# holding its outputs, a RESULTS.md, and a small compare.py / summarize.py that makes the tables and figures.
# Full usage is in the docstring at the top of each script.

BANK=analysis/compare_notched_vs_unnotched_2026-10-13/notch_paired_val_inputs   # the frozen 2,500 val windows
#   unnotched.npz   = the standard evaluation inputs used by nearly every notebook section
#   raw_windows.npz = the same windows before normalization; input to the bank builders below


# -- Build Frozen window banks (build once, reuse everywhere) to compare different models on same exact samples or to subject same exact samples do different preprocessing (here notch filter at 50 & 60 Hz vs not notching) --
$PY scripts/evaluate_eeg.py --prepare-paired-inputs \
  --config runs/<run>/config_resolved.yml --output <new_dir>        # makes unnotched.npz, notched.npz, raw_windows.npz
$PY scripts/make_matched_bank.py --raw $BANK/raw_windows.npz \
  --old-root <dataset_A> --new-root <dataset_B> --old-label A --new-label B \
  --output <new_dir>                                                # same windows from a second dataset (HPF 0.5 Hz ablation, 10-23)
$PY scripts/make_multichannel_bank.py --raw $BANK/raw_windows.npz \
  --output analysis/cross_channel_2026-10-23/bank                   # all electrodes at each window -> multichannel.npz (10-29)

# -- Rate: how many bits/s do the codes really carry? (10-23, Result #1) --
$PY scripts/code_entropy.py --inputs $BANK/unnotched.npz --output entropy.csv \
  runs/<run_A>:<label_A> runs/<run_B>:<label_B>                     # per-codebook entropy, effective bits/s, adjacent-frame redundancy

# -- Cross-channel redundancy: does electrode A's code predict electrode B's? (10-29) --
$PY scripts/cross_channel_entropy.py --inputs analysis/cross_channel_2026-10-23/bank/multichannel.npz \
  --output <out.csv> runs/<run>:<label> --mdct 128:102 --transform fourier:128:102    # val bank; small, estimate is sparse
# Larger train-set version, three stages (all under analysis/cross_channel_train_2026-11-04/):
$PY scripts/make_train_multichannel_bank.py --manifest <DIR>/train_manifest.csv --output <DIR>/bank --target-channel-seconds 1.2e8
$PY scripts/encode_bank_codes.py --run runs/<run> --label <label> --bank <DIR>/bank --output <DIR>/codes   # encode_slurm.sh runs this per checkpoint
$PY scripts/tally_bank_codes.py  --bank <DIR>/bank --codes <DIR>/codes/<label> --output <DIR>/tally/<label>.csv


# -- Classical transform-coder baselines at matched bit rates (10-23 Results #3-5) --
# Each writes reconstructions as .npz that evaluate_eeg.py accepts in place of a checkpoint,
# so baselines and DAC runs go through the same evaluator on the same windows.
$PY scripts/mdct_coder.py        --inputs $BANK/unnotched.npz --output <dir> --N 128 --targets 50 102 204 405   # MDCT
$PY scripts/fourier_coder.py     --inputs $BANK/unnotched.npz --output <dir> --N 128                            # block Fourier
$PY scripts/wavelet_coder.py     --inputs $BANK/unnotched.npz --output <dir> --N 128                            # Haar wavelet
$PY scripts/db4_wavelet_coder.py --inputs $BANK/unnotched.npz --output <dir> --N 128                            # db4 wavelet
# (scripts/transform_coder.py is the shared quantizer these import; not run directly.)

# -- Theory benchmarks ... Prob not that useful ... (10-23 Results #2 and #6) --
# analysis/shannon_bound_2026-10-23/shannon_bound.py              Gaussian rate-distortion curve from the mean PSD
# analysis/block_adaptive_bound_2026-11-03/block_adaptive_bound.py  same with per-window spectra (tighter)
# analysis/sample_distribution_2026-10-22/sample_distribution.py  sample-value distribution of the as-trained EEG



# ---------- THINGS YOU MIGHT FORGET ----------

# - All Slurm logs (training and eval) go to $CKPT/slurm_logs; older training logs are in <repo>/runs/slurm_logs.

# - The checkpoint path is hardcoded in four places: 
#     CKPT_DIR in submit_cw_sweep.py,
#     CKPT_DIR in evaluate_eeg.py, 
#     the #SBATCH --output line in train_cw_slurm.sh.,
#     and the #SBATCH --output line in evaluate_eeg_slurm.sh.

# - The scripts under analysis/ still read <repo>/runs/<name> and will fail until repointed to $CKPT.
```
