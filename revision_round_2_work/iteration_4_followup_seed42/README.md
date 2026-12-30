# Navigation refits with primary seed 42

This is an isolated analysis alongside `../iteration_4_followup`. The working manuscript in [the sibling folder](../iteration_4_followup/manuscript/README.md) reports these results. The original controller is unchanged. The pre-rerun comparison inputs are preserved in `baseline/` and the original analysis folder. The path `manuscript/supplement/data` here holds numerical inputs and regenerated tables only.

## Progress

Open [PROGRESS.md](PROGRESS.md) or run the following from this directory.

```sh
~/miniforge3/envs/robot-vlp/bin/python -B progress.py
```

Status files update after every epoch. A fit counts as complete only after restoring and evaluating the best weights and saving its predictions. Individual training logs are in `logs/`. The queue records starts and exits in `queue.log`. Early stopping, the three-worker limit and competing CPU use determine the actual finish. The computer must remain awake.

After an interruption, check the queue status and the failed log. Once the cause is resolved and the queue is stopped, run `sh resume.sh` from this directory. A file lock prevents a second active queue. Finished jobs with saved artifacts are skipped. An interrupted fit restarts from the seed. The dependent analyses run again after training. For a fresh rebuild, first run `grid42.py train` and `rss42.py historical` with the Python interpreter above. Both sets of inputs were generated separately for this run.

## Protocol

- 40 primary fits use seed 42, four input variants and ten held-out Vive-guided recordings. The next recording, wrapping after 10, supplies early stopping. Only the eight fit runs supply encoder calibration and input normalization. Windows use 20 samples from row 2 onward, with the first prediction at row 21 using zero-based indexing.
- Four seed-42 models trained on runs 1–8 with run 9 for stopping are frozen for replay. The nine trial recordings never enter training. The archived deployed model is a separate reference.
- Selection uses the ten seed-42 folds. Each recording has equal weight. Selection uses mean run median position error, then heading error to break ties.
- LSTM fits use a batch size of 32, a 500-epoch ceiling, 50 epochs of patience and minimum validation loss. The previously deployed fit ended after 222 epochs. The comparison rerun changes both seed and stopping policy, so the aggregate change cannot isolate either effect.
- The classical models have no stochastic training. Their saved fold traces are reused and independently checked against recomputed estimates in `reference_check_folds.py`. All 12 estimators are replayed on the same 299 endpoints in each of the nine trial recordings. Intervals use 10,000 paired whole-recording bootstrap draws with seed 42.
- The grid and RSS studies use seed 42 with their own established protocols. The 150 capture events and 50 initialization segments remain fixed for direct comparison. See `grid42/`, `rss42/` and `recovery42/`. Outputs in `recovery42/smoke/` use the earlier checkpoint only to check the code.

## Completion

`downstream.py` runs automatically once all 44 fits finish. Follow `pipeline.json` and `logs/post_*.log`. The final review is in `RESULTS.md` once the phase is Verified. The archived-fit regression check can be repeated with `check_scripts.py`, which stages inputs in a temporary folder and writes only check logs here.
