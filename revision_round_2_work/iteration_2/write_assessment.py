"""Render the revision drafts from this iteration's validated result tables."""
from pathlib import Path
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
out=here/'results'
def read(name):
    return pd.read_csv(out/f'{name}.csv')

def write(name, content):
    (here/name).write_text(content.strip()+'\n')

fields=['position_mm_median','heading_deg_median']
paired=read('paired_live_by_run').groupby('method')[fields].mean()
fold=read('folds_by_run').groupby('method')[fields].mean()
rr=read('motion_recovery_summary')
boot=read('paired_intervals')
offset=np.load(out/'training_offset.npy')*1000
def pose(table,method):
    xy,yaw=table.loc[method]
    return f'{xy:.2f} mm / {yaw:.2f}°'

def recovery_rate(method,condition):
    table=rr.query('method==@method and condition==@condition').set_index('scenario')
    return '/'.join(f'{table.loc[c,"recovered_pct"]:.0f}%' for c in ['Translation only','Rotation only','Combined'])

def delta(method, metric):
    row=boot.query('metric==@metric and comparator==@method').iloc[0]
    return f'{row["mean"]:+.2f} [{row.low:+.2f}, {row.high:+.2f}]'

paired_text=f"""Across nine recordings, the deployed-history LSTM scored {pose(paired,'Deployed-history LSTM')} and the original position EKF scored {pose(paired,'Position EKF')}. The calibrated position EKF scored {pose(paired,'Calibrated position EKF')}, with lower median position error on all nine recordings. LSTM minus calibrated EKF differences were {delta('Calibrated position EKF','position_mm_median')} mm and {delta('Calibrated position EKF','heading_deg_median')}° (95% paired recording-bootstrap intervals). Each value summarizes one recording median per cell in the 3 × 3 path/controller design. The intervals describe these recordings. There is one recording per cell."""

comparator_text=f"""The pooled runs 1–8 VLP-minus-Vive offset was ({offset[0]:.2f}, {offset[1]:.2f}) mm. Subtract it from VLP fixes for the calibrated classical controls. Treat this as a post hoc, fit-only correction with unresolved physical origin. The calibrated dynamic bias EKF scored {pose(paired,'Calibrated Bias EKF')}, the calibrated 20-step window scored {pose(paired,'Calibrated 20-step estimator')}, and the spatial EKF scored {pose(paired,'Spatial EKF')}. The spatial model uses up to 64 neighboring training samples, a Gaussian kernel with bandwidth chosen by holding out one fit run at a time, and shrinkage to the pooled mean where support is weak. It evaluates the field at the causal EKF prediction, neglects the field derivative in the measurement Jacobian, and estimates measurement covariance from out-of-run residuals. The one-linearization window uses up to 20 fixes with a soft prior carried forward from before the first fix, so it also carries earlier history. All saved window solves returned LSQR status 2. Existing batch timings measure throughput. Comparative online latency and on-device timing were not measured."""

parity_text=f"""Inference starts with 20 rows and increases to 25, the deployed upper limit. On rows 20–319, the replay matches the logs within {read('history_parity').max_position_mm.max():.6f} mm. Fixed 20-row inference scores {pose(paired,'20-row LSTM')} and differs from deployed replay by as much as {read('history_parity').max_fixed_difference_mm.max():.2f} mm. Start classical live replay at the assigned zero origin and keep the logged encoder input for deployed LSTM parity. Describe simulated captures as replay using deployed history lengths with recomputed VLP angles."""

recovery_text=f"""In translation, rotation and combined captures respectively, the LSTM recovered in {recovery_rate('Deployed-history LSTM','Capture')}, the raw position EKF in {recovery_rate('Position EKF','Capture')}, and the calibrated position EKF in {recovery_rate('Calibrated position EKF','Capture')}. Matched nominal rates were {recovery_rate('Deployed-history LSTM','Nominal')}, {recovery_rate('Position EKF','Nominal')}, and {recovery_rate('Calibrated position EKF','Nominal')}, respectively. Capture classes use Vive pose at the prefix end p and relocation row j, before the recorded encoder command into j+1. The encoder trajectory continues from the old pose using the suffix commands. Confirmation occurs after five consecutive samples under 50 mm and 10°. Report the last of the 50 scored samples for all events, including those that never recovered. Nominal windows retain their own subsequent trajectory. Keep the previous splice protocol as a sensitivity comparison and distinguish the three physical demonstrations from the simulated sample."""

fold_text=f"""In ten fixed-architecture held-out folds with a separate stopping run, mean run medians were {pose(fold,'LSTM')} for the archived fold-local retrains, {pose(fold,'Position EKF')} for the original EKF, and {pose(fold,'Calibrated position EKF')} for the calibrated EKF. Encoder calibration, covariance and bias estimation exclude both the test and stopping runs. The original fold fits ran for up to 40 epochs and many hit that cap. The LSTM comparison is specific to that budget and fixed configuration. Include all fold rows and fit/test drift distributions. Fold 4 contributed 18 rows beyond its fit maximum and fold 2 contributed one. The live encoder drift stays below the training P90 of 811 mm, so the live replay cannot test that threshold. Training windows start at row 19 in the fold reanalysis. The original 25-to-20 crop starts later."""

calibration_text="""Robot heading equals tracker yaw plus 180° after wrapping. Subtract the forward 70 mm offset using robot heading, which is equivalent to adding along tracker yaw in the code. Turns support the 70 mm mounting offset. The three-point room-transform residual is an in-sample fit diagnostic. Archived 3D RMS was 2.74–16.77 mm and alternative 3D RMS was 1.19–2.66 mm across ten navigation calibrations. Keeping dataset 10 predictions fixed, the alternate transform changed the LSTM–EKF median position gap from 6.58 to 6.49 mm with EKF anchoring on row 19. The Table VII interval includes the EKF anchor. The supplement gives results on rows 19–318 and the original post-anchor interval. This sensitivity does not validate all live calibrations or propagate a transform change through training. Straight-motion yaw discrepancies range from −2.10° to −1.84° across live runs and combine tracking, mounting and motion effects. The archived and alternative planar RMS ranges were 1.00–2.71 mm and 1.19–2.66 mm, respectively. The original conversion matches pooled datasets 1–9. The retained step-length SD was 1.404 mm across 12,732 steps, with a mean of 0.111764 m. The controller notebook records MOVE 445.2 and nominal 0.1117553 m. Archived turns of at least 1° account for 55% of live rows, with 747/900 under VLP and 377/900 under LSTM control. Executed counts and live calibration linkage remain unverified."""

grid_text="""Matched 25/50/100 mm models scored CNC median errors of 22.33/23.76/23.94 mm on 528 non-overlapping survey-2 locations. In dataset 10, frozen-LSTM median position error increased from 16.77 to 17.46 mm and heading error from 1.73° to 2.52° between the 25 and 100 mm grids. The sparse fits used dense labels for stopping, one grid phase, and the same small room. The result describes sensitivity to subsampling the fit grid under that procedure."""

if (out/'ablations_by_run.csv').exists():
    variants=['full','incremental','no_vlp_heading','vlp_only']
    ab=read('ablations_by_run').groupby('method')[fields].mean()
    epochs=[]
    for variant in variants:
        h=read(f'repaired_{variant}_history')
        epochs.append(f'{variant}: best epoch {h.val_loss.idxmin()+1} of {len(h)}')
    ablation_text=('The matched full, incremental, no-VLP-heading and VLP-only fits scored '
                   + ', '.join(pose(ab,v) for v in variants)+', respectively. '
                   +'All used the same seed, batch size 32, 222-epoch cap and validation stopping. '
                   + ', '.join(epochs)+'. The paired median position and heading intervals for incremental and no-VLP-heading both cross zero. VLP-only was worse on both metrics in this single-seed comparison. ')
else:
    ablation_text='The shared retraining run is in progress. Do not cite the previous incremental ranking. '
ablation_text += """The incremental variant retains commanded turn and omits absolute encoder pose and the near-constant distance. Removing VLP heading removes both course and course change. Raw missing feature values are zero-filled before normalization without a missingness mask. Course uses atan2(Δx, Δy), heading output uses atan2(sine, cosine), and differences are wrapped. Drift beyond a fitted P90 should be distinguished from drift beyond the fitted maximum."""

novelty="""Distinguish [19] (Chew et al., VLP and CNC orientation) from [23] (Amsters et al., photodiodes and odometry with an IEKF and an external reference). Course from successive positions is established. Frame the contribution around closed-loop differential-drive fusion, independent Vive scoring and practical estimator trade-offs. Describe the LSTM’s 605-trial search and the empirical tuning of the EKF, and state that the LSTM has no calibrated predictive uncertainty. Verify any added Vive or learned-filtering citations against the reviewed bibliography before inserting them."""

write('02_improvement_assessment.md',f"""
# Iteration 2 improvement assessment

{paired_text}

{parity_text}

{comparator_text}

{recovery_text}

{ablation_text}

{fold_text}

{calibration_text}

{grid_text}

The supplement verifies sample alignment, logged history parity, prefix invariance, event categories, complete horizons, confirmation steps, solver status, and ablation feature removal. The original fits, calibration outputs and density results are read-only. The full round of longer LORO retraining, independent live calibrations, additional ablation seeds, sparse-only stopping and device latency remain outside these results.
""")
write('paper_modifications.md',f"""
# Manuscript modifications proposed for Sensors-117101-2026

## Abstract and conclusion

Lead with the closed-loop demonstration in the 1.0 × 0.9 m stop-and-measure testbed. State that in paired replay the calibrated position EKF had lower position and heading error than the deployed LSTM. Report weak LSTM recovery under rotations and combined disturbances. Scope the empirical claims to the recorded room and paths.

## Paired navigation evaluation

{paired_text}

{parity_text}

{comparator_text}

{fold_text}

## Input ablations

{ablation_text}

## Recovery

{recovery_text}

## Experimental methods and scope

{calibration_text}

{grid_text}

## Contributions and length

{novelty}

Merge physical and simulated capture sections with separate denominators. Consolidate limitations, shorten the controller hardware discussion, and move detailed per-run and fold tables to supplementary material. Check the requested 14-page target on the revised typeset manuscript.
""")
write('reviewer_response_draft.md',f"""
# Draft response to the reviewers

Manuscript Sensors-117101-2026. This draft proposes responses grounded in the supplement. Insert final manuscript locations once the paper edits are made.

## Reviewer 1

### 1. Different trajectories, repeats and uncertainty

{paired_text}

{parity_text}

### 2. Recovery weakness and physical tests

{recovery_text}

We propose reporting the rotational recovery weakness in the abstract and conclusion. The physical rotation demonstration had a peak error of approximately 77° on the reported interval.

### 3a. Tuning and uncertainty

The LSTM used a 605-trial search. The EKF used empirical straight and turning process covariances and VLP measurement covariance. We propose disclosing this tuning asymmetry and the absence of calibrated LSTM prediction uncertainty.

### 3b. Tracker-offset equations

The tracker yaw differs from the robot heading by 180°. The proposed equations subtract the 70 mm offset along the robot heading, consistent with the existing code and supported by the recorded turns.

### 4. Encoder calibration

{calibration_text}

### 5. Area and grid density

{grid_text}

## Reviewer 2

### 1. Paired replay and run-level evaluation

{paired_text}

{fold_text}

### 2. Classical comparators and computation

{comparator_text}

On these recordings, the calibrated classical baselines provide lower errors with a simpler estimation model. The evidence for LSTM use in this study comes from the closed-loop feasibility demonstration. Learned covariance and hybrid filtering are possible follow-up studies.

### 3. Ablations and drift

{ablation_text}

### 4. Recovery criterion and all-event errors

{recovery_text}

### 5. Contribution and earlier work

{novelty}

### 6. Scale and fingerprint density

{grid_text}

The abstract already identifies the workspace dimensions and the stop-and-measure protocol.

### 7. Tracker calibration and ground truth

{calibration_text}

### Organization and length

We propose consolidating the recovery and limitations material, shortening the edge implementation discussion, and moving the detailed replay and fold tables to the supplement. Final section numbers and page count are pending manuscript edits.
""")
