Reviewer 1



=================================================================================================================================================================================================================================================================================
====================== Analysis to Run ===================

Run all estimators on all runs - calculate bootstrap confidnece.
Run leave one out validation

Comment on limitation of lack of repeats and confidnece interval
for the paper, what is the utility/purpose of the leave one out test on training data vs the rerun of all models on the 9 traiing runs - what is the high level way to frame this spilt

EKF did not have as much tuning?
20 step smoother (such as factor graph), EKF with spatially correlated bias. (then disscuss hybrid approaches such as learned noise covariances or differentiable filters)

Compare incremental window or realitive odometry to solve out of bounds odometery, removal of vlp heading and heading change, and vlp only sequence. (plot error against accumulated drift alongside trainign drift)? what does this mean?

Reassess the recovery stats
more fair baseline recovery.

Down sample vlp model capture. 

=================================================================================================================================================================================================================================================================================
====================== Naritive/minor changes ===================

What does the LSTM add - noting, but a demonstration of the approach. Classical approaches are more suited to this environment, it could be possible the variable step sizes, more complex trajectories, sensor fusiton may make the lstm approach more suitable. This should be future work.

State in intro/conclusins where lstm justifies cost. 

outline what paper adds in addtion of others showning pose from vlp.  [23] has planar vlp pose, what does closed loop, independent ground truth and learned fusion add - include work on learned odometry and filtering. 

State testbed size and stop and measure protocol in abstract/title

report vive to room calibration residuals
Live was used on recalibrated mapping - check distribution

tracker to robot yaw alignment?

fix sensor offset calibration
Tracker geometry correction

verify step size error/standard deviation


=================================================================================================================================================================================================================================================================================
====================== Changes/updates ===================

Abstract:
add comment that the lstm perhps does not warrent the added computaiton cost in this instance, (could possible add that that lstm flexibility may change this when expanding to more complex scenarios)

Introduction:
make the closed loop control more explicit in contribution 1 - lstm estimates were used to derive movement commands. 

VLP System Design and Calibration:
in VLP Fingerprint Dataset - indicate that a later section explores downsampling of this dense grid (refer to that section)

IV. Navidation Data Colledction and Encoder Calibration:
In'recording protocol' drop 'six first rows also follow a turn'. repharase 'reported offline settings' to state a set threshold. drop the 'the aquisitiaon version needed to veriry....' disclaimer.

c. raw observations and split:
replace the phrase 'network features' and make the section wording clearer. 

In "encoder calibration" simply state that a move request was 445 steps (devired from initial calibration). 
In "turn calibrtion" dont mention excluding rows or requiring vive changes to agree. bemtion removal of standard deviations. make it clearer that a first linear model was fitted, resituals identirfied and removed and a second liner model fitted. also make more explicit that a seperate liner model was fitted for each turn direction. 


V. Single Modality Navidation Models:
A. Encoder odometry: make the writing more readable.

VI learned fusion:
A feature engineering and sequential windows: Do not metion the wrapping topic as it made no differnce. Do not metinon that commands greater than 180 were excecuted without alteration.

Explain that we generated windows of length 25 and during hyperparameter tuning looked at using vairus length slices of this. 



Drop this : "The live implementation instead grew
the history from 20 to 25 rows and then slid at 25. We
distinguish replay of that history from the fixed-20 application
of the same weights."



C: 
drop the window number and write: “During hyperparameter tuning, the final 20% of windows from runs 1–8 were reserved for internal validation. This split fell within run 7, so adjacent training and validation windows shared samples. The final model was then trained on all eight runs, with run 9 used for early stopping and run 10 held out for testing.” (or similar)


VII. Navigation Performance:
A. Seperate closed-loop trajectories

add a short introduction here stating that after the offline data collection and model traiinging, 9 closed loop runs were undertaken where the position and pose estimates were used to derive ruther navigation commands. Outline that runs lasted at least 300 steps, with 300 steps being used for comparison.

rewrite; "We retained the
reviewed manifest’s one recording for each path under LSTM,
VLP and odometry feedback, with complete scoring rows for
all nine. Additional recordings are documented in Supplement
S1." to clearly explain that for each naivgation model we ran three runs, one for each trajectory - for 9 total runs. 


drop: "The saved controller requests 445.2 counts per live MOVE.
Logged steps are 111.7553 mm. The controller uses that
nominal distance directly and inverts separate turn fits before
integer conversion. Its turn fits differ from the historical offline
conversion (Supplement S7). The acquisition version for each
log is unverified. Replay takes requested turns and differences
of logged integrated coordinates. Executed counts and actual
travel per request remain unverified." and replace it with a short statement that the robot contorller encodes the fixed stepsize of 111.7553mm into 445 encoder counts, and maps desired heading change to steps, both using the calibration derived in the previous section. 

instead of: "At least 1◦ of turn preceded " say something along the lines of " A turn proceeded..."

Repharase the followig to more clearly communicate that it relates to the number of turns in a run: "The VLP, LSTM and odometry
counts were 747, 377 and 361 per 900 rows, respectively."




move VIII into the end of IX B.


IX. Offline Replay and Simulation:
Rewirte a more informative intro to this section, frame it as a further exploration given experinmental data. We need to outline that we explored ekf and lstm variants on a leave one out cross evaluation of the 10 training sets. and that we then compared the best performers on the 9 live runs. 

drop: "The historical single-run comparison
retains its original alignment protocol."

when presenting the model variants, create two sections, one for lstm and one for EKF, and in each have a subsention outlining each model. The following comments relate to the sections as is (make the changes listed, then do the sectino change)

A. LSTM input variants: instead of "The incremental model" use more explanatory language such a "A model with incremental odometry inputs"
We should state that keeping the same archetecture may not be fully indicitive of a full retuned model with the new inputs. 

drop "starting at
row 2, after the undefined course and course-change entries,
and first predict row 21."

B. Extended Kalman filters:
remove this: "For replay, runs 1–8 supply sample covariances of distance and
wrapped turn residuals against Vive, estimated separately for
|∆θk| < 1◦ and larger turns, and of finite VLP minus Vive
positions for R."

C. Spatial measurment model and causal 20-step solves
split 20-step solve into own subsection (as metioned above)



D. Leave-one-out comparison:
make it clear this was done for the vive-guided runs. 
use clearer working for "The
next recording supplied early stopping, wrapping after run 10."

use clearer wording for "Table VII separates the effect of the spatial
measurement model from the effect of solving over 20 steps"

drop: "These data were also used to select variants, so the table
describes the candidate comparisons."


E. Accumulated drift and input range
Change this section to something along the lines of 'exploration of findings' and have two sub sections - lstm input range, and VLP postion bias

for the lstm input range, drop "We also compared the endpoint encoder error with the fit-run distribution." and ", and 19 endpoints exceeded the largest fit-run encoder
error. The two checks capture different aspects of extrapola-
tion." and "These comparisons describe the observed runs.
Encoder drift can covary with elapsed motion and location."

introduce the section by stating that improved performance of the incremental lstm suggested that retaining full odometry position estimates hampered the model when inputs were out of bounds, and that to check that we did some analysis on out of range windows (the presnet findings)

for the ekf section state that the large improvement in the spatial ekf suggests bias in the data. then outline the vlp -vive data offset, state it could be a missalighen or dim light, alignment issue etc, that the lstm normilses this autmatically, and then compare an bias vlp corrected regular ekf on the same leave one out analysis against the positional ekf, indicating that performance could be explianed by that. 
pull and rephrase the following from section F (remove from F): "The mean VLP-minus-Vive residual across the fit record-
ings was (−16.17,−25.06)⊤mm, with variation across
the workspace. Frame registration, mounting geometry and
received-light differences could contribute. The spatial model
estimates a local mean from reference-labelled fit runs. The
LSTM also saw paired raw VLP features and Vive labels
during fitting and could learn systematic discrepancies."



F. Paired replay of nine recordings

make it clear models were trained/calibrated on the vive-derived data - not the 9 runs. 
drop this " Archived LSTM weights replayed
with the logged encoder history reproduced the live outputs to
within 0.0003 mm in position. We include this deployed model
and the single-modality estimates as references"

split into two subsections, the first stating that 5 models were run over all 9 runs - refer to table VIII. 

The second should outline the differnce between the spatial EKF and incremental lstm for each 9 runs and outlinen the bootstrap method and results. 
Mention that ekf outperforms across the board. 



G Simulated robot capture
replace this "We selected 50 events per class from the live recordings
using Vive geometry." with a more informative introduction. something along the lines of "To explore a models robustness to pertubations, we used the live recordings to construct 50 simulated captures of three different types: translation only, rotation only, and combined translation and rotation.”

refer to both table IX and Fig 9.
For Figure 9, plot the fraction of events within tolerance at each sample. At sample \(k\), count how many events have both position error below 50 mm and heading error below 10°. An event can leave tolerance as well as enter it, so the curve shows the initial recovery trend and how consistently each model stays within tolerance afterward.

State that lstm has poorer baseline performance but faster perturbation recoverly. try and fit the plots in a 1 column layout. 


H. Initilisation errors
replace "Each
replay began at the second of two VLP fixes separated by
at least 20 mm" with something like this "Each replay began at the second of two consecutive VLP fixes recorded one movement step apart (approximately 110 mm)."

Revise Section H around the live handover from odometry to the deployed LSTM. Replay each of the 50 segments twice, initialising odometry at the second VLP fix with either the Vive pose or the two-fix VLP pose. Use identical recorded movements in both replays and carry the encoder estimate through handover without resetting it.

Report median position and heading errors at three points:
- Start (row 0): the initial error under each starting method.
- Handover (row 19): compare odometry and the first LSTM prediction at the same pose. The starting row plus 19 moves provides the 20-sample history used in live navigation.
- Twenty moves later (row 39): compare the two LSTM replays to show how much of the starting-pose difference persists.
Describe this as a replay of the live handover protocol. Give the incremental LSTM one sentence explaining why its predictions are identical under both starting poses.
nclude the EKF at the same checkpoints and with the same two starting poses, but let it predict and update from the first move. The 20-sample warm-up is specific to the LSTM.

At row 19, compare odometry, the first deployed LSTM prediction, and the EKF estimate at the same robot pose. At row 39, report how much difference remains between the Vive-start and VLP-start replays for each estimator. Use the same EKF parameters and initial covariance in both replays so the comparison isolates the effect of the starting pose.

I’d label row 19 “first LSTM prediction” in the table. That makes clear why this checkpoint matters without implying the EKF also waited to start.


I. Historical single run-run comparison:
remove this section, move what is relevant to the short section just after the results of the leave one out analysis on vive derived data. 

J. Fingerprint density and RSS sensitivity:
Give a more informative intro. 

use phrasing more like this: "We used the same 304 validation locations for early stopping across all three grid spacings. These locations came from selected 200 × 200 mm squares distributed across the test area."

expand the reference to table XI (something like: Table XI shows a larger impact on lstm heading, and that VLP position error actually decreased with a corser grid.)

split the sensitivity into a subsection and expand slightly. 

X. Computaion and Deployment
drop "or 160,000 over 25 rows" and "The latter applies at 296 of the
300 scored endpoints per deployed log." 

bring back some of the original content for this section from the 1st paper revision, the high level stats for runnign on board processing, the time/computaiton stats that the reviewrs had requested. do not bring it all, but pull relevent details. 

XI. Conclusion and Future Work
A. Key findings
keep the opening sentnece, then expand that in later additional analysis it is indicated that lstm may not justify the additional computational cost over ekf. State that with differing parameters - variable step size, or continious deployemnt, further fusion it may, and that although baseline performance is indicated to be worse, simulations indicate it may recover faster from pertubations. 

C. Future directions
empahsis that a live trial comparing lstm and ekf is needed. 


=================================================================================================================================================================================================================================================================================
====================== stylistic points ===================

Do not make references such as "the reported offline settings", or "the offleine logs record...". make language more direct in that the experinments were configured such and such. avoid sounding like a post hock analysis, but frame language like a designed experinemnt. 

In the code, and subsequently the writeup we used a 1 degree turn thereshold to specify a turn, but in reality this was a binary flag and had nothing to do with the actual turn threshold, we could just have easilty checkedf for turn command !=0. I think we should tidy this up and remove reference to a 1 degree threshold as it is distracting. 


We should name the dataset collections by how the trajectories were generated. use "vive-guided runs" and "closed-loop trial recordings" to specify the runs. introduce this somewhere at the beginning of the paper and make sure all data references adhered to the convention. 





=================================================================================================================================================================================================================================================================================
====================== Reviewer responses ===================

State that at the begining of each run there was a missing vlp reading, and missing vlp heading chance for the first two steps, and that these were zero filled.






=================
===new experinemnts

- full training for all leave one out lstms
- 



=================================================================================================================================================================================================================================================================================
====================== Later review/exploration ===================
D Ground truth tracking with HTC vive:
This section is dense and it is unclear what we are saying, review and parse down - find out what 'reruns mean'




=================================================================================================================================================================================================================================================================================
====================== second round comments ===================

introduction:
contributions:
put 'live' in front of "closed loop control' for contrubution 1.
say in contribution 2 that we compare models by simulating performance on data already collected. 
Reword contribution 3 for clarity. 

reword "We
evaluated the selected EKF by replay." to something like "Unlike th lstm which controled live closed loop control, EKF comparisons were simulated on collected datasets limiting the utility of direct comparison" (or similar but better sounding).

III Experimental Setup:
D. Ground Truth Tracking with HTC Vive:
drop "As a check, we
removed nominal forward travel from tracker displacements
and projected the remainder onto the change in the forward
unit vector, dividing by its squared norm. Over 3,387 turns
exceeding 320 counts in magnitude, run medians of this arm
estimate spanned 69.58–70.06 mm."

IV Navidation Data Collection and Encoder Calibration:
B. Encoder Calibration:
remove refernces to "(Supplement S7)."

VI. Learned Fusion:
there needs ot be a section after C, this section needs to be titled something like performance on vive-driven navigation. it needs to refer to tabel VI 'vive-guided run 10' and outline results at a high level. 

VII. Navigation Performance
section VII needs to be titled something differnt, more like "model performance under live closed loop conditions"


VIII. Offline Replay and Simulation:
C. Leave-one-run-out-comparison:
drop "For context, our original test on Vive-guided run 10 used the
deployed weights with a fixed 20-sample window. We aligned
encoder position and heading to Vive at row 19 and initialized
the position EKF at that pose with zero covariance. Over rows
19–318, median position errors were 17.8 mm for the LSTM and 24.4 mm for the position EKF, with similar P90 errors
(34.9 and 34.6 mm). Median heading errors were 1.66◦ and
1.31◦, respectively. The 6.6 mm position advantage on this
trajectory did not persist across folds for the full LSTM" but include a summary in response to reviewr 2 on their comment on leave on out validation and how it led to differing results. 

D. Exploring the differnces between estimators:
rewrite this "These data cannot distinguish the causes." to something like "The causes cannot be distingushed from the data"

The entire D section can be condensed 20-25% or so. 

E. Paired replay of the closed-loop trial recordings:
drop the reference to Supplement S2. 


G. Initilisation errors:
remove "The history then grew to 25 samples and
slid forward one row per move."

This statement  "With the two-fix start, the first LSTM prediction reduced
median position error from 78.46 to 27.54 mm and heading
error from 13.15◦ to 3.30◦ relative to odometry at the same
pose (Table X). " should be expanded to day that this demonstrates that the lstm is capable of recovering, and that this continues over the next 20 steps. Also state the EKF performs better. 

The G section could be condensed by 20% or so. 

H. Fingerprint density and RSS sensitivity:
drop refernce to supplement s6.

because although the 
