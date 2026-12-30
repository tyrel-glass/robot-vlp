# Verified literature and proposed citation placement

| Source | Supported manuscript statement | Proposed location |
|---|---|---|
| Chew, Alam, Noble, Legg and Sen Gupta, *Electronics* 13(2), 368 (2024). [Publisher](https://doi.org/10.3390/electronics13020368) | Live photodiode VLP guided a Cartesian CNC end effector. The controller used VLP positions to determine movement direction. | Related work, existing key `chewVisibleLightPositioningBased2024` |
| Amsters, Demeester, Stevens and Slaets, *Sensors* 19(23), 5198 (2019). [Publisher](https://doi.org/10.3390/s19235198) | An IEKF combined photodiode intensities and odometry on a mobile robot. The experiments used a separate Marvelmind ultrasound reference and teleoperation. | Related work, existing key `amstersInDepthAnalysisUnmodulated2019` |
| Chen, Lu, Markham and Trigoni, IONet, *AAAI* 32(1) (2018). [Publisher](https://doi.org/10.1609/aaai.v32i1.12102) | A recurrent model estimates windowed motion from inertial measurements. | Related work, learned odometry |
| Haarnoja, Ajay, Levine and Abbeel, Backprop KF, *NeurIPS* 29 (2016). [Proceedings](https://proceedings.neurips.cc/paper/2016/hash/697e382cfd25b07a3e62275d3ee132b3-Abstract.html) | Differentiable filtering can learn state-estimation components end to end. A hybrid VLP filter could learn measurement covariance from signal quality, an approach for future evaluation here. | Discussion, learned filtering |
| Niehorster, Li and Lappe, *i-Perception* 8(3) (2017). [Publisher](https://doi.org/10.1177/2041669517708205) | Their headset experiments show how reference alignment and changes after tracking loss can affect accuracy. | Reference limitations, existing key `niehorsterAccuracyPrecisionPosition2017` |
| Bauer, Lienhart and Jost, *Sensors* 21(5), 1622 (2021). [Publisher](https://doi.org/10.3390/s21051622) | Controlled Vive Pro tests found reference-plane tilt and dependence on tracking geometry. | Reference limitations, tracker validation |

The reviewed package numbers Chew [19] and Amsters [23]. Cite by key and use the numbers produced by the revised build. The Vive studies use different setups from the robot recordings, so their numerical results cannot supply the missing calibration linkage or uncertainty here.
