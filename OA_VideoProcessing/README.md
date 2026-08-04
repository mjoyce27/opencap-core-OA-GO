This folder is copied from ReproducePaperResults and edited for processing videos for the out of lab OA gait retraining study.  



Overview of the files:
Edited:
- `VideosToKinematics.py`: computes kinematics from videos collected with sony cameras. Edited version of labValidationVideosToKinematics.py. 

Have not edited:
- `gatherSimulationResults.py`: loads the outputs from dynamic simulations and saves a file with kinematics and kinetics for each subject and activity.
- `computeScalars.py`: computes scalar values and averages time series data across activities for all participants.
- `makePaperPlots.py`: loads metrics averaged across subjects and generate plots for the paper.