"""
---------------------------------------------------------------------------
Edited from OpenCap: labValidationVideosToKinematics.py 
---------------------------------------------------------------------------

Copyright 2022 Stanford University and the Authors

Author(s): Scott Uhlrich, Antoine Falisse

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy
of the License at http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

This script processes videos to estimate kinematics. 
The dataset includes # subjects, with baseline walking and walking with feedback. 


We used a 3 camera configurations: 
    3 cameras at +/- 45deg and 0deg ('3-cameras');  
where 0deg faces the participant. 
To use OpenPose at default resolution, set the variable resolutionPoseDetection to
'default'. To use OpenPose with higher accuracy, set the variable 
resolutionPoseDetection to '1x1008_4scales'. Take a look at 
Examples/reprocessSessions for more details about OpenPose settings and the
GPU requirements. 
"""

# %% Paths and imports.
import os
import sys
import shutil
import yaml

repoDir = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),'../'))
sys.path.append(repoDir)

from main import main
from utils import importMetadata

# %% User inputs
# Path to the 'Data' folder. Trials are read from:
#   <dataDir>/<subject>/<session>/Videos/<Cam>/InputMedia/<trial>/<trial>.<ext>
dataDir = os.path.normpath(r'G:\Shared drives\HIT\A_OA-GO\Data')

# Subjects to process (folder names under <dataDir>).
subjects = ['S15']

# Sessions to process for every subject ('session_NearCams' and 'session_FarCams).
sessions = ['session_NearCams']

# Camera folders used for each session. The FIRST camera in each list is the
# reference camera whose InputMedia folder is used to list the trials.
sessionCameras = {
    'session_NearCams': ['Cam1b', 'Cam2b', 'Cam3b'],
    'session_FarCams':  ['Cam4b', 'Cam5b', 'Cam7b'],
}

# We only support OpenPose on Windows.
poseDetectors = ['OpenPose']

# this study uses a 3 camera setup
cameraSetups = ['3-cameras']

# Select the resolution at which you would like to use OpenPose. More details
# about the options in Examples/reprocessSessions. 
resolutionPoseDetection = '1x736_2scales'

# False = skip synchronizeVideos(); after OpenPose, keypoints load via
# loadPresynchronizedVideosAndFilter (assumes cameras are already aligned).
# True = run time-shift sync across cameras before triangulation.
runSynchronization = True

# Using the latest augmenter model
augmenter_model = 'v0.3'

# %% Data re-organization
# To reprocess the data, we need to re-organize the data so that the folder
# structure is the same one as the one expected by OpenCap. It is only done
# once as long as the variable overwriteRestructuring is False. To overwrite
# flip the flag to True.
overwriteRestructuring = False

# Restructure: if True, copy only <trial>_trimmed.mp4 from each trial folder and
# save it as <trial>.mp4 under InputMedia/<trial>/ (OpenCap resolves video via
# basename <trial> + extension; see getVideoExtension). Trials with no
# *_trimmed.mp4 are skipped. If False, restores original behavior (copy
# <trial>.avi only).
restructure_copy_trimmed_mp4_only = True

# If True, do not run main() on trials whose folder name contains "extrinsics"
# (e.g. already have calibration).
process_skip_extrinsics_trials = False

for subject in subjects:
    for session in sessions:
        pathSubject = os.path.join(dataDir, subject)
        pathVideos = os.path.join(pathSubject, session, 'Videos')
        for session in os.listdir(pathVideos):
            if 'Session' not in session:
                continue
            pathSession = os.path.join(pathVideos, session)
            pathSessionNew = os.path.join(dataDir, subject + '_' + session)
            if os.path.exists(pathSessionNew) and not overwriteRestructuring:
                continue
            os.makedirs(pathSessionNew, exist_ok=True)
            # Copy metadata
            pathMetadata = os.path.join(pathSubject, 'sessionMetadata.yaml')
            shutil.copy2(pathMetadata, pathSessionNew)
            pathMetadataNew = os.path.join(pathSessionNew, 'sessionMetadata.yaml')
            # Adjust model name
            sessionMetadata = importMetadata(pathMetadataNew)
            sessionMetadata['openSimModel'] = (
                'LaiUhlrich2022')
            with open(pathMetadataNew, 'w') as file:
                    yaml.dump(sessionMetadata, file)        
            for cam in os.listdir(pathSession):
                if "Cam" not in cam:
                    continue            
                pathCam = os.path.join(pathSession, cam)
                pathCamNew = os.path.join(pathSessionNew, 'Videos', cam)
                pathInputMediaNew = os.path.join(pathCamNew, 'InputMedia')
                # Copy videos.
                for trial in os.listdir(pathCam):
                    pathTrial = os.path.join(pathCam, trial)
                    if not os.path.isdir(pathTrial):
                        continue
                    pathTrialNew = os.path.join(pathInputMediaNew, trial)
                    os.makedirs(pathTrialNew, exist_ok=True)
                    if restructure_copy_trimmed_mp4_only:
                        src_trimmed = os.path.join(
                            pathTrial, trial + '_test.mp4')
                        if not os.path.isfile(src_trimmed):
                            continue
                        # Destination basename must be <trial>.<ext> so
                        # .../InputMedia/<trial>/<trial> matches getVideoExtension.
                        dst = os.path.join(pathTrialNew, trial + '.mp4')
                        shutil.copy2(src_trimmed, dst)
                    else:
                        pathVideo = os.path.join(pathTrial, trial + '.avi')
                        shutil.copy2(pathVideo, os.path.join(pathTrialNew,
                                                            trial + '.avi'))
                # Copy camera parameters
                pathParameters = os.path.join(pathCam, 
                                            'cameraIntrinsicsExtrinsics.pickle')
                shutil.copy2(pathParameters, pathCamNew)

# # %% Functions for re-processing the data.
def process_trial(trial_name=None, session_name=None, isDocker=False,
                  cam2Use=['all'],
                  intrinsicsFinalFolder='Deployed', extrinsicsTrial=False,
                  alternateExtrinsics=None, markerDataFolderNameSuffix=None,
                  imageUpsampleFactor=4, poseDetector='OpenPose',
                  resolutionPoseDetection='default', scaleModel=False,
                  bbox_thr=0.8, augmenter_model='v0.2', benchmark=False,
                  calibrationOptions=None, offset=True, dataDir=None,
                  run_synchronization=True):

    # Run main processing pipeline.
    main(session_name, trial_name, trial_name, cam2Use, intrinsicsFinalFolder,
          isDocker, extrinsicsTrial, alternateExtrinsics, calibrationOptions,
          markerDataFolderNameSuffix, imageUpsampleFactor, poseDetector,
          resolutionPoseDetection=resolutionPoseDetection,
          scaleModel=scaleModel, bbox_thr=bbox_thr,
          augmenter_model=augmenter_model, benchmark=benchmark, offset=offset,
          dataDir=dataDir, runSynchronization=run_synchronization)

    return

# %% Process trials.
# main() builds the session folder as <dataDir>/<sessionName>, so the
# session name passed to it is the relative path '<subject>/<session>'.
sessionList = [(subject, session)
               for subject in subjects for session in sessions]

for count, (subject, session) in enumerate(sessionList):
    sessionName = os.path.join(subject, session)
    cam2Use = sessionCameras[session]
    # Get trial names from the reference (first) camera.
    pathCam0 = os.path.join(dataDir, sessionName, 'Videos',
                            cam2Use[0], 'InputMedia')
    if not os.path.isdir(pathCam0):
        print('Skipping {}: {} not found.'.format(sessionName, pathCam0))
        continue
    print('=== Session {} ==='.format(sessionName))

    # Work around to re-order trials and have the extrinsics trial first, and
    # the static second (if available).
    trials_tmp = os.listdir(pathCam0)
    trials_tmp = [t for t in trials_tmp if
                  os.path.isdir(os.path.join(pathCam0, t))]
    session_with_static = False
    for trial in trials_tmp:
        if 'extrinsics' in trial.lower():
            extrinsics_idx = trials_tmp.index(trial)
        if 'static' in trial.lower():
            static_idx = trials_tmp.index(trial)
            session_with_static = True
    trials = [trials_tmp[extrinsics_idx]]
    if session_with_static:
        trials.append(trials_tmp[static_idx])
        for trial in trials_tmp:
            if ('static' not in trial.lower() and
                'extrinsics' not in trial.lower()):
                trials.append(trial)
    else:
        for trial in trials_tmp:
            if 'extrinsics' not in trial.lower():
                trials.append(trial)

    if process_skip_extrinsics_trials:
        trials = [t for t in trials if 'extrinsics' not in t.lower()]
    
    for poseDetector in poseDetectors:
        for cameraSetup in cameraSetups:
            # Process trial.
            for trial in trials:                
                print('Processing {}'.format(trial))
                
                # Detect if extrinsics trial to compute extrinsic parameters. 
                if 'extrinsics' in trial.lower():                    
                    extrinsicsTrial = True
                else:
                    extrinsicsTrial = False
                
                # Detect if static trial with neutral pose to scale model.
                if 'static' in trial.lower():                    
                    scaleModel = True
                else:
                    scaleModel = False
                
                # Session specific intrinsic parameters
                # if 'subject2' in sessionName or 'subject3' in sessionName:
                #     intrinsicsFinalFolder = 'Deployed_720_240fps'
                # else:
                intrinsicsFinalFolder = 'Deployed_720_60fps'                    
                    
                process_trial(trial,
                              session_name=sessionName,
                              cam2Use=cam2Use, 
                              intrinsicsFinalFolder=intrinsicsFinalFolder,
                              extrinsicsTrial=extrinsicsTrial,
                              markerDataFolderNameSuffix=cameraSetup,
                              poseDetector=poseDetector,
                              resolutionPoseDetection=resolutionPoseDetection,
                              scaleModel=scaleModel, 
                              augmenter_model=augmenter_model,
                              dataDir=dataDir,
                              run_synchronization=runSynchronization)