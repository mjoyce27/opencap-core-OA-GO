"""
Trim full trial videos into segments for OpenCap processing.  

"""


import subprocess
import os
import json
import sys
from fractions import Fraction
from pathlib import Path
import pandas as pd

# Change per subject
SUBJECT = "OA_GO_S01"
DATE = "7-7-2026" 

###############################################################################
# CONFIG
###############################################################################
# File Paths
DATA_DIR = Path(r"W:\OA_GaitRetraining\OA_GaitOutside")
# Full videos
VIDEO_DIR = Path(os.path.join(DATA_DIR, SUBJECT, "Videos"))
# Output trimmed videos here
TRIMMED_DIR = Path(os.path.join(DATA_DIR, SUBJECT, "TrimmedVideos"))
# excel file with frames to trim
TRIM_FILE = Path(r"G:\Shared drives\HIT\A_OA-GO\Data\VideoTrimming.xlsx")


# cams in each setup group
CAMERA_GROUPS = {
    "near": ["1b", "2b", "3b"],
    "far":  ["4b", "5b", "7b"],
}
# Folder naming pattern, e.g. "Cam1b"
def cam_folder_name(cam: str) -> str:
    return f"Cam{cam}"

VIDEO_EXT = ".mp4"

# Nominal frame rate. NTSC video reporting "59.94fps" is actually 60000/1001.
# Using an exact Fraction avoids drift when converting frame numbers to
# timestamps for ffmpeg.
NOMINAL_FPS = Fraction(60000, 1001)
 
# If True, ffprobe each input video and warn (not fail) if its actual fps
# doesn't match NOMINAL_FPS, or if cameras within the same group (near/far)
# don't match each other.
VERIFY_FPS = True
FPS_TOLERANCE = 0.02  # allowed absolute difference in fps before warning


# How to perform the cut:
#   True  -> use ffmpeg's `select` filter with StartFrame/EndFrame directly
#            (no time conversion at all, but decodes each video from the
#            start every time, so it's slower -- especially for windows
#            late in a video, or videos with many windows)
#   False -> convert frame numbers to a timestamp and use -ss for a fast,
#            accurate seek (same frame-accuracy, but quicker)
USE_FRAME_SELECT = False
 
# Re-encode settings. Re-encoding (rather than stream copy) is what makes
# frame-accurate trimming possible.
VIDEO_CODEC = ["-c:v", "libx264", "-crf", "16", "-preset", "fast"]
INCLUDE_AUDIO = False  # set True to keep audio 

###############################################################################


def get_actual_fps(video_path: Path) -> float:
    """Query the real frame rate of a video via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    num, den = result.stdout.strip().split("/")
    return float(num) / float(den)
 
 
def frame_to_seconds(frame_num: int) -> float:
    return float(Fraction(frame_num) / NOMINAL_FPS)


# function for reading the excel file with all trimming information
def load_windows(excel_path: Path, subject: str) -> list:
    """
    Returns a list of dicts:
        {trial, camsetup, segment_number, start_frame, num_frames}
    one per excel row (from the sheet matching `subject`), in row order.
    """
    all_sheets = pd.ExcelFile(excel_path, engine="openpyxl").sheet_names
    if subject not in all_sheets:
        raise ValueError(
            f"Sheet '{subject}' not found in {excel_path.name}. "
            f"Available sheets: {all_sheets}"
        )
 
    df = pd.read_excel(excel_path, sheet_name=subject, engine="openpyxl")
    df.columns = [c.strip().lower() for c in df.columns]
 
    required = {"trial", "camsetup", "segmentnumber", "startframe", "endframe"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Excel file is missing required column(s): {sorted(missing)}")
 
    rows = []
    for row_num, row in df.iterrows():
        trial = str(row["trial"]).strip()
        camsetup = str(row["camsetup"]).strip().lower()
 
        if camsetup not in CAMERA_GROUPS:
            raise ValueError(
                f"Row {row_num} (trial '{trial}'): CamSetup '{camsetup}' not recognized "
                f"(expected one of {list(CAMERA_GROUPS.keys())})"
            )
 
        segment_number = int(row["segmentnumber"])
        start_frame = int(row["startframe"])
        end_frame = int(row["endframe"])
        num_frames = end_frame - start_frame + 1
 
        if num_frames <= 0:
            raise ValueError(
                f"Row {row_num} (trial '{trial}'): EndFrame must be >= StartFrame"
            )
 
        rows.append({
            "trial": trial,
            "camsetup": camsetup,
            "segment_number": segment_number,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "num_frames": num_frames,
        })
 
    return rows

def trim_video_by_select(input_path: Path, output_path: Path, start_frame: int, end_frame: int) -> None:
    """
    Frame-accurate trim using ffmpeg's select filter, addressed purely by
    frame number (n) -- no time conversion. Decodes from the start of the
    file, so slower than the -ss method, especially for later windows.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
 
    select_expr = f"between(n\\,{start_frame}\\,{end_frame})"
    vf = f"select='{select_expr}',setpts=N/FRAME_RATE/TB"
 
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vf", vf,
        "-vsync", "vfr",  # older ffmpeg: use "-vsync", "vfr" instead
        *VIDEO_CODEC,
        "-an",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
 
 
def trim_video_by_seek(input_path: Path, output_path: Path, start_frame: int, num_frames: int) -> None:
    """
    Frame-accurate trim by converting the start frame to a timestamp and
    using -ss for a fast, accurate seek before decoding.
    """
    start_time = frame_to_seconds(start_frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
 
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_time:.6f}",
        "-i", str(input_path),
        "-frames:v", str(num_frames),
        *VIDEO_CODEC,
    ]
    if INCLUDE_AUDIO:
        duration = num_frames / float(NOMINAL_FPS)
        cmd += ["-t", f"{duration:.6f}", "-c:a", "aac"]
    else:
        cmd += ["-an"]
    cmd += [str(output_path)]
 
    subprocess.run(cmd, check=True, capture_output=True, text=True)
 
 
def trim_video(input_path: Path, output_path: Path, start_frame: int, end_frame: int, num_frames: int) -> None:
    if USE_FRAME_SELECT:
        trim_video_by_select(input_path, output_path, start_frame, end_frame)
    else:
        trim_video_by_seek(input_path, output_path, start_frame, num_frames)
 
 
def verify_fps_for_trial(trial: str, errors: list) -> None:
    """
    For a given trial, checks each camera group's 3 videos against each
    other and against NOMINAL_FPS, warning (not failing) on mismatch.
    """
    for group_name, cams in CAMERA_GROUPS.items():
        group_fps = {}
        for cam in cams:
            path = VIDEO_DIR / cam_folder_name(cam) / DATE / f"{trial}{VIDEO_EXT}"
            if not path.exists():
                continue
            try:
                group_fps[cam] = get_actual_fps(path)
            except Exception as e:
                print(f"  [WARN] Could not verify fps for {path}: {e}")
 
        if not group_fps:
            continue
 
        for cam, fps in group_fps.items():
            if abs(fps - float(NOMINAL_FPS)) > FPS_TOLERANCE:
                msg = (f"{trial} [{group_name}] {cam_folder_name(cam)} reports "
                       f"{fps:.4f}fps, expected ~{float(NOMINAL_FPS):.4f}fps")
                print(f"  [WARN] {msg}")
                errors.append(msg)
 
        fps_values = list(group_fps.values())
        if max(fps_values) - min(fps_values) > FPS_TOLERANCE:
            detail = ", ".join(f"{cam_folder_name(c)}={f:.4f}" for c, f in group_fps.items())
            msg = f"{trial} [{group_name} group] fps mismatch within group: {detail}"
            print(f"  [WARN] {msg}")
            errors.append(msg)


def main():
    if not TRIM_FILE.exists():
        sys.exit(f"Excel file not found: {TRIM_FILE}")
 
    print(f"Subject: {SUBJECT}")
    rows = load_windows(TRIM_FILE, SUBJECT)
    print(f"Loaded {len(rows)} window row(s) from sheet '{SUBJECT}'.\n")
 
    errors = []
 
    if VERIFY_FPS:
        trials = sorted({r["trial"] for r in rows})
        print("Checking frame rates per camera group...")
        for trial in trials:
            verify_fps_for_trial(trial, errors)
        print()
 
    for row in rows:
        trial = row["trial"]
        camsetup = row["camsetup"]
        segment_number = row["segment_number"]
        start_frame = row["start_frame"]
        end_frame = row["end_frame"]
        num_frames = row["num_frames"]
 
        for cam in CAMERA_GROUPS[camsetup]:
            input_path = VIDEO_DIR / cam_folder_name(cam) / DATE / f"{trial}{VIDEO_EXT}"
 
            if not input_path.exists():
                msg = f"MISSING input file, skipping: {input_path}"
                print(f"  [WARN] {msg}")
                errors.append(msg)
                continue
 
            out_name = f"{trial}_{segment_number}{VIDEO_EXT}"
            output_path = TRIMMED_DIR / cam_folder_name(cam) / out_name
 
            print(f"  {input_path.name:20s} [{cam_folder_name(cam)}] "
                  f"frame {start_frame:>6d} + {num_frames:>4d} frames -> {out_name}")
 
            try:
                trim_video(input_path, output_path, start_frame, end_frame, num_frames)
            except subprocess.CalledProcessError as e:
                msg = f"ffmpeg failed on {input_path} segment {segment_number}: {e.stderr[-500:]}"
                print(f"    [ERROR] {msg}")
                errors.append(msg)
 
    print("\nDone.")
    if errors:
        print(f"\n{len(errors)} issue(s) encountered:")
        for e in errors:
            print(f"  - {e}")
 
 
if __name__ == "__main__":
    main()