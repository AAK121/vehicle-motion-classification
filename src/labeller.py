"""
Video Frame Labelling Tool
Usage:
    python src/labeller.py --video_dir data/images/0000
    python src/labeller.py --merge
"""

import argparse
import csv
import glob
import os
import sys
import time

import cv2

from config import LABELS_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LABELS = {"h": "HALTED", "a": "AHEAD", "b": "BACKWARDS", "l": "SHARP-LEFT", "r": "SHARP-RIGHT"}
DEFAULT_LABEL = "AHEAD"
FPS = 3
FRAME_DELAY_MS = int(1000 / FPS)
AUTO_SAVE_EVERY = 10
DISPLAY_W, DISPLAY_H = 1280, 720

LABEL_GUIDE = """
=== LABELLING GUIDE ===
HALTED     : Scene frozen, no change between frames
AHEAD      : Road markings drift toward bottom, symmetric motion
BACKWARDS  : Scene contracts, road markings drift upward
SHARP-LEFT : Entire scene slides RIGHT (new content enters from right edge)
SHARP-RIGHT: Entire scene slides LEFT (new content enters from left edge)
NOTE: Gradual curves = AHEAD. Only label SHARP when panning is visually obvious.
======================
Controls:
  SPACE       : Toggle pause / resume
  H           : Label current frame HALTED      + advance
  A           : Label current frame AHEAD       + advance
  B           : Label current frame BACKWARDS   + advance
  L           : Label current frame SHARP-LEFT  + advance
  R           : Label current frame SHARP-RIGHT + advance
  LEFT / RIGHT: (paused) navigate one frame
  S           : Save progress and continue
  Q           : Save and quit
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_frames(video_dir):
    """Return sorted list of image paths in video_dir (png or jpg)."""
    # Only lowercase extensions — on Windows glob is case-insensitive so *.png
    # already matches *.PNG too. Using both would double-count every file.
    exts = ("*.png", "*.jpg", "*.jpeg")
    seen = set()
    paths = []
    for ext in exts:
        for p in glob.glob(os.path.join(video_dir, ext)):
            key = os.path.normcase(p)   # normalise case for dedup on Windows
            if key not in seen:
                seen.add(key)
                paths.append(p)
    paths.sort(key=lambda p: os.path.basename(p))
    return paths


def csv_path_for_folder(label_dir, folder_name):
    os.makedirs(label_dir, exist_ok=True)
    return os.path.join(label_dir, f"labels_{folder_name}.csv")


def load_existing_labels(csv_path, filenames):
    """Load existing labels from CSV. Returns dict {filename: label}."""
    labels = {}
    if not os.path.exists(csv_path):
        return labels
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["filename"]] = row["label"]
    return labels


def save_labels(csv_path, frame_paths, labels_dict):
    """Write labels to CSV with forward-fill for unlabelled frames."""
    last_label = DEFAULT_LABEL
    rows = []
    for idx, path in enumerate(frame_paths):
        fname = os.path.basename(path)
        label = labels_dict.get(fname)
        if label:
            last_label = label
        else:
            label = last_label
        rows.append((idx + 1, fname, label))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_no", "filename", "label"])
        writer.writerows(rows)


def find_resume_index(frame_paths, labels_dict):
    """Return index of first unlabelled frame, or len(frame_paths)-1 if all done."""
    for idx, path in enumerate(frame_paths):
        fname = os.path.basename(path)
        if fname not in labels_dict:
            return idx
    return len(frame_paths) - 1


def dataset_status(dataset_dir, label_dir):
    """Return (done_folders, remaining_folders) lists."""
    all_folders = sorted(
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )
    done, remaining = [], []
    for folder in all_folders:
        csv_file = csv_path_for_folder(label_dir, folder)
        if os.path.exists(csv_file):
            done.append(folder)
        else:
            remaining.append(folder)
    return done, remaining


def draw_overlay(frame, folder_name, frame_idx, total_frames, current_label, playing, last_label):
    """Draw HUD text and key guide onto frame (in-place)."""
    h, w = frame.shape[:2]
    status = "PLAYING" if playing else "PAUSED  (SPACE to start)"

    # Explicit label for this frame, or NA
    display_label = current_label if current_label else "NA"

    # Colour for the big label badge
    label_colors = {
        "AHEAD":       (100, 220, 100),
        "HALTED":      (0,   200, 255),
        "BACKWARDS":   (0,   100, 255),
        "SHARP-LEFT":  (255, 160,  50),
        "SHARP-RIGHT": (255,  80, 200),
        "NA":          (160, 160, 160),
    }
    badge_color = label_colors.get(display_label, (200, 200, 200))

    # --- Large label badge — top-right corner ---
    badge_font_scale = 1.2
    badge_thickness = 2
    (bw, bh), baseline = cv2.getTextSize(
        display_label, cv2.FONT_HERSHEY_SIMPLEX, badge_font_scale, badge_thickness)
    pad = 10
    bx2, by2 = w - 8, 8 + bh + pad * 2
    bx1 = bx2 - bw - pad * 2
    by1 = 8
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), badge_color, 2)
    cv2.putText(frame, display_label,
                (bx1 + pad, by1 + pad + bh),
                cv2.FONT_HERSHEY_SIMPLEX, badge_font_scale,
                (0, 0, 0), badge_thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, display_label,
                (bx1 + pad, by1 + pad + bh),
                cv2.FONT_HERSHEY_SIMPLEX, badge_font_scale,
                badge_color, badge_thickness, cv2.LINE_AA)

    # --- Top-left status block ---
    info_lines = [
        f"Folder : {folder_name}",
        f"Frame  : {frame_idx + 1} / {total_frames}",
        f"Status : {status}",
    ]
    x, y0, dy = 10, 30, 28
    for i, line in enumerate(info_lines):
        y = y0 + i * dy
        cv2.putText(frame, line, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2, cv2.LINE_AA)

    # --- Bottom key-guide bar (dark background strip) ---
    bar_h = 52
    bar_y = h - bar_h
    cv2.rectangle(frame, (0, bar_y), (w, h), (30, 30, 30), -1)

    key_items = [
        ("[H] HALTED", (100, 220, 100)),
        ("[A] AHEAD", (100, 220, 100)),
        ("[B] BACKWARDS", (100, 220, 100)),
        ("[L] SHARP-LEFT", (100, 220, 100)),
        ("[R] SHARP-RIGHT", (100, 220, 100)),
        ("[SPACE] Play/Pause", (220, 220, 100)),
        ("[<>] Navigate", (220, 220, 100)),
        ("[S] Save", (180, 180, 255)),
        ("[Q] Quit", (180, 180, 255)),
    ]
    font_scale = 0.52
    thickness = 1
    gap = 14
    cur_x = 8
    for text, color in key_items:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if cur_x + tw + gap > w:
            break
        cv2.putText(frame, text, (cur_x, bar_y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, text, (cur_x, bar_y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)
        cur_x += tw + gap

    # Second row of key guide
    note = "NOTE: Gradual curves = AHEAD. Only label SHARP-LEFT/RIGHT when panning is visually obvious."
    cv2.putText(frame, note, (8, bar_y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, note, (8, bar_y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (200, 200, 200), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main labelling loop
# ---------------------------------------------------------------------------


def run_labeller(video_dir, label_dir="labels"):
    video_dir = os.path.normpath(video_dir)
    folder_name = os.path.basename(video_dir)

    print(LABEL_GUIDE)

    frame_paths = load_frames(video_dir)
    if not frame_paths:
        print(f"ERROR: No images found in {video_dir}")
        sys.exit(1)

    total_frames = len(frame_paths)
    csv_file = csv_path_for_folder(label_dir, folder_name)
    labels_dict = load_existing_labels(csv_file, [os.path.basename(p) for p in frame_paths])

    if labels_dict:
        print(f"Resuming from existing CSV: {csv_file} ({len(labels_dict)} frames already labelled)")
    else:
        print(f"Starting fresh. {total_frames} frames to label.")

    frame_idx = find_resume_index(frame_paths, labels_dict)

    # Start PAUSED — user must press Space to begin
    playing = False
    # last_label: the label applied to frames during playback (auto-assign).
    # Derives from previous explicit key press, or the last label in the CSV when resuming.
    last_label = DEFAULT_LABEL
    if labels_dict:
        # Seed last_label from the most recently labelled frame before resume point
        for i in range(frame_idx, -1, -1):
            fn = os.path.basename(frame_paths[i])
            if fn in labels_dict:
                last_label = labels_dict[fn]
                break

    labelled_this_session = 0
    last_auto_save = frame_idx
    last_frame_time = time.time()

    cv2.namedWindow("Labeller", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Labeller", DISPLAY_W, DISPLAY_H)

    while True:
        fname = os.path.basename(frame_paths[frame_idx])
        current_label = labels_dict.get(fname, "")

        img = cv2.imread(frame_paths[frame_idx])
        if img is None:
            print(f"WARNING: Could not read {frame_paths[frame_idx]}, skipping.")
            frame_idx = min(frame_idx + 1, total_frames - 1)
            continue

        display = cv2.resize(img, (DISPLAY_W, DISPLAY_H))
        draw_overlay(display, folder_name, frame_idx, total_frames, current_label, playing, last_label)
        cv2.imshow("Labeller", display)

        # Wait duration: fast during playback, responsive when paused
        if playing:
            elapsed = time.time() - last_frame_time
            wait_ms = max(1, FRAME_DELAY_MS - int(elapsed * 1000))
        else:
            wait_ms = 50

        # waitKeyEx returns full extended keycode — required for arrow keys on Windows.
        # Regular waitKey masks to 8 bits and loses the high bytes that encode arrow keys.
        key_raw = cv2.waitKeyEx(wait_ms)
        key = key_raw & 0xFF

        # Normalise printable ASCII to lowercase so CapsLock state is irrelevant
        key_ch = chr(key).lower() if 0 < key < 128 else ""

        # Arrow key detection — covers Windows (2424832 / 2555904) and Linux (65361 / 65363)
        is_left  = key_raw in (2424832, 65361)
        is_right = key_raw in (2555904, 65363)

        # ---- Key handling ----
        if key_ch == "q":
            save_labels(csv_file, frame_paths, labels_dict)
            print(f"Saved {csv_file}. Quitting.")
            break

        elif key_ch == "s":
            save_labels(csv_file, frame_paths, labels_dict)
            print(f"Progress saved to {csv_file}.")
            last_auto_save = frame_idx

        elif key == ord(" "):
            playing = not playing
            last_frame_time = time.time()  # reset timer so first frame isn't skipped instantly

        elif key_ch == "h":
            last_label = "HALTED"
            labels_dict[fname] = last_label
            labelled_this_session += 1
            frame_idx = min(frame_idx + 1, total_frames - 1)

        elif key_ch == "a":
            last_label = "AHEAD"
            labels_dict[fname] = last_label
            labelled_this_session += 1
            frame_idx = min(frame_idx + 1, total_frames - 1)

        elif key_ch == "b":
            last_label = "BACKWARDS"
            labels_dict[fname] = last_label
            labelled_this_session += 1
            frame_idx = min(frame_idx + 1, total_frames - 1)

        elif key_ch == "l":
            last_label = "SHARP-LEFT"
            labels_dict[fname] = last_label
            labelled_this_session += 1
            frame_idx = min(frame_idx + 1, total_frames - 1)

        elif key_ch == "r":
            last_label = "SHARP-RIGHT"
            labels_dict[fname] = last_label
            labelled_this_session += 1
            frame_idx = min(frame_idx + 1, total_frames - 1)

        elif is_left:
            # Arrow keys always work — pause playback first
            playing = False
            frame_idx = max(frame_idx - 1, 0)

        elif is_right:
            playing = False
            frame_idx = min(frame_idx + 1, total_frames - 1)

        # ---- Auto-advance during playback ----
        if playing:
            now = time.time()
            if now - last_frame_time >= 1.0 / FPS:
                # Auto-label the current frame with last_label before advancing
                if fname not in labels_dict:
                    labels_dict[fname] = last_label
                frame_idx = min(frame_idx + 1, total_frames - 1)
                last_frame_time = now
                # Auto-pause at end of sequence
                if frame_idx == total_frames - 1:
                    playing = False

        # ---- Auto-save every N frames ----
        if abs(frame_idx - last_auto_save) >= AUTO_SAVE_EVERY:
            save_labels(csv_file, frame_paths, labels_dict)
            last_auto_save = frame_idx

    cv2.destroyAllWindows()

    # Final save
    save_labels(csv_file, frame_paths, labels_dict)

    # Summary
    print("\n--- Session Summary ---")
    print(f"Frames labelled this session : {labelled_this_session}")
    print(f"Total labelled in CSV        : {len(labels_dict)} / {total_frames}")

    # Dataset-wide status (guess dataset_dir as parent of video_dir)
    dataset_dir = os.path.dirname(video_dir)
    done, remaining = dataset_status(dataset_dir, label_dir)
    done_str = ", ".join(done) if done else "(none)"
    rem_str = ", ".join(remaining) if remaining else "(none)"
    print(f"\nDone     : {done_str}")
    print(f"Remaining: {rem_str}")


# ---------------------------------------------------------------------------
# Merge function
# ---------------------------------------------------------------------------


def run_merge(label_dir):
    label_dir = os.path.normpath(label_dir)

    csv_files = sorted(glob.glob(os.path.join(label_dir, "labels_*.csv")))
    if not csv_files:
        print(f"No per-folder CSVs found in {label_dir}")
        sys.exit(1)

    master_rows = []
    counts = {}

    for csv_file in csv_files:
        basename = os.path.basename(csv_file)           # labels_0000.csv
        video_id = basename[len("labels_"):-len(".csv")]  # 0000

        with open(csv_file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row["label"]
                master_rows.append({
                    "video_id": video_id,
                    "image_no": row["image_no"],
                    "filename": row["filename"],
                    "label": label,
                })
                counts[label] = counts.get(label, 0) + 1

    master_path = os.path.join(label_dir, "master_labels.csv")
    with open(master_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "image_no", "filename", "label"])
        writer.writeheader()
        writer.writerows(master_rows)

    total = len(master_rows)
    print(f"\nMerged {total} rows from {len(csv_files)} folders → {master_path}\n")
    print("Class distribution:")
    for label in ["AHEAD", "HALTED", "SHARP-LEFT", "SHARP-RIGHT", "BACKWARDS"]:
        n = counts.get(label, 0)
        pct = 100.0 * n / total if total else 0.0
        print(f"  {label:<12}: {n:>5} frames ({pct:>5.1f}%)")
    # Print any unexpected labels too
    for label, n in sorted(counts.items()):
        if label not in ("AHEAD", "HALTED", "SHARP-LEFT", "SHARP-RIGHT", "BACKWARDS"):
            pct = 100.0 * n / total if total else 0.0
            print(f"  {label:<12}: {n:>5} frames ({pct:>5.1f}%)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Video frame labelling tool")
    parser.add_argument("--video_dir", type=str, default=None,
                        help="Path to folder of images to label (e.g. path/to/0000)")
    parser.add_argument("--merge", action="store_true",
                        help="Merge all per-folder CSVs into master_labels.csv")
    parser.add_argument("--label_dir", type=str, default=str(LABELS_DIR),
                        help="Directory where label CSVs are stored (default: data/labels)")
    args = parser.parse_args()

    if args.merge:
        run_merge(args.label_dir)
    elif args.video_dir:
        run_labeller(args.video_dir, label_dir=args.label_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
