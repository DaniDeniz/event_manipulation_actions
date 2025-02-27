import dv
import pandas as pd
import os
import numpy as np
import argparse

current_id = 1

def process_aedat(event_file, group, aedat_dir, output_dir, subject_map, subject_counters):
    global current_id
    aedat_file = os.path.join(aedat_dir, f"{event_file}.aedat4")
    if not os.path.exists(aedat_file):
        print(f"File not found: {aedat_file}")
        return
    
    with dv.AedatFile(aedat_file) as aedat:
        events, frames = aedat["events"], {f.timestamp: f.image for f in aedat["frames"]}
        current_idx = 0

        for _, row in group.iterrows():
            start_idx, end_idx = row['start_event_idx'], row['end_event_idx']
            object_name, action_name = row['object'], row['action']
            start_time, end_time = None, None

            for event in events:
                if current_idx == start_idx:
                    start_time = event.timestamp
                if current_idx == end_idx:
                    end_time = event.timestamp
                    break
                current_idx += 1
            
            if start_time and end_time:
                frames_in_range = [frame for ts, frame in frames.items() if start_time <= ts <= end_time]
                if frames_in_range:
                    base_name = event_file.split("_")[0]
                    if base_name.endswith("2"):
                        base_name = base_name[:-1]
                    print(base_name)
                    key = (base_name, object_name, action_name)
                    if base_name not in subject_map:
                        subject_map[base_name] = f"s{current_id}"
                        current_id += 1
                    identifier = subject_map[base_name]
                    if key not in subject_counters:
                        subject_counters[key] = 0
                    counter = subject_counters[key]
                    dir_path = os.path.join(output_dir, object_name, action_name)
                    os.makedirs(dir_path, exist_ok=True)
                    
                    new_name = f"{identifier}_{object_name}_{action_name}_{counter:03d}.npy"
                    new_path = os.path.join(dir_path, new_name)
                    np.save(new_path, {"frames": np.array(frames_in_range), "timestamps": (start_time, end_time)})
                    print(f"Saved: {new_path}")
                    subject_counters[key] += 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process AEDAT4 files to video npy and rename them.")
    parser.add_argument("--aedat_dir", required=True, help="Directory containing AEDAT4 files")
    parser.add_argument("--csv_file", required=True, help="CSV file with event ranges")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    csv_data = pd.read_csv(args.csv_file)
    subject_map, subject_counters = {}, {}

    grouped = csv_data.groupby("event_id")
    for event_file, group in grouped:
        process_aedat(event_file, group, args.aedat_dir, args.output_dir, subject_map, subject_counters)

    print("Processing completed.")
