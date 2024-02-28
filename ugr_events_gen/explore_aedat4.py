import aedat
import os
import numpy as np
import tqdm
import argparse


def convert_aedat4_to_npy(aedat_file: str, dest_path: str):
    file_name = os.path.basename(aedat_file).split(".")[0]

    decoder = aedat.Decoder(aedat_file)
    selected_x = []
    selected_y = []
    selected_ts = []
    selected_p = []
    width = None
    height = None
    if decoder.id_to_stream()[0]['type'] == 'events':
        width = decoder.id_to_stream()[0]['width']
        height = decoder.id_to_stream()[0]['height']

    for packet in decoder:
        if "events" in packet:
            for event in packet["events"]:
                t, x, y, p = event
                selected_x.append(x)
                selected_y.append(y)
                selected_ts.append(t)
                selected_p.append(1 if p else -1)

    print("Finished iterations")

    segment = {
        "x": np.array(selected_x, dtype=np.uint32),
        "y": np.array(selected_y, dtype=np.uint32),
        "ts": np.array(selected_ts),
        "p": np.array(selected_p, dtype=np.int16),
        "max_width": width,
        "max_height": height
    }

    os.makedirs(dest_path, exist_ok=True)
    np.save(os.path.join(dest_path, "{}.npy".format(file_name)), segment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Aedat2Npy',
        description='Convert aedat4 events to npy format')

    parser.add_argument("--aedat_dir", help="Path to directory with files in aedat format")
    parser.add_argument("--destination_path", help="Path directory to save npy files")

    args = parser.parse_args()

    for aedat_basename in tqdm.tqdm(os.listdir(args.aedat_dir)):
        convert_aedat4_to_npy(aedat_file=os.path.join(args.aedat_dir, aedat_basename),
                              dest_path=args.destination_path)
