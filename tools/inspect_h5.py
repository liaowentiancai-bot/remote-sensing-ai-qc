import argparse

import h5py


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()

    with h5py.File(args.file, "r") as dataset:
        for key in dataset.keys():
            value = dataset[key]
            print(f"{key}: shape={value.shape} dtype={value.dtype}")


if __name__ == "__main__":
    main()
