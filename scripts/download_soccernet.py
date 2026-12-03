"""
Download SoccerNet data into data/SoccerNet/ (needs the SoccerNet NDA / Hugging Face access).

Usage:
    python scripts/download_soccernet.py                                  # tracking train + test
    python scripts/download_soccernet.py --task spotting-ball-2024 --split valid test
"""
import argparse

from SoccerNet.Downloader import SoccerNetDownloader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="tracking")
    ap.add_argument("--split", nargs="+", default=["train", "test"])
    ap.add_argument("--dir", default="data/SoccerNet")
    a = ap.parse_args()
    SoccerNetDownloader(LocalDirectory=a.dir).downloadDataTask(task=a.task, split=a.split)


if __name__ == "__main__":
    main()
