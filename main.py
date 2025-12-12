from platform import python_version
import torch

import player_detector_simple
if __name__ == "__main__":
    print("PYTHON VERSION:"+ python_version())

    player_detector_simple.run_player_detector()
