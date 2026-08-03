from pathlib import Path
import subprocess
import json
import sys

NO_NETWORK_SIZE = 3568

def get_text_size(folder: Path):

    """
    From a path to a folder, get the size of the text (instructions) of the compiled code
    and save it with the other stats.
    """

    path = folder / "maupiti.o"
    result = subprocess.run(["size", path], capture_output=True, text=True)
    text_size = int(result.stdout.strip().splitlines()[1].split()[0])

    with open(folder / "stats.json", "r") as f:
        stats = json.load(f)
    stats["memory"]["text"] = text_size - NO_NETWORK_SIZE
    with open(folder / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

if __name__ == '__main__':
    get_text_size(Path(sys.argv[1]))