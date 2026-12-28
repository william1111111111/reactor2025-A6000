from pathlib import Path
import argparse, json

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)
run = parser.parse_args().run
scores = []
for e in (2, 4, 6):
    s = json.loads((run / f"val{e}.json").read_text())["summary"]
    assert s["inputs"] == 1142 and s["input_reference_pairs"] == 81770
    outside = max(0.0, abs(s["FRDiv"] - 0.15) - 0.005)
    gap = max(0.0, 1.05 - s["FRC"]) / 1.05 + outside / 0.15
    scores.append((gap, s["FRD"], -s["FRC"], e))
print(run / f"epoch{min(scores)[-1]}.pt")
