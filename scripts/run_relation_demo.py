"""Budgeted truck-behind-car lookup on synthetic paired track windows."""
import argparse
import json
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "truck_behind_car.json"


def truck_behind_car(window):
    car, truck = window["car"], window["truck"]
    car_start, car_end = car["positions"]
    truck_start, truck_end = truck["positions"]
    return (
        car["track_id"] != truck["track_id"]
        and car["lane"] == truck["lane"]
        and car_end >= car_start and truck_end >= truck_start
        and truck_start < car_start and truck_end < car_end
    )


def score_intervals(returned, events):
    """Score up to ten windows for a single query and video."""
    overlaps = [
        [i for i, (left, right) in enumerate(events) if max(start, left) < min(end, right)]
        for start, end in returned[:10]
    ]
    # A relevant window contributes to precision. Each event can earn recall once.
    owner = {}

    def match(window, visited):
        for event in overlaps[window]:
            if event in visited:
                continue
            visited.add(event)
            if event not in owner or match(owner[event], visited):
                owner[event] = window
                return True
        return False

    for window in range(len(overlaps)):
        match(window, set())
    return {
        "precision@10": sum(bool(hits) for hits in overlaps) / 10,
        "recall@10": len(owner) / len(events) if events else None,
    }


def run(example, budget):
    if budget < 0:
        raise ValueError("budget must be non-negative")
    windows = example["windows"]
    results = []
    checked = 0
    for window in windows:
        if checked == budget or len(results) == 10:
            break
        checked += 1
        if truck_behind_car(window):
            results.append({
                "interval": window["interval"],
                "car_id": window["car"]["track_id"],
                "truck_id": window["truck"]["track_id"],
            })
    return {
        "query": "truck behind car",
        "video_id": example["video_id"],
        "candidate_count": len(windows),
        "budget": budget,
        "logical_checks": checked,
        "returned_count": len(results),
        "results": results,
        "metrics": score_intervals([row["interval"] for row in results], example["events"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE)
    parser.add_argument("--budget", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be non-negative")
    example = json.loads(args.input.read_text(encoding="utf-8"))
    print(json.dumps(run(example, args.budget), indent=2))


if __name__ == "__main__":
    main()
