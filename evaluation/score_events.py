"""Score a manual event-label pilot, keeping ambiguous annotations separate."""
from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path

PILOT_WINDOWS = ((200, 299), (400, 499))
EVENT_TYPES = ("in", "out", "zone_entry")


def read_events(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def match(reference: list[int], predicted: list[int], tolerance: int):
    """Maximize ordered, one-to-one matches within the given frame tolerance."""
    reference = sorted(reference)
    predicted = sorted(predicted)
    pairs = []
    missed = []
    extra = []
    i = j = 0
    while i < len(reference) and j < len(predicted):
        if predicted[j] < reference[i] - tolerance:
            extra.append(predicted[j])
            j += 1
        elif reference[i] < predicted[j] - tolerance:
            missed.append(reference[i])
            i += 1
        else:
            pairs.append((reference[i], predicted[j]))
            i += 1
            j += 1
    return pairs, missed + reference[i:], extra + predicted[j:]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manual", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--tolerance", type=int, default=5)
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")
    manual = read_events(args.manual)
    predicted = read_events(args.predictions)
    print("Reference windows (inclusive, zero-based):", PILOT_WINDOWS)
    print(f"One-to-one matching tolerance: ±{args.tolerance} frames")
    for kind in EVENT_TYPES:
        count = Counter()
        all_pairs = []
        all_missed = []
        all_extra = []
        all_ambiguous = []
        for start, end in PILOT_WINDOWS:
            r = [int(row["frame"]) for row in manual if
                 row["kind"] == kind and row["confidence"] == "clear" and start <= int(row["frame"]) <= end]
            u = [int(row["frame"]) for row in manual if
                 row["kind"] == kind and row["confidence"] == "uncertain" and start <= int(row["frame"]) <= end]
            p = [int(row["frame"]) for row in predicted if
                 row["kind"] == kind and start <= int(row["frame"]) <= end]
            pairs, missed, extras = match(r, p, args.tolerance)
            ambiguous_pairs, _, false_positives = match(u, extras, args.tolerance)
            count.update(reference=len(r), ambiguous_labels=len(u), predicted=len(p),
                         matched=len(pairs), missed=len(missed),
                         extra=len(false_positives), ambiguous_predictions=len(ambiguous_pairs))
            all_pairs.extend(pairs)
            all_missed.extend(missed)
            all_extra.extend(false_positives)
            all_ambiguous.extend(ambiguous_pairs)
        print(kind, dict(count))
        print("  matched (manual, predicted):", all_pairs)
        print("  missed manual frames:", all_missed)
        print("  unmatched predicted frames:", all_extra)
        print("  matches to uncertain manual flags (excluded from TP/FP):", all_ambiguous)


if __name__ == "__main__":
    main()
