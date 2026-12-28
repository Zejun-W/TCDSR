"""Compare a generated report with the published split and feature summary."""
import argparse
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return {row["dataset"]: row for row in json.load(f)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    reference = read(Path(__file__).with_name("reference.json"))
    result = read(args.report)
    if not result or not result.keys() <= reference.keys():
        raise SystemExit("Expected one or more study datasets")
    for d, a in result.items():
        b = reference[d]
        for key in ["dimensions", "hidden", "binary_csr"]:
            if a[key] != b[key]:
                raise SystemExit(f"{d} differs in {key}")
        if a["archive_sha256"] != b["archive_sha256"]:
            print(d, "archive file differs in bytes. Check identifier mappings and provenance.")
        else:
            print(d, "archive checksum matches")
        print(d, "all five binary matrix coordinate sets match")
        if "text" in a:
            for view in ["full", "retained"]:
                for k in ["documents", "multiple", "empty_text", "terms", "zero_tfidf"]:
                    if a["text"][view][k] != b["text"][view][k]:
                        raise SystemExit(f"{d} differs in {view}/{k}")
            print(d, "both document and vocabulary summaries match")
        else:
            print(d, "text summaries not evaluated")
    print("Datasets checked:", ", ".join(sorted(result)))

