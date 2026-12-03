from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a human-readable attribution registry from approved asset manifests")
    parser.add_argument("--manifest", type=Path, required=True, help="Approved or cleaned asset JSONL")
    parser.add_argument("--output", type=Path, default=Path("ATTRIBUTION.md"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = ["# OMNIMESH dataset attribution registry", "", f"Generated asset records: {len(rows)}", ""]
    for row in sorted(rows, key=lambda item: str(item.get("asset_id", ""))):
        lines.extend([
            f"## {row.get('asset_id', 'unknown')}",
            f"- Category: {row.get('category', 'uncategorized')}",
            f"- Source: {row.get('source', 'not recorded')}",
            f"- Source URL: {row.get('source_url', 'not recorded')}",
            f"- License: {row.get('license', 'not recorded')}",
            f"- Author: {row.get('author', 'not recorded')}",
            f"- Attribution: {row.get('attribution', 'not recorded')}",
            f"- Asset SHA-256: {row.get('source_file_sha256', 'not recorded')}",
            "",
        ])
    lines.extend([
        "## Important", "",
        "This file records supplied provenance metadata; it is not legal verification. "
        "Before publication or commercial use, verify the item page, rights holder, license version, "
        "attribution requirements, dataset terms and rights to train on/redistribute derived outputs.",
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} attribution entries to {args.output}")


if __name__ == "__main__":
    main()
