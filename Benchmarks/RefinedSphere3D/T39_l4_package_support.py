"""Verify a completed D96 L4 package against its support and frozen layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from T38_l4_surface_shell import (
    DEFAULT_LAYOUT,
    FROZEN_LAYOUT,
    FROZEN_LAYOUT_SHA256,
    buffered_blocks,
    check_source_inputs,
    check_support_case,
    check_surfel_snapshot,
    effective_lower_level_cuts,
    occupied,
    radial_extents,
    read_layout,
    sampled_ray_thickness,
    support_cells,
    validate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-snapshot", type=Path)
    parser.add_argument("--block-edge", type=int, choices=(2, 4), required=True)
    args = parser.parse_args()

    package = args.package.resolve(strict=True)
    layout = args.layout.resolve(strict=True)
    source_snapshot = (
        args.source_snapshot.resolve(strict=True)
        if args.source_snapshot is not None
        else None
    )
    provenance = check_support_case(package)
    inputs, input_hash = check_source_inputs(package)
    if Path(inputs["refinement.layout_file"]).resolve(strict=True) != layout:
        raise ValueError("Requested layout is not the completed package layout")
    manifest = json.loads((package.parent / "manifest.json").read_text())
    layout_hash = hashlib.sha256(layout.read_bytes()).hexdigest()
    if (
        layout_hash != manifest["layout_sha256"]
        or input_hash != manifest["input_sha256"]
    ):
        raise ValueError("Completed package layout or inputs differ from manifest")
    levels = read_layout(layout, expected_levels=5)
    if [len(boxes) for boxes in levels] != manifest["level_boxes"]:
        raise ValueError("Completed package layout box counts differ from manifest")
    if manifest["l4_block_edge"] != args.block_edge:
        raise ValueError("Completed package block edge differs from its manifest")
    if source_snapshot is None:
        if (
            hashlib.sha256(FROZEN_LAYOUT.read_bytes()).hexdigest()
            != FROZEN_LAYOUT_SHA256
            or layout_hash != FROZEN_LAYOUT_SHA256
            or manifest["support_source"] != "checked_in_frozen_layout"
            or manifest["frozen_layout_sha256"] != FROZEN_LAYOUT_SHA256
        ):
            raise ValueError("Completed package differs from the checked-in L4 layout")
        snapshot_provenance = {}
    else:
        snapshot_provenance = check_surfel_snapshot(source_snapshot, DEFAULT_LAYOUT)
        if manifest["support_source"] != str(source_snapshot) or any(
            manifest[key] != value for key, value in snapshot_provenance.items()
        ):
            raise ValueError(
                "Completed package manifest differs from its Surfel source"
            )
    valid_cells, guard_centers, cut_cells, records = support_cells(package)
    required, blocks = buffered_blocks(
        valid_cells, guard_centers, args.block_edge, buffer_cells=2
    )
    validate(levels, blocks, args.block_edge, cut_cells)
    lower_cuts = effective_lower_level_cuts(package, levels)
    if not cut_cells:
        raise ValueError("Completed package has no L4 cut-fluid cells")
    snapshot_report = {}
    if source_snapshot is not None:
        _, snapshot_guards, snapshot_cuts, snapshot_records = support_cells(
            source_snapshot, include_transport=False
        )
        extra_cuts = len(cut_cells - snapshot_cuts)
        missing_cuts = len(snapshot_cuts - cut_cells)
        extra_guards = len(guard_centers - snapshot_guards)
        missing_guards = len(snapshot_guards - guard_centers)
        if any((extra_cuts, missing_cuts, extra_guards, missing_guards)):
            raise ValueError(
                "Completed package changes sphere support: "
                f"cuts +{extra_cuts}/-{missing_cuts}, "
                f"guard centers +{extra_guards}/-{missing_guards}"
            )
        if records["surfels"] != snapshot_records["surfels"]:
            raise ValueError("Completed package changes the Surfel direction count")
        snapshot_report = {
            "source_cut_cells": len(snapshot_cuts),
            "source_guard_centers": len(snapshot_guards),
            "source_support_difference_cells": {
                "extra_cuts": extra_cuts,
                "missing_cuts": missing_cuts,
                "extra_guard_centers": extra_guards,
                "missing_guard_centers": missing_guards,
            },
        }
    if any(records[key] <= 0 for key in ("sources", "targets", "gradients")):
        raise ValueError("Completed V13 package has no transport or gradients")

    l4_cells = occupied(levels[4])
    thickness = sampled_ray_thickness(l4_cells)
    if (
        thickness["missing_surface_rays"]
        or thickness["sampled_min_inner_cells"] < 2.0
        or thickness["sampled_min_outer_cells"] < 2.0
    ):
        raise ValueError("L4 lacks two inner and outer cells on sampled rays")
    report = {
        "status": "l4_support_verified",
        "verification_scope": (
            "L4 support, guards, lower cuts and radial thickness; snapshot "
            "comparisons apply only when a source snapshot is supplied. "
            "This does not validate Surfel values or flow."
        ),
        "package": str(package),
        "layout": str(layout),
        "source_snapshot": str(source_snapshot)
        if source_snapshot is not None
        else None,
        "layout_sha256": layout_hash,
        "manifest_sha256": hashlib.sha256(
            (package.parent / "manifest.json").read_bytes()
        ).hexdigest(),
        **provenance,
        **snapshot_provenance,
        "support_records": records,
        "effective_lower_level_cut_cells": lower_cuts,
        **snapshot_report,
        "l4_cells": len(l4_cells),
        "l4_boxes": len(levels[4]),
        "l4_radial_extents": radial_extents(l4_cells),
        "l4_sampled_ray_thickness": thickness,
        "weighted_cell_updates_per_coarse_step": sum(
            math.prod(box[axis + 3] - box[axis] for axis in range(3)) * (1 << level)
            for level, boxes in enumerate(levels)
            for box in boxes
        ),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
