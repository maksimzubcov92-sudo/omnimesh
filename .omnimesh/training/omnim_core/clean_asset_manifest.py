from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from build_npz_dataset import _vertex_material_channel, _vertex_rgba



def inspect_self_intersections(mesh: trimesh.Trimesh) -> tuple[int | None, str]:
    """Return selected intersecting-face count; None means the optional checker is unavailable."""
    try:
        import pymeshlab
    except ImportError:
        return None, "pymeshlab_not_installed"
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(
        vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
        face_matrix=np.asarray(mesh.faces, dtype=np.int32),
    ), "omnimesh_asset")
    ms.apply_filter("compute_selection_by_self_intersections_per_face")
    selected = np.asarray(ms.current_mesh().face_selection_array(), dtype=bool).reshape(-1)
    return int(selected.sum()), "pymeshlab_meshLab_self_intersection_filter"


def load_asset(path: Path, check_self_intersections: bool = False) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene", process=True)
    mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Unsupported geometry type: {type(mesh).__name__}")
    mesh.remove_unreferenced_vertices()
    mesh.process(validate=True)
    if len(mesh.vertices) < 8 or len(mesh.faces) < 6:
        raise ValueError("too few vertices/faces for a closed 3D object (minimum 8 vertices and 6 faces)")
    if len(mesh.faces) > 2_000_000:
        raise ValueError("more than 2,000,000 triangles; simplify before ingest")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("non-finite vertex coordinates")
    if not np.isfinite(mesh.bounds).all() or np.any(mesh.extents <= 1e-8):
        raise ValueError("invalid or degenerate bounding box")
    # Reject geometry that is effectively a flat sheet while keeping ordinary
    # thin solid objects (cards, laptops, panels). The ratio is scale-invariant.
    positive_extents = np.sort(np.asarray(mesh.extents, dtype=np.float64))
    minimum_extent_ratio = float(positive_extents[0] / max(positive_extents[-1], 1e-12))
    if minimum_extent_ratio < 5e-4:
        raise ValueError(f"flat sheet-like geometry: min/max extent ratio {minimum_extent_ratio:.6g} < 0.0005")
    degenerate = np.asarray(mesh.nondegenerate_faces(), dtype=bool)
    degenerate_ratio = float((~degenerate).mean()) if len(degenerate) else 1.0
    if degenerate_ratio > 0.005:
        raise ValueError(f"degenerate triangle ratio {degenerate_ratio:.3%} > 0.5%")
    if not mesh.is_winding_consistent:
        raise ValueError("inconsistent face winding")
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    if face_normals.shape != (len(mesh.faces), 3) or not np.isfinite(face_normals).all():
        raise ValueError("invalid or non-finite face normals")
    face_normal_lengths = np.linalg.norm(face_normals, axis=1)
    if np.any(face_normal_lengths < 1e-8):
        raise ValueError("zero-length face normals")
    if not mesh.is_watertight:
        raise ValueError("not watertight (cannot create reliable occupancy ground truth)")
    if not mesh.is_volume:
        raise ValueError("mesh is not a valid oriented volume")
    mesh.metadata["minimum_extent_ratio"] = minimum_extent_ratio
    intersection_count = None
    intersection_status = "not_checked"
    if check_self_intersections:
        intersection_count, intersection_status = inspect_self_intersections(mesh)
        if intersection_count is None:
            raise RuntimeError("Strict self-intersection audit requested, but PyMeshLab is not installed")
        if intersection_count > 0:
            raise ValueError(f"self-intersection checker selected {intersection_count} intersecting faces")
        mesh.metadata["self_intersection_report"] = {
            "faces": intersection_count, "method": intersection_status,
        }
    components = mesh.split(only_watertight=False)
    if len(components) > 64:
        raise ValueError(f"too many disconnected components: {len(components)}")
    areas = np.asarray([max(0.0, float(part.area)) for part in components])
    total_area = max(float(areas.sum()), 1e-9)
    largest_component_ratio = float(areas.max() / total_area) if len(areas) else 0.0
    if len(components) > 1 and largest_component_ratio < 0.35:
        raise ValueError("multi-object/scene-like asset: largest connected component < 35% total area")
    return mesh


def shape_signature(mesh: trimesh.Trimesh, resolution: int = 16) -> tuple[str, bytes]:
    """PCA-aligned normalized occupancy signature with sign ambiguity handled.

    This is a geometric near-duplicate heuristic, not a proof of equivalence or
    a substitute for image-embedding review on very symmetric objects.
    """
    copy = mesh.copy()
    vertices = np.asarray(copy.vertices, dtype=np.float64)
    center = vertices.mean(axis=0)
    centered = vertices - center
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    basis = eigenvectors[:, order]
    max_extent = float(np.max(copy.extents))
    if max_extent <= 1e-9:
        raise ValueError("zero-sized geometry")
    canonical = centered @ basis
    canonical *= 1.8 / max_extent
    # Resolve each PCA eigenvector sign by the skewness of the projected
    # vertex distribution. This avoids eight full voxelizations per asset.
    skew = np.mean(canonical ** 3, axis=0)
    signs = np.where(np.abs(skew) > 1e-10, np.sign(skew), 1.0)
    canonical *= signs[None, :]
    temp = trimesh.Trimesh(vertices=canonical, faces=np.asarray(copy.faces), process=False)
    vox = temp.voxelized(pitch=2.0 / resolution, method="subdivide").fill()
    points = np.asarray(vox.points, dtype=np.float32)
    grid = np.zeros((resolution, resolution, resolution), dtype=np.uint8)
    if len(points):
        ijk = np.floor((points + 1.0) * (resolution / 2.0)).astype(np.int32)
        valid = np.all((ijk >= 0) & (ijk < resolution), axis=1)
        ijk = ijk[valid]
        if len(ijk):
            grid[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = 1
    packed = np.packbits(grid.reshape(-1)).tobytes()
    return hashlib.sha256(packed).hexdigest(), packed

def hamming_bytes(left: bytes, right: bytes) -> float:
    if len(left) != len(right):
        return 1.0
    a, b = np.frombuffer(left, dtype=np.uint8), np.frombuffer(right, dtype=np.uint8)
    return float(np.unpackbits(np.bitwise_xor(a, b)).mean())


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash large source assets without reading the whole file into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class MultiIndexHammingIndex:
    """Disk-backed multi-index hashing for low-radius binary near-duplicate search.

    If the Hamming distance is <= r and the signature is split into r+1
    disjoint chunks, at least one chunk must be identical. The index therefore
    returns every possible match within the configured radius; exact Hamming
    distance is still checked before rejecting an asset.
    """

    def __init__(self, database_path: Path, threshold: float, signature_bytes: int = 512):
        self.signature_bytes = int(signature_bytes)
        self.signature_bits = self.signature_bytes * 8
        self.threshold = float(threshold)
        self.max_distance = int(math.floor(self.threshold * self.signature_bits + 1e-12))
        self.partition_count = max(1, self.max_distance + 1)
        if self.partition_count > self.signature_bytes:
            raise ValueError("Near-duplicate threshold creates more partitions than signature bytes")
        self.ranges = self._partition_ranges(self.signature_bytes, self.partition_count)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(database_path))
        self.connection.execute("PRAGMA journal_mode=OFF")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("PRAGMA temp_store=MEMORY")
        self.connection.execute(
            "CREATE TABLE chunks (partition_id INTEGER NOT NULL, chunk BLOB NOT NULL, asset_idx INTEGER NOT NULL, "
            "PRIMARY KEY (partition_id, chunk, asset_idx)) WITHOUT ROWID"
        )

    @staticmethod
    def _partition_ranges(total_bytes: int, partitions: int) -> list[tuple[int, int]]:
        base, remainder = divmod(total_bytes, partitions)
        ranges = []
        offset = 0
        for index in range(partitions):
            length = base + (1 if index < remainder else 0)
            ranges.append((offset, offset + length))
            offset += length
        return ranges

    def chunks(self, signature: bytes) -> list[tuple[int, bytes]]:
        if len(signature) != self.signature_bytes:
            raise ValueError(f"Expected {self.signature_bytes}-byte shape signature, got {len(signature)}")
        return [(index, signature[start:end]) for index, (start, end) in enumerate(self.ranges)]

    def candidates(self, signature: bytes) -> list[int]:
        chunks = self.chunks(signature)
        clauses = " OR ".join("(partition_id=? AND chunk=?)" for _ in chunks)
        parameters: list[Any] = []
        for partition_id, chunk in chunks:
            parameters.extend((partition_id, sqlite3.Binary(chunk)))
        query = f"SELECT DISTINCT asset_idx FROM chunks WHERE {clauses}"
        return [int(row[0]) for row in self.connection.execute(query, parameters)]

    def add(self, asset_index: int, signature: bytes) -> None:
        self.connection.executemany(
            "INSERT INTO chunks (partition_id, chunk, asset_idx) VALUES (?, ?, ?)",
            [(partition_id, sqlite3.Binary(chunk), int(asset_index)) for partition_id, chunk in self.chunks(signature)],
        )

    def close(self) -> None:
        self.connection.close()


def clean_manifest(
    source: Path,
    assets_root: Path,
    output: Path,
    report_path: Path,
    near_duplicate_threshold: float,
    require_materials: bool = True,
    require_self_intersection_check: bool = False,
) -> dict[str, Any]:
    """Stream the cleaning pipeline and avoid O(N^2) duplicate comparisons.

    Full rejection details are written to a sidecar JSONL. The main report keeps
    only a bounded sample so 100k-300k asset runs do not accumulate all errors
    in Python memory.
    """
    if not 0 <= near_duplicate_threshold <= 0.0075:
        raise ValueError("near_duplicate_threshold must be within 0..0.0075 for the exact multi-index search")
    assets_root = assets_root.resolve()
    source = source.resolve()
    output = output.resolve()
    report_path = report_path.resolve()
    if source == output:
        raise ValueError("Input and output manifests must be different files")
    output.parent.mkdir(parents=True, exist_ok=True)
    rejected_log = report_path.with_suffix(report_path.suffix + ".rejected.jsonl")

    approved_count = 0
    rejected_count = 0
    rejected_sample: list[dict[str, str]] = []
    signatures: list[bytes] = []
    signature_ids: list[str] = []
    shape_hashes: dict[str, str] = {}
    exact_hashes: dict[str, str] = {}
    category_counts: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="omnimesh-shape-dedupe-") as temp_dir:
        index = MultiIndexHammingIndex(Path(temp_dir) / "shape_index.sqlite3", near_duplicate_threshold)
        try:
            with source.open("r", encoding="utf-8") as source_handle, \
                    output.open("w", encoding="utf-8") as approved_handle, \
                    rejected_log.open("w", encoding="utf-8") as rejected_handle:
                for line_number, line in enumerate(source_handle, 1):
                    if not line.strip():
                        continue
                    asset_id = f"row-{line_number}"
                    try:
                        row = json.loads(line)
                        asset_id = str(row.get("asset_id", asset_id))
                        path = Path(str(row["asset_path"])).resolve()
                        if not path.is_file():
                            raise FileNotFoundError(path)
                        if assets_root not in path.parents:
                            raise ValueError("asset path is outside the approved assets root")

                        raw_digest = sha256_file(path)
                        if raw_digest in exact_hashes:
                            raise ValueError(f"exact file duplicate of {exact_hashes[raw_digest]}")

                        mesh = load_asset(path, check_self_intersections=require_self_intersection_check)
                        intersection_meta = mesh.metadata.get("self_intersection_report", {})
                        intersection_count = intersection_meta.get("faces")
                        intersection_status = intersection_meta.get("method", "not_checked")
                        if require_materials:
                            _, has_base_color = _vertex_rgba(mesh)
                            _, has_roughness = _vertex_material_channel(mesh, "roughness", 0.65)
                            _, has_metallic = _vertex_material_channel(mesh, "metallic", 0.0)
                            if not (has_base_color or has_roughness or has_metallic):
                                raise ValueError("no authored base colour, roughness or metallic material data")

                        shape_digest, signature = shape_signature(mesh)
                        duplicate_of = shape_hashes.get(shape_digest)
                        if duplicate_of is None:
                            for candidate_index in index.candidates(signature):
                                if hamming_bytes(signature, signatures[candidate_index]) <= near_duplicate_threshold:
                                    duplicate_of = signature_ids[candidate_index]
                                    break
                        if duplicate_of:
                            raise ValueError(f"shape duplicate/near-duplicate of {duplicate_of}")

                        category = str(row.get("category") or "uncategorized").strip().lower() or "uncategorized"
                        signature_index = len(signatures)
                        signatures.append(signature)
                        signature_ids.append(asset_id)
                        index.add(signature_index, signature)
                        shape_hashes[shape_digest] = asset_id
                        exact_hashes[raw_digest] = asset_id
                        category_counts[category] += 1
                        approved_row = {
                            **row,
                            "asset_id": asset_id,
                            "asset_path": str(path),
                            "category": category,
                            "source_file_sha256": raw_digest,
                            "shape_signature_sha256": shape_digest,
                            "geometry_quality": {
                                "vertices": int(len(mesh.vertices)),
                                "faces": int(len(mesh.faces)),
                                "watertight": bool(mesh.is_watertight),
                                "winding_consistent": bool(mesh.is_winding_consistent),
                                "connected_components": int(len(mesh.split(only_watertight=False))),
                                "bounds_extents": [float(v) for v in mesh.extents],
                                "minimum_extent_ratio": float(mesh.metadata.get("minimum_extent_ratio", 0.0)),
                                "face_normals_finite_nonzero": True,
                                "self_intersection_faces": intersection_count,
                                "self_intersection_check": intersection_status,
                            },
                        }
                        approved_handle.write(json.dumps(approved_row, ensure_ascii=False) + "\n")
                        approved_count += 1
                    except Exception as exc:
                        rejected_record = {
                            "line": str(line_number),
                            "asset_id": asset_id,
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                        rejected_handle.write(json.dumps(rejected_record, ensure_ascii=False) + "\n")
                        rejected_count += 1
                        if len(rejected_sample) < 100:
                            rejected_sample.append(rejected_record)
                index.connection.commit()
        finally:
            index.close()

    report = {
        "input_assets": approved_count + rejected_count,
        "approved_assets": approved_count,
        "rejected_assets": rejected_count,
        "category_counts": dict(category_counts),
        "near_duplicate_hamming_fraction_threshold": near_duplicate_threshold,
        "dedupe_method": "disk-backed multi-index Hamming search with exact candidate verification",
        "dedupe_partition_count": int(max(1, math.floor(near_duplicate_threshold * 4096 + 1e-12)) + 1),
        "dedupe_guarantee": "Candidate retrieval is complete for signatures whose Hamming distance is within the configured radius; shape signature itself remains a PCA-voxel heuristic, not semantic proof of equivalence.",
        "require_authored_material_data": require_materials,
        "require_self_intersection_check": require_self_intersection_check,
        "rejections_sample": rejected_sample,
        "rejections_sample_limit": 100,
        "rejections_truncated": rejected_count > len(rejected_sample),
        "rejection_log_jsonl": str(rejected_log),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter broken, non-manifold, scene-like and duplicate 3D assets")
    parser.add_argument("--manifest", type=Path, required=True, help="Approved JSONL from audit_asset_manifest.py")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/clean_assets.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("data/asset_cleaning_report.json"))
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.005)
    parser.add_argument("--allow-no-materials", action="store_true", help="Keep geometry-only objects; appearance losses remain masked")
    parser.add_argument("--require-self-intersection-check", action="store_true", help="Fail closed unless PyMeshLab checks each asset for self-intersecting faces")
    args = parser.parse_args()
    if not 0 <= args.near_duplicate_threshold <= 0.0075:
        parser.error("near-duplicate-threshold must be within 0..0.0075 (exact multi-index Hamming search)")
    report = clean_manifest(
        args.manifest, args.assets.resolve(), args.output, args.report, args.near_duplicate_threshold,
        require_materials=not args.allow_no_materials,
        require_self_intersection_check=args.require_self_intersection_check,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rejections"}, ensure_ascii=False, indent=2))
    if not report["approved_assets"]:
        raise SystemExit("No assets remain after geometry and duplicate filtering")


if __name__ == "__main__":
    main()
