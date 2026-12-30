"""Verify benchmark inputs, link original workstation files, or regenerate vectors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from retry_fixture import DATASETS, ROOT, dataset, text_for_doc, vector_paths
from sift_concurrency import DATA


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_inputs(workspace, manifest):
    for relative in manifest:
        target = ROOT / relative
        source = workspace / relative.replace("diagnostics/", "hybrid-diagnostics/", 1)
        if not target.exists():
            if not source.is_file():
                raise FileNotFoundError(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source.resolve())


def encode_vectors(model, device):
    from hybrid_client import BGEEncoder

    encoder = BGEEncoder(
        device=device, profile=ROOT / "embedding-profile.json", model_path=model
    )
    for name in DATASETS:
        docs, queries, _, _ = dataset(name)
        for path, texts, encode in zip(
            vector_paths(name),
            ([text_for_doc(doc) for doc in docs], [text for _, text in queries]),
            (encoder.encode_documents, encoder.encode_queries),
            strict=True,
        ):
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.asarray(encode(texts), dtype=np.float32))
                print(path.relative_to(ROOT), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--link-workspace", type=Path, help="Original course workspace root"
    )
    sources.add_argument(
        "--encode", type=Path, metavar="MODEL", help="Local pinned BGE snapshot"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-regenerated-vectors", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("RETRY-INPUTS.json").read_text())
    if args.link_workspace:
        link_inputs(args.link_workspace, manifest)
    if args.encode:
        encode_vectors(args.encode, args.device)
    for relative, expected in manifest.items():
        path = ROOT / relative
        actual = sha256(path)
        if actual != expected:
            if path.suffix != ".npy" or not args.allow_regenerated_vectors:
                raise SystemExit(f"SHA-256 mismatch: {path}")
            print(f"regenerated: {relative} ({actual})")
        else:
            print(f"verified: {relative}")
    for name in DATASETS:
        docs, queries, _, _ = dataset(name)
        for path, rows in zip(
            vector_paths(name), (len(docs), len(queries)), strict=True
        ):
            v = np.load(path, mmap_mode="r")
            assert v.shape == (rows, 768) and v.dtype == np.float32, path
    import h5py

    with h5py.File(DATA) as sift:
        assert sift["train"].shape == (1000000, 128)
        assert sift["test"].shape == (10000, 128)


if __name__ == "__main__":
    main()
