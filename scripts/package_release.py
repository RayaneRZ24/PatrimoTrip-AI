"""Build a source release from a verified earlier source archive and current files."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
EXTRA = (
    "README.md",
    "docs/*.md",
    "scripts/*.ps1",
    "scripts/*.py",
    "backups/2026-12-03-before-integration/manifest.json",
    "backups/2026-12-03-before-integration/recovered-readme.json",
    "experiments/marrakech/*.py",
    "experiments/marrakech/*.json",
    "experiments/marrakech/results/*/*.json",
    "experiments/marrakech/results/*/*.md",
    "experiments/reranker/*.py",
    "experiments/reranker/*.md",
    "experiments/reranker/*.json",
    "experiments/reranker/*.txt",
    "experiments/reranker/data*/*.json",
    "experiments/reranker/data*/*.md",
    "experiments/reranker/results/*/*.json",
    "models/mmarco-minilm/provenance.json",
    "morocco-marrakech-v1/*.py",
    "morocco-marrakech-v1/*.json",
    "morocco-marrakech-v1/*.md",
    "morocco-marrakech-v1/*.html",
    "morocco-marrakech-v1/images/*.jpg",
    "morocco-marrakech-v1/results/marrakech-textes.zip",
    "morocco-marrakech-v1/results/snapshot-checksums.json",
    "morocco-marrakech-v1/results/text-acquisition.json",
    "morocco-marrakech-v1/text-snapshots/*.json",
    "morocco-marrakech-v1/reviewed-rag-v1/README.md",
    "morocco-marrakech-v1/reviewed-rag-v1/corpus/*",
    "morocco-marrakech-v1/reviewed-rag-v1/results/*.json",
    "morocco-marrakech-v1/reviewed-rag-v1/results/*.md",
    "morocco-marrakech-v1/visual-pilot-v1/*.json",
    "morocco-marrakech-v1/visual-pilot-v1/*.html",
    "morocco-marrakech-v1/visual-pilot-v1/images/*.jpg",
    "morocco-marrakech-v1/visual-candidates-v1/*.json",
    "morocco-marrakech-v1/visual-candidates-v1/*.md",
    "morocco-marrakech-v1/visual-candidates-v1/*.html",
    "morocco-marrakech-v1/visual-candidates-v1/images/*.jpg",
    "morocco-marrakech-v1/source-reviews/*.json",
    "morocco-marrakech-v1/source-reviews/*.md",
    "morocco-marrakech-v1/source-reviews/imported/*",
)
MANIFEST = "MANIFESTE-REMISE.json"


def collect(base):
    with ZipFile(base) as archive:
        if archive.testzip() is not None:
            raise ValueError("L’archive de référence est corrompue.")
        names = {item.filename for item in archive.infolist() if not item.is_dir()}
    names.discard(MANIFEST)
    paths = {PurePosixPath(name) for name in names}
    for pattern in EXTRA:
        paths.update(PurePosixPath(path.relative_to(ROOT).as_posix())
                     for path in ROOT.glob(pattern) if path.is_file())
    for manifest in (
        ROOT / "morocco-marrakech-v1" / "checksums.json",
        ROOT / "experiments" / "reranker" / "data" / "manifest.json",
        ROOT / "experiments" / "reranker" / "data-expanded" / "manifest.json",
    ):
        if not manifest.is_file():
            continue
        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        entries = manifest_data.get("files_sha256", manifest_data.get("files", {}))
        if isinstance(entries, dict):
            for name in entries:
                paths.add(PurePosixPath(manifest.parent.relative_to(ROOT).as_posix()) / name)
    pilot = ROOT / "morocco-marrakech-v1"
    for flat_manifest in (
        pilot / "checksums.json",
        pilot / "reviewed-rag-v1" / "corpus" / "checksums.json",
        ROOT / "backups" / "2026-12-03-before-integration" / "manifest.json",
    ):
        if flat_manifest.is_file():
            entries = json.loads(flat_manifest.read_text(encoding="utf-8"))
            base_dir = PurePosixPath(flat_manifest.parent.relative_to(ROOT).as_posix())
            paths.update(base_dir / name for name in entries)
    original_files = pilot / "source-reviews" / "original-files.json"
    if original_files.is_file():
        entries = json.loads(original_files.read_text(encoding="utf-8"))
        paths.update(PurePosixPath(name) for name in entries)
    paths.add(PurePosixPath("morocco-marrakech-v1/.gitignore"))
    paths.update(PurePosixPath(path.relative_to(ROOT).as_posix())
                 for path in (pilot / "text-snapshots").glob("*.json"))
    for path in paths:
        if path.is_absolute() or ".." in path.parts or "\\" in str(path):
            raise ValueError(f"Chemin non valide : {path}")
        if not (ROOT / path).is_file() or not (ROOT / path).resolve().is_relative_to(ROOT):
            raise ValueError(f"Fichier source absent ou externe : {path}")
    return sorted(paths)


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def package(base, destination):
    paths = collect(base)
    checks = {}
    with ZipFile(destination, "x", ZIP_DEFLATED) as archive:
        for name in paths:
            source = ROOT / name
            with source.open("rb") as stream:
                checks[str(name)] = digest(stream)
            archive.write(source, str(name))
        manifest = {"format": 1, "files_sha256": checks}
        archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with ZipFile(destination) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(paths) + 1:
            raise ValueError("Échec de validation de l’archive.")
        for name, expected in checks.items():
            with archive.open(name) as stream:
                if digest(stream) != expected:
                    raise ValueError(f"Empreinte différente : {name}")
    with destination.open("rb") as stream:
        print(f"{destination} | {len(paths) + 1} fichiers | SHA256 {digest(stream)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    package(options.base, options.output)
