# Hydrate files declared in lesson front matter (colab-files) into the staged
# notebook tree. comet_main.yml runs this before uploading the notebooks
# artifact, so a declared file outside the usual packaged extensions (or one
# still stored as an LFS pointer) is present for Colab.
import argparse
import posixpath
import shutil
import subprocess
import sys
from pathlib import Path

from prepare_colab_notebook import normalized_colab_files, read_qmd_metadata

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _is_lfs_pointer(path):
    try:
        with open(path, "rb") as handle:
            return handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX
    except OSError:
        return False


def _parse_source(value):
    repo, separator, docs = value.partition(":")
    if not separator or not repo or not docs:
        raise ValueError(f"expected REPO:PROJECT_DOCS, got {value!r}")
    return Path(repo), Path(docs)


def _docs_relative(doc_rel):
    prefix = "docs/"
    if not doc_rel.startswith(prefix):
        raise ValueError(f"declared path must be under docs/: {doc_rel!r}")
    return doc_rel[len(prefix):]


def _find_source(sources, doc_rel):
    """Return the first existing source file in declared priority order."""
    relative = _docs_relative(doc_rel)
    for repo, docs_rel in sources:
        candidate = repo / docs_rel / relative
        if candidate.is_file():
            return repo, docs_rel, candidate
    return None


def _git_lfs_pull(repo, repo_rel_path):
    print(f"  Pulling LFS object: {repo_rel_path}")
    result = subprocess.run(
        ["git", "-C", str(repo), "lfs", "pull", f"--include={repo_rel_path}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git lfs pull failed for {repo_rel_path}:\n{result.stdout}{result.stderr}"
        )


def collect(docs_root, sources):
    docs_root = Path(docs_root).resolve()
    if not docs_root.is_dir():
        print(f"Error: docs tree not found: {docs_root}", file=sys.stderr)
        return 1

    staged_root = docs_root.parent
    errors = []
    hydrated = []

    for qmd in sorted(docs_root.rglob("*.qmd")):
        metadata = read_qmd_metadata(qmd)
        lesson_rel = posixpath.normpath(
            posixpath.join("docs", qmd.parent.relative_to(docs_root).as_posix())
        )
        try:
            declared_files = normalized_colab_files(metadata, lesson_rel)
        except ValueError as error:
            errors.append(f"{qmd}: {error}")
            continue

        for doc_rel in declared_files:
            destination = staged_root / doc_rel
            if destination.is_dir():
                errors.append(f"{qmd}: declared path is a directory, not a file: {doc_rel}")
                continue
            if destination.exists() and not _is_lfs_pointer(destination):
                continue

            source = _find_source(sources, doc_rel)
            if source is None:
                errors.append(f"{qmd}: declared file not found in source checkouts: {doc_rel}")
                continue

            repo, docs_rel, source_path = source
            if _is_lfs_pointer(source_path):
                try:
                    _git_lfs_pull(
                        repo, (docs_rel / _docs_relative(doc_rel)).as_posix()
                    )
                except RuntimeError as error:
                    errors.append(f"{qmd}: {error}")
                    continue

            if not source_path.exists() or _is_lfs_pointer(source_path):
                errors.append(f"{qmd}: unresolved LFS pointer for declared file: {source_path}")
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            hydrated.append(doc_rel)

            if not destination.exists() or _is_lfs_pointer(destination):
                errors.append(f"{qmd}: declared file is missing or still an LFS pointer: {doc_rel}")

    if errors:
        print("Colab file collection failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    if hydrated:
        print(f"Hydrated {len(hydrated)} declared Colab file(s):")
        for doc_rel in hydrated:
            print(f"  {doc_rel}")
    else:
        print("No declared Colab files needed hydration.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Hydrate colab-files declared in staged lesson front matter."
    )
    parser.add_argument("--docs", required=True, help="staged docs tree, e.g. final-notebooks/docs")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="REPO:PROJECT_DOCS",
        help="source checkout and its project docs path, in priority order",
    )
    args = parser.parse_args(argv)

    try:
        sources = [_parse_source(value) for value in args.source]
    except ValueError as error:
        parser.error(str(error))
    if not sources:
        parser.error("at least one --source is required")

    return collect(args.docs, sources)


if __name__ == "__main__":
    sys.exit(main())
