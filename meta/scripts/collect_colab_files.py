# Copy files declared in lesson front matter (colab-files) into the staged
# notebook tree before artifact upload. Colab resolves LFS pointers at runtime.
import argparse
import posixpath
import shutil
import sys
from pathlib import Path

from prepare_colab_notebook import normalized_colab_files, read_qmd_metadata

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
        root = (repo / docs_rel).resolve()
        candidate = root / relative
        if (
            candidate.is_file()
            and not candidate.is_symlink()
            and candidate.resolve().is_relative_to(root)
        ):
            return candidate
    return None


def _is_converted_qmd(qmd, docs_root):
    """Match the QMDs the notebook conversion loop skips."""
    relative = qmd.relative_to(docs_root)
    if "slideshow" in relative.parts[:-1]:
        return False
    return "plan" not in qmd.name and "stub" not in qmd.name


def collect(docs_root, sources):
    docs_root = Path(docs_root).resolve()
    if not docs_root.is_dir():
        print(f"Error: docs tree not found: {docs_root}", file=sys.stderr)
        return 1

    staged_root = docs_root.parent
    errors = []
    copied = []

    for qmd in sorted(docs_root.rglob("*.qmd")):
        if not _is_converted_qmd(qmd, docs_root):
            continue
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
            if not destination.resolve().is_relative_to(docs_root):
                errors.append(f"{qmd}: destination is outside the docs tree: {doc_rel}")
                continue
            if destination.is_symlink() or (destination.exists() and not destination.is_file()):
                errors.append(f"{qmd}: declared path is not a regular file: {doc_rel}")
                continue
            if destination.is_file():
                continue

            source = _find_source(sources, doc_rel)
            if source is None:
                errors.append(f"{qmd}: declared file not found in source checkouts: {doc_rel}")
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(doc_rel)

    if errors:
        print("Colab file collection failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    if copied:
        print(f"Copied {len(copied)} declared Colab file(s):")
        for doc_rel in copied:
            print(f"  {doc_rel}")
    else:
        print("No extra Colab files needed copying.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Copy colab-files declared in staged lesson front matter."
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
