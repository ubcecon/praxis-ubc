# Adds a Colab setup cell that pulls the notebook's lesson folder and declared
# files when run on Colab. Integrated into comet_main.yml.
import argparse
import json
import os
import re
import sys
from pathlib import Path

from prepare_colab_notebook import (
    is_r_kernelspec,
    normalized_colab_files,
    read_qmd_metadata,
    split_front_matter,
)

DEFAULT_BRANCH = "praxis-notebooks"
REPO_URL = "https://github.com/ubcecon/praxis-ubc.git"
REPO_DIR = "/content/praxis-ubc"
LFS_MEDIA_URL = "https://media.githubusercontent.com/media/ubcecon/praxis-ubc"
LFS_POINTER_LIMIT = 4096

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_R_CHUNK = re.compile(r"^\{r(?:[\s,}]|$)")


def _docs_dir(ipynb_path):
    # Repo-relative folder of the notebook on the praxis-notebooks branch,
    # e.g. docs/1_Getting_Started/getting_started_intro_to_data
    parts = Path(ipynb_path).parts
    indexes = [index for index, part in enumerate(parts) if part == "docs"]
    if not indexes:
        raise ValueError(f"notebook path is not under docs/: {ipynb_path}")
    return "/".join(parts[indexes[-1]:-1])


def _escape_sparse_pattern(path):
    """Escape a repo-relative path for a literal no-cone sparse pattern."""
    if "\n" in path or "\r" in path or "\0" in path:
        raise ValueError(f"Colab path contains a line break or NUL: {path!r}")
    escaped = []
    for char in path:
        if char in "\\*?[] \t":
            escaped.append("\\")
        escaped.append(char)
    return "".join(escaped)


def _sparse_patterns(lesson_rel, extra_files):
    # An anchored directory pattern selects the lesson recursively; declared
    # files are exact anchored patterns so sibling LFS objects stay untouched.
    patterns = [f"/{_escape_sparse_pattern(lesson_rel)}/"]
    seen = set(patterns)
    for file_rel in extra_files:
        pattern = f"/{_escape_sparse_pattern(file_rel)}"
        if pattern not in seen:
            seen.add(pattern)
            patterns.append(pattern)
    return patterns


def _has_r_chunk(text):
    # Walk top-level Markdown fences only: a nested (shorter) fence inside a
    # longer one is literal example text, not an executable R chunk.
    fence_char = None
    fence_length = 0
    for line in text.splitlines():
        match = _FENCE.match(line)
        if fence_char is not None:
            if match is None:
                continue
            marker, info = match.group(1), match.group(2)
            if marker[0] == fence_char and len(marker) >= fence_length and not info.strip():
                fence_char = None
            continue
        if match is None:
            continue
        marker, info = match.group(1), match.group(2)
        if marker[0] == "`" and "`" in info:
            continue
        if _R_CHUNK.match(info.strip()):
            return True
        fence_char = marker[0]
        fence_length = len(marker)
    return False


def _r_chr(values):
    if not values:
        return "character(0)"
    return "c(" + ", ".join(json.dumps(value) for value in values) + ")"


def _r_setup_cell(lesson_rel, extra_files, branch):
    patterns = _sparse_patterns(lesson_rel, extra_files)
    source = [
        "# praxis-colab-setup: on Colab, pull this notebook's folder and declared files. If on JupyterOpen do NOT run\n",
        'on_colab <- nzchar(Sys.getenv("COLAB_RELEASE_TAG"))\n',
        "if (!on_colab) {\n",
        '  message("Not running on Colab; skipping the Praxis notebook checkout. ",\n',
        '          "Open the lesson folder in your current environment.")\n',
        "} else {\n",
        f"  repo <- {json.dumps(REPO_DIR)}\n",
        f"  branch <- {json.dumps(branch)}\n",
        f"  lesson <- {json.dumps(lesson_rel)}\n",
        f"  files <- {_r_chr(extra_files)}\n",
        f"  patterns <- {_r_chr(patterns)}\n",
        f"  pointer_limit <- {LFS_POINTER_LIMIT}L\n",
        "  git <- function(...) {\n",
        "    args <- c(...)\n",
        '    out <- system2("git", shQuote(args), stdout = TRUE, stderr = TRUE,\n',
        '                   env = "GIT_LFS_SKIP_SMUDGE=1")\n',
        '    if (length(attr(out, "status")) && attr(out, "status") != 0L)\n',
        '      stop(paste("git", paste(args, collapse = " "), "failed:\\n",\n',
        '                 paste(out, collapse = "\\n")), call. = FALSE)\n',
        "    out\n",
        "  }\n",
        '  if (!dir.exists(file.path(repo, ".git"))) {\n',
        '    git("clone", "--depth", "1", "--filter=blob:none", "--sparse",\n',
        f'        "-b", branch, {json.dumps(REPO_URL)}, repo)\n',
        '  } else if (git("-C", repo, "rev-parse", "--abbrev-ref", "HEAD")[[1]] != branch) {\n',
        '    stop(paste("Checkout is on a different branch; expected", branch), call. = FALSE)\n',
        "  }\n",
        '  git("-C", repo, "sparse-checkout", "set", "--no-cone", "--", patterns)\n',
        "\n",
        "  is_link <- function(path) {\n",
        "    link <- Sys.readlink(path)\n",
        "    !is.na(link) && nzchar(link)\n",
        "  }\n",
        "  regular <- function(path) {\n",
        '    !is_link(path) && isTRUE(file_test("-f", path))\n',
        "  }\n",
        "  collect <- function(root) {\n",
        "    found <- character(0)\n",
        "    pending <- root\n",
        "    while (length(pending)) {\n",
        "      current <- pending[[length(pending)]]\n",
        "      pending <- pending[-length(pending)]\n",
        "      entries <- list.files(current, full.names = TRUE, all.files = TRUE, no.. = TRUE)\n",
        "      for (entry in entries) {\n",
        "        if (is_link(entry)) next\n",
        "        if (dir.exists(entry)) {\n",
        "          pending <- c(pending, entry)\n",
        '        } else if (file_test("-f", entry)) {\n',
        "          found <- c(found, entry)\n",
        "        }\n",
        "      }\n",
        "    }\n",
        "    found\n",
        "  }\n",
        "\n",
        '  missing <- files[!vapply(file.path(repo, files), regular, logical(1))]\n',
        '  if (length(missing)) stop(paste("Missing declared files:", paste(missing, collapse = ", ")), call. = FALSE)\n',
        "  lesson_dir <- file.path(repo, lesson)\n",
        '  if (is_link(lesson_dir) || !dir.exists(lesson_dir)) stop(paste("Missing lesson directory:", lesson), call. = FALSE)\n',
        "\n",
        "  selected <- unique(c(collect(lesson_dir), file.path(repo, files)))\n",
        '  header <- charToRaw("version https://git-lfs.github.com/spec/v1")\n',
        "  pointer_size <- function(path) {\n",
        "    size <- file.size(path)\n",
        "    if (is.na(size) || size > pointer_limit) return(NA_real_)\n",
        '    if (!identical(readBin(path, "raw", length(header)), header)) return(NA_real_)\n',
        '    entry <- grep("^size [0-9]+$", readLines(path, warn = FALSE), value = TRUE)\n',
        '    if (length(entry) != 1L) stop(paste("Invalid LFS pointer:", path), call. = FALSE)\n',
        '    as.numeric(sub("^size ", "", entry))\n',
        "  }\n",
        "  sizes <- vapply(selected, pointer_size, numeric(1))\n",
        "  pointers <- which(!is.na(sizes))\n",
        "  if (length(pointers)) {\n",
        '    revision <- git("-C", repo, "rev-parse", "HEAD")[[1]]\n',
        "    for (index in pointers) {\n",
        "      target <- selected[[index]]\n",
        "      relative <- substring(target, nchar(repo) + 2L)\n",
        "      temp <- tempfile(tmpdir = dirname(target))\n",
        '      parts <- strsplit(relative, "/", fixed = TRUE)[[1]]\n',
        '      encoded <- paste(vapply(parts, utils::URLencode, "", reserved = TRUE, repeated = TRUE), collapse = "/")\n',
        f'      url <- paste({json.dumps(LFS_MEDIA_URL)}, revision, encoded, sep = "/")\n',
        '      fetched <- tryCatch(utils::download.file(url, temp, mode = "wb", quiet = TRUE) == 0L,\n',
        "                          error = function(e) FALSE)\n",
        "      if (!fetched || !isTRUE(file.size(temp) == sizes[[index]]) ||\n",
        "          !is.na(pointer_size(temp)) || !file.rename(temp, target)) {\n",
        "        unlink(temp)\n",
        '        stop(paste("Could not download LFS file:", relative), call. = FALSE)\n',
        "      }\n",
        "    }\n",
        "  }\n",
        "\n",
        "  setwd(lesson_dir)\n",
        "}\n",
    ]
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def _python_setup_cell(lesson_rel, extra_files, branch):
    patterns = _sparse_patterns(lesson_rel, extra_files)
    source = [
        "# praxis-colab-setup: on Colab, pull this notebook's folder and declared files. If on JupyterOpen do NOT run\n",
        "try:\n",
        "    import google.colab  # noqa: F401\n",
        "except ImportError:\n",
        "    pass\n",
        "else:\n",
        "    import os\n",
        "    import subprocess\n",
        "    from pathlib import Path\n",
        "    from tempfile import TemporaryDirectory\n",
        "    from urllib.parse import quote\n",
        "    from urllib.request import urlretrieve\n",
        "\n",
        f"    repo = Path({json.dumps(REPO_DIR)})\n",
        f"    branch = {json.dumps(branch)}\n",
        f"    lesson = {json.dumps(lesson_rel)}\n",
        f"    files = {json.dumps(extra_files)}\n",
        f"    patterns = {json.dumps(patterns)}\n",
        f"    pointer_limit = {LFS_POINTER_LIMIT}\n",
        "\n",
        "    def git(*args):\n",
        '        result = subprocess.run(["git", *args], capture_output=True, text=True,\n',
        '                                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})\n',
        "        if result.returncode:\n",
        "            raise RuntimeError(f\"git {' '.join(args)} failed:\\n{result.stdout}{result.stderr}\")\n",
        "        return result.stdout.strip()\n",
        "\n",
        '    if not (repo / ".git").is_dir():\n',
        '        git("clone", "--depth", "1", "--filter=blob:none", "--sparse",\n',
        f'            "-b", branch, {json.dumps(REPO_URL)}, str(repo))\n',
        '    elif git("-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD") != branch:\n',
        '        raise RuntimeError(f"Checkout is on a different branch; expected {branch}")\n',
        '    git("-C", str(repo), "sparse-checkout", "set", "--no-cone", "--", *patterns)\n',
        "\n",
        "    def regular(path):\n",
        "        return not path.is_symlink() and path.is_file()\n",
        "\n",
        "    def lesson_files(root):\n",
        "        found = []\n",
        "        for directory, dirnames, filenames in os.walk(root, followlinks=False):\n",
        "            dirnames[:] = sorted(\n",
        "                name for name in dirnames\n",
        "                if not (Path(directory) / name).is_symlink()\n",
        "            )\n",
        "            for name in sorted(filenames):\n",
        "                path = Path(directory) / name\n",
        "                if regular(path):\n",
        "                    found.append(path)\n",
        "        return found\n",
        "\n",
        "    missing = [path for path in files if not regular(repo / path)]\n",
        "    if missing:\n",
        '        raise FileNotFoundError("Missing declared files: " + ", ".join(missing))\n',
        "\n",
        "    lesson_dir = repo / lesson\n",
        "    if lesson_dir.is_symlink() or not lesson_dir.is_dir():\n",
        '        raise FileNotFoundError("Missing lesson directory: " + lesson)\n',
        "\n",
        "    selected = dict.fromkeys(lesson_files(lesson_dir) + [repo / path for path in files])\n",
        "\n",
        '    header = b"version https://git-lfs.github.com/spec/v1"\n',
        "    def pointer_size(path):\n",
        "        if path.stat().st_size > pointer_limit:\n",
        "            return None\n",
        '        with path.open("rb") as handle:\n',
        "            if handle.read(len(header)) != header:\n",
        "                return None\n",
        '            sizes = [line[5:] for line in handle.read(pointer_limit).splitlines() if line.startswith(b"size ")]\n',
        "        if len(sizes) != 1 or not sizes[0].isdigit():\n",
        '            raise ValueError(f"Invalid LFS pointer: {path}")\n',
        "        return int(sizes[0])\n",
        "\n",
        "    pointers = [(path, size) for path in selected if (size := pointer_size(path)) is not None]\n",
        "    if pointers:\n",
        '        revision = git("-C", str(repo), "rev-parse", "HEAD")\n',
        "        for path, expected_size in pointers:\n",
        "            relative = path.relative_to(repo).as_posix()\n",
        "            with TemporaryDirectory(dir=path.parent) as scratch:\n",
        '                download = Path(scratch) / "payload"\n',
        "                try:\n",
        f'                    urlretrieve(f"{LFS_MEDIA_URL}/{{revision}}/{{quote(relative)}}", download)\n',
        "                except OSError as error:\n",
        '                    raise RuntimeError(f"Could not download LFS file: {relative}: {error}") from error\n',
        "                if download.stat().st_size != expected_size or pointer_size(download) is not None:\n",
        '                    raise RuntimeError("Could not download LFS file: " + relative)\n',
        "                download.replace(path)\n",
        "\n",
        "    os.chdir(lesson_dir)\n",
    ]
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def _validate_export(ipynb_path, nb, metadata):
    declared = metadata.get("kernelspec") if metadata else None
    if not is_r_kernelspec(declared):
        return

    kernelspec = (nb.get("metadata") or {}).get("kernelspec") or {}
    language = (kernelspec.get("language") or "").strip().lower()
    name = (kernelspec.get("name") or "").strip().lower()
    if language != "r" and name != "ir":
        raise RuntimeError(
            f"{ipynb_path}: this lesson declares an R Quarto kernel, but the "
            f"exported notebook uses kernelspec language={language!r}, name={name!r}. "
            "Refusing to publish a non-R notebook for an R lesson."
        )

    if not any(cell.get("cell_type") == "code" for cell in nb.get("cells", [])):
        # Text-only guides can declare an R kernel without containing R chunks.
        source = ipynb_path.with_suffix(".qmd")
        if source.is_file():
            body = split_front_matter(source.read_text(encoding="utf-8"))["body"]
            if _has_r_chunk(body):
                raise RuntimeError(
                    f"{ipynb_path}: the exported R notebook has no runnable code cells."
                )

    for index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", [])
        text = "".join(source) if isinstance(source, list) else str(source)
        if _has_r_chunk(text):
            raise RuntimeError(
                f"{ipynb_path}: R chunks were left as Markdown in cell {index} "
                "after conversion. Check the Quarto/R installation before publishing."
            )


def add_setup(ipynb_path, branch=DEFAULT_BRANCH):
    path = Path(ipynb_path)
    metadata = read_qmd_metadata(path.with_suffix(".qmd"))
    with open(path, encoding="utf-8") as handle:
        nb = json.load(handle)

    _validate_export(path, nb, metadata)

    lesson_rel = _docs_dir(path)
    extra_files = normalized_colab_files(metadata, lesson_rel)

    declared_r = is_r_kernelspec(metadata.get("kernelspec") if metadata else None)
    kernelspec = (nb.get("metadata") or {}).get("kernelspec") or {}
    language = (kernelspec.get("language") or "").strip().lower()
    name = (kernelspec.get("name") or "").strip().lower()
    is_r = declared_r or language == "r" or name == "ir"

    if is_r:
        cell = _r_setup_cell(lesson_rel, extra_files, branch)
    else:
        cell = _python_setup_cell(lesson_rel, extra_files, branch)

    cells = nb["cells"]
    # Place after the title markdown so the setup cell is the first thing users run.
    position = 1 if cells and cells[0]["cell_type"] == "markdown" else 0
    cells.insert(position, cell)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(nb, handle, indent=2, ensure_ascii=False)

    kind = "R" if is_r else "Python"
    extras = f", files: {', '.join(extra_files)}" if extra_files else ""
    print(f"Added {kind} Colab setup cell to {ipynb_path} (cd {lesson_rel}{extras})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Add a Colab setup cell to a converted notebook.")
    parser.add_argument("ipynb", help="converted notebook under final-notebooks")
    parser.add_argument(
        "--branch",
        default=os.environ.get("PRAXIS_NOTEBOOKS_BRANCH", DEFAULT_BRANCH),
        help=f"praxis-notebooks branch to fetch (default: {DEFAULT_BRANCH})",
    )
    args = parser.parse_args(argv)

    try:
        add_setup(args.ipynb, args.branch)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"Error adding Colab setup to {args.ipynb}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
