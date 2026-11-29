# Adds a Colab setup cell that pulls the notebook's lesson folder and declared
# files when run on Colab. Integrated into comet_main.yml.
import argparse
import json
import os
import posixpath
import re
import shlex
import sys
from pathlib import Path
from urllib.parse import quote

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


def _sparse_dirs(lesson_rel, extra_files):
    directories = [lesson_rel]
    for file_rel in extra_files:
        parent = posixpath.dirname(file_rel)
        if parent and parent not in directories:
            directories.append(parent)
    return directories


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
    paths = _sparse_dirs(lesson_rel, extra_files)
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
        f"  paths <- {_r_chr(paths)}\n",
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
        '  git("-C", repo, "sparse-checkout", "set", paths)\n',
    ]
    if extra_files:
        source += [
            f"  files <- {_r_chr(extra_files)}\n",
            '  missing <- files[!file_test("-f", file.path(repo, files))]\n',
            '  if (length(missing)) stop(paste("Missing declared files:", paste(missing, collapse = ", ")), call. = FALSE)\n',
            '  header <- charToRaw("version https://git-lfs.github.com/spec/v1")\n',
            '  pointer <- function(path) identical(readBin(path, "raw", length(header)), header)\n',
            '  revision <- git("-C", repo, "rev-parse", "HEAD")[[1]]\n',
            "  for (path in files) {\n",
            "    target <- file.path(repo, path)\n",
            "    if (!pointer(target)) next\n",
            "    temp <- tempfile(tmpdir = dirname(target))\n",
            '    parts <- strsplit(path, "/", fixed = TRUE)[[1]]\n',
            '    encoded <- paste(vapply(parts, utils::URLencode, "", reserved = TRUE), collapse = "/")\n',
            f'    url <- paste({json.dumps(LFS_MEDIA_URL)}, revision, encoded, sep = "/")\n',
            '    fetched <- tryCatch(utils::download.file(url, temp, mode = "wb", quiet = TRUE) == 0L,\n',
            "                        error = function(e) FALSE)\n",
            "    if (!fetched || !file.exists(temp) || file.size(temp) <= 0 ||\n",
            "        pointer(temp) || !file.rename(temp, target)) {\n",
            "      unlink(temp)\n",
            '      stop(paste("Could not download LFS file:", path), call. = FALSE)\n',
            "    }\n",
            "  }\n",
        ]
    source += [
        '  if (!dir.exists(file.path(repo, lesson))) stop(paste("Missing lesson directory:", lesson), call. = FALSE)\n',
        "  setwd(file.path(repo, lesson))\n",
        "}\n",
    ]
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def _legacy_python_setup_cell(lesson_rel, branch):
    repo = REPO_DIR if branch == DEFAULT_BRANCH else f"{REPO_DIR}-{quote(branch, safe='')}"
    source = [
        "# praxis-colab-setup: on Colab, pull this notebook's folder and declared files. If on JupyterOpen do NOT run\n",
        "try:\n",
        "    import google.colab  # noqa: F401\n",
        f"    !git clone --depth 1 --filter=blob:none --sparse -b {shlex.quote(branch)} {REPO_URL} {shlex.quote(repo)}\n",
        f"    !git -C {shlex.quote(repo)} sparse-checkout set {shlex.quote(lesson_rel)}\n",
        f"    %cd {repo}/{lesson_rel}\n",
        "except ImportError:\n",
        "    pass\n",
    ]
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def _python_setup_cell(lesson_rel, extra_files, branch):
    paths = _sparse_dirs(lesson_rel, extra_files)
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
        f"    paths = {json.dumps(paths)}\n",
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
        '    git("-C", str(repo), "sparse-checkout", "set", *paths)\n',
        "\n",
        "    missing = [path for path in files if not (repo / path).is_file()]\n",
        "    if missing:\n",
        '        raise FileNotFoundError("Missing declared files: " + ", ".join(missing))\n',
        "\n",
        '    header = b"version https://git-lfs.github.com/spec/v1"\n',
        "    def pointer(path):\n",
        '        with path.open("rb") as handle:\n',
        "            return handle.read(len(header)) == header\n",
        "\n",
        "    pointers = [path for path in files if pointer(repo / path)]\n",
        "    if pointers:\n",
        '        revision = git("-C", str(repo), "rev-parse", "HEAD")\n',
        "        for path in pointers:\n",
        "            destination = repo / path\n",
        "            with TemporaryDirectory(dir=destination.parent) as scratch:\n",
        '                download = Path(scratch) / "payload"\n',
        f'                urlretrieve(f"{LFS_MEDIA_URL}/{{revision}}/{{quote(path)}}", download)\n',
        "                if download.stat().st_size == 0 or pointer(download):\n",
        '                    raise RuntimeError("Could not download LFS file: " + path)\n',
        "                download.replace(destination)\n",
        "\n",
        "    if not (repo / lesson).is_dir():\n",
        '        raise FileNotFoundError("Missing lesson directory: " + lesson)\n',
        "    os.chdir(repo / lesson)\n",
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
    elif not extra_files:
        cell = _legacy_python_setup_cell(lesson_rel, branch)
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
