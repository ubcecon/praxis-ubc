# Stage a lesson QMD for notebook export. This runs on the copy under
# final-notebooks, never on the authoring file: it exposes a Jupyter kernelspec
# declared under format.ipynb at the top level and removes the course's answer
# markers before Quarto converts the source. Integrated into comet_main.yml.
import posixpath
import re
import sys
from pathlib import Path

import yaml

FRONT_MATTER_RE = re.compile(
    r"\A(?:\ufeff)?---[ \t]*\r?\n"
    r"(?P<yaml>.*?)"
    r"(?P<close>\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z))",
    re.S,
)
FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
DIV_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<colons>:{3,})(?P<attrs>(?:[ \t].*|\{.*))?[ \t]*$"
)
CELL_MARK_RE = re.compile(r"^#\|\s*(?:class(?:es)?|tags?)\s*:\s*(?P<value>.+?)\s*$")


def split_front_matter(text):
    """Return the front-matter pieces of a QMD, or a body-only result."""
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {"yaml": None, "prefix": "", "close": "", "body": text}

    return {
        "prefix": text[: match.start("yaml")],
        "yaml": match.group("yaml"),
        "close": match.group("close"),
        "body": text[match.end():],
    }


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _kernelspec_from_jupyter(value):
    """Normalize a jupyter declaration (mapping or shorthand) to a kernelspec."""
    if isinstance(value, str):
        name = value.strip()
        if not name:
            return None
        if name.lower() == "ir":
            return {"display_name": "R", "language": "r", "name": "ir"}
        return {"name": name}

    if not isinstance(value, dict):
        return None

    kernelspec = value.get("kernelspec", value)
    if isinstance(kernelspec, str):
        return _kernelspec_from_jupyter(kernelspec)
    if not isinstance(kernelspec, dict):
        return None

    spec = {
        key: _text(kernelspec.get(key))
        for key in ("display_name", "language", "name")
        if key in kernelspec
    }
    if not spec:
        return None
    if spec.get("name", "").lower() == "ir":
        spec.setdefault("display_name", "R")
        spec.setdefault("language", "r")
    return spec


def _nested_jupyter(data):
    format_value = data.get("format")
    if not isinstance(format_value, dict):
        return None
    ipynb = format_value.get("ipynb")
    if not isinstance(ipynb, dict):
        return None
    return ipynb.get("jupyter")


def _load_metadata(yaml_text):
    data = yaml.safe_load(yaml_text) if yaml_text else None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Quarto front matter must be a YAML mapping")
    return data


def _colab_metadata(data):
    declared = "jupyter" in data
    jupyter = data["jupyter"] if declared else _nested_jupyter(data)
    return {
        "kernelspec": _kernelspec_from_jupyter(jupyter),
        "jupyter_declared": declared,
        "colab_files": data.get("colab-files", []),
    }


def read_qmd_metadata(qmd_path):
    path = Path(qmd_path)
    if not path.exists():
        return None

    parts = split_front_matter(path.read_text(encoding="utf-8"))
    try:
        return _colab_metadata(_load_metadata(parts["yaml"]))
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: invalid Quarto front matter: {error}") from error


def is_r_kernelspec(kernelspec):
    if not isinstance(kernelspec, dict):
        return False
    language = _text(kernelspec.get("language")).lower()
    name = _text(kernelspec.get("name")).lower()
    return language == "r" or (not language and name == "ir")


def normalized_colab_files(metadata, lesson_rel):
    """Resolve colab-files entries to docs/-prefixed repository paths."""
    if not metadata:
        return []

    declared_files = metadata.get("colab_files", [])
    if declared_files is None:
        return []
    if not isinstance(declared_files, list):
        raise ValueError("colab-files must be a YAML sequence of relative file paths")

    lesson = str(lesson_rel).replace("\\", "/").rstrip("/")
    if lesson != "docs" and not lesson.startswith("docs/"):
        raise ValueError(f"lesson path must be under docs/: {lesson_rel!r}")

    normalized = []
    for declared in declared_files:
        if not isinstance(declared, str):
            raise ValueError(f"colab-files entry must be a file path string: {declared!r}")

        entry = declared.strip()
        if not entry:
            raise ValueError("colab-files entries must not be empty")

        portable = entry.replace("\\", "/")
        if posixpath.isabs(portable) or re.match(r"^[A-Za-z]:", portable):
            raise ValueError(f"colab-files entry must be relative: {declared!r}")

        resolved = posixpath.normpath(posixpath.join(lesson, portable))
        if not resolved.startswith("docs/"):
            raise ValueError(
                f"colab-files entry escapes the docs tree: {declared!r} "
                f"(resolved to {resolved!r})"
            )
        if resolved not in normalized:
            normalized.append(resolved)
    return normalized


def _complete_kernelspec(spec):
    """Return a canonical top-level kernelspec for a supported declaration."""
    if not spec:
        return None

    language = _text(spec.get("language")).lower()
    name = _text(spec.get("name")).lower()
    if (language or name) in {"python", "python3"}:
        language, name, default_display = "python", "python3", "Python 3"
    elif is_r_kernelspec(spec) or (not language and name == "r"):
        language, name, default_display = "r", "ir", "R"
    else:
        return None

    return {
        "display_name": _text(spec.get("display_name")) or default_display,
        "language": language,
        "name": name,
    }


def _declare_jupyter_kernel(yaml_text):
    data = _load_metadata(yaml_text)
    metadata = _colab_metadata(data)
    if metadata["jupyter_declared"]:
        return yaml_text

    explicit = _complete_kernelspec(metadata["kernelspec"])
    if explicit is None:
        return yaml_text

    # A complete top-level kernelspec lets Quarto convert cells without a local kernel.
    declaration = yaml.safe_dump({"jupyter": {"kernelspec": explicit}}, sort_keys=False)
    return yaml_text.rstrip("\n") + "\n" + declaration.rstrip("\n")


def _is_answer_div(attrs):
    if not attrs:
        return False
    attrs = attrs.strip()
    if not attrs:
        return False
    if re.search(r"(?:^|[\s{])\.answer(?:[\s}.]|$)", attrs):
        return True
    if re.search(r"\btags\s*=\s*[\"']?answer[\"']?(?:\s|\}|$)", attrs, re.I):
        return True
    return re.match(r"^\{?\s*answer(?:\s|\}|$)", attrs) is not None


def _classes(value):
    value = value.strip().strip("[]")
    return [item.strip().strip("\"'") for item in value.split(",") if item.strip()]


def _chunk_is_answer(info, option_lines):
    if re.search(r"(?:^|[\s,{])\.answer(?:[\s,}]|$)", info):
        return True
    for match in re.finditer(r"\b(?:class(?:es)?|tags?)\s*=\s*[\"']?([^,}\"']+)", info, re.I):
        if "answer" in _classes(match.group(1)):
            return True
    for line in option_lines:
        match = CELL_MARK_RE.match(line)
        if match and "answer" in _classes(match.group("value")):
            return True
    return False


def _leading_cell_options(chunk_lines):
    options = []
    for line in chunk_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#|"):
            options.append(stripped)
        else:
            break
    return options


def _find_chunk_end(lines, start, fence_char, fence_length):
    for index in range(start + 1, len(lines)):
        match = FENCE_RE.match(lines[index].rstrip("\r\n"))
        if (
            match
            and match.group("fence")[0] == fence_char
            and len(match.group("fence")) >= fence_length
            and not match.group("info").strip()
        ):
            return index
    return len(lines) - 1


def strip_answers(body):
    """Remove answer-marked chunks and fenced divs from a student export."""
    lines = body.splitlines(keepends=True)
    output = []
    index = 0

    while index < len(lines):
        line = lines[index].rstrip("\r\n")
        div = DIV_RE.match(line)
        if div and _is_answer_div(div.group("attrs")):
            div_stack = [len(div.group("colons"))]
            index += 1
            while index < len(lines) and div_stack:
                inner = lines[index].rstrip("\r\n")
                fence = FENCE_RE.match(inner)
                if fence:
                    index = _find_chunk_end(
                        lines, index, fence.group("fence")[0], len(fence.group("fence"))
                    ) + 1
                    continue

                nested = DIV_RE.match(inner)
                if nested:
                    length = len(nested.group("colons"))
                    if (nested.group("attrs") or "").strip():
                        div_stack.append(length)
                    elif length >= div_stack[-1]:
                        div_stack.pop()
                index += 1
            if div_stack:
                raise ValueError("unclosed answer div")
            continue

        fence = FENCE_RE.match(line)
        if fence:
            fence_text = fence.group("fence")
            end = _find_chunk_end(lines, index, fence_text[0], len(fence_text))
            info = fence.group("info")
            if info.lstrip().startswith("{"):
                chunk_body = [chunk.rstrip("\r\n") for chunk in lines[index + 1:end]]
                if _chunk_is_answer(info, _leading_cell_options(chunk_body)):
                    index = end + 1
                    continue
            output.extend(lines[index:end + 1])
            index = end + 1
            continue

        output.append(lines[index])
        index += 1

    return "".join(output)


def prepare(qmd_path):
    path = Path(qmd_path)
    text = path.read_text(encoding="utf-8")
    parts = split_front_matter(text)
    yaml_text = parts["yaml"]
    changes = []

    if yaml_text is not None and yaml_text.strip():
        yaml_text = _declare_jupyter_kernel(yaml_text)
        if yaml_text != parts["yaml"]:
            changes.append("declared Jupyter kernelspec")

    body = strip_answers(parts["body"])
    if body != parts["body"]:
        changes.append("removed answer blocks")

    if not changes:
        print(f"No staging changes: {qmd_path}")
        return

    if parts["yaml"] is None:
        staged = body
    else:
        staged = parts["prefix"] + yaml_text + parts["close"] + body

    path.write_text(staged, encoding="utf-8")
    print(f"Prepared {qmd_path}: {', '.join(changes)}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print("Usage: python prepare_colab_notebook.py <lesson.qmd>")
        return 1

    try:
        prepare(argv[0])
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Error preparing {argv[0]}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
