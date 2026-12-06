"""Tests of `experimaestro tools refactor default-values`"""

import ast

from experimaestro.cli.refactor import add_field_import, refactor_file


def test_add_field_import_single_line():
    assert (
        add_field_import("from experimaestro import Param, Meta\n")
        == "from experimaestro import field, Param, Meta\n"
    )


def test_add_field_import_parentheses():
    source = "from experimaestro import (\n    Param,\n    Meta,\n)\n"
    result = add_field_import(source)
    ast.parse(result)
    assert "field, Param," in result


def test_add_field_import_already_imported():
    source = "from experimaestro import (\n    Param,\n    field,\n)\n"
    assert add_field_import(source) == source


def test_add_field_import_new_line():
    source = "import os\nfrom experimaestro.core.arguments import Param\n\nx = 1\n"
    result = add_field_import(source)
    assert "from experimaestro import field\n" in result
    ast.parse(result)


def test_refactor_file_multiline_import(tmp_path):
    path = tmp_path / "module.py"
    path.write_text(
        "from experimaestro import (\n"
        "    Config,\n"
        "    Param,\n"
        ")\n"
        "\n"
        "\n"
        "class A(Config):\n"
        "    x: Param[int] = 23\n"
    )
    assert refactor_file(path, perform=True) == 1
    result = path.read_text()
    ast.parse(result)
    assert "x: Param[int] = field(default=23, ignore_default=True)" in result
    assert "field, Config," in result
