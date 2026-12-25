"""Real declarations for library errors, from type files in a fake node_modules shaped like aws-amplify v6."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from picocoder.skills import type_facts
from picocoder.skills.type_facts import FACT_CHARS, Fact, TypeFacts, library_facts

FILES = {
    "aws-amplify/package.json": json.dumps({"exports": {".": {"types": "./dist/esm/index.d.ts"},
                                                        "./storage": {"import": {"types": "./dist/esm/storage/index.d.ts"}}}}),
    "aws-amplify/dist/esm/index.d.ts": "export { Amplify } from '@aws-amplify/core';\nexport declare const DefaultAmplify: {};\n",
    "aws-amplify/dist/esm/storage/index.d.ts": "export * from '@aws-amplify/storage';\n",
    "@aws-amplify/core/package.json": json.dumps({"types": "./index.d.ts"}),
    "@aws-amplify/core/index.d.ts": "export declare class Amplify {\n    static configure(config: object): void;\n}\n",
    "@aws-amplify/storage/package.json": json.dumps({"typings": "./dist/esm/index.d.ts"}),
    "@aws-amplify/storage/dist/esm/index.d.ts": (
        "export { uploadData, getUrl } from './providers/s3';\nexport type { UploadDataWithPathOutput, ItemWithPath as Item } from './providers/s3/types';\n"
    ),
    "@aws-amplify/storage/dist/esm/providers/s3/index.d.ts": "export { uploadData } from './apis/uploadData';\nexport { getUrl } from './apis/getUrl';\n",
    "@aws-amplify/storage/dist/esm/providers/s3/apis/uploadData.d.ts": (
        "import { UploadDataWithPathInput, UploadDataWithPathOutput } from '../types';\n"
        "/**\n * Upload data to S3.\n */\nexport declare const uploadData: {\n    (input: UploadDataWithPathInput): UploadDataWithPathOutput;\n};\n"
    ),
    "@aws-amplify/storage/dist/esm/providers/s3/apis/getUrl.d.ts": (
        "import { GetUrlWithPathInput, GetUrlWithPathOutput } from '../types';\n"
        "export declare function getUrl(input: GetUrlWithPathInput): Promise<GetUrlWithPathOutput>;\n"
    ),
    "@aws-amplify/storage/dist/esm/providers/s3/types/index.d.ts": "export * from './outputs';\nexport * from './inputs';\n",
    "@aws-amplify/storage/dist/esm/providers/s3/types/outputs.d.ts": (
        "import { UploadTask } from '../../../types';\n"
        "export type UploadDataWithPathOutput = UploadTask<ItemWithPath>;\n"
        "export interface ItemWithPath {\n    /** Where the file is. */\n    path: string;\n    eTag?: string;\n}\n"
        "export interface GetUrlWithPathOutput {\n    url: URL;\n    expiresAt: Date;\n}\n"
    ),
    "@aws-amplify/storage/dist/esm/providers/s3/types/inputs.d.ts": (
        "export interface UploadDataWithPathInput {\n    path: string | ((o: { identityId?: string }) => string);\n    data: Blob | string;\n}\n"
        "export interface GetUrlWithPathInput {\n    path: string;\n}\n"
    ),
    "@aws-amplify/storage/dist/esm/types/index.d.ts": (  # aliases in a chain, as in the real package
        "export type UploadTask<Result> = TransferTask<Result>;\n"
        "export interface TransferTask<Result> {\n    result: Promise<Result>;\n    cancel(): void;\n}\n"
        "export type Result = 'a decoy: a type parameter is not looked up';\n"
    ),
}
CODE = "import { uploadData, getUrl } from 'aws-amplify/storage';\nconst task = uploadData({ path: 'a', data: 'b' });\nconst p = task.path;\nawait getUrl(a, b);\n"


def amplify(root: Path) -> Path:
    for name, text in FILES.items():
        file = root / "node_modules" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return root


def facts_for(root: Path, *errors: str, code: str = CODE, path: str = "src/app/a.ts") -> dict[str, list[Fact]]:
    return library_facts(root, path, code, list(errors))


PATH_ERROR = "line 3: error TS2339: Property 'path' does not exist on type 'UploadDataWithPathOutput'."


def test_a_missing_property_gets_the_real_type_and_what_it_names(tmp_path: Path):
    found = facts_for(amplify(tmp_path), PATH_ERROR)
    names = [f.name for f in found[PATH_ERROR]]
    assert names == ["UploadDataWithPathOutput", "UploadTask", "ItemWithPath", "TransferTask"]  # not Result
    texts = "\n".join(f.text for f in found[PATH_ERROR])
    assert "export type UploadDataWithPathOutput = UploadTask<ItemWithPath>;" in texts
    assert "result: Promise<Result>;" in texts and "path: string;" in texts and "Where the file is" not in texts  # comments are left out
    assert found[PATH_ERROR][0].where == "@aws-amplify/storage: outputs.d.ts"


def test_other_type_errors_name_the_right_type(tmp_path: Path):
    amplify(tmp_path)
    errors = [
        "line 2: error TS2353: Object literal may only specify known properties, and 'key' does not exist in type 'UploadDataWithPathInput'.",
        "line 2: error TS2345: Argument of type 'string' is not assignable to parameter of type 'UploadDataWithPathInput'.",
        "line 3: error TS2551: Property 'url' does not exist on type 'ItemWithPath'. Did you mean 'path'?",
        "line 4: error TS2554: Expected 1 arguments, but got 2.",
    ]
    found = facts_for(tmp_path, *errors)
    assert [f.name for f in found[errors[0]]][0] == "UploadDataWithPathInput" and [f.name for f in found[errors[1]]][0] == "UploadDataWithPathInput"
    assert found[errors[2]][0].name == "ItemWithPath"
    assert "declare function getUrl(input: GetUrlWithPathInput): Promise<GetUrlWithPathOutput>;" in found[errors[3]][0].text


def test_a_long_chain_stops_at_its_size(tmp_path: Path, monkeypatch):
    amplify(tmp_path)
    monkeypatch.setattr(type_facts, "ERROR_CHARS", 60)
    assert [f.name for f in facts_for(tmp_path, PATH_ERROR)[PATH_ERROR]] == ["UploadDataWithPathOutput"]
    monkeypatch.setattr(type_facts, "ERROR_CHARS", 900)
    monkeypatch.setattr(type_facts, "MAX_DECLARATIONS", 2)
    assert len(facts_for(tmp_path, PATH_ERROR)[PATH_ERROR]) == 2


def test_a_long_export_list_is_cut(tmp_path: Path, monkeypatch):
    amplify(tmp_path)
    monkeypatch.setattr(type_facts, "EXPORT_CHARS", 70)
    error = "line 1: error TS2724: '\"aws-amplify/storage\"' has no exported member named 'upload'."
    text = facts_for(tmp_path, error)[error][0].text
    assert text.startswith("// 'aws-amplify/storage' exports: uploadData") and "more)" in text and len(text) < 100


def test_a_const_with_a_body_is_cut_whole(tmp_path: Path):
    error = "line 2: error TS2554: Expected 1 arguments, but got 2."
    found = facts_for(amplify(tmp_path), error, code="import { uploadData } from 'aws-amplify/storage';\nuploadData(a, b);\n")
    assert found[error][0].text == "export declare const uploadData: {\n    (input: UploadDataWithPathInput): UploadDataWithPathOutput;\n};"


def test_missing_exports_get_the_real_list(tmp_path: Path):
    amplify(tmp_path)
    root_error = "line 1: error TS2305: Module '\"aws-amplify\"' has no exported member 'Storage'."
    sub_error = "line 1: error TS2724: '\"aws-amplify/storage\"' has no exported member named 'upload'. Did you mean 'uploadData'?"
    found = facts_for(tmp_path, root_error, sub_error)
    head, names = found[root_error][0].text.split(": ", 1)
    assert head == "// 'aws-amplify' exports" and set(names.split(", ")) == {"Amplify", "DefaultAmplify"}
    assert "uploadData, getUrl, UploadDataWithPathOutput, Item" in found[sub_error][0].text


def test_a_type_of_the_project_itself(tmp_path: Path):
    (tmp_path / "src/app").mkdir(parents=True)
    (tmp_path / "src/app/image.model.ts").write_text("export interface Image {\n  id: string;\n}\n", encoding="utf-8")
    error = "line 1: error TS2339: Property 'url' does not exist on type 'Image[]'."
    found = facts_for(tmp_path, error, code="import { Image } from './image.model';\nconst x: Image[] = [];\n", path="src/app/list.ts")
    assert found[error][0].where == "src/app/image.model.ts" and "id: string;" in found[error][0].text


@pytest.mark.parametrize("error", [
    "line 2: error TS1005: ';' expected.", "line 2: error NG8002: Can't bind to 'x' since it isn't a known property of 'div'.",
    "line 2: error TS2339: Property 'x' does not exist on type 'Unknown'.", "something else",
])
def test_errors_that_get_nothing(tmp_path: Path, error):
    assert facts_for(amplify(tmp_path), error) == {}


def test_no_node_modules_and_broken_packages(tmp_path: Path):
    assert facts_for(tmp_path, PATH_ERROR) == {}
    amplify(tmp_path)
    (tmp_path / "node_modules/aws-amplify/package.json").write_text("{ not json", encoding="utf-8")
    (tmp_path / "node_modules/@aws-amplify/storage/dist/esm/providers/s3/types/outputs.d.ts").write_bytes(b"\xff\xfe export type {{{")
    assert isinstance(facts_for(tmp_path, PATH_ERROR), dict)


def test_nothing_outside_the_project_is_read(tmp_path: Path):
    root = tmp_path / "app"
    (root / "src").mkdir(parents=True)
    (tmp_path / "secret.d.ts").write_text("export interface Secret { key: string; }\n", encoding="utf-8")
    facts = TypeFacts(root)
    assert facts.inside(root / ".." / "secret.d.ts") is None and facts.entry("../secret", "src/a.ts") == []
    error = "line 1: error TS2305: Module '\"../../secret\"' has no exported member 'X'."
    assert facts_for(root, error, code="import { X } from '../../secret';\n") == {}


def test_file_limit_stops_the_search(tmp_path: Path, monkeypatch):
    amplify(tmp_path)
    monkeypatch.setattr(type_facts, "MAX_FILES", 2)
    assert facts_for(tmp_path, PATH_ERROR) == {}


def test_render_keeps_to_the_limit_and_says_each_declaration_once(tmp_path: Path):
    big = Fact("Big", "pkg: big.d.ts", "export interface Big {\n" + "  field: string;\n" * 200 + "}")
    small = Fact("Small", "pkg: s.d.ts", "export type Small = string;")
    text = TypeFacts.render({"e1": [small, big], "e2": [small]})
    assert len(text) <= FACT_CHARS and text.count("export type Small") == 1 and text.endswith("…")
    assert TypeFacts.render({}) == ""
