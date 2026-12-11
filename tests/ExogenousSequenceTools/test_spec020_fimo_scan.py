"""SPEC016 and SPEC020 contracts for the ExogenousSequenceTools FIMO CLI."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
MOTIF_BACKGROUND = "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n"


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("candidate.fa").write_text(">candidate_A\nAACGT\n")
    Path("motif.meme").write_text("""MEME version 4

ALPHABET=ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF M1
letter-probability matrix: alength= 4 w= 3 nsites= 8 E= 1e-4
0.7 0.1 0.1 0.1
0.1 0.7 0.1 0.1
0.1 0.1 0.7 0.1
""")
    return [
        "--fasta", "candidate.fa",
        "--motif_file", "motif.meme",
        "--output_header", "run",
    ]


def run_cli(*args, env=None):
    env = {**(os.environ if env is None else env), "PYTHONPATH": str(SRC_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "ExogenousSequenceTools", "fimo_scan", *args],
        capture_output=True, text=True, env=env,
    )


@pytest.mark.parametrize("required", ["--fasta", "--motif_file", "--output_header"])
def test_spec016_fimo_scan_requires_paths(example, required):
    position = example.index(required)
    result = run_cli(*example[:position], *example[position + 2:])
    assert result.returncode == 2
    assert f"the following arguments are required: {required}" in result.stderr


@pytest.mark.parametrize(
    "explicit_forward,background,pseudocount,has_motif_background",
    [
        (False, "motif_file", 0.1, True),
        (True, "motif_file", 0.1, True),
        (True, "motif_file", 7.5, True),
        (True, "uniform", 0.1, True),
        (True, "uniform", 0.1, False),
        (True, "file", 7.5, False),
    ],
)
def test_spec020_forward_tracks_match_fimo_5_5_7(
    example, fimo_5_5_7, explicit_forward, background, pseudocount, has_motif_background,
):
    flags = []
    if explicit_forward:
        flags = ["--binary", os.path.relpath(fimo_5_5_7), "--reverse_complement", "false"]
    if pseudocount != 0.1:
        flags.extend(["--motif_pseudocount", str(pseudocount)])
    fimo_background = "motif-file"
    frequencies = dict.fromkeys("ACGT", 0.25)
    if background == "uniform":
        flags.extend(["--background", "uniform"])
        fimo_background = "--uniform--"
    if background == "file":
        background_file = Path("background probabilities.txt")
        background_file.write_text(
            "# Zero order\nC 0.1002 # comment\nA 4.003e-1\nG 0.2001\nT 0.3001\n"
        )
        flags.extend(["--background", str(background_file)])
        fimo_background = str(background_file.absolute())
        frequencies = {"A": 0.4003, "C": 0.1002, "G": 0.2001, "T": 0.3001}
    motif_file = Path("motif.meme")
    if not has_motif_background:
        motif_file.write_text(motif_file.read_text().replace(MOTIF_BACKGROUND, ""))
    elif background == "uniform" or pseudocount != 0.1:
        motif_file.write_text(motif_file.read_text().replace(
            "A 0.25 C 0.25 G 0.25 T 0.25", "A 0.4 C 0.1 G 0.2 T 0.3",
        ))
        if background == "motif_file":
            frequencies = {"A": 0.4, "C": 0.1, "G": 0.2, "T": 0.3}
    result = run_cli(*example, *flags)
    assert result.returncode == 0, result.stderr
    assert "FIMO 5.5.7" in result.stderr

    args = [
        os.path.abspath(fimo_5_5_7), "--text", "--thresh", "1", "--no-pgc", "--bgfile", fimo_background,
        "--motif-pseudo", str(pseudocount), "--norc", "motif.meme", "candidate.fa",
    ]
    direct = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(direct.stdout.strip().splitlines(), delimiter="\t"))
    assert [(row["start"], row["stop"], row["strand"]) for row in rows] == [
        ("1", "3", "+"), ("2", "4", "+"), ("3", "5", "+"),
    ]
    score = np.load("run.M1.plus.score.npy")
    pvalue = np.load("run.M1.plus.pvalue.npy")
    assert score.shape == pvalue.shape == (1, 5)
    np.testing.assert_array_equal(score, [[*[float(row["score"]) for row in rows], np.nan, np.nan]])
    np.testing.assert_array_equal(pvalue, [[*[float(row["p-value"]) for row in rows], np.nan, np.nan]])
    if pseudocount == 0.1:
        assert pvalue[0, 2] == 1

    manifest = json.loads(Path("run.manifest.json").read_text())
    if explicit_forward:
        args[0] = str(Path(flags[1]).absolute())
    assert manifest == {
        "format_version": 1,
        "fimo": {"version": "5.5.7", "argv": args},
        "background": {
            "source": background,
            "input_frequencies": frequencies,
        },
        "motif_pseudocount": pseudocount,
        "strands": ["plus"],
        "sequence_length": 5,
        "sequence_ids_in_row_order": ["candidate_A"],
        "position_axis": "zero_based_window_start",
        "motifs": [{
            "id": "M1",
            "width": 3,
            "shape": [1, 5],
            "expected_windows_per_strand": 3,
            "tracks": {
                "plus": {
                    "observed_windows": 3,
                    "score": "run.M1.plus.score.npy",
                    "pvalue": "run.M1.plus.pvalue.npy",
                },
            },
        }],
    }


def test_spec020_missing_motif_background_requests_explicit_selection(example):
    motif_file = Path("motif.meme")
    motif_file.write_text(motif_file.read_text().replace(MOTIF_BACKGROUND, ""))
    result = run_cli(*example)
    assert result.returncode != 0
    assert "--background uniform" in result.stderr
    assert not list(Path(".").glob("run.*"))


def test_spec020_fimo_output_cannot_replace_selected_background(example):
    background = Path("run.M1.plus.score.npy")
    frequencies = "A 0.4\nC 0.1\nG 0.2\nT 0.3\n"
    background.write_text(frequencies)
    if shutil.which("fimo") is None:
        pytest.skip("The background collision check requires FIMO on PATH")
    result = run_cli(*example, "--background", str(background))
    assert result.returncode != 0
    assert "FIMO output path collides with an input" in result.stderr
    assert list(Path(".").glob("run.*")) == [background]
    assert background.read_text() == frequencies


@pytest.mark.parametrize("explicit_binary", [False, True])
def test_spec020_missing_fimo_executable_fails_before_publication(example, explicit_binary):
    flags = ["--binary", "missing-fimo"] if explicit_binary else []
    result = run_cli(*example, *flags, env={**os.environ, "PATH": ""})
    assert result.returncode != 0
    assert "--binary" in result.stderr
    assert ("missing-fimo" if explicit_binary else "not found on PATH") in result.stderr
    assert not list(Path(".").glob("run.*"))


@pytest.mark.parametrize("stage", ["version", "scan"])
def test_spec020_fimo_subprocess_failure_is_reported_before_publication(example, stage):
    binary = Path("broken-fimo")
    version_code = "raise SystemExit(13)" if stage == "version" else "print('5.5.7')"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        f"    {version_code}\n"
        "else:\n"
        "    print('scan aborted')\n"
        "    print('could not read motifs', file=sys.stderr)\n"
        "    raise SystemExit(13)\n"
    )
    binary.chmod(0o755)
    result = run_cli(*example, "--binary", binary.name)
    assert result.returncode != 0
    assert "exited with code 13" in result.stderr
    assert ("--version" if stage == "version" else "could not read motifs") in result.stderr
    assert not list(Path(".").glob("run.*"))


@pytest.fixture
def fimo_5_5_7():
    binary = shutil.which("fimo")
    if binary is None or subprocess.check_output([binary, "--version"], text=True).strip() != "5.5.7":
        pytest.skip("The direct comparison requires FIMO 5.5.7 on PATH")
    return binary


def test_spec020_both_strand_tracks_and_manifest_match_fimo_5_5_7(example, fimo_5_5_7):
    Path("candidate.fa").write_text(">candidate_A\naAcGt\n>candidate_B\nAANGT\n")

    result = run_cli(*example, "--reverse_complement", "true")
    assert result.returncode == 0, result.stderr

    manifest = json.loads(Path("run.manifest.json").read_text())
    assert manifest["sequence_ids_in_row_order"] == ["candidate_A", "candidate_B"]
    assert manifest["strands"] == ["plus", "minus"]
    assert manifest["motifs"] == [{
        "id": "M1",
        "width": 3,
        "shape": [2, 5],
        "expected_windows_per_strand": 3,
        "tracks": {
            "plus": {
                "observed_windows": 3, "score": "run.M1.plus.score.npy",
                "pvalue": "run.M1.plus.pvalue.npy",
            },
            "minus": {
                "observed_windows": 3, "score": "run.M1.minus.score.npy",
                "pvalue": "run.M1.minus.pvalue.npy",
            },
        },
    }]
    direct_argv = [
        fimo_5_5_7, "--text", "--thresh", "1", "--no-pgc", "--bgfile", "motif-file",
        "--motif-pseudo", "0.1", "motif.meme", "candidate.fa",
    ]
    assert manifest["fimo"] == {"version": "5.5.7", "argv": direct_argv}
    direct = subprocess.run(direct_argv, capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(direct.stdout.strip().splitlines(), delimiter="\t"))
    assert len(rows) == 6
    for strand, label in [("plus", "+"), ("minus", "-")]:
        strand_rows = sorted(
            (row for row in rows if row["strand"] == label),
            key=lambda row: int(row["start"]),
        )
        assert [(row["sequence_name"], row["start"], row["stop"]) for row in strand_rows] == [
            ("candidate_A", "1", "3"), ("candidate_A", "2", "4"), ("candidate_A", "3", "5"),
        ]
        filenames = manifest["motifs"][0]["tracks"][strand]
        for field, key in [("score", "score"), ("p-value", "pvalue")]:
            expected = [
                [*[float(row[field]) for row in strand_rows], np.nan, np.nan],
                [np.nan] * 5,
            ]
            np.testing.assert_array_equal(np.load(filenames[key]), expected)
    assert len(list(Path(".").glob("run.*.npy"))) == 4


def test_spec020_collection_preserves_fasta_order_and_meme_motif_widths(example, fimo_5_5_7):
    Path("candidate.fa").write_text(">chr1:100-105 description\naacgt\n>another\naaNgT\n")
    widths = [("Z.1", 1), ("A5", 5), ("Y6", 6)]
    with Path("motif.meme").open("a") as motifs:
        for name, width in widths:
            motifs.write(f"\nMOTIF {name} alternate_{name}\n")
            motifs.write(f"letter-probability matrix: alength= 4 w= {width} nsites= 8 E= 1e-4\n")
            motifs.write("0.7 0.1 0.1 0.1\n" * width)

    result = run_cli(*example)
    assert result.returncode == 0, result.stderr

    manifest = json.loads(Path("run.manifest.json").read_text())
    assert manifest["sequence_ids_in_row_order"] == ["chr1:100-105", "another"]
    assert [(motif["id"], motif["width"]) for motif in manifest["motifs"]] == [("M1", 3), *widths]
    direct = subprocess.run(
        [fimo_5_5_7, "--text", "--thresh", "1", "--no-pgc", "--bgfile", "motif-file",
         "--motif-pseudo", "0.1", "--norc", "motif.meme", "candidate.fa"],
        capture_output=True, text=True, check=True,
    )
    rows = list(csv.DictReader(direct.stdout.strip().splitlines(), delimiter="\t"))
    sequence_index = {"chr1:100-105": 0, "another": 1}
    valid_starts = {
        "M1": [(0, 0), (0, 1), (0, 2)],
        "Z.1": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1), (1, 3), (1, 4)],
        "A5": [(0, 0)],
        "Y6": [],
    }
    for motif in manifest["motifs"]:
        plus = motif["tracks"]["plus"]
        assert motif["shape"] == [2, 5]
        assert motif["expected_windows_per_strand"] == plus["observed_windows"] == len(
            valid_starts[motif["id"]]
        )
        motif_rows = {
            (sequence_index[row["sequence_name"]], int(row["start"]) - 1): row
            for row in rows if row["motif_id"] == motif["id"]
        }
        assert sorted(motif_rows) == valid_starts[motif["id"]]
        for field, key in [("score", "score"), ("p-value", "pvalue")]:
            assert plus[key] == f"run.{motif['id']}.plus.{key}.npy"
            expected = np.full((2, 5), np.nan)
            for index, row in motif_rows.items():
                expected[index] = float(row[field])
            np.testing.assert_array_equal(np.load(plus[key]), expected)


def test_spec020_collection_with_no_valid_windows_publishes_nan_tracks(example, fimo_5_5_7):
    Path("candidate.fa").write_text(">ambiguous\nAANGT\n>all_ambiguous\nNNNNN\n")

    result = run_cli(*example)
    assert result.returncode == 0, result.stderr

    manifest = json.loads(Path("run.manifest.json").read_text())
    motif = manifest["motifs"][0]
    assert motif["expected_windows_per_strand"] == motif["tracks"]["plus"]["observed_windows"] == 0
    for key in ("score", "pvalue"):
        track = np.load(motif["tracks"]["plus"][key])
        assert track.shape == (2, 5)
        assert np.isnan(track).all()


def test_spec020_uracil_windows_are_nan_even_when_fimo_emits_rows(example, fimo_5_5_7):
    Path("candidate.fa").write_text(">partial\nAUCGT\n>no_valid\naaugt\n")

    result = run_cli(*example, "--reverse_complement", "true")
    assert result.returncode == 0, result.stderr

    manifest = json.loads(Path("run.manifest.json").read_text())
    motif = manifest["motifs"][0]
    assert motif["expected_windows_per_strand"] == 1
    direct = subprocess.run(manifest["fimo"]["argv"], capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(direct.stdout.strip().splitlines(), delimiter="\t"))
    assert len(rows) == 12
    assert {
        (row["strand"], row["matched_sequence"])
        for row in rows if row["sequence_name"] == "no_valid" and row["start"] == "1"
    } == {("+", "aau"), ("-", "ATT")}
    for strand, symbol in [("plus", "+"), ("minus", "-")]:
        track = motif["tracks"][strand]
        assert track["observed_windows"] == 1
        hit = next(
            row for row in rows
            if (row["sequence_name"], row["start"], row["strand"]) == ("partial", "3", symbol)
        )
        for field, key in [("score", "score"), ("p-value", "pvalue")]:
            expected = [[np.nan, np.nan, float(hit[field]), np.nan, np.nan], [np.nan] * 5]
            np.testing.assert_array_equal(np.load(track[key]), expected)


_FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\t"
    "strand\tscore\tp-value\tq-value\tmatched_sequence\n"
)
_FIMO_ROWS = [
    "M1\t\tcandidate_A\t1\t3\t+\t-1.11847\t0.578\t\tAAC",
    "M1\t\tcandidate_A\t2\t4\t+\t4.225\t0.0156\t\tACG",
    "M1\t\tcandidate_A\t3\t5\t+\t-3.85714\t1\t\tCGT",
]


def write_fimo_with_output(output):
    binary = Path("test-fimo")
    binary.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('5.5.7')\n"
        "else:\n"
        f"    sys.stdout.write({output!r})\n"
    )
    binary.chmod(0o755)
    return binary.name


@pytest.mark.parametrize(("output", "diagnostic"), [
    ("", "missing its text header"),
    ("bad header\n", "Unexpected FIMO output header"),
    (_FIMO_HEADER + "\n".join(_FIMO_ROWS[:2]), "Incomplete FIMO output"),
    (_FIMO_HEADER + "\n".join([*_FIMO_ROWS[:2], _FIMO_ROWS[1]]), "Duplicate FIMO window"),
    (_FIMO_HEADER + "M1\tcandidate_A\t1", "Malformed FIMO output row"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("\tAAC", "\t"), "Malformed FIMO output row"),
    (
        _FIMO_HEADER + "\n".join([_FIMO_ROWS[0].replace("AAC", "AAG"), *_FIMO_ROWS[1:]]),
        "matched_sequence disagrees with the FASTA window",
    ),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("M1", "missing"), "Unexpected motif"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("candidate_A", "missing"), "Unexpected motif"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("\t+\t", "\t-\t"), "Unexpected motif"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("\t1\t3", "\t0\t2"), "Invalid FIMO coordinates"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("\t1\t3", "\t1\t4"), "Invalid FIMO coordinates"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("\t1\t3", "\t4\t6"), "Invalid FIMO coordinates"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("\t1\t3", "\tone\t3"), "Invalid FIMO coordinates"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("-1.11847", "NaN"), "Invalid FIMO score or p-value"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("0.578", "1.1"), "Invalid FIMO score or p-value"),
    (_FIMO_HEADER + _FIMO_ROWS[0].replace("0.578", "unknown"), "Invalid FIMO score or p-value"),
])
def test_spec020_invalid_fimo_output_fails_before_publication(example, output, diagnostic):
    binary = write_fimo_with_output(output)
    Path("run.manifest.json").write_text("previous manifest\n")
    Path("run.M1.plus.score.npy").write_bytes(b"previous score track")

    result = run_cli(*example, "--binary", binary)

    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert Path("run.manifest.json").read_text() == "previous manifest\n"
    assert Path("run.M1.plus.score.npy").read_bytes() == b"previous score track"
    assert not Path("run.M1.plus.pvalue.npy").exists()


def test_spec020_missing_minus_rows_fail_before_publication(example):
    minus_row = "M1\t\tcandidate_A\t3\t5\t-\t4.4216\t0.0156\t\tACG"
    binary = write_fimo_with_output(_FIMO_HEADER + "\n".join([*_FIMO_ROWS, minus_row]))
    previous = Path("run.M1.minus.score.npy")
    previous.write_bytes(b"previous score track")

    result = run_cli(*example, "--binary", binary, "--reverse_complement", "true")

    assert result.returncode != 0
    assert (
        "Incomplete FIMO output for motif 'M1', minus strand: expected 3 windows, observed 1."
        in result.stderr
    )
    assert list(Path(".").glob("run.*")) == [previous]
    assert previous.read_bytes() == b"previous score track"


def test_spec020_ambiguous_hit_cannot_replace_a_missing_valid_window(example):
    Path("candidate.fa").write_text(">candidate_A\nAACGT\n>candidate_B\nAANGT\n")
    ambiguous = _FIMO_ROWS[2].replace("candidate_A", "candidate_B").replace("CGT", "NGT")
    binary = write_fimo_with_output(_FIMO_HEADER + "\n".join([*_FIMO_ROWS[:2], ambiguous]))

    result = run_cli(*example, "--binary", binary)

    assert result.returncode != 0
    assert "Unexpected FIMO hit at an ambiguous window" in result.stderr
    assert not list(Path(".").glob("run.*"))


@pytest.mark.parametrize(("strand", "matched"), [("+", "aau"), ("-", "ATT")])
def test_spec020_duplicate_uracil_hits_fail_before_publication(example, strand, matched):
    Path("candidate.fa").write_text(">candidate_A\naau\n")
    row = f"M1\t\tcandidate_A\t1\t3\t{strand}\t-1.11847\t0.578\t\t{matched}\n"
    binary = write_fimo_with_output(_FIMO_HEADER + row * 2)

    result = run_cli(*example, "--binary", binary, "--reverse_complement", "true")

    assert result.returncode != 0
    assert "Duplicate FIMO window" in result.stderr
    assert not list(Path(".").glob("run.*"))


@pytest.mark.parametrize("window", ["aAc", "aau"])
def test_spec020_minus_matched_sequence_must_be_reverse_complemented(example, window):
    Path("candidate.fa").write_text(f">candidate_A\n{window}\n")
    row = f"M1\t\tcandidate_A\t1\t3\t-\t-1.11847\t0.578\t\t{window}\n"
    binary = write_fimo_with_output(_FIMO_HEADER + row)

    result = run_cli(*example, "--binary", binary, "--reverse_complement", "true")

    assert result.returncode != 0
    assert "matched_sequence disagrees with the FASTA window" in result.stderr
    assert not list(Path(".").glob("run.*"))


@pytest.mark.parametrize(("fasta", "motif_id", "diagnostic"), [
    (">one\nAACGT\n>two\nAANG\n", "M1", "equal-length FASTA"),
    (">one description\nAACGT\n>one other description\nAANGT\n", "M1", "unique FASTA sequence IDs"),
    (">candidate_A\nAACGT\n", "unsafe/name", "must not contain path separators"),
])
def test_spec020_collection_rejects_invalid_input_before_starting_fimo(
    example, fasta, motif_id, diagnostic,
):
    Path("candidate.fa").write_text(fasta)
    motif_path = Path("motif.meme")
    motif_path.write_text(motif_path.read_text().replace("MOTIF M1", f"MOTIF {motif_id}"))

    result = run_cli(*example, "--binary", "must-not-execute")

    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert not list(Path(".").glob("run.*"))


def test_spec020_output_filename_cannot_replace_input_fasta(example):
    binary = write_fimo_with_output(_FIMO_HEADER + "\n".join(_FIMO_ROWS))
    path = Path("run.M1.plus.score.npy")
    original_fasta = Path("candidate.fa").read_bytes()
    Path("candidate.fa").rename(path)
    example[example.index("--fasta") + 1] = str(path)

    result = run_cli(*example, "--binary", binary)

    assert result.returncode != 0
    assert "FIMO output path collides with an input" in result.stderr
    assert path.read_bytes() == original_fasta
    assert not Path("run.manifest.json").exists()
    assert not Path("run.M1.plus.pvalue.npy").exists()
