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
    example, explicit_forward, background, pseudocount, has_motif_background,
):
    binary = shutil.which("fimo")
    if binary is None or subprocess.check_output([binary, "--version"], text=True).strip() != "5.5.7":
        pytest.skip("The direct comparison requires FIMO 5.5.7 on PATH")

    flags = []
    if explicit_forward:
        flags = ["--binary", os.path.relpath(binary), "--reverse_complement", "false"]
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
        os.path.abspath(binary), "--text", "--thresh", "1", "--bgfile",
        fimo_background,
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
