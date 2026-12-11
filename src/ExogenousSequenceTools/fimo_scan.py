"""Export positional motif tracks from the FIMO executable."""

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from RGTools.ExogenousSequences import ExogenousSequences
from RGTools.MemeMotif import MemeMotif
from RGTools.utils import str2bool


def set_parser(parser):
    ExogenousSequences.set_parser_exogenous_sequences(parser)
    parser.add_argument("--motif_file", required=True, help="Path to the DNA MEME motif file.")
    parser.add_argument("--output_header", required=True, help="Path prefix for output tracks.")
    parser.add_argument("--binary", help="Path to the FIMO executable (default: fimo on PATH).")
    parser.add_argument(
        "--reverse_complement", type=str2bool, default=False,
        help="Use false for a forward-only scan (default: false).",
    )
    parser.add_argument(
        "--background", default="motif_file",
        help="Select motif_file (default), uniform, or a MEME background file path.",
    )
    parser.add_argument(
        "--motif_pseudocount", type=float, default=0.1,
        help="Finite nonnegative motif pseudocount passed to FIMO (default: 0.1).",
    )


_FIMO_COLUMNS = (
    "motif_id", "motif_alt_id", "sequence_name", "start", "stop",
    "strand", "score", "p-value", "q-value", "matched_sequence",
)


def _fimo_executable(binary):
    if binary is None:
        binary = shutil.which("fimo")
        if binary is None:
            raise FileNotFoundError("FIMO was not found on PATH. Install FIMO or pass --binary.")
    return str(Path(binary).absolute())


def _fimo_version(binary):
    try:
        result = subprocess.run([binary, "--version"], capture_output=True, text=True, check=True)
    except OSError as exc:
        raise RuntimeError(f"Could not execute FIMO at {binary!r}: {exc}. Check --binary.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FIMO at {binary!r} --version exited with code {exc.returncode}: {exc.stderr.strip()}"
        ) from exc

    version = result.stdout.strip()
    if not version:
        raise RuntimeError(f"FIMO at {binary!r} returned an empty version.")
    return version


def _fimo_background(selection, meme):
    if selection == "uniform":
        return "--uniform--", "uniform", dict.fromkeys("ACGT", 0.25)
    if selection == "motif_file":
        frequencies = meme.get_bg_freq()
        if frequencies is None:
            raise ValueError(
                "The MEME motif file does not declare background frequencies. "
                "Pass --background uniform or --background PATH."
            )
        return "motif-file", "motif_file", dict(zip("ACGT", frequencies))

    path = Path(selection).absolute()
    frequencies = {}
    with path.open(encoding="utf-8") as background:
        for line in background:
            fields = line.partition("#")[0].split()
            if not fields or fields[0] not in {"A", "C", "G", "T"}:
                continue
            base = fields[0]
            if len(fields) != 2 or base in frequencies:
                raise ValueError(f"Invalid --background record for {base} in {path}.")
            try:
                frequency = float(fields[1])
            except ValueError as exc:
                raise ValueError(f"Invalid --background frequency for {base} in {path}.") from exc
            if not 0 <= frequency <= 1:
                raise ValueError(f"Invalid --background frequency for {base} in {path}.")
            frequencies[base] = frequency
    if frequencies.keys() != {"A", "C", "G", "T"}:
        raise ValueError(f"--background file {path} must declare frequencies for A, C, G and T.")
    return str(path), "file", frequencies


def _scan_fimo(argv, sequence_rows, motif_widths, shape):
    # Spool stderr separately so diagnostics never block the stdout stream.
    with tempfile.TemporaryFile(mode="w+t") as diagnostics:
        try:
            process = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=diagnostics, text=True, errors="replace",
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start the FIMO scan at {argv[0]!r}: {exc}") from exc

        with process:
            output_error = None
            try:
                result = _collect_tracks(process.stdout, sequence_rows, motif_widths, shape)
            except ValueError as exc:
                output_error = exc
                # Let FIMO finish and report its exit code even if output is malformed.
                for _ in process.stdout:
                    pass

            status = process.wait()
            if status:
                diagnostics.seek(0)
                raise RuntimeError(
                    f"FIMO scan at {argv[0]!r} exited with code {status}: {diagnostics.read().strip()}"
                )
            if output_error is not None:
                raise output_error
            return result


def _collect_tracks(rows, sequence_rows, motif_widths, shape):
    tracks = {
        motif: (np.full(shape, np.nan), np.full(shape, np.nan)) for motif in motif_widths
    }
    observed = dict.fromkeys(motif_widths, 0)
    header_seen = False
    for line in rows:
        fields = line.rstrip("\r\n").split("\t")
        if not line.strip() or (line.startswith("#") and len(fields) == 1):
            continue
        if not header_seen:
            if tuple(fields) != _FIMO_COLUMNS:
                raise ValueError(f"Unexpected FIMO output header: {line.strip()!r}")
            header_seen = True
            continue
        if len(fields) != len(_FIMO_COLUMNS):
            raise ValueError(f"Malformed FIMO output row: {line.strip()!r}")

        motif, _, sequence, start, stop, strand, score, pvalue, _, _ = fields
        if motif not in motif_widths or sequence not in sequence_rows or strand != "+":
            raise ValueError(f"Unexpected motif, sequence or strand in FIMO row: {line.strip()!r}")
        start, stop = int(start) - 1, int(stop)
        score, pvalue = float(score), float(pvalue)
        if start < 0 or stop > shape[1] or stop - start != motif_widths[motif]:
            raise ValueError(f"Invalid FIMO coordinates: {line.strip()!r}")
        if not math.isfinite(score) or not 0 <= pvalue <= 1:
            raise ValueError(f"Invalid FIMO score or p-value: {line.strip()!r}")

        row = sequence_rows[sequence]
        score_track, pvalue_track = tracks[motif]
        if not np.isnan(score_track[row, start]):
            raise ValueError(f"Duplicate FIMO window: {line.strip()!r}")
        score_track[row, start] = score
        pvalue_track[row, start] = pvalue
        observed[motif] += 1

    if not header_seen:
        raise ValueError("FIMO output is missing its text header.")
    return tracks, observed


def main(args):
    if args.reverse_complement:
        raise ValueError("fimo_scan currently requires --reverse_complement false.")
    motif_pseudocount = args.motif_pseudocount
    if not math.isfinite(motif_pseudocount) or motif_pseudocount < 0:
        raise ValueError("--motif_pseudocount must be finite and nonnegative.")

    collection = ExogenousSequences(args.fasta)
    sequence_ids = collection.get_sequence_ids().tolist()
    lengths = set(collection.get_all_region_lens())
    if len(lengths) != 1:
        raise ValueError("fimo_scan requires a nonempty, equal-length FASTA collection.")
    if len(set(sequence_ids)) != len(sequence_ids):
        raise ValueError("fimo_scan requires unique FASTA sequence IDs.")
    sequence_length = lengths.pop()
    shape = (len(sequence_ids), sequence_length)

    meme = MemeMotif(args.motif_file, require_background=False)
    if meme.get_alphabet() != "ACGT":
        raise ValueError("fimo_scan requires a DNA MEME motif file (ALPHABET=ACGT).")
    motifs = {motif: meme.get_motif_length(motif) for motif in meme.get_motif_list()}
    if not motifs:
        raise ValueError("fimo_scan requires at least one MEME motif.")
    if any("/" in motif or "\\" in motif for motif in motifs):
        raise ValueError("MEME motif IDs must not contain path separators.")

    background_arg, background_source, input_frequencies = _fimo_background(args.background, meme)
    binary = _fimo_executable(args.binary)
    version = _fimo_version(binary)
    print(f"FIMO {version}", file=sys.stderr)
    argv = [
        binary, "--text", "--thresh", "1", "--bgfile", background_arg,
        "--motif-pseudo", str(motif_pseudocount), "--norc", args.motif_file, args.fasta,
    ]
    tracks, observed = _scan_fimo(
        argv, {seq: index for index, seq in enumerate(sequence_ids)}, motifs, shape,
    )

    output_header = Path(args.output_header)
    manifest = {
        "format_version": 1,
        "fimo": {"version": version, "argv": argv},
        "background": {
            "source": background_source,
            "input_frequencies": input_frequencies,
        },
        "motif_pseudocount": motif_pseudocount,
        "strands": ["plus"],
        "sequence_length": sequence_length,
        "sequence_ids_in_row_order": sequence_ids,
        "position_axis": "zero_based_window_start",
        "motifs": [],
    }
    output_tracks = {}
    for motif, width in motifs.items():
        expected = len(sequence_ids) * max(sequence_length - width + 1, 0)
        if observed[motif] != expected:
            raise ValueError(
                f"Incomplete FIMO output for motif {motif!r}: "
                f"expected {expected} windows, observed {observed[motif]}."
            )
        stem = f"{output_header.name}.{motif}.plus"
        score_name, pvalue_name = f"{stem}.score.npy", f"{stem}.pvalue.npy"
        output_tracks[score_name], output_tracks[pvalue_name] = tracks[motif]
        manifest["motifs"].append({
            "id": motif,
            "width": width,
            "shape": shape,
            "expected_windows_per_strand": expected,
            "tracks": {
                "plus": {"observed_windows": observed[motif], "score": score_name, "pvalue": pvalue_name},
            },
        })

    manifest_name = f"{output_header.name}.manifest.json"
    publication_order = (*output_tracks, manifest_name)
    for name in publication_order:
        if (output_header.parent / name).is_dir():
            raise IsADirectoryError(f"FIMO output path is a directory: {output_header.parent / name}")

    with tempfile.TemporaryDirectory(dir=output_header.parent) as directory:
        staging = Path(directory)
        for name, track in output_tracks.items():
            np.save(staging / name, track)
        (staging / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in publication_order:
            (staging / name).replace(output_header.parent / name)
