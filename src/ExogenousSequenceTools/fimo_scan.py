"""Export positional motif tracks from the FIMO executable."""

from dataclasses import dataclass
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
        help="Scan both strands with true, or forward only with false (default: false).",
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
_FIMO_DNA_COMPLEMENT = str.maketrans("ACGTU", "TGCAA")


@dataclass(frozen=True)
class _ScanLayout:
    sequence_rows: dict[str, tuple[int, str]]
    motif_widths: dict[str, int]
    strands: dict[str, str]
    shape: tuple[int, int]
    invalid_prefix: np.ndarray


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


def _scan_fimo(argv, layout):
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
                result = _collect_tracks(process.stdout, layout)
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


def _collect_tracks(rows, layout):
    tracks = {
        (motif, strand): (np.full(layout.shape, np.nan), np.full(layout.shape, np.nan))
        for motif in layout.motif_widths for strand in layout.strands
    }
    observed = dict.fromkeys(tracks, 0)
    discarded = set()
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

        motif, _, sequence, start, stop, strand, score, pvalue, _, matched = fields
        if (motif, strand) not in tracks or sequence not in layout.sequence_rows:
            raise ValueError(f"Unexpected motif, sequence or strand in FIMO row: {line.strip()!r}")
        try:
            start, stop = int(start) - 1, int(stop)
        except ValueError as exc:
            raise ValueError(f"Invalid FIMO coordinates: {line.strip()!r}") from exc
        width = layout.motif_widths[motif]
        if start < 0 or stop > layout.shape[1] or stop - start != width:
            raise ValueError(f"Invalid FIMO coordinates: {line.strip()!r}")
        if len(matched) != width:
            raise ValueError(f"Malformed FIMO output row: {line.strip()!r}")
        try:
            score, pvalue = float(score), float(pvalue)
        except ValueError as exc:
            raise ValueError(f"Invalid FIMO score or p-value: {line.strip()!r}") from exc
        if not math.isfinite(score) or not 0 <= pvalue <= 1:
            raise ValueError(f"Invalid FIMO score or p-value: {line.strip()!r}")

        row, bases = layout.sequence_rows[sequence]
        window = bases[start:stop].upper()
        prefix = layout.invalid_prefix[row]
        is_valid_window = prefix[stop] == prefix[start]
        if not is_valid_window and any(base not in "ACGTU" for base in window):
            raise ValueError(f"Unexpected FIMO hit at an ambiguous window: {line.strip()!r}")
        # FIMO reports the forward substring and complements U to A on the minus strand.
        oriented_window = window if strand == "+" else window.translate(_FIMO_DNA_COMPLEMENT)[::-1]
        if matched.upper() != oriented_window:
            raise ValueError(f"FIMO matched_sequence disagrees with the FASTA window: {line.strip()!r}")
        if not is_valid_window:
            # FIMO scores U as T. Leave those positions NaN in DNA-only tracks.
            key = (motif, strand, row, start)
            if key in discarded:
                raise ValueError(f"Duplicate FIMO window: {line.strip()!r}")
            discarded.add(key)
            continue
        score_track, pvalue_track = tracks[motif, strand]
        if not np.isnan(score_track[row, start]):
            raise ValueError(f"Duplicate FIMO window: {line.strip()!r}")
        score_track[row, start] = score
        pvalue_track[row, start] = pvalue
        observed[motif, strand] += 1

    invalid_prefix = layout.invalid_prefix
    expected = {
        motif: np.count_nonzero(invalid_prefix[:, width:] == invalid_prefix[:, :-width])
        for motif, width in layout.motif_widths.items()
    }
    # FIMO 5.5.7 emits its header only when it emits its first hit.
    if not header_seen and any(expected.values()):
        raise ValueError("FIMO output is missing its text header.")
    return tracks, observed, expected


def main(args):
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
    sequences = collection.get_all_region_seqs()
    # Prefix counts let each row check for non-ACGT bases in constant time.
    invalid_prefix = np.zeros((shape[0], sequence_length + 1), dtype=int)
    for seq, prefix in zip(sequences, invalid_prefix):
        invalid = np.fromiter((base not in "ACGTacgt" for base in seq), dtype=bool, count=sequence_length)
        np.cumsum(invalid, out=prefix[1:])

    binary = _fimo_executable(args.binary)
    version = _fimo_version(binary)
    print(f"FIMO {version}", file=sys.stderr)
    argv = [
        binary, "--text", "--thresh", "1", "--no-pgc", "--bgfile", background_arg,
        "--motif-pseudo", str(motif_pseudocount),
    ]
    strands = {"+": "plus"}
    if args.reverse_complement:
        strands["-"] = "minus"
    else:
        argv.append("--norc")
    argv.extend((args.motif_file, args.fasta))
    sequence_rows = {
        name: (row, seq) for row, (name, seq) in enumerate(zip(sequence_ids, sequences))
    }
    layout = _ScanLayout(
        sequence_rows=sequence_rows,
        motif_widths=motifs,
        strands=strands,
        shape=shape,
        invalid_prefix=invalid_prefix,
    )
    tracks, observed, expected_windows = _scan_fimo(argv, layout)

    output_header = Path(args.output_header)
    manifest = {
        "format_version": 1,
        "fimo": {"version": version, "argv": argv},
        "background": {
            "source": background_source,
            "input_frequencies": input_frequencies,
        },
        "motif_pseudocount": motif_pseudocount,
        "strands": list(strands.values()),
        "sequence_length": sequence_length,
        "sequence_ids_in_row_order": sequence_ids,
        "position_axis": "zero_based_window_start",
        "motifs": [],
    }
    output_tracks = {}
    for motif, width in motifs.items():
        expected = expected_windows[motif]
        motif_tracks = {}
        for strand, label in strands.items():
            observed_windows = observed[motif, strand]
            if observed_windows != expected:
                raise ValueError(
                    f"Incomplete FIMO output for motif {motif!r}, {label} strand: "
                    f"expected {expected} windows, observed {observed_windows}."
                )
            stem = f"{output_header.name}.{motif}.{label}"
            score_name, pvalue_name = f"{stem}.score.npy", f"{stem}.pvalue.npy"
            output_tracks[score_name], output_tracks[pvalue_name] = tracks[motif, strand]
            motif_tracks[label] = {
                "observed_windows": observed_windows, "score": score_name, "pvalue": pvalue_name,
            }
        manifest["motifs"].append({
            "id": motif,
            "width": width,
            "shape": shape,
            "expected_windows_per_strand": expected,
            "tracks": motif_tracks,
        })

    manifest_name = f"{output_header.name}.manifest.json"
    publication_order = (*output_tracks, manifest_name)
    input_paths = {Path(path).resolve() for path in (args.fasta, args.motif_file, binary)}
    if background_source == "file":
        input_paths.add(Path(background_arg).resolve())
    for name in publication_order:
        target = output_header.parent / name
        if target.resolve() in input_paths:
            raise ValueError(f"FIMO output path collides with an input: {target}")
        if target.is_dir():
            raise IsADirectoryError(f"FIMO output path is a directory: {target}")

    with tempfile.TemporaryDirectory(dir=output_header.parent) as directory:
        staging = Path(directory)
        for name, track in output_tracks.items():
            with (staging / name).open("xb") as output:
                np.save(output, track)
        with (staging / manifest_name).open("x", encoding="utf-8") as output:
            output.write(json.dumps(manifest, indent=2) + "\n")
        for name in publication_order:
            (staging / name).replace(output_header.parent / name)
