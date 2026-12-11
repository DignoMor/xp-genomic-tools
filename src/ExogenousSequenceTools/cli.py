#!/usr/bin/env python

import argparse

from .ExogenousSequenceAssemble import ExogenousSequenceAssemble
from .SignalTrack import SignalTrack
from .Mutagenesis import Mutagenesis
from .Motif import Motif
from .OneHot import OneHot
from . import fimo_scan


class ExogenousSequenceTools:
    @staticmethod
    def set_parser(parser: argparse.ArgumentParser):
        subparsers = parser.add_subparsers(dest="subcommand")

        parser_assemble = subparsers.add_parser("assemble",
                                               help="Assemble exogenous sequences.",
                                               )
        ExogenousSequenceAssemble.set_parser(parser_assemble)

        parser_track_dim_reduction = subparsers.add_parser("track_dim_reduction",
                                                          help="Reduce the dimension of the signal track.",
                                                          )
        SignalTrack.set_parser_track_dim_reduction(parser_track_dim_reduction)

        parser_mutagenesis = subparsers.add_parser("mutagenesis",
                                                   help="Mutate the exogenous sequences on a given base location.",
                                                   )
        Mutagenesis.set_parser_mutagenesis(parser_mutagenesis)

        parser_gen_track = subparsers.add_parser("gen_track",
                                                 help="Generate a signal track.",
                                                 )
        SignalTrack.set_parser_gen_track(parser_gen_track)

        parser_print_stat = subparsers.add_parser("print_stat",
                                                   help="Print the region stat.",
                                                   )
        SignalTrack.set_parser_print_stat(parser_print_stat)

        parser_motif_search = subparsers.add_parser("motif_search",
                                                   help="Search for motifs in the exogenous sequences.",
                                                   )
        Motif.set_parser_motif_search(parser_motif_search)

        parser_fimo_scan = subparsers.add_parser(
            "fimo_scan", help="Export FIMO scores and p-values as positional tracks.",
        )
        fimo_scan.set_parser(parser_fimo_scan)

        parser_onehot = subparsers.add_parser("onehot",
                                              help="One-hot encode exogenous sequences.",
                                              )
        OneHot.set_parser_onehot(parser_onehot)

    @staticmethod
    def main(args: argparse.Namespace):
        if args.subcommand == "assemble":
            ExogenousSequenceAssemble.main(args)
        elif args.subcommand == "track_dim_reduction":
            SignalTrack.track_dim_reduction_main(args)
        elif args.subcommand == "mutagenesis":
            Mutagenesis.mutagenesis_main(args)
        elif args.subcommand == "gen_track":
            SignalTrack.gen_track_main(args)
        elif args.subcommand == "motif_search":
            Motif.motif_search_main(args)
        elif args.subcommand == "fimo_scan":
            fimo_scan.main(args)
        elif args.subcommand == "print_stat":
            SignalTrack.print_stat_main(args)
        elif args.subcommand == "onehot":
            OneHot.onehot_main(args)
        else:
            raise ValueError(f"Subcommand {args.subcommand} not found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exogenous sequence tools.")
    ExogenousSequenceTools.set_parser(parser)
    args = parser.parse_args()

    ExogenousSequenceTools.main(args)
