"""``bench/slurm/a4/ladders.tsv`` (the A4 job arrays' sizes, read by submit.sh) equals the ladders."""

from pathlib import Path

from bench.accuracy.ladders import ladder_table


def test_a4_ladder_table_is_current():
    path = (
        Path(__file__).resolve().parents[2] / "bench" / "slurm" / "a4" / "ladders.tsv"
    )
    assert (
        path.read_text() == ladder_table()
    ), "regenerate: python -m bench.accuracy.ladders > bench/slurm/a4/ladders.tsv"
