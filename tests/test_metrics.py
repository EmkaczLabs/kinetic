import os

from kinetic.metrics import (
    parse_nvidia_smi_memory,
    parse_nvidia_smi_utilization,
    percentile,
    process_cpu_percent,
    process_cpu_ticks,
    process_resident_memory_mb,
)


def test_process_cpu_ticks_parses_parenthesized_command_name(tmp_path):
    stat = tmp_path / "stat"
    fields = ["S"] + ["0"] * 10 + ["125", "75"]
    stat.write_text(f"123 (worker (camera)) {' '.join(fields)}\n")

    assert process_cpu_ticks(str(stat)) == 200


def test_process_cpu_percent_uses_one_core_units():
    tick_rate = os.sysconf("SC_CLK_TCK")

    assert process_cpu_percent(100, 100 + tick_rate // 2, 1.0) == 50.0
    assert process_cpu_percent(None, 100, 1.0) is None
    assert process_cpu_percent(100, 100, 0.0) is None


def test_percentile_uses_nearest_rank_for_small_and_large_samples():
    values = list(map(float, range(1, 101)))

    assert percentile(values, 0.5) == 50
    assert percentile(values, 0.95) == 95
    assert percentile(values, 0.99) == 99
    assert percentile([1.0, 2.0], 0.95) == 2.0


def test_nvidia_smi_utilization_parser_handles_missing_data():
    assert parse_nvidia_smi_utilization("27\n") == 27.0
    assert parse_nvidia_smi_utilization("N/A\n", 0) is None
    assert parse_nvidia_smi_utilization("27\n", 1) is None
    assert parse_nvidia_smi_utilization("27, 1800\n") == 27.0
    assert parse_nvidia_smi_memory("27, 1800\n") == 1800.0
    assert parse_nvidia_smi_memory("N/A, N/A\n") is None


def test_process_resident_memory_parser_reports_mib(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\ttest\nVmRSS:\t2048 kB\n")
    assert process_resident_memory_mb(str(status)) == 2.0
