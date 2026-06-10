"""
Синхронизация отчёта и графиков в Obsidian Vault.

Запуск из new_project/:
  python experiments/sync_to_obsidian.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

EXP = Path(__file__).resolve().parent
VAULT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole")

FIGS = [
    "01_muscle_openloop.png", "02_lif_response.png", "03_chain_theta_force_spikes.png",
    "04_classic_episode_length.png", "05_classic_theta_best.png", "06_ppo_learning_quick.png",
    "07_compare_lengths.png", "08_compare_theta_one_seed.png",
    "09_action_to_force.png", "09b_action_to_force.png", "09c_action_to_force.png",
    "10_muscle_all_variables.png", "11_neuron_all_variables.png",
    "15_phase_portrait_pid_fuzzy_ppo.png", "16_phase_portrait_overlay.png", "17_phase_portrait_seeds_grid.png",
    "18_lif_spike_V_vs_current.png", "18_chain_u_F_vs_current.png", "18_env_vs_current_grid.png",
    "18_timeseries_V_spike_vs_current.png", "19_timeseries_u_force_theta_vs_current.png",
    "20_calibration_force_vs_current.png", "20_calibration_theta_vs_current.png", "20_single_step_vs_current.png",
    "20_env_peak_force_theta_vs_current.png", "20_pulse_force_theta_vs_current.png",
    "22_muscle_oscillograms_by_current.png", "22_muscle_u_force_overlay.png", "22_lif_muscle_chain_by_current.png",
    "22_muscle_grid_vars_vs_current.png",
    "23_all_variables_matrix_by_current.png", "23_all_variables_stacked_by_current.png", "23_chain_blocks_by_current.png",
    "23_key_variables_overlay_by_current.png",
    "23_timeseries_I000pA.png", "23_timeseries_I080pA.png", "23_timeseries_I140pA.png",
    "23_timeseries_I220pA.png", "23_timeseries_I320pA.png", "23_timeseries_I450pA.png",
    "25_ppo_balance_learning.png",
    "26_phase_portrait_balance_ppo.png", "26_phase_portrait_balance_ppo_overlay.png",
    "26_phase_portrait_balance_ppo_seeds.png",
    "27_ppo_balance_velocity_penalty.png",
    "27_phase_portrait_balance_ppo.png", "27_phase_portrait_balance_ppo_overlay.png",
    "27_phase_portrait_balance_ppo_seeds.png",
    "28_compare_balance_pid_fuzzy_ppo.png",
    "28_phase_portrait_balance_pid_fuzzy_ppo.png",
    "28_phase_portrait_balance_overlay.png",
    "29_ppo_balance_2x_reward.png",
    "30_ppo_balance_tight_origin.png",
    "30_phase_portrait_balance_ppo.png",
    "30_phase_portrait_balance_ppo_overlay.png",
    "30_phase_portrait_balance_ppo_seeds.png",
    "31_balance_theta_theta_dot_vs_time.png",
    "32_ppo_balance_theta12.png",
    "32_phase_portrait_balance_ppo.png",
    "32_phase_portrait_balance_ppo_overlay.png",
    "32_phase_portrait_balance_ppo_seeds.png",
    "32_balance_theta_theta_dot_vs_time.png",
    "33_ppo_balance_theta12_cv007.png",
    "33_balance_theta_theta_dot_vs_time.png",
    "34_compare_balance_pid_fuzzy_ppo.png",
    "34_phase_portrait_balance_pid_fuzzy_ppo.png",
    "34_phase_portrait_balance_overlay.png",
    "35_timeseries_pid_fuzzy_ppo_grid.png",
    "35_timeseries_pid_fuzzy_ppo_overlay.png",
    "41_ppo_generalization_mean_len_heatmap.png",
    "41_ppo_generalization_ratio_heatmap.png",
    "41_ppo_generalization_source_summary.png",
    "41_ppo_generalization_source_set1_N10000_w2.0_default.png",
    "41_ppo_generalization_source_set1_N10000_w2.0_fast.png",
    "41_ppo_generalization_source_set1_N1000_w10.0_slow.png",
    "41_ppo_generalization_source_set2_N10000_w10.0_slow.png",
    "41_ppo_generalization_source_set2_N1000_w10.0_default.png",
    "41_ppo_generalization_source_set2_N1000_w10.0_slow.png",
    "42_rl_methods_training_curves.png",
    "42_rl_methods_generalization_summary.png",
    "42_rl_methods_target_heatmap.png",
    "43_ppo_yesterday_training_curve.png",
    "43_rl_methods_plus_yesterday_summary.png",
    "43_rl_methods_plus_yesterday_heatmap.png",
]

RUN_FILES = [
    "runs/20260407_161703/figures/sweep_mean_len.png",
    "runs/phase3_20260407_201335/figures/12_diagnostic_rollout.png",
    "runs/phase3_20260407_201335/figures/13_action_histogram.png",
    "runs/phase3_20260407_201335/figures/14_compare_classic_ppo.png",
    "runs/balance_train_20260602_164300/results.json",
    "runs/balance_train_20260602_164300/figures/ppo_balance_learning.png",
    "runs/balance_train_20260602_175350/results.json",
    "runs/balance_train_20260602_175350/figures/ppo_balance_velocity_penalty.png",
    "runs/balance_comparison_pid_fuzzy_ppo.json",
    "runs/balance_train_20260602_221652/results.json",
    "runs/balance_train_20260602_225215/results.json",
    "runs/balance_train_20260602_225215/figures/ppo_balance_tight_origin.png",
    "runs/balance_train_20260602_230632/results.json",
    "runs/balance_train_20260602_230632/figures/ppo_balance_theta12.png",
    "runs/balance_train_20260602_232938/results.json",
    "runs/balance_train_20260602_232938/figures/ppo_balance_theta12_cv007.png",
    "runs/balance_comparison_pid_fuzzy_ppo_34.json",
    "runs/current_sweep_20260602_125230/current_sweep_results.json",
]


def main() -> None:
    VAULT.mkdir(parents=True, exist_ok=True)
    (VAULT / "figures").mkdir(exist_ok=True)

    for name in ["CURRENT_DEPENDENCIES_REPORT.md", "results_summary.json"]:
        src = EXP / name
        if src.is_file():
            shutil.copy2(src, VAULT / name)
    # REPORT.md: каноническая копия в Vault; не перезаписываем из experiments
    vault_report = VAULT / "REPORT.md"
    exp_report = EXP / "REPORT.md"
    if vault_report.is_file():
        shutil.copy2(vault_report, exp_report)

    n = 0
    for f in FIGS:
        s = EXP / "figures" / f
        if s.is_file():
            shutil.copy2(s, VAULT / "figures" / f)
            n += 1

    for rel in RUN_FILES:
        s = EXP / rel
        if s.is_file():
            d = VAULT / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)

  # restore full report if experiments has stub
    report = EXP / "REPORT.md"
    if report.is_file() and report.read_text(encoding="utf-8").startswith("# Отчёт перенесён"):
        restore = EXP / "_restore_from_transcript.py"
        if restore.is_file():
            import subprocess
            subprocess.run(["python", str(restore)], check=False)

    print(f"Vault: {VAULT}")
    print(f"  figures: {n} png")
    print(f"  REPORT: {(VAULT / 'REPORT.md').stat().st_size if (VAULT / 'REPORT.md').is_file() else 0} bytes")


if __name__ == "__main__":
    main()
