"""Reproduce the cohort, geometry, paired experiment, verification and figures."""
from layout_experiment import main as experiment
from summarize_layout import main as summarize
from verify_layout import main as verify
from figures_layout import main as figures

if __name__ == '__main__':
    experiment()
    summarize()
    verify()
    figures()
