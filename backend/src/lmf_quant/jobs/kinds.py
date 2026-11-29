"""The job kinds the worker can run. Kept free of heavy imports so the settings can validate the agenda against it;
a test keeps it equal to ``jobs.handlers.HANDLERS``."""

JOB_KINDS = frozenset({
    "experiment", "sensitivity", "walk_forward", "backtest", "tesouro_sync", "curves_sync", "twse_archive",
    "cvm_ipe_refresh", "crosscheck", "b3_register", "factor", "paper_advance", "strategy_comparison",
    "allocator_comparison", "cost_sensitivity", "delay_sensitivity",
})
