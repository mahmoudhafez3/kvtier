PY ?= uv run python
SCENARIOS = s1_popular_long_vs_many_short s2_uniform_short_loses s3_burst s4_noisy_neighbour

.PHONY: main-figure figures test traces

# One command: regenerate the main figure (p95 TTFT per scenario and system) from the raw CSVs in results/raw.
main-figure:
	$(PY) scripts/analyze.py "results/raw/base_s*" --out results/tables/summary_all.csv
	$(PY) scripts/make_figures.py

# Every figure and table in the paper.
figures: main-figure
	$(PY) scripts/make_loss_fig.py
	$(PY) scripts/make_regime_table.py
	$(PY) scripts/make_ablation_table.py
	$(PY) scripts/make_capacity.py
	$(PY) scripts/make_restore_table.py results/raw/restore_12039090
	$(PY) scripts/make_roofline.py
	$(PY) scripts/make_sweep_fig.py results/raw/extra_11626189
	$(PY) scripts/make_tex_tables.py --out results/tex

test:
	uv run pytest

# Regenerate the traces (deterministic; compare SHA-256 with data/manifests).
traces:
	$(PY) scripts/fetch_data.py
	for sc in $(SCENARIOS); do for sd in 0 1 2; do $(PY) -m kvtier.workload.generate configs/scenarios/$$sc.yaml --seed $$sd --out data/traces/$${sc}_seed$$sd; done; done
