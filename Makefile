test:
	python -m unittest discover -s tests -v
quick:
	python -m regsuite --dataset breast_cancer --quick --out results_quick
run:
	python -m regsuite --dataset breast_cancer noisy_synthetic --out results
