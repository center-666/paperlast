.PHONY: all clean results

all:
	powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1

results:
	uv run --python 3.15 --with matplotlib==3.10.8 python -B scripts/generate_results.py

clean:
	powershell -NoProfile -ExecutionPolicy Bypass -File clean.ps1