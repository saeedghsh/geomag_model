.PHONY: ensure-mamba
ensure-mamba: ## Ensure mamba is installed in the conda base environment.
	@conda list -n base mamba 1>/dev/null 2>&1 \
	&& echo "mamba already installed in conda base." \
    || (echo "Installing mamba into conda base..." && conda install -n base -c conda-forge -y mamba)

.PHONY: create-env
create-env: ensure-mamba ## Create the conda environment for this repo.
	@echo "\n=== Creating conda virtual environment (using mamba) ==="
	mamba env create -f environment/environment.yaml

# does not update existing environment even if it is outdated ignores lock file if it exists
.PHONY: update-env
update-env: ensure-mamba ## Update the conda environment to match the repo dependencies.
	@echo "\n=== Updating conda virtual environment (using mamba) ==="
	mamba env update -f environment/environment.yaml

# Install lock using: conda-lock install --name YOURENV environment-lock.yaml
.PHONY: lock-env
lock-env: ## lock is full reproducibility, all packages & deps, cross-platform, CI/CD-friendly
	@echo "\n=== Locking conda virtual environment ==="
	conda-lock lock --mamba -f environment/environment.yaml --lockfile environment/environment-lock.yaml

.PHONY: pin-env
pin-env: ensure-mamba ## pin is human-readable, top-level packages only, less reproducible, single-platform
	@echo "\n=== Pinning conda virtual environment ==="
	mamba env export --from-history > environment/environment-pinned.yaml

.PHONY: outdated-env
outdated-env: ensure-mamba ## Checks which package in the currently activated conda env is outdated
	@echo "\n=== Checking for outdated packages in conda virtual environment ==="
	mamba update --all --dry-run