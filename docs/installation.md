# Installation

## Requirements

- **Python**: 3.9 or newer (Python 2 is not supported)
- **Core dependencies** (installed automatically):
  - `nibabel >= 3.2.1`
  - `numpy`
  - `scipy`
  - `tqdm`

It is recommended to install `dwigradunwarp` inside a dedicated virtual environment (`conda`, `mamba`, or `venv`).

## Installing from Source

Currently, `dwigradunwarp` is installed locally from the GitHub repository:

```bash
git clone https://github.com/daniuher/dwigradunwarp.git
cd dwigradunwarp
pip install -e .
```  

The package is under active development. When version 0.1.0 release is reached, then it will distributed via common python package repositories.

### Verify the Installation

Confirm that the command-line tools are available on your `PATH`:

```bash
dwigradunwarp --version
dwigradunwarp --help
```

## Installing Documentation Dependencies

You likely don't need this, but you would need this to build these readthedocs pages locally with Sphinx:

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

## Development disclaimer
Everything was coded, tested, and developed on Debian GNU/Linux 13 x86_64. Since this is a Python package, it should be pretty OS-agnostic, but if you encounter anything related to OS-level implementation, then please open an issue on GitHub.