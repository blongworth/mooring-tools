# mooring-tools

Tools for processing mooring burst data (CTD + DOSTA oxygen): computing
15-minute burst statistics, merging them into a dataset with variable
metadata, and plotting the results.

## Modules

- `mooring_tools.stats`: burst median and median absolute deviation (MAD)
- `mooring_tools.merge`: merge CTD and DOSTA burst statistics, with units and attributes
- `mooring_tools.plots`: plotting helpers for burst statistics and gap filling

## Setup

Requires Python >= 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

See [notebooks/first_analysis.ipynb](notebooks/first_analysis.ipynb) for an example analysis.
