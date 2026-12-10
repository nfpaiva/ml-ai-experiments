# Notebook builders

Each `make_part_XX_*.py` is the text source of one notebook: its markdown and code cells, in order, without outputs.
They exist so a notebook can be reviewed and edited as plain text.

To change a notebook:

```bash
# 1. edit the builder, then write the notebook from it
python notebooks/builders/make_part_08_unresolved_fault.py
# 2. execute it, so the outputs match the code
jupyter nbconvert --to notebook --execute --inplace notebooks/part_08_unresolved_fault.ipynb
```

If a notebook was edited directly in Jupyter, refresh its builder so the two do not drift:

```bash
python notebooks/builders/from_notebook.py notebooks/part_08_unresolved_fault.ipynb
```

Run times are in the main README; part 11 is the long one.
