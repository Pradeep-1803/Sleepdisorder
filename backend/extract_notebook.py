"""Extract encoding logic from training notebook to file."""
import json

nb = json.load(open(r'c:\Users\prade\Downloads\sleepwell-ai-buddy-main\DSERN_v2_Improvements (1).ipynb', encoding='utf-8'))
sources = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']

with open('notebook_cells.txt', 'w', encoding='utf-8') as f:
    f.write(f"Total code cells: {len(sources)}\n\n")
    for i, s in enumerate(sources):
        f.write(f"{'='*80}\nCELL {i}: {len(s)} chars\n{'='*80}\n")
        f.write(s)
        f.write("\n\n")
