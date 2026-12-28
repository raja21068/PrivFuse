"""Dataset sizes quoted in Section 5 of the paper, counted from the stored feature files."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[2]; rows = []
for f in ('fedisic', 'camelyon', 'tcga', 'tcga_stad'):
    z = np.load(R / f'02_Code/features/{f}_biomedclip.npz'); c, t, y = z['center'], z['official_test'], z['y']; u = np.unique(c)
    two = [k for k in u if len(np.unique(y[(c == k) & t])) == 2]; n = np.bincount(c)[u]
    rows.append(dict(dataset=f, sites=len(u), images=len(c), smallest_site=n.min(), largest_site=n.max(), test_images=int(t.sum()),
                     sites_two_class=len(two), test_images_two_class=int((np.isin(c, two) & t).sum()), tsne_images=min(4000, len(c)) if f in ('fedisic', 'camelyon') else 0))
d = pd.DataFrame(rows); d.to_csv(R / '04_Outputs/results/r1/dataset_counts.csv', index=False); print(d.to_string())
