from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'iteration_2'))
import evaluate_iteration as e
from evaluate_iteration import np, pd, r, tf

def spatial_fit(ids):
    samples = e.residual_data(ids)
    widths = [.05, .10, .20, .40, .80]
    residuals = {width: [] for width in widths}
    for i, (xy, z) in enumerate(samples):
        fit_xy, fit_z = map(np.concatenate, zip(*(samples[:i] + samples[i+1:])))
        mean = fit_z.mean(axis=0)
        distance, indices = e.cKDTree(fit_xy).query(xy, k=64)
        differences = fit_z[indices] - mean
        for width in widths:
            weights = np.exp(-0.5 * (distance / width)**2)
            weighted = np.einsum("ij,ijk->ik", weights, differences)
            predicted = mean + weighted / (1.0 + weights.sum(axis=1, keepdims=True))
            residuals[width].append(z - predicted)
    width = min(widths,key=lambda w:np.mean([np.mean(np.sum(v**2,axis=1)) for v in residuals[w]]))
    _, field = e.fit_field(samples)
    return lambda xy: field(xy,width)[0], r.positive_definite_covariance(np.concatenate(residuals[width]))

