"""IST real-treatment check (src/dgps/ist.load_rct): reproducible, ~3,000 patients,
real arms and outcomes, propensity of the kept patients = the selection probability."""

import numpy as np
import pytest

from src.dgps import ist

pytestmark = pytest.mark.skipif(not (ist.DATA_DIR / "IST_corrected.csv").exists(),
                                reason="IST data not downloaded")


def test_reproducible_and_real():
    a, b = ist.load_rct(7), ist.load_rct(7)
    assert a.equals(b) and not a.equals(ist.load_rct(8))
    assert 2800 < len(a) < 3200 and set(a.W.unique()) == {0, 1}
    pop = ist.population()
    assert a.Y.isin([0.0, 1.0]).all() and a.attrs["tau_true"] == ist.rct_reference()["ATE"][0]
    assert len(np.unique(a.H)) == pop.H.nunique()


def test_selection_gives_propensity_p():
    # over the population, kept-and-treated rate / kept rate in bins of p ~ p
    pop = ist.population()
    p = ist.rct_selection_prob()
    rng = np.random.default_rng(0)
    keep = (rng.random(len(pop)) < p).astype(int) == pop.W_asp.to_numpy()
    bins = np.digitize(p, [0.2, 0.4, 0.6, 0.8])
    for k in range(5):
        m = (bins == k) & keep
        assert abs(pop.W_asp.to_numpy()[m].mean() - p[m].mean()) < 0.05
    assert abs(keep.mean() - 0.5) < 0.02  # P(kept | x) = 1/2: covariates unchanged
