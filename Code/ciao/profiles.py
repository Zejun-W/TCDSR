from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.random_projection import SparseRandomProjection
import numpy as np, scipy.sparse as sp
def features(texts, users, n):
    h = HashingVectorizer(
        n_features=16384,
        stop_words="english",
        alternate_sign=False,
        binary=True,
        norm="l2",
        dtype=np.float32,
    )
    z = h.transform(texts)
    assert z.shape == (len(users), 16384)
    A = sp.csr_matrix((np.ones(len(users), "f"), (users, np.arange(len(users)))), shape=(n, len(users)))
    S = (A @ z).tocsr()
    S = S.multiply((1 + np.log((1 + S.shape[0]) / (1 + S.getnnz(0)))).astype("f")).tocsr()
    S = sp.diags(1 / np.maximum(1.0e-10, np.sqrt(S.multiply(S).sum(1).A1))) @ S
    proj = SparseRandomProjection(n_components=1024, density=1 / 32, random_state=1218)
    T = proj.fit_transform(S).toarray().astype("f")
    T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1.0e-8)
    assert T.shape == (n, 1024) and np.isfinite(T).all()
    np.testing.assert_allclose(np.linalg.norm(T, axis=1), np.ones(n), atol=1e-5)
    return T, int((z.getnnz(1) == 0).sum())
