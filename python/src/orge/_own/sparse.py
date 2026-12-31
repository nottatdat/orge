"""Stands in for scipy.sparse where it is not installed: just enough for the sparse results of this package, and to take them back."""

from .._np import np


def issparse(x) -> bool:
    return hasattr(x, "tocsr")


class csr_matrix:
    """Rows of the elements that are not zero: `data`, their columns `indices`, and in `indptr` where each row begins."""

    format = "csr"
    has_canonical_format = True

    def __init__(self, given, shape=None):
        if isinstance(given, csr_matrix):
            self.data, self.indices, self.indptr, self.shape = given.data, given.indices, given.indptr, given.shape
            return
        if isinstance(given, tuple) and all(isinstance(n, int) for n in given):
            cells, shape, dtype = [], given, np.float64
        elif isinstance(given, tuple):
            data, (rows, columns) = given
            sums = {}
            for at, v in zip(zip(rows.tolist(), columns.tolist()), data.tolist()):
                sums[at] = sums.get(at, 0) + v
            cells, dtype = [(r, c, v) for (r, c), v in sorted(sums.items())], data.dtype
        else:
            x = np.atleast_2d(given)
            n = x.shape[1]
            cells, shape, dtype = [(i // n, i % n, v) for i, v in enumerate(x.ravel().tolist()) if v != 0], x.shape, x.dtype
        starts = [0] * (shape[0] + 1)
        for r, _, _ in cells:
            starts[r + 1] += 1
        self.shape = tuple(shape)
        self.data, self.indices = np.array([v for _, _, v in cells], dtype), np.array([c for _, c, _ in cells], np.int32)
        self.indptr = np.cumsum(starts).astype(np.int32)

    dtype = property(lambda self: self.data.dtype)
    nnz = property(lambda self: len(self.data))
    ndim = 2

    def toarray(self):
        out = np.zeros(self.shape, self.dtype)
        starts, columns, values = self.indptr.tolist(), self.indices.tolist(), self.data.tolist()
        for r in range(self.shape[0]):
            for i in range(starts[r], starts[r + 1]):
                out[r, columns[i]] = values[i]
        return out

    def tocsr(self):
        return self

    tocsc = asformat = lambda self, *_: self

    def astype(self, dtype):
        out = csr_matrix(self)
        out.data = self.data.astype(dtype)
        return out

    def copy(self):
        return csr_matrix(self)

    def sum_duplicates(self):
        pass

    def __repr__(self):
        return f"<sparse matrix of {self.shape[0]} x {self.shape[1]} with {self.nnz} stored elements of type {self.dtype}>"


csr_array = csr_matrix
