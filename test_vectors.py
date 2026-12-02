import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vector_index import VectorIndex


class TestVectorIndex(unittest.TestCase):

    def test_search(self):
        index = VectorIndex()
        index.add(["A", "B"], [[1, 0], [0, 1]])
        self.assertEqual(
            index.search([1, 0], 1)[0]["document"], "A"
        )

    def test_empty_index(self):
        self.assertEqual(VectorIndex().search([1, 0]), [])

    def test_dimension_mismatch(self):
        index = VectorIndex()
        index.add(["A"], [[1, 0]])

        with self.assertRaises(ValueError):
            index.search([1, 0, 0])

    def test_zero_vector(self):
        with self.assertRaises(ValueError):
            VectorIndex().add(["A"], [[0, 0]])

    def test_persistence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.npz"

            index = VectorIndex()
            index.add(["A", "B"], [[1, 0], [0, 1]])
            index.save(path)

            loaded = VectorIndex.load(path)

            self.assertEqual(
                loaded.search([0, 1], 1)[0]["document"], "B"
            )


if __name__ == "__main__":
    unittest.main()
