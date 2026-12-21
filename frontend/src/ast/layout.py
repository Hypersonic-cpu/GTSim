"""Physical layout for a sequence of independently tiled matrices."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TileMajorLayout:
    tile_k: int
    tile_n: int
    matrix_k: int

    def validate(self, shape):
        rows, cols = shape
        if (
            min(self.tile_k, self.tile_n, self.matrix_k) <= 0
            or rows % self.matrix_k
            or cols <= 0
        ):
            raise ValueError(f"tile-major shape {shape} incompatible with {self}")

    def storage_elements(self, shape):
        self.validate(shape)
        rows, cols = shape
        k_tiles = (self.matrix_k + self.tile_k - 1) // self.tile_k
        n_tiles = (cols + self.tile_n - 1) // self.tile_n
        return (rows // self.matrix_k) * k_tiles * n_tiles * self.tile_k * self.tile_n

    def pages(self, width, row, col, height, columns):
        """Physical memory tile indices intersecting a logical rectangle."""
        k_tiles = (self.matrix_k + self.tile_k - 1) // self.tile_k
        tiles_per_matrix = k_tiles * ((width + self.tile_n - 1) // self.tile_n)
        stop = row + height
        while row < stop:
            matrix, local = divmod(row, self.matrix_k)
            local_stop = min(self.matrix_k, local + stop - row)
            for tk in range(local // self.tile_k, (local_stop - 1) // self.tile_k + 1):
                for tn in range(col // self.tile_n, (col + columns - 1) // self.tile_n + 1):
                    yield matrix * tiles_per_matrix + tn * k_tiles + tk
            row += local_stop - local
