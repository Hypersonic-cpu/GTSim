"""Physical layout for a sequence of independently tiled matrices."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TileMajorLayout:
    tile_k: int
    tile_n: int
    matrix_k: int
    column_padding_tiles: int

    @classmethod
    def from_config(cls, layout):
        return cls(**{"column_padding_tiles": 0, **layout})

    def validate(self, shape):
        rows, cols = shape
        if (
            min(self.tile_k, self.tile_n, self.matrix_k) <= 0
            or type(self.column_padding_tiles) is not int
            or self.column_padding_tiles < 0
            or rows % self.matrix_k
            or cols <= 0
        ):
            raise ValueError(f"tile-major shape {shape} incompatible with {self}")

    def column_stride_tiles(self):
        return (
            self.matrix_k + self.tile_k - 1
        ) // self.tile_k + self.column_padding_tiles

    def storage_elements(self, shape):
        self.validate(shape)
        rows, cols = shape
        column_stride = self.column_stride_tiles()
        n_tiles = (cols + self.tile_n - 1) // self.tile_n
        return (
            (rows // self.matrix_k)
            * column_stride
            * n_tiles
            * self.tile_k
            * self.tile_n
        )

    def pages(self, width, row, col, height, columns):
        """Physical memory tile indices intersecting a logical rectangle."""
        column_stride = self.column_stride_tiles()
        tiles_per_matrix = column_stride * ((width + self.tile_n - 1) // self.tile_n)
        stop = row + height
        while row < stop:
            matrix, local = divmod(row, self.matrix_k)
            local_stop = min(self.matrix_k, local + stop - row)
            for tk in range(local // self.tile_k, (local_stop - 1) // self.tile_k + 1):
                for tn in range(
                    col // self.tile_n, (col + columns - 1) // self.tile_n + 1
                ):
                    yield matrix * tiles_per_matrix + tn * column_stride + tk
            row += local_stop - local
