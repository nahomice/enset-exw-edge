package et.edu.aau.exw

import java.nio.ByteBuffer
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class SceneRgbTest {
    @Test fun matchesPythonCoordinatesAndSignedTileHashes() {
        val rows = checkNotNull(javaClass.getResourceAsStream("/tiler.txt"))
            .bufferedReader().use { it.readLines() }.filterNot { it.startsWith("#") }
        assertEquals(10, rows.size)
        val dst = ByteBuffer.allocate(SceneRgb.TILE_BYTES)
        for (line in rows) {
            val fields = line.split(' ')
            val (w, h, targetW, targetH) = fields.take(4).map { it.toInt() }
            val scene = SceneRgb.resize(w, h) { y, row ->
                for (x in row.indices) {
                    val red = (13 * x + 3 * y) and 255
                    val green = (5 * x + 17 * y + 19) and 255
                    val blue = (x xor y xor 157) and 255
                    row[x] = (255 shl 24) or (red shl 16) or (green shl 8) or blue
                }
            }
            assertEquals(targetW, scene.width)
            assertEquals(targetH, scene.height)
            val grid = Tiler.grid(scene.height, scene.width, SceneRgb.TILE, SceneRgb.STRIDE)
            assertEquals(fields.size - 4, grid.rows * grid.cols)
            var pos = 4
            var checked = 0
            for (y in grid.ys) for (x in grid.xs) {
                val (tx, ty, expected) = fields[pos++].split(':')
                assertEquals(tx.toInt(), x)
                assertEquals(ty.toInt(), y)
                if (expected == "-") continue
                scene.writeTile(x, y, dst)
                assertEquals(SceneRgb.TILE_BYTES, dst.remaining())
                val hex = MessageDigest.getInstance("SHA-256").digest(dst.array())
                    .joinToString("") { "%02x".format(it) }
                assertEquals("${w}x$h at ($x,$y)", expected, hex)
                checked++
            }
            assertEquals(true, checked > 0)
        }
    }

    @Test fun rejectsIncompleteTilesAndNarrowScenes() {
        val bmp = SceneRgb(96, 96, IntArray(96 * 96))
        assertThrows(IllegalArgumentException::class.java) {
            bmp.writeTile(0, 1, ByteBuffer.allocate(SceneRgb.TILE_BYTES))
        }
        assertThrows(IllegalArgumentException::class.java) { SceneRgb.resize(960, 95) { _, _ -> } }
    }
}
