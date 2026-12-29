package et.edu.aau.exw

import java.nio.ByteBuffer
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Test

class SceneRgbTest {
    @Test fun colorNormalizationMatchesAuditPixelsWithoutChangingOriginal() {
        val vivid = SceneRgb(5, 5, IntArray(25) { 0xffc86432.toInt() })
        val muted = SceneRgb(5, 5, IntArray(25) { 0xffc8b4a0.toInt() })
        val gray = SceneRgb(1, 1, intArrayOf(0xff888888.toInt()))
        assertEquals(0xffc88b6c.toInt(), vivid.forInference(0.46, 1.35).pixels.last())
        assertEquals(0xffc8ad92.toInt(), muted.forInference(0.46, 1.35).pixels.last())
        assertEquals(0xffc86432.toInt(), vivid.pixels.last())
        assertSame(gray, gray.forInference(0.46, 1.35))
    }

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

    @Test fun fitKeepsSmallPhotosAndCapsLargePhotosWithoutUpscaling() {
        val pattern = { y: Int, row: IntArray ->
            for (x in row.indices) row[x] = (255 shl 24) or ((x + y) and 255 shl 16) or ((2 * x) and 255 shl 8) or ((3 * y) and 255)
        }
        val small = SceneRgb.fit(651, 471, pattern)
        assertEquals(651, small.width)
        assertEquals(471, small.height)
        val expected = (255 shl 24) or (((650 + 470) and 255) shl 16) or
            (((2 * 650) and 255) shl 8) or ((3 * 470) and 255)
        assertEquals(expected, small.pixels.last())
        val exact = SceneRgb.fit(1920, 960) { y, row -> java.util.Arrays.fill(row, y) }
        assertEquals(1920, exact.width)
        assertEquals(960, exact.height)
        val large = SceneRgb.fit(3840, 2160) { _, _ -> }
        assertEquals(1920, large.width)
        assertEquals(1080, large.height)
    }

    @Test fun rejectsIncompleteTilesAndNarrowScenes() {
        val bmp = SceneRgb(96, 96, IntArray(96 * 96))
        assertThrows(IllegalArgumentException::class.java) {
            bmp.writeTile(0, 1, ByteBuffer.allocate(SceneRgb.TILE_BYTES))
        }
        assertThrows(IllegalArgumentException::class.java) { SceneRgb.resize(960, 95) { _, _ -> } }
        assertThrows(IllegalArgumentException::class.java) { SceneRgb.fit(960, 95) { _, _ -> } }
    }
}
