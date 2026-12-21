package et.edu.aau.exw

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.round

/** Oriented, opaque RGB pixels, stored in Android's packed ARGB representation. */
class SceneRgb(val width: Int, val height: Int, val pixels: IntArray) {
    init {
        require(width > 0 && height > 0 && width.toLong() * height == pixels.size.toLong())
    }

    fun writeTile(x: Int, y: Int, dst: ByteBuffer) {
        require(x in 0..width - TILE && y in 0..height - TILE && dst.capacity() == TILE_BYTES)
        dst.clear()
        for (row in y until y + TILE) {
            val start = row * width + x
            for (i in start until start + TILE) {
                val p = pixels[i]
                dst.put(((p ushr 16 and 255) - 128).toByte())
                dst.put(((p ushr 8 and 255) - 128).toByte())
                dst.put(((p and 255) - 128).toByte())
            }
        }
        dst.flip()
    }

    companion object {
        const val TILE = 96
        const val STRIDE = 48
        const val TILE_BYTES = TILE * TILE * 3
        const val LONG_SIDE = 960 // interim F-series scene profile

        /** PIL RGB BILINEAR: pixel centers, wider downsampling support, rounded 8-bit passes. */
        fun resize(w: Int, h: Int, readRow: (Int, IntArray) -> Unit): SceneRgb {
            require(w > 0 && h > 0)
            val ratio = LONG_SIDE.toDouble() / max(w, h)
            val width = round(w * ratio).toInt()
            val height = round(h * ratio).toInt()
            require(minOf(width, height) >= TILE) { "Scene too narrow for a full tile" }
            val horizontal = coefficients(w, width)
            val vertical = coefficients(h, height)
            val row = IntArray(w)
            val pass = IntArray(Math.multiplyExact(width, h))
            for (y in 0 until h) {
                readRow(y, row)
                for (x in 0 until width) pass[y * width + x] = horizontal[x].filter(row, 0, 1)
            }
            val out = IntArray(width * height)
            for (y in 0 until height) for (x in 0 until width) {
                out[y * width + x] = vertical[y].filter(pass, x, width)
            }
            return SceneRgb(width, height, out)
        }

        private const val BITS = 22
        private class Taps(val start: Int, val weights: IntArray) {
            fun filter(src: IntArray, offset: Int, step: Int): Int {
                var r = 1 shl (BITS - 1)
                var g = r
                var b = r
                var index = offset + start * step
                for (weight in weights) {
                    val pixel = src[index]
                    index += step
                    r += weight * (pixel ushr 16 and 255)
                    g += weight * (pixel ushr 8 and 255)
                    b += weight * (pixel and 255)
                }
                return (255 shl 24) or ((r shr BITS) shl 16) or ((g shr BITS) shl 8) or (b shr BITS)
            }
        }

        private fun coefficients(src: Int, dst: Int): Array<Taps> {
            val scale = src.toDouble() / dst
            val support = max(1.0, scale)
            val inverse = 1.0 / support
            return Array(dst) { index ->
                val center = (index + 0.5) * scale
                val start = maxOf(0, (center - support + 0.5).toInt())
                val end = minOf(src, (center + support + 0.5).toInt())
                val weights = DoubleArray(end - start) { i ->
                    max(0.0, 1.0 - abs((i + start - center + 0.5) * inverse))
                }
                val sum = weights.sum()
                Taps(start, IntArray(weights.size) { (weights[it] / sum * (1 shl BITS) + 0.5).toInt() })
            }
        }
    }
}
