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

    /** Match the scene audit's HSV saturation sample and Q8 RGB adjustment, leaving the source intact. */
    fun forInference(target: Double, maxGain: Double): SceneRgb {
        if (target == 0.0) return this
        var sum = 0L
        var samples = 0
        for (y in 0 until height step 4) for (x in 0 until width step 4) {
            val pixel = pixels[y * width + x]
            val r = pixel ushr 16 and 255
            val g = pixel ushr 8 and 255
            val b = pixel and 255
            val high = maxOf(r, g, b)
            sum += 255 * (high - minOf(r, g, b)) / maxOf(high, 1)
            samples++
        }
        if (sum == 0L) return this
        val mean = sum.toDouble() / samples / 255
        val scale = round(256 * minOf(maxGain, target / mean)).toInt()
        if (scale == 256) return this
        return SceneRgb(width, height, IntArray(pixels.size) { index ->
            val pixel = pixels[index]
            val r = pixel ushr 16 and 255
            val g = pixel ushr 8 and 255
            val b = pixel and 255
            val peak = maxOf(r, g, b)
            fun adjust(ch: Int) = maxOf(0, peak - ((peak - ch) * scale + 128) / 256)
            (255 shl 24) or (adjust(r) shl 16) or (adjust(g) shl 8) or adjust(b)
        })
    }

    companion object {
        const val TILE = 96
        const val STRIDE = 48
        const val TILE_BYTES = TILE * TILE * 3
        const val LONG_SIDE = 960 // frozen F-series comparison profile
        const val MAX_SCENE_SIDE = 1920 // field working cap; smaller photos are never upscaled

        fun fit(w: Int, h: Int, readRow: (Int, IntArray) -> Unit): SceneRgb {
            require(w > 0 && h > 0)
            if (max(w, h) <= MAX_SCENE_SIDE) {
                require(minOf(w, h) >= TILE) { "Scene too narrow for a full tile" }
                val out = IntArray(w * h)
                val row = IntArray(w)
                for (y in 0 until h) {
                    readRow(y, row)
                    row.copyInto(out, y * w)
                }
                return SceneRgb(w, h, out)
            }
            return resize(w, h, MAX_SCENE_SIDE, readRow)
        }

        /** PIL RGB BILINEAR: pixel centers, wider downsampling support, rounded 8-bit passes. */
        fun resize(w: Int, h: Int, longSide: Int = LONG_SIDE, readRow: (Int, IntArray) -> Unit): SceneRgb {
            require(w > 0 && h > 0 && longSide > 0)
            val ratio = longSide.toDouble() / max(w, h)
            val width = round(w * ratio).toInt().coerceAtLeast(1)
            val height = round(h * ratio).toInt().coerceAtLeast(1)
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
