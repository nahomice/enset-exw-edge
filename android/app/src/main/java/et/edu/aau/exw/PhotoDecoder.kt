package et.edu.aau.exw

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.media.ExifInterface
import android.net.Uri
import java.io.IOException

/** Apply EXIF orientation before the same resize used for the Python reference. */
object PhotoDecoder {
    fun read(resolver: ContentResolver, uri: Uri): SceneRgb {
        fun stream() = resolver.openInputStream(uri) ?: throw IOException("Cannot open photo")
        val orientation = stream().use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }
        val opts = BitmapFactory.Options().apply {
            inScaled = false
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
        }
        val bitmap = stream().use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IOException("Cannot decode photo")
        return try {
            orient(bitmap, orientation)
        } finally {
            bitmap.recycle()
        }
    }

    internal fun orient(bitmap: Bitmap, orientation: Int): SceneRgb {
        // Read a column for a transposed view; avoid a second full-resolution Bitmap.
        val swap = orientation in 5..8
        val reverseLine = orientation == 3 || orientation == 4 || orientation == 7 || orientation == 8
        val reverseRow = orientation == 2 || orientation == 3 || orientation == 6 || orientation == 7
        val w = if (swap) bitmap.height else bitmap.width
        val h = if (swap) bitmap.width else bitmap.height
        return SceneRgb.resize(w, h) { y, row ->
            val line = if (reverseLine) h - 1 - y else y
            if (swap) bitmap.getPixels(row, 0, 1, line, 0, 1, w)
            else bitmap.getPixels(row, 0, w, 0, line, w, 1)
            if (reverseRow) row.reverse()
        }
    }
}
