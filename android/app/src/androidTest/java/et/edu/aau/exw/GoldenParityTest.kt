package et.edu.aau.exw

import android.graphics.Bitmap
import android.os.Build
import android.os.Bundle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.math.abs
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class GoldenParityTest {
    // Strict greater-than gives the first maximum, including tied logits, like NumPy.
    private fun argmax(x: ByteArray) = x.indices.reduce { best, j -> if (x[j] > x[best]) j else best }

    @Test fun matchesS0GoldenAndReference() {
        val batch = GoldenBatch()
        var maxDiff = 0
        val outside = JSONArray()
        val disagreements = JSONArray()
        val raw = JSONArray()
        val report = JSONObject()
            .put("device", Build.MODEL).put("sdk", Build.VERSION.SDK_INT)
            .put("abi", Build.SUPPORTED_ABIS.first()).put("tiles", batch.count)
            .put("model_sha256", BuildConfig.MODEL_SHA256).put("input_sha256", batch.inputsSha256)
            .put("reference", "NumPy golden == Python BUILTIN_REF").put("tolerance_lsb", 2)
        TileClassifier(batch.context).use { classifier ->
            report.put("threads", classifier.threads).put("delegate", "CPU, XNNPACK requested")
            repeat(batch.count) { i ->
                val expected = batch.logits.copyOfRange(3 * i, 3 * i + 3)
                val actual = classifier.logits(batch.input(i))
                raw.put(JSONArray(actual.map { it.toInt() }))
                val diff = actual.indices.maxOf { abs(actual[it].toInt() - expected[it].toInt()) }
                maxDiff = maxOf(maxDiff, diff)
                if (diff > 2) outside.put(i)
                if (argmax(actual) != argmax(expected)) disagreements.put(i)
            }
        }
        val pass = outside.length() == 0 && disagreements.length() == 0
        val summary = "${if (pass) "PASS" else "FAIL"} n=${batch.count} max_lsb=$maxDiff " +
            "outside_2_lsb=${outside.length()} class_disagreements=${disagreements.length()}"
        report.put("max_lsb", maxDiff).put("outside_2_lsb", outside)
            .put("class_disagreements", disagreements).put("actual_logits", raw).put("status", summary)
        File(batch.context.filesDir, "golden_parity.json").writeText(report.toString())
        InstrumentationRegistry.getInstrumentation().sendStatus(0, Bundle().apply { putString("exw", summary) })
        assertTrue(summary, pass)
    }

    @Test fun exifCornerOrder() {
        val bitmap = Bitmap.createBitmap(960, 480, Bitmap.Config.ARGB_8888)
        val corners = intArrayOf(0xffee0000.toInt(), 0xff001100.toInt(), 0xff123456.toInt(), 0xff00ffff.toInt())
        bitmap.setPixel(0, 0, corners[0]); bitmap.setPixel(959, 0, corners[1])
        bitmap.setPixel(0, 479, corners[2]); bitmap.setPixel(959, 479, corners[3])
        val orders = listOf("0123", "1032", "3210", "2301", "0213", "2031", "3120", "1302")
        orders.forEachIndexed { i, expected ->
            val scene = PhotoDecoder.orient(bitmap, i + 1)
            val w = scene.width
            assertEquals(if (i < 4) 960 else 480, w)
            val offsets = listOf(0, w - 1, scene.pixels.size - w, scene.pixels.lastIndex)
            assertEquals(expected, offsets.joinToString("") { corners.indexOf(scene.pixels[it]).toString() })
        }
        bitmap.recycle()
    }
}
