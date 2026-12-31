package et.edu.aau.exw

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.tensorflow.lite.Interpreter

@RunWith(AndroidJUnit4::class)
class LocalRealParityTest {
    @Test fun cb12FixtureLogits() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("exw_local_real_parity") == "true")
        val dir = File(InstrumentationRegistry.getInstrumentation().targetContext.filesDir, "r4_parity")
        val model = File(dir, "cb12.tflite")
        val input = File(dir, "inputs.bin").readBytes()
        fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256")
            .digest(bytes).joinToString("") { "%02x".format(it) }
        assertEquals("00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6", sha(model.readBytes()))
        assertEquals(args.getString("input_sha"), sha(input))
        val count = 512
        assertEquals(count * SceneRgb.TILE_BYTES, input.size)
        val result = ByteArray(3 * count)
        val row = ByteBuffer.allocateDirect(SceneRgb.TILE_BYTES).order(ByteOrder.nativeOrder())
        val output = Array(1) { ByteArray(3) }
        Interpreter(model, Interpreter.Options().setNumThreads(1).setUseXNNPACK(true)).use { native ->
            repeat(count) { i ->
                row.clear()
                row.put(input, i * SceneRgb.TILE_BYTES, SceneRgb.TILE_BYTES)
                row.rewind()
                native.run(row, output)
                output[0].copyInto(result, 3 * i)
            }
        }
        File(dir, "android_logits.bin").writeBytes(result)
    }
}
