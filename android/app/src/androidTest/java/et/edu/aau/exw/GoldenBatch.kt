package et.edu.aau.exw

import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.json.JSONObject

/** Test-only inputs produced by the same S0 run as the APK model. */
class GoldenBatch {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    val context = instrumentation.targetContext
    private fun asset(name: String) = instrumentation.context.assets.open(name).use { it.readBytes() }
    private fun hash(data: ByteArray) = MessageDigest.getInstance("SHA-256").digest(data)
        .joinToString("") { "%02x".format(it) }

    val count: Int
    val inputs: ByteArray
    val logits: ByteArray
    val inputsSha256: String

    init {
        val manifest = JSONObject(asset("manifest.json").decodeToString())
        val vectorBytes = asset("vectors.json")
        val link = manifest.getJSONObject("vectors")
        check(hash(vectorBytes) == link.getString("sha256"))
        val index = JSONObject(vectorBytes.decodeToString())
        val modelHash = context.assets.open("model_int8.tflite").use { hash(it.readBytes()) }
        check(modelHash == BuildConfig.MODEL_SHA256 && modelHash == manifest.getString("model_sha256"))
        check(modelHash == index.getString("model_sha256"))
        count = index.getInt("count")
        check(count >= 256 && count == link.getInt("count") && count == index.getJSONArray("tiles").length())
        check(index.getString("interpreter") == "BUILTIN_REF" && index.getInt("mismatches") == 0)
        check(index.getInt("layer_checks") == count * index.getJSONArray("layer_order").length())
        inputs = asset("inputs.bin")
        logits = asset("logits.bin")
        val hashes = index.getJSONObject("packed_sha256")
        inputsSha256 = hash(inputs)
        check(inputs.size == count * SceneRgb.TILE_BYTES && inputsSha256 == hashes.getString("inputs.bin"))
        check(logits.size == count * 3 && hash(logits) == hashes.getString("logits.bin"))
    }

    fun input(i: Int): ByteBuffer {
        require(i in 0 until count)
        return ByteBuffer.allocateDirect(SceneRgb.TILE_BYTES).order(ByteOrder.nativeOrder()).apply {
            put(inputs, i * SceneRgb.TILE_BYTES, SceneRgb.TILE_BYTES)
            flip()
        }
    }
}
