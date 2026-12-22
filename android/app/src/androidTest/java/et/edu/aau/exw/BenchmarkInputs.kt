package et.edu.aau.exw

import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.json.JSONObject

/** D5 inputs. All allocation, tiling, packing and hashing precede the timed section. */
class BenchmarkInputs(val batch: GoldenBatch = GoldenBatch()) {
    private fun bytes(name: String) = InstrumentationRegistry.getInstrumentation().context.assets
        .open(name).use { it.readBytes() }
    private fun sha(data: ByteArray) = MessageDigest.getInstance("SHA-256").digest(data)
        .joinToString("") { "%02x".format(it) }

    val index = JSONObject(bytes("bench_index.json").decodeToString())
    val tiles = List(64) { batch.input(it) }
    val scenes: List<List<ByteBuffer>>

    init {
        check(index.getString("schema") == "exw-phone-v1")
        check(index.getString("model_sha256") == BuildConfig.MODEL_SHA256)
        check(index.getString("input_sha256") == batch.inputsSha256)
        check(index.getInt("first_tiles") == tiles.size)
        check(sha(batch.inputs.copyOf(tiles.size * SceneRgb.TILE_BYTES)) == index.getString("prefix_sha256"))
        check(index.getInt("tile_size") == SceneRgb.TILE && index.getInt("stride") == SceneRgb.STRIDE)
        val width = index.getInt("width")
        val height = index.getInt("height")
        val items = index.getJSONArray("scenes")
        val raw = bytes("bench_scenes.rgb")
        val frameSize = width * height * 3
        check(items.length() == 3 && raw.size == items.length() * frameSize)
        check(sha(raw) == index.getString("scenes_sha256"))
        val grid = Tiler.grid(height, width, SceneRgb.TILE, SceneRgb.STRIDE)
        scenes = List(items.length()) { i ->
            val meta = items.getJSONObject(i)
            val rgb = raw.copyOfRange(i * frameSize, (i + 1) * frameSize)
            check(sha(rgb) == meta.getString("rgb_sha256"))
            val scene = SceneRgb(width, height, IntArray(width * height) { j ->
                val r = rgb[3*j].toInt() and 255
                val g = rgb[3*j+1].toInt() and 255
                val b = rgb[3*j+2].toInt() and 255
                (255 shl 24) or (r shl 16) or (g shl 8) or b
            })
            val digest = MessageDigest.getInstance("SHA-256")
            val packed = grid.ys.flatMap { y -> grid.xs.map { x ->
                val input = ByteBuffer.allocateDirect(SceneRgb.TILE_BYTES).order(ByteOrder.nativeOrder())
                scene.writeTile(x, y, input)
                digest.update(input.duplicate())
                input
            } }
            check(packed.size == meta.getInt("count"))
            check(digest.digest().joinToString("") { "%02x".format(it) } == meta.getString("tiles_sha256"))
            packed
        }
    }
}
