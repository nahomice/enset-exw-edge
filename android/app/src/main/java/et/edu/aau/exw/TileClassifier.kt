package et.edu.aau.exw

import android.content.Context
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp

/**
 * Runs the INT8 TFLite tile model. Input per tile: int8 = round(((pixel - 128) / 128) / inScale) + inZeroPoint
 * (with the exported model inScale = 1/128 and zero point 0, so simply pixel - 128). Output: 3 int8 logits
 * (EXW-suspect, other condition, healthy/background) -> softmax probabilities.
 */
class TileClassifier(context: Context, modelAsset: String = "model_int8.tflite", val threads: Int = 2) : java.io.Closeable {
    private val interpreter: Interpreter
    private val outScale: Float
    private val outZero: Int
    val tileSize = SceneRgb.TILE

    init {
        val map = context.assets.openFd(modelAsset).use { fd ->
            FileInputStream(fd.fileDescriptor).channel.use { channel ->
                channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
        interpreter = Interpreter(map, Interpreter.Options().setUseXNNPACK(true).setNumThreads(threads))
        require(interpreter.getInputTensor(0).dataType() == DataType.INT8 &&
            interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, tileSize, tileSize, 3)))
        require(interpreter.getOutputTensor(0).dataType() == DataType.INT8 &&
            interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 3)))
        val inQ = interpreter.getInputTensor(0).quantizationParams()
        val outQ = interpreter.getOutputTensor(0).quantizationParams()
        require(inQ.scale == 1f / 128 && inQ.zeroPoint == 0)
        outScale = outQ.scale; outZero = outQ.zeroPoint
    }

    private val input = ByteBuffer.allocateDirect(SceneRgb.TILE_BYTES).order(ByteOrder.nativeOrder())
    private val output = Array(1) { ByteArray(3) }

    /** Same inference entry point for camera tiles, golden vectors and benchmarks. */
    fun logits(bytes: ByteBuffer): ByteArray {
        require(bytes.isDirect && bytes.capacity() == SceneRgb.TILE_BYTES && bytes.limit() == bytes.capacity())
        bytes.rewind()
        interpreter.run(bytes, output)
        return output[0].copyOf()
    }

    /** Probabilities [EXW, other, healthy] for the tile whose top-left corner is (x, y). */
    fun classify(scene: SceneRgb, x: Int, y: Int): FloatArray {
        scene.writeTile(x, y, input)
        val raw = logits(input)
        val logits = FloatArray(3) { (raw[it].toInt() - outZero) * outScale }
        val m = logits.max()
        val e = FloatArray(3) { exp(logits[it] - m) }
        val s = e.sum()
        return FloatArray(3) { e[it] / s }
    }

    override fun close() = interpreter.close()
}
