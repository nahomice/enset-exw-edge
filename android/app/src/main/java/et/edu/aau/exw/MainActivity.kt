package et.edu.aau.exw

import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import java.util.concurrent.Executors

/** Pick a wide-view photo -> tile -> INT8 model -> heat map + risk score. Everything happens on the phone. */
class MainActivity : AppCompatActivity() {
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var classifier: TileClassifier

    private val picker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) analyze(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        classifier = TileClassifier(this)
        findViewById<Button>(R.id.pickButton).setOnClickListener { picker.launch("image/*") }
    }

    private fun analyze(uri: Uri) {
        val text = findViewById<TextView>(R.id.resultText)
        text.setText(R.string.analyzing)
        val pick = findViewById<Button>(R.id.pickButton)
        pick.isEnabled = false
        worker.execute {
            val scene = try {
                PhotoDecoder.read(contentResolver, uri)
            } catch (e: Exception) {
                runOnUiThread {
                    text.setText(R.string.photo_error)
                    pick.isEnabled = true
                }
                return@execute
            }
            val t0 = SystemClock.elapsedRealtime()
            val grid = Tiler.grid(scene.height, scene.width, SceneRgb.TILE, SceneRgb.STRIDE)
            val p = FloatArray(grid.rows * grid.cols)
            var k = 0
            for (y in grid.ys) for (x in grid.xs) p[k++] = classifier.classify(scene, x, y)[0]
            val profile = OperatingPoint.forModel(BuildConfig.MODEL_SHA256)
            val res = profile?.let { RiskScorer.score(p, grid.rows, grid.cols, it.tile) }
            val bmp = Bitmap.createBitmap(scene.pixels, scene.width, scene.height, Bitmap.Config.ARGB_8888)
            val overlay = HeatmapOverlay.render(bmp, grid, p)
            val ms = SystemClock.elapsedRealtime() - t0
            runOnUiThread {
                if (isDestroyed || isFinishing) return@runOnUiThread
                pick.isEnabled = true
                findViewById<ImageView>(R.id.imageView).setImageBitmap(overlay)
                text.text = if (profile == null || res == null) {
                    getString(R.string.uncalibrated)
                } else {
                    val verdict = getString(if (profile.inspect(res.risk)) R.string.result_flagged else R.string.result_clear)
                    "$verdict\nrisk R=%.2f  clusters=%d  tiles=%d  %d ms".format(res.risk, res.clusters, p.size, ms)
                }
            }
        }
    }

    override fun onDestroy() {
        worker.execute { classifier.close() }
        worker.shutdown()
        super.onDestroy()
    }

}
