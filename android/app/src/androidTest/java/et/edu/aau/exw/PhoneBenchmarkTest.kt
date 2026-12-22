package et.edu.aau.exw

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.time.Instant
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Explicit physical-device measurement only. The default instrumentation suite skips it. */
@RunWith(AndroidJUnit4::class)
class PhoneBenchmarkTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    private fun conditions(): JSONObject {
        val battery = context.getSystemService(BatteryManager::class.java)
        val power = context.getSystemService(PowerManager::class.java)
        val intent = checkNotNull(context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)))
        val resolver = context.contentResolver
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
        val charge = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
        val temp = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
        return JSONObject()
            .put("utc", Instant.now().toString())
            .put("charging", battery.isCharging)
            .put("plugged", intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1))
            .put("battery_pct", if (level >= 0 && scale > 0) 100.0 * level / scale else JSONObject.NULL)
            .put("charge_uah", if (charge > 0) charge else JSONObject.NULL)
            .put("battery_temp_c", if (temp != Int.MIN_VALUE) temp / 10.0 else JSONObject.NULL)
            .put("thermal_status", if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else JSONObject.NULL)
            .put("screen_interactive", power.isInteractive)
            .put("brightness_setting", Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS, -1))
            .put("airplane_mode", Settings.Global.getInt(resolver, Settings.Global.AIRPLANE_MODE_ON, -1))
    }

    private fun infer(model: TileClassifier, inputs: List<ByteBuffer>) {
        for (tile in inputs) model.logits(tile)
    }

    @Test fun physicalPhoneOnly() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("exwBenchmark") == "physical")
        check(!Build.FINGERPRINT.startsWith("generic") && !Build.MODEL.startsWith("sdk_") &&
            Build.HARDWARE !in listOf("ranchu", "goldfish")) { "Physical phone required" }
        val runId = requireNotNull(args.getString("runId"))
        require(runId.matches(Regex("[a-f0-9]{32}")))
        val threads = requireNotNull(args.getString("threads")).toInt()
        require(threads in listOf(1, 2, 4))
        val output = File(context.filesDir, "bench_$runId.json")
        check(!output.exists())
        val inputs = BenchmarkInputs()
        val warmup = 5
        val repeats = 30
        val tileNs = Array(repeats) { LongArray(inputs.tiles.size) }
        val sceneNs = Array(repeats) { LongArray(inputs.scenes.size) }
        val report = JSONObject().put("run_id", runId).put("input", inputs.index)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT)
            .put("abi", Build.SUPPORTED_ABIS.first()).put("model_sha256", BuildConfig.MODEL_SHA256)
            .put("threads", threads).put("delegate", "CPU, XNNPACK requested")
            .put("warmup", warmup).put("repeats", repeats).put("scope", "prepacked TileClassifier.logits")
        TileClassifier(context, threads = threads).use { classifier ->
            repeat(warmup) {
                infer(classifier, inputs.tiles)
                for (scene in inputs.scenes) infer(classifier, scene)
            }
            report.put("start", conditions())
            repeat(repeats) { r ->
                for (i in inputs.tiles.indices) {
                    val tile = inputs.tiles[i]
                    val start = SystemClock.elapsedRealtimeNanos()
                    classifier.logits(tile)
                    tileNs[r][i] = SystemClock.elapsedRealtimeNanos() - start
                }
                for (i in inputs.scenes.indices) {
                    val scene = inputs.scenes[i]
                    val start = SystemClock.elapsedRealtimeNanos()
                    infer(classifier, scene)
                    sceneNs[r][i] = SystemClock.elapsedRealtimeNanos() - start
                }
            }
            report.put("end", conditions())
            report.put("tile_ns", JSONArray(tileNs.map { JSONArray(it.toList()) }))
            report.put("scene_ns", JSONArray(sceneNs.map { JSONArray(it.toList()) }))
            if (args.getString("chargeCounter") == "yes") {
                val trials = JSONArray()
                repeat(3) {
                    val before = conditions()
                    repeat(300) { infer(classifier, inputs.scenes[it % inputs.scenes.size]) }
                    trials.put(JSONObject().put("images", 300).put("start", before).put("end", conditions()))
                }
                report.put("charge_trials", trials)
            }
        }
        check(output.createNewFile())
        output.writeText(report.toString())
        println("EXW_BENCH_COMPLETE $runId")
    }
}
