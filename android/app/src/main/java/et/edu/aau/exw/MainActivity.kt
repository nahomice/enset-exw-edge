package et.edu.aau.exw

import android.content.ActivityNotFoundException
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors
import kotlin.math.max

/** Offline wide-view enset screening: pick or capture a photo, tile, run the INT8 model and show a heatmap. */
class MainActivity : AppCompatActivity() {
    private enum class Tab { HOME, SCAN, HISTORY, ABOUT }

    private enum class Screen(val tab: Tab) {
        HOME(Tab.HOME),
        SCAN(Tab.SCAN),
        PROCESSING(Tab.SCAN),
        RESULT(Tab.SCAN),
        HISTORY(Tab.HISTORY),
        ABOUT(Tab.ABOUT),
    }

    private data class NavBinding(val root: View, val icon: ImageView, val label: TextView)

    private data class VerdictStyle(val card: Int, val ink: Int, val icon: Int, val title: Int, val body: Int)

    private val worker = Executors.newSingleThreadExecutor()
    private val loader = Executors.newSingleThreadExecutor()
    private lateinit var classifier: TileClassifier
    private lateinit var screenContainer: FrameLayout
    private lateinit var appBarTitle: TextView
    private lateinit var appBarSubtitle: TextView
    private lateinit var backButton: ImageButton
    private lateinit var navBindings: Map<Tab, NavBinding>

    private var currentScreen: Screen? = null
    @Volatile
    private var activeJobId = 0
    private var jobCounter = 0
    private var openToken = 0
    private var pendingUri: Uri? = null
    private var pendingCameraUri: Uri? = null
    private var currentPayload: ResultPayload? = null
    private var resultSaved = true
    private var showingOverlay = true
    private var resultImageView: ImageView? = null
    private var resultLegendRow: View? = null
    private var resultHeatmapButton: Button? = null
    private var resultOriginalButton: Button? = null

    private val picker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) analyze(uri)
    }

    private val camera = registerForActivityResult(ActivityResultContracts.TakePicture()) { saved: Boolean ->
        val uri = pendingCameraUri
        pendingCameraUri = null
        if (saved && uri != null) analyze(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        classifier = TileClassifier(this)
        bindChrome()
        navBindings.forEach { (tab, binding) -> binding.root.setOnClickListener { navigateToTab(tab) } }
        backButton.setOnClickListener { navigateBack() }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (!navigateBack()) {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                    isEnabled = true
                }
            }
        })
        pendingCameraUri = savedInstanceState?.getString(KEY_CAMERA_URI)?.let { Uri.parse(it) }
        val restored = savedInstanceState?.getString(KEY_SCREEN)?.let { name ->
            Screen.values().firstOrNull { it.name == name }
        }
        val initial = when (restored) {
            Screen.SCAN, Screen.HISTORY, Screen.ABOUT -> restored
            else -> Screen.HOME
        }
        showScreen(initial)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_SCREEN, currentScreen?.name)
        pendingCameraUri?.let { outState.putString(KEY_CAMERA_URI, it.toString()) }
    }

    private fun bindChrome() {
        screenContainer = findViewById(R.id.screenContainer)
        appBarTitle = findViewById(R.id.appBarTitle)
        appBarSubtitle = findViewById(R.id.appBarSubtitle)
        backButton = findViewById(R.id.backButton)
        navBindings = mapOf(
            Tab.HOME to NavBinding(findViewById(R.id.navHome), findViewById(R.id.navHomeIcon), findViewById(R.id.navHomeLabel)),
            Tab.SCAN to NavBinding(findViewById(R.id.navScan), findViewById(R.id.navScanIcon), findViewById(R.id.navScanLabel)),
            Tab.HISTORY to NavBinding(findViewById(R.id.navHistory), findViewById(R.id.navHistoryIcon), findViewById(R.id.navHistoryLabel)),
            Tab.ABOUT to NavBinding(findViewById(R.id.navAbout), findViewById(R.id.navAboutIcon), findViewById(R.id.navAboutLabel)),
        )
    }

    private fun layoutFor(screen: Screen): Int = when (screen) {
        Screen.HOME -> R.layout.screen_home
        Screen.SCAN -> R.layout.screen_scan
        Screen.PROCESSING -> R.layout.screen_processing
        Screen.RESULT -> R.layout.screen_result
        Screen.HISTORY -> R.layout.screen_history
        Screen.ABOUT -> R.layout.screen_about
    }

    private fun showScreen(target: Screen) {
        if (target == Screen.RESULT && currentPayload == null) {
            showScreen(Screen.HOME)
            return
        }
        openToken++
        screenContainer.removeAllViews()
        if (currentScreen == Screen.RESULT && target != Screen.RESULT) clearResult()
        currentScreen = target
        val view = layoutInflater.inflate(layoutFor(target), screenContainer, false)
        screenContainer.addView(view)
        when (target) {
            Screen.HOME -> bindHome(view)
            Screen.SCAN -> bindScan(view)
            Screen.PROCESSING -> bindProcessing(view)
            Screen.RESULT -> bindResult(view, currentPayload!!, resultSaved)
            Screen.HISTORY -> bindHistory(view)
            Screen.ABOUT -> bindAbout(view)
        }
        updateChrome(target)
    }

    private fun updateChrome(screen: Screen) {
        val titleRes: Int
        val subtitleRes: Int
        when (screen) {
            Screen.HOME -> { titleRes = R.string.title_home; subtitleRes = R.string.subtitle_home }
            Screen.SCAN -> { titleRes = R.string.title_scan; subtitleRes = R.string.subtitle_scan }
            Screen.PROCESSING -> { titleRes = R.string.title_processing; subtitleRes = R.string.subtitle_processing }
            Screen.RESULT -> { titleRes = R.string.title_result; subtitleRes = R.string.subtitle_result }
            Screen.HISTORY -> { titleRes = R.string.title_history; subtitleRes = R.string.subtitle_history }
            Screen.ABOUT -> { titleRes = R.string.title_about; subtitleRes = R.string.subtitle_about }
        }
        appBarTitle.setText(titleRes)
        appBarSubtitle.setText(subtitleRes)
        backButton.visibility = if (screen == Screen.HOME) View.GONE else View.VISIBLE
        for ((tab, binding) in navBindings) {
            val active = tab == screen.tab
            val color = ContextCompat.getColor(this, if (active) R.color.primary else R.color.text_tertiary)
            binding.icon.setColorFilter(color)
            binding.label.setTextColor(color)
            binding.root.isSelected = active
        }
    }

    private fun navigateToTab(tab: Tab) {
        if (tab == Tab.SCAN && currentScreen == Screen.PROCESSING) return
        if (activeJobId != 0) activeJobId = 0
        val target = when (tab) {
            Tab.HOME -> Screen.HOME
            Tab.SCAN -> Screen.SCAN
            Tab.HISTORY -> Screen.HISTORY
            Tab.ABOUT -> Screen.ABOUT
        }
        showScreen(target)
    }

    private fun navigateBack(): Boolean {
        return when (currentScreen) {
            Screen.HOME, null -> false
            Screen.PROCESSING -> {
                activeJobId = 0
                showScreen(Screen.SCAN)
                true
            }
            Screen.RESULT, Screen.SCAN, Screen.HISTORY, Screen.ABOUT -> {
                showScreen(Screen.HOME)
                true
            }
        }
    }
    // ---- Home / scan / about -------------------------------------------------

    private fun bindHome(view: View) {
        view.findViewById<Button>(R.id.homeAnalyzeButton).setOnClickListener { showScreen(Screen.SCAN) }
        view.findViewById<TextView>(R.id.homeModelName).text = BuildConfig.MODEL_NAME
        view.findViewById<TextView>(R.id.homeModelMeta).text =
            getString(R.string.about_model_stats, BuildConfig.MODEL_PARAMS, modelKb())
        view.findViewById<TextView>(R.id.homeModelLink).setOnClickListener { showScreen(Screen.ABOUT) }

        val latest = HistoryStore.loadAll(this).firstOrNull()
        val card = view.findViewById<View>(R.id.homeLastCard)
        val empty = view.findViewById<View>(R.id.homeEmptyCard)
        if (latest == null) {
            card.visibility = View.GONE
            empty.visibility = View.VISIBLE
        } else {
            card.visibility = View.VISIBLE
            empty.visibility = View.GONE
            val style = verdictStyle(latest.verdict)
            val verdict = view.findViewById<TextView>(R.id.homeLastVerdict)
            verdict.text = getString(style.title)
            verdict.setTextColor(ContextCompat.getColor(this, style.ink))
            view.findViewById<TextView>(R.id.homeLastMeta).text = getString(
                R.string.home_last_meta,
                latest.risk * 100.0,
                latest.flaggedTiles,
                formatWhen(latest.timestamp),
            )
            val thumb = view.findViewById<ImageView>(R.id.homeLastThumb)
            val file = HistoryStore.file(this, latest.thumbFile)
            if (latest.thumbFile.isNotBlank() && file.isFile) {
                BitmapFactory.decodeFile(file.absolutePath)?.let { thumb.setImageBitmap(it) }
            }
            card.setOnClickListener { openRecord(latest) }
        }
    }

    private fun bindScan(view: View) {
        view.findViewById<Button>(R.id.scanCameraButton).setOnClickListener { launchCamera() }
        view.findViewById<Button>(R.id.scanGalleryButton).setOnClickListener { launchGallery() }
    }

    private fun bindAbout(view: View) {
        view.findViewById<TextView>(R.id.aboutModelName).text =
            getString(R.string.about_model_name, BuildConfig.MODEL_NAME)
        view.findViewById<TextView>(R.id.aboutModelStats).text =
            getString(R.string.about_model_stats, BuildConfig.MODEL_PARAMS, modelKb())
        view.findViewById<TextView>(R.id.aboutSha).text =
            getString(R.string.about_sha, BuildConfig.MODEL_SHA256)
        val tileRule = view.findViewById<TextView>(R.id.aboutDecisionTile)
        val farmRule = view.findViewById<TextView>(R.id.aboutDecisionFarm)
        val profile = OperatingPoint.forModel(BuildConfig.MODEL_SHA256, BuildConfig.MODEL_PROFILE)
        if (profile == null) {
            tileRule.text = getString(R.string.result_uncalibrated_body)
            farmRule.visibility = View.GONE
        } else {
            tileRule.text = getString(R.string.about_tile_rule, profile.tile)
            farmRule.text = getString(R.string.about_farm_rule, profile.farm * 100.0)
        }
        view.findViewById<TextView>(R.id.aboutFooter).text =
            getString(R.string.about_footer, BuildConfig.VERSION_NAME, BuildConfig.VERSION_CODE.toString())
        view.findViewById<Button>(R.id.aboutClearButton).setOnClickListener {
            confirmClearHistory {
                Toast.makeText(this, R.string.history_cleared, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun launchCamera() {
        try {
            val dir = File(cacheDir, "camera")
            if (!dir.exists() && !dir.mkdirs()) throw IllegalStateException("Cannot create camera cache")
            dir.listFiles()?.forEach { it.delete() }
            val file = File(dir, "capture_${System.currentTimeMillis()}.jpg")
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            pendingCameraUri = uri
            camera.launch(uri)
        } catch (e: ActivityNotFoundException) {
            pendingCameraUri = null
            showErrorDialog(R.string.scan_error_camera_title, R.string.scan_error_camera)
        } catch (e: Exception) {
            pendingCameraUri = null
            showErrorDialog(R.string.scan_error_camera_title, R.string.scan_error_camera)
        }
    }

    private fun launchGallery() {
        try {
            picker.launch("image/*")
        } catch (e: ActivityNotFoundException) {
            showErrorDialog(R.string.scan_error_gallery_title, R.string.scan_error_gallery)
        } catch (e: Exception) {
            showErrorDialog(R.string.scan_error_gallery_title, R.string.scan_error_gallery)
        }
    }

    private fun showErrorDialog(titleRes: Int, messageRes: Int) {
        AlertDialog.Builder(this)
            .setTitle(titleRes)
            .setMessage(messageRes)
            .setPositiveButton(android.R.string.ok, null)
            .show()
    }
    // ---- Analysis ------------------------------------------------------------

    private fun analyze(uri: Uri) {
        if (activeJobId != 0) return
        pendingUri = uri
        val jobId = ++jobCounter
        activeJobId = jobId
        showScreen(Screen.PROCESSING)
        worker.execute { runAnalysis(jobId, uri) }
    }

    private fun runAnalysis(jobId: Int, uri: Uri) {
        try {
            checkActive(jobId)
            val started = SystemClock.elapsedRealtime()
            val scene = PhotoDecoder.read(contentResolver, uri)
            checkActive(jobId)
            val profile = OperatingPoint.forModel(BuildConfig.MODEL_SHA256, BuildConfig.MODEL_PROFILE)
            val inferenceScene = profile?.let { scene.forInference(it.saturationTarget, it.saturationMaxGain) } ?: scene
            val grid = Tiler.grid(scene.height, scene.width, SceneRgb.TILE, SceneRgb.STRIDE)
            val total = grid.rows * grid.cols
            val probabilities = FloatArray(total)
            val progressEvery = max(1, total / 20)
            var index = 0
            var done = 0
            for (y in grid.ys) {
                for (x in grid.xs) {
                    checkActive(jobId)
                    probabilities[index++] = classifier.classify(inferenceScene, x, y)[0]
                    done++
                    if (done == total || done % progressEvery == 0) postProgress(jobId, done, total)
                }
            }
            checkActive(jobId)
            val scored = RiskScorer.score(probabilities, grid.rows, grid.cols, profile?.tile ?: DEFAULT_TILE)
            val verdict = when {
                profile == null -> Verdict.UNCALIBRATED
                profile.inspect(scored.risk) -> Verdict.FLAGGED
                else -> Verdict.CLEAR
            }
            val opaque = IntArray(scene.pixels.size) { scene.pixels[it] or OPAQUE_ALPHA }
            val original = Bitmap.createBitmap(opaque, scene.width, scene.height, Bitmap.Config.ARGB_8888)
            val overlay = HeatmapOverlay.render(original, grid, probabilities)
            val tops = probabilities.indices.sortedByDescending { probabilities[it] }.take(3).map { flat ->
                val row = flat / grid.cols
                val col = flat % grid.cols
                NewTopRegion(
                    p = probabilities[flat].toDouble(),
                    x = grid.xs[col],
                    y = grid.ys[row],
                    bitmap = Bitmap.createBitmap(original, grid.xs[col], grid.ys[row], SceneRgb.TILE, SceneRgb.TILE),
                )
            }
            val elapsed = SystemClock.elapsedRealtime() - started
            checkActive(jobId)
            postSaving(jobId)
            val flagged = scored.flagged.count { it }
            val savedRecord = try {
                HistoryStore.save(
                    context = applicationContext,
                    verdict = verdict,
                    risk = scored.risk,
                    flaggedTiles = flagged,
                    totalTiles = total,
                    clusters = scored.clusters,
                    elapsedMs = elapsed,
                    width = scene.width,
                    height = scene.height,
                    original = original,
                    overlay = overlay,
                    tops = tops,
                )
            } catch (e: Exception) {
                null
            }
            val record = savedRecord ?: ScanRecord(
                id = "",
                timestamp = System.currentTimeMillis(),
                verdict = verdict,
                risk = scored.risk,
                flaggedTiles = flagged,
                totalTiles = total,
                clusters = scored.clusters,
                elapsedMs = elapsed,
                width = scene.width,
                height = scene.height,
                modelName = BuildConfig.MODEL_NAME,
                modelSha256 = BuildConfig.MODEL_SHA256,
                modelProfile = BuildConfig.MODEL_PROFILE,
                originalFile = "",
                overlayFile = "",
                thumbFile = "",
                topRegions = emptyList(),
            )
            val payload = ResultPayload(record, original, overlay, tops.map { TopCrop(it.p, it.bitmap) })
            runOnUiThread {
                if (jobId != activeJobId) {
                    releasePayload(payload)
                    return@runOnUiThread
                }
                activeJobId = 0
                presentResult(payload, savedRecord != null)
            }
        } catch (e: CancellationException) {
            // The job was cancelled or superseded; nothing is saved.
        } catch (e: Exception) {
            postFailure(jobId)
        } catch (e: OutOfMemoryError) {
            postFailure(jobId)
        }
    }

    private fun checkActive(jobId: Int) {
        if (jobId != activeJobId) throw CancellationException("Analysis superseded")
    }

    private fun postProgress(jobId: Int, done: Int, total: Int) {
        runOnUiThread {
            if (jobId == activeJobId && currentScreen == Screen.PROCESSING) {
                screenContainer.findViewById<TextView>(R.id.processingStatus)?.text =
                    getString(R.string.processing_scoring, done, total)
            }
        }
    }

    private fun postSaving(jobId: Int) {
        runOnUiThread {
            if (jobId == activeJobId && currentScreen == Screen.PROCESSING) {
                screenContainer.findViewById<TextView>(R.id.processingStatus)?.text =
                    getString(R.string.processing_saving)
            }
        }
    }

    private fun postFailure(jobId: Int) {
        runOnUiThread {
            if (jobId != activeJobId) return@runOnUiThread
            activeJobId = 0
            if (currentScreen == Screen.PROCESSING) {
                screenContainer.findViewById<View>(R.id.processingRunningGroup)?.visibility = View.GONE
                screenContainer.findViewById<View>(R.id.processingErrorGroup)?.visibility = View.VISIBLE
            }
        }
    }

    private fun presentResult(payload: ResultPayload, saved: Boolean) {
        val previous = currentPayload
        if (previous != null && previous !== payload) {
            resultImageView?.setImageDrawable(null)
            releasePayload(previous)
        }
        resultSaved = saved
        currentPayload = payload
        showScreen(Screen.RESULT)
    }

    private fun bindProcessing(view: View) {
        view.findViewById<TextView>(R.id.processingDetail).text =
            getString(R.string.processing_detail, BuildConfig.MODEL_NAME)
        view.findViewById<Button>(R.id.processingRetryButton).setOnClickListener {
            val uri = pendingUri
            if (uri != null) analyze(uri) else showScreen(Screen.SCAN)
        }
        view.findViewById<Button>(R.id.processingChooseButton).setOnClickListener {
            pendingUri = null
            showScreen(Screen.SCAN)
        }
    }
    // ---- Result --------------------------------------------------------------

    private fun openRecord(record: ScanRecord) {
        val token = ++openToken
        loader.execute {
            val payload = try {
                HistoryStore.loadPayload(applicationContext, record)
            } catch (e: Exception) {
                null
            } catch (e: OutOfMemoryError) {
                null
            }
            runOnUiThread {
                if (token != openToken || isDestroyed || isFinishing) {
                    payload?.let { releasePayload(it) }
                    return@runOnUiThread
                }
                if (payload == null) {
                    Toast.makeText(this, R.string.history_open_failed, Toast.LENGTH_LONG).show()
                    return@runOnUiThread
                }
                presentResult(payload, true)
            }
        }
    }

    private fun bindResult(view: View, payload: ResultPayload, saved: Boolean) {
        val record = payload.record
        showingOverlay = true
        val image = view.findViewById<ImageView>(R.id.resultImage)
        val heatmap = view.findViewById<Button>(R.id.resultHeatmapButton)
        val original = view.findViewById<Button>(R.id.resultOriginalButton)
        resultImageView = image
        resultLegendRow = view.findViewById(R.id.resultLegendRow)
        resultHeatmapButton = heatmap
        resultOriginalButton = original
        image.setImageBitmap(payload.overlay)
        heatmap.setOnClickListener { selectResultImage(true) }
        original.setOnClickListener { selectResultImage(false) }
        updateResultSegment()

        view.findViewById<TextView>(R.id.resultImageMeta).text = getString(
            R.string.result_image_meta, record.width, record.height, record.totalTiles, record.modelName,
        )

        val style = verdictStyle(record.verdict)
        val verdictCard = view.findViewById<LinearLayout>(R.id.resultVerdictCard)
        verdictCard.setBackgroundResource(style.card)
        val verdictIcon = view.findViewById<ImageView>(R.id.resultVerdictIcon)
        verdictIcon.setImageResource(style.icon)
        verdictIcon.imageTintList = ColorStateList.valueOf(ContextCompat.getColor(this, style.ink))
        view.findViewById<TextView>(R.id.resultVerdictTitle).setText(style.title)
        view.findViewById<TextView>(R.id.resultVerdictBody).setText(style.body)

        view.findViewById<TextView>(R.id.resultRiskValue).apply {
            text = getString(R.string.result_risk_percent, record.risk * 100.0)
            setTextColor(ContextCompat.getColor(this@MainActivity, style.ink))
        }
        view.findViewById<TextView>(R.id.resultFlaggedValue).text =
            getString(R.string.result_flag_fraction, record.flaggedTiles, record.totalTiles)
        view.findViewById<TextView>(R.id.resultClustersValue).text = record.clusters.toString()
        view.findViewById<TextView>(R.id.resultTimeValue).text = if (record.elapsedMs < 1000) {
            getString(R.string.result_time_ms, record.elapsedMs)
        } else {
            getString(R.string.result_time_seconds, record.elapsedMs / 1000.0)
        }
        val profile = OperatingPoint.forModel(record.modelSha256, record.modelProfile)
        view.findViewById<TextView>(R.id.resultRuleNote).text = profile?.let {
            getString(R.string.result_rule_note, it.tile, it.farm * 100.0)
        } ?: getString(R.string.result_uncalibrated_body)

        val topRow = view.findViewById<LinearLayout>(R.id.resultTopRow)
        topRow.removeAllViews()
        val gap = dp(8)
        payload.crops.take(3).forEachIndexed { index, crop ->
            val item = layoutInflater.inflate(R.layout.item_top_tile, topRow, false)
            val lp = item.layoutParams as LinearLayout.LayoutParams
            if (index > 0) lp.marginStart = gap
            item.layoutParams = lp
            item.findViewById<ImageView>(R.id.topTileImage).setImageBitmap(crop.bitmap)
            item.findViewById<TextView>(R.id.topTileRank).text = getString(R.string.result_top_rank, index + 1)
            item.findViewById<TextView>(R.id.topTileProb).text = getString(R.string.result_top_prob, crop.p)
            topRow.addView(item)
        }
        view.findViewById<TextView>(R.id.resultModelLine).text =
            getString(R.string.result_model_line, record.modelName, BuildConfig.VERSION_NAME)
        view.findViewById<Button>(R.id.resultAgainButton).setOnClickListener { showScreen(Screen.SCAN) }
        view.findViewById<Button>(R.id.resultDoneButton).setOnClickListener { showScreen(Screen.HOME) }
        if (!saved) Toast.makeText(this, R.string.result_not_saved, Toast.LENGTH_LONG).show()
    }

    private fun selectResultImage(overlay: Boolean) {
        val payload = currentPayload ?: return
        if (showingOverlay == overlay) return
        showingOverlay = overlay
        resultImageView?.setImageBitmap(if (overlay) payload.overlay else payload.original)
        updateResultSegment()
    }

    private fun updateResultSegment() {
        resultHeatmapButton?.isSelected = showingOverlay
        resultOriginalButton?.isSelected = !showingOverlay
        resultLegendRow?.visibility = if (showingOverlay) View.VISIBLE else View.GONE
    }

    private fun clearResult() {
        resultImageView?.setImageDrawable(null)
        resultImageView = null
        resultLegendRow = null
        resultHeatmapButton = null
        resultOriginalButton = null
        currentPayload?.let { releasePayload(it) }
        currentPayload = null
    }

    private fun releasePayload(payload: ResultPayload) {
        if (!payload.original.isRecycled) payload.original.recycle()
        if (!payload.overlay.isRecycled) payload.overlay.recycle()
        for (crop in payload.crops) if (!crop.bitmap.isRecycled) crop.bitmap.recycle()
    }
    // ---- History -------------------------------------------------------------

    private fun bindHistory(view: View) {
        val records = HistoryStore.loadAll(this)
        view.findViewById<TextView>(R.id.historyCount).text =
            resources.getQuantityString(R.plurals.history_count, records.size, records.size)
        val clear = view.findViewById<Button>(R.id.historyClearButton)
        val empty = view.findViewById<View>(R.id.historyEmpty)
        val list = view.findViewById<LinearLayout>(R.id.historyList)
        if (records.isEmpty()) {
            empty.visibility = View.VISIBLE
            list.visibility = View.GONE
            clear.visibility = View.GONE
        } else {
            empty.visibility = View.GONE
            list.visibility = View.VISIBLE
            clear.visibility = View.VISIBLE
            for (record in records) {
                val item = layoutInflater.inflate(R.layout.item_history, list, false)
                val style = verdictStyle(record.verdict)
                val pill = item.findViewById<TextView>(R.id.historyItemVerdict)
                pill.setText(style.title)
                pill.setTextColor(ContextCompat.getColor(this, style.ink))
                pill.backgroundTintList =
                    ColorStateList.valueOf(ContextCompat.getColor(this, verdictPillColor(record.verdict)))
                item.findViewById<TextView>(R.id.historyItemMeta).text = getString(
                    R.string.history_item_meta,
                    record.risk * 100.0,
                    record.flaggedTiles,
                    record.totalTiles,
                    record.clusters,
                )
                item.findViewById<TextView>(R.id.historyItemTime).text = formatWhen(record.timestamp)
                val thumb = item.findViewById<ImageView>(R.id.historyItemThumb)
                val file = HistoryStore.file(this, record.thumbFile)
                if (record.thumbFile.isNotBlank() && file.isFile) {
                    BitmapFactory.decodeFile(file.absolutePath)?.let { thumb.setImageBitmap(it) }
                }
                item.setOnClickListener { openRecord(record) }
                list.addView(item)
            }
        }
        clear.setOnClickListener {
            confirmClearHistory {
                Toast.makeText(this, R.string.history_cleared, Toast.LENGTH_SHORT).show()
                if (currentScreen == Screen.HISTORY) showScreen(Screen.HISTORY)
            }
        }
        view.findViewById<Button>(R.id.historyEmptyButton).setOnClickListener { showScreen(Screen.SCAN) }
    }

    private fun confirmClearHistory(onCleared: () -> Unit) {
        AlertDialog.Builder(this)
            .setTitle(R.string.history_clear_title)
            .setMessage(R.string.history_clear_message)
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.history_clear_confirm) { _, _ ->
                HistoryStore.clear(this)
                onCleared()
            }
            .show()
    }

    private fun verdictStyle(verdict: String): VerdictStyle = when (verdict) {
        Verdict.FLAGGED -> VerdictStyle(
            R.drawable.bg_card_warn, R.color.warn_ink, R.drawable.ic_warning,
            R.string.result_flagged_title, R.string.result_flagged_body,
        )
        Verdict.CLEAR -> VerdictStyle(
            R.drawable.bg_card_success, R.color.success_ink, R.drawable.ic_check_circle,
            R.string.result_clear_title, R.string.result_clear_body,
        )
        else -> VerdictStyle(
            R.drawable.bg_card_neutral, R.color.neutral_ink, R.drawable.ic_info,
            R.string.result_uncalibrated_title, R.string.result_uncalibrated_body,
        )
    }

    private fun verdictPillColor(verdict: String): Int = when (verdict) {
        Verdict.FLAGGED -> R.color.warn_bg
        Verdict.CLEAR -> R.color.success_bg
        else -> R.color.neutral_bg
    }

    private fun modelKb(): Int = (BuildConfig.MODEL_BYTES + 1023) / 1024

    private fun formatWhen(timestamp: Long): String {
        val now = Calendar.getInstance()
        val then = Calendar.getInstance().apply { timeInMillis = timestamp }
        val pattern =
            if (now.get(Calendar.YEAR) == then.get(Calendar.YEAR)) "d MMM, HH:mm" else "d MMM yyyy, HH:mm"
        return SimpleDateFormat(pattern, Locale.getDefault()).format(Date(timestamp))
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        activeJobId = 0
        openToken++
        if (::screenContainer.isInitialized) {
            screenContainer.removeAllViews()
            clearResult()
        }
        if (::classifier.isInitialized) {
            worker.execute { classifier.close() }
        }
        worker.shutdown()
        loader.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val KEY_SCREEN = "screen"
        private const val KEY_CAMERA_URI = "camera_uri"
        private const val DEFAULT_TILE = 0.5
        private const val OPAQUE_ALPHA = -0x1000000
    }
}
