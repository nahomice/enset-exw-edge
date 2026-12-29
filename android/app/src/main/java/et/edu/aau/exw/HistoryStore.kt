package et.edu.aau.exw

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import org.json.JSONArray

data class TopCrop(val p: Double, val bitmap: Bitmap)

data class ResultPayload(
    val record: ScanRecord,
    val original: Bitmap,
    val overlay: Bitmap,
    val crops: List<TopCrop>,
)

data class NewTopRegion(val p: Double, val x: Int, val y: Int, val bitmap: Bitmap)

object HistoryStore {
    private const val DIR = "history"
    private const val INDEX = "index.json"
    private const val MAX_RECORDS = 20
    private const val IMAGE_SIDE = 1280
    private const val THUMB_SIDE = 200

    private fun directory(context: Context): File =
        File(context.filesDir, DIR).apply { mkdirs() }

    fun file(context: Context, name: String): File = File(directory(context), name)

    fun loadAll(context: Context): List<ScanRecord> {
        val index = File(directory(context), INDEX)
        if (!index.isFile) return emptyList()
        return try {
            val array = JSONArray(index.readText())
            val records = mutableListOf<ScanRecord>()
            for (i in 0 until array.length()) {
                val item = array.optJSONObject(i) ?: continue
                try {
                    records.add(ScanRecord.fromJson(item))
                } catch (_: Exception) {
                }
            }
            records.sortedByDescending { it.timestamp }
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun save(
        context: Context,
        verdict: String,
        risk: Double,
        flaggedTiles: Int,
        totalTiles: Int,
        clusters: Int,
        elapsedMs: Long,
        width: Int,
        height: Int,
        original: Bitmap,
        overlay: Bitmap,
        tops: List<NewTopRegion>,
    ): ScanRecord {
        val dir = directory(context)
        val timestamp = System.currentTimeMillis()
        val id = timestamp.toString()
        val originalName = "${id}_original.jpg"
        val overlayName = "${id}_overlay.jpg"
        val thumbName = "${id}_thumb.jpg"
        writeScaledJpeg(File(dir, originalName), original, IMAGE_SIDE)
        writeScaledJpeg(File(dir, overlayName), overlay, IMAGE_SIDE)
        writeScaledJpeg(File(dir, thumbName), overlay, THUMB_SIDE)
        val regions = tops.mapIndexed { index, top ->
            val cropName = "${id}_tile${index + 1}.jpg"
            writeJpeg(File(dir, cropName), top.bitmap)
            TopRegion(top.p, top.x, top.y, cropName)
        }
        val record = ScanRecord(
            id = id,
            timestamp = timestamp,
            verdict = verdict,
            risk = risk,
            flaggedTiles = flaggedTiles,
            totalTiles = totalTiles,
            clusters = clusters,
            elapsedMs = elapsedMs,
            width = width,
            height = height,
            modelName = BuildConfig.MODEL_NAME,
            modelSha256 = BuildConfig.MODEL_SHA256,
            modelProfile = BuildConfig.MODEL_PROFILE,
            originalFile = originalName,
            overlayFile = overlayName,
            thumbFile = thumbName,
            topRegions = regions,
        )
        val records = loadAll(context).toMutableList()
        records.add(0, record)
        while (records.size > MAX_RECORDS) {
            deleteFiles(dir, records.removeAt(records.lastIndex))
        }
        writeIndex(dir, records)
        return record
    }

    fun loadPayload(context: Context, record: ScanRecord): ResultPayload? {
        val dir = directory(context)
        val original = decodeFile(File(dir, record.originalFile)) ?: return null
        val overlay = decodeFile(File(dir, record.overlayFile))
        if (overlay == null) {
            original.recycle()
            return null
        }
        val crops = record.topRegions.mapNotNull { region ->
            decodeFile(File(dir, region.cropFile))?.let { TopCrop(region.p, it) }
        }
        return ResultPayload(record, original, overlay, crops)
    }

    fun delete(context: Context, record: ScanRecord) {
        val dir = directory(context)
        deleteFiles(dir, record)
        writeIndex(dir, loadAll(context).filterNot { it.id == record.id })
    }

    fun clear(context: Context) {
        val dir = directory(context)
        dir.listFiles()?.forEach { it.delete() }
    }

    private fun writeIndex(dir: File, records: List<ScanRecord>) {
        val array = JSONArray()
        for (record in records) array.put(record.toJson())
        val target = File(dir, INDEX)
        val temp = File(dir, "$INDEX.tmp")
        temp.writeText(array.toString())
        if (target.exists() && !target.delete()) {
            temp.delete()
            throw IOException("Could not replace history index")
        }
        if (!temp.renameTo(target)) {
            target.writeText(array.toString())
            temp.delete()
        }
    }

    private fun deleteFiles(dir: File, record: ScanRecord) {
        val names = mutableListOf(record.originalFile, record.overlayFile, record.thumbFile)
        names.addAll(record.topRegions.map { it.cropFile })
        for (name in names) {
            if (name.isBlank()) continue
            val file = File(dir, name)
            if (file.parentFile?.canonicalFile == dir.canonicalFile) file.delete()
        }
    }

    private fun writeScaledJpeg(file: File, source: Bitmap, maxSide: Int) {
        val maxDim = maxOf(source.width, source.height)
        if (maxDim <= maxSide) {
            writeJpeg(file, source)
            return
        }
        val ratio = maxSide.toFloat() / maxDim
        val scaled = Bitmap.createScaledBitmap(
            source,
            (source.width * ratio).toInt().coerceAtLeast(1),
            (source.height * ratio).toInt().coerceAtLeast(1),
            true,
        )
        try {
            writeJpeg(file, scaled)
        } finally {
            if (scaled !== source) scaled.recycle()
        }
    }

    private fun writeJpeg(file: File, bitmap: Bitmap) {
        FileOutputStream(file).use { out ->
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 88, out)) {
                throw IOException("JPEG encode failed")
            }
        }
    }

    private fun decodeFile(file: File): Bitmap? {
        if (!file.isFile) return null
        return BitmapFactory.decodeFile(file.absolutePath)
    }
}
