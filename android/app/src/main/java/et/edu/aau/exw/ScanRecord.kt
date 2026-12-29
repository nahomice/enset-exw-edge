package et.edu.aau.exw

import org.json.JSONArray
import org.json.JSONObject

object Verdict {
    const val FLAGGED = "flagged"
    const val CLEAR = "clear"
    const val UNCALIBRATED = "uncalibrated"
}

data class TopRegion(val p: Double, val x: Int, val y: Int, val cropFile: String)

data class ScanRecord(
    val id: String,
    val timestamp: Long,
    val verdict: String,
    val risk: Double,
    val flaggedTiles: Int,
    val totalTiles: Int,
    val clusters: Int,
    val elapsedMs: Long,
    val width: Int,
    val height: Int,
    val modelName: String,
    val modelSha256: String,
    val originalFile: String,
    val overlayFile: String,
    val thumbFile: String,
    val topRegions: List<TopRegion>,
    val modelProfile: String = "",
) {
    fun toJson(): JSONObject {
        val regions = JSONArray()
        for (region in topRegions) {
            regions.put(
                JSONObject()
                    .put("p", region.p)
                    .put("x", region.x)
                    .put("y", region.y)
                    .put("cropFile", region.cropFile)
            )
        }
        return JSONObject()
            .put("id", id)
            .put("timestamp", timestamp)
            .put("verdict", verdict)
            .put("risk", risk)
            .put("flaggedTiles", flaggedTiles)
            .put("totalTiles", totalTiles)
            .put("clusters", clusters)
            .put("elapsedMs", elapsedMs)
            .put("width", width)
            .put("height", height)
            .put("modelName", modelName)
            .put("modelSha256", modelSha256)
            .put("modelProfile", modelProfile)
            .put("originalFile", originalFile)
            .put("overlayFile", overlayFile)
            .put("thumbFile", thumbFile)
            .put("topRegions", regions)
    }

    companion object {
        fun fromJson(json: JSONObject): ScanRecord {
            val regions = mutableListOf<TopRegion>()
            val array = json.optJSONArray("topRegions") ?: JSONArray()
            for (i in 0 until array.length()) {
                val item = array.optJSONObject(i) ?: continue
                regions.add(
                    TopRegion(
                        p = item.optDouble("p"),
                        x = item.optInt("x"),
                        y = item.optInt("y"),
                        cropFile = item.optString("cropFile"),
                    )
                )
            }
            return ScanRecord(
                id = json.getString("id"),
                timestamp = json.getLong("timestamp"),
                verdict = json.getString("verdict"),
                risk = json.getDouble("risk"),
                flaggedTiles = json.getInt("flaggedTiles"),
                totalTiles = json.getInt("totalTiles"),
                clusters = json.getInt("clusters"),
                elapsedMs = json.getLong("elapsedMs"),
                width = json.getInt("width"),
                height = json.getInt("height"),
                modelName = json.optString("modelName"),
                modelSha256 = json.optString("modelSha256"),
                modelProfile = json.optString("modelProfile"),
                originalFile = json.optString("originalFile"),
                overlayFile = json.optString("overlayFile"),
                thumbFile = json.optString("thumbFile"),
                topRegions = regions,
            )
        }
    }
}
