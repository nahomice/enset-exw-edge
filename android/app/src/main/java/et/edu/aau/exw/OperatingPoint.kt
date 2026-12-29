package et.edu.aau.exw

/** Decision profile bound to the deployed model bytes. */
data class OperatingPoint(
    val tile: Double,
    val farm: Double,
    val saturationTarget: Double = 0.0,
    val saturationMaxGain: Double = 1.0,
) {
    fun inspect(risk: Double): Boolean = risk > farm

    companion object {
        const val REAL_V1_SHA256 = "2982b5d703c9e8616b878d373942476df3cfb278e715b0d285891835ae14a8aa"
        const val SMALL_SHA256 = "4781d760dd7359fbd3d5afcbb60efbf867c3bfafd93449d5883c0135369a45db"

        fun forModel(sha256: String, profile: String = ""): OperatingPoint? = when {
            sha256 == REAL_V1_SHA256 && profile == "real_v1_s0_scene_v1" ->
                OperatingPoint(tile = 0.60, farm = 0.025, saturationTarget = 0.46, saturationMaxGain = 1.35)
            sha256 == REAL_V1_SHA256 && profile.isEmpty() ->
                OperatingPoint(tile = 0.7074645161628724, farm = 0.041353383458646614)
            sha256 == SMALL_SHA256 && (profile.isEmpty() || profile == "legacy_small") ->
                OperatingPoint(tile = 0.5, farm = 0.05)
            else -> null
        }
    }
}
