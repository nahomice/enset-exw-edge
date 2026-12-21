package et.edu.aau.exw

/** Frozen synthetic-validation decisions, keyed by the bytes of the deployed model. */
data class OperatingPoint(val tile: Double, val farm: Double) {
    fun inspect(risk: Double) = if (farm == 0.0) risk > 0.0 else risk >= farm

    companion object {
        // results/f_series/F01/report.json: archive CB12, cuts.int8["1"].
        private const val CB12 = "00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6"

        fun forModel(sha256: String): OperatingPoint? = when (sha256) {
            CB12 -> OperatingPoint(tile = 0.1349959969520569, farm = 0.08646616541353383)
            else -> null
        }
    }
}
