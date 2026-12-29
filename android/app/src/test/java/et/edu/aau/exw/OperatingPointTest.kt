package et.edu.aau.exw

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OperatingPointTest {
    @Test fun packagedRuleMatchesManifestAndRequiresStrictImageCutoff() {
        val point = checkNotNull(OperatingPoint.forModel(BuildConfig.MODEL_SHA256, BuildConfig.MODEL_PROFILE))
        assertEquals(BuildConfig.TILE_THRESHOLD, point.tile, 0.0)
        assertEquals(BuildConfig.FARM_THRESHOLD, point.farm, 0.0)
        assertEquals(BuildConfig.SATURATION_TARGET, point.saturationTarget, 0.0)
        assertEquals(BuildConfig.SATURATION_MAX_GAIN, point.saturationMaxGain, 0.0)
        assertFalse(point.inspect(point.farm))
        assertTrue(point.inspect(Math.nextUp(point.farm)))
        assertNull(OperatingPoint.forModel(BuildConfig.MODEL_SHA256, "unknown"))
    }

    @Test fun realV1ModelUsesCalibratedOnePercentOperatingPoint() {
        val point = checkNotNull(OperatingPoint.forModel(OperatingPoint.REAL_V1_SHA256))
        assertEquals(0.7074645161628724, point.tile, 0.0)
        assertEquals(0.041353383458646614, point.farm, 0.0)
        val r = RiskScorer.score(floatArrayOf(0.70f, 0.72f), 1, 2, point.tile)
        assertArrayEquals(booleanArrayOf(false, true), r.flagged)
        assertFalse(point.inspect(1.0 / 25.0))
        assertTrue(point.inspect(1.0 / 24.0))
    }

    @Test fun legacySmallModelProfileRemainsBoundForOldHistory() {
        val point = checkNotNull(OperatingPoint.forModel(OperatingPoint.SMALL_SHA256))
        assertEquals(0.5, point.tile, 0.0)
        assertEquals(0.05, point.farm, 0.0)
        val below = Math.nextDown(0.5f)
        val r = RiskScorer.score(floatArrayOf(below, 0.5f), 1, 2, point.tile)
        assertArrayEquals(booleanArrayOf(false, true), r.flagged)
        assertFalse(point.inspect(1.0 / 20.0))
        assertTrue(point.inspect(2.0 / 20.0))
    }

    @Test fun unknownModelAndZeroRiskDoNotGetAutomaticVerdicts() {
        assertNull(OperatingPoint.forModel("0".repeat(64)))
        assertFalse(OperatingPoint(0.5, 0.05).inspect(0.0))
    }
}
