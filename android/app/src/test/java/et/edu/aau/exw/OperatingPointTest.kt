package et.edu.aau.exw

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OperatingPointTest {
    @Test fun excludesTiedNegativeButIncludesFollowingFloat() {
        val point = checkNotNull(OperatingPoint.forModel(
            "00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6"))
        val tied = 0.13499599695205688f
        val r = RiskScorer.score(floatArrayOf(tied, Math.nextUp(tied)), 1, 2, point.tile)
        assertArrayEquals(booleanArrayOf(false, true), r.flagged)
        assertTrue(point.inspect(23.0 / 266))
        assertFalse(point.inspect(22.0 / 266))
    }

    @Test fun unknownModelAndZeroRiskDoNotGetAutomaticVerdicts() {
        assertNull(OperatingPoint.forModel("0".repeat(64)))
        assertFalse(OperatingPoint(0.5, 0.0).inspect(0.0))
    }
}
