package et.edu.aau.exw

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class BenchmarkInputsTest {
    @Test fun reconstructsSignedPythonInputs() {
        val workload = BenchmarkInputs() // rejects any scene or packed-byte SHA mismatch
        assertEquals(64, workload.tiles.size)
        assertEquals(listOf(266, 266, 266), workload.scenes.map { it.size })
    }
}
