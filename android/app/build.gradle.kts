import groovy.json.JsonSlurper
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val modelFile = layout.projectDirectory.file("src/main/assets/model_int8.tflite")
val modelManifest = rootProject.layout.projectDirectory.file("../fpga/sim/vectors/manifest.json")
val exportHint = "Run scripts/export_hw_files.py --all from the repository root"
check(modelFile.asFile.isFile && modelManifest.asFile.isFile) { exportHint }
val modelHash = MessageDigest.getInstance("SHA-256")
    .digest(providers.fileContents(modelFile).asBytes.get()).joinToString("") { "%02x".format(it) }
val exported = JsonSlurper().parseText(providers.fileContents(modelManifest).asText.get()) as Map<*, *>
check(exported["model_sha256"] == modelHash) { "FPGA/Android model mismatch. $exportHint" }

android {
    namespace = "et.edu.aau.exw"
    compileSdk = 34
    buildFeatures { buildConfig = true }

    defaultConfig {
        applicationId = "et.edu.aau.exw"
        minSdk = 26                       // Android 12 target device (Galaxy A13) is far above this
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"
        buildConfigField("String", "MODEL_SHA256", "\"$modelHash\"")
    }
    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += "tflite" }   // the model must stay uncompressed to be memory-mapped
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("androidx.activity:activity-ktx:1.8.2")
    implementation("org.tensorflow:tensorflow-lite:2.14.0")
    testImplementation("junit:junit:4.13.2")
}
